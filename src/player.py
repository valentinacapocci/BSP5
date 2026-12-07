"""Play originals and splice at most one prepared handover into live playback."""

from collections import OrderedDict
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal
import numpy as np

from analyzer import FEATURE_VERSION, VERSION, prepare
from audio_engine import SR
from database import save_preparation_error
from transition_planner import RULES_VERSION
from pcm_playback import Deck, Output, FRAME_BYTES, Status, State, frames, mix_pcm

from queue_playback import (
    ADAPTIVE_BUFFER_MS, ENTRY_TOLERANCE_MS, FALLBACK_SECONDS, MIN_FADE_MS, SKIP_FADE_MS,
    PreparationCancelled, TrackAssetsChanged, cached_grid, fallback_reason, prepare_bridge, source_stamp,
)

log = logging.getLogger(__name__)
PREPARATION_VERSION = f"{VERSION}:{FEATURE_VERSION}:"


def track_key(track):
    return track["path"], track["fingerprint"]


class Preparation(QThread):
    result = Signal(object, object)
    failed = Signal(object, str)
    track_ready = Signal(object, object, object)
    track_failed = Signal(object, str)
    assets_changed = Signal(object)

    def __init__(self, request, first, second, target, min_a, parent, stamps=None):
        super().__init__(parent)
        self.request = request
        self.first = first
        self.second = second
        self.target = target
        self.min_a = min_a
        self.stamps = stamps

    def run(self):
        start = perf_counter()
        try:
            if self.second is None:
                stamp = source_stamp(self.first)
                analysis = prepare(self.first, log.debug, self.isInterruptionRequested)
                if source_stamp(self.first) != stamp:
                    raise ValueError("Source audio changed during preparation.")
                grid = {key: analysis[key] for key in ("beats", "downbeats", "vocal_regions")}
                self.track_ready.emit(self.first, stamp, grid)
            else:
                bridge = prepare_bridge(
                    self.first, self.second, self.target, log.debug,
                    self.isInterruptionRequested, min_a=self.min_a, expected_stamps=self.stamps,
                )
                self.result.emit(self.request, bridge)
        except PreparationCancelled:
            return
        except TrackAssetsChanged as error:
            self.assets_changed.emit(error.track)
        except Exception as error:
            log.exception("Adaptive preparation failed")
            if self.second is None:
                detail = str(error).splitlines()[0] if str(error) else type(error).__name__
                try:
                    save_preparation_error(self.first, PREPARATION_VERSION + detail)
                except Exception:
                    log.exception("Could not save track preparation status")
                self.track_failed.emit(self.first, detail)
            else:
                self.failed.emit(self.request, "Adaptive preparation failed. Playback will continue.")
        finally:
            log.debug("Adaptive preparation %.3fs for %s%s", perf_counter() - start, self.first["title"],
                      f' -> {self.second["title"]}' if self.second else "")


class Player(QObject):
    changed = Signal()
    preparation_finished = Signal()
    track_preparation_changed = Signal(object)
    queue_wrapped = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.decks = [Deck() for _ in range(4)]
        self.output = Output(self)
        self.active, self.standby, self.bridge_deck, self.continuation = self.decks
        self.queue = []
        self.repeat_queue = False
        self.current = None
        self.committed = None
        self.mode = "adaptive"
        self.fade_ms = 5000
        self.volume = 0.75
        self.wants_play = False
        self.phase = "original"
        self.generation = 0
        self.request = None
        self.bridge = None
        self.armed = False
        self.rejected = False
        self.no_overlap_reason = ""
        self.job = None
        self.stopping = False
        self.catalogue = {}
        self.pending_tracks = {}
        self.ready_tracks = {}
        self.failed_tracks = {}
        self.cache = OrderedDict()
        self.prewarm_attempt = None
        self.beats = {}
        self.folder = None
        self.error = ""
        self.notice = ""
        self.finished = False
        self.fade_length = 0
        self.fade_switch = 0
        self.clock = QTimer(self)
        self.clock.setTimerType(Qt.TimerType.PreciseTimer)
        self.clock.setInterval(10)
        self.ui_ticks = 0
        self.last_tick = None
        self.clock.timeout.connect(self.tick)
        self.clock.start()

    def set_library(self, tracks, imported_id=None):
        catalogue = {track_key(track): track for track in tracks}
        for states in (self.pending_tracks, self.ready_tracks, self.failed_tracks):
            for key in states.keys() - catalogue.keys():
                del states[key]
        for key, track in catalogue.items():
            if track.get("id") == imported_id and imported_id is not None:
                self.failed_tracks.pop(key, None)
            if key in self.ready_tracks or key in self.failed_tracks:
                continue
            error = track.get("preparation_error") or ""
            if error.startswith(PREPARATION_VERSION) and track.get("id") != imported_id:
                self.pending_tracks.pop(key, None)
                self.failed_tracks[key] = error[len(PREPARATION_VERSION):]
            else:
                self.pending_tracks[key] = track
        self.catalogue = catalogue

    def track_status(self, track):
        key = track_key(track)
        if key in self.ready_tracks:
            return "Ready", "Adaptive track assets are ready."
        if key in self.failed_tracks:
            return "Failed", self.failed_tracks[key]
        return "Preparing", "Track preparation is queued or running in the background."

    def priority_tracks(self):
        if self.current:
            return tuple(track for track in (self.displayed, self.following) if track)
        return self.queue[:2]

    def schedule_track(self):
        priority = [track_key(track) for track in self.priority_tracks()]
        priority_pending = next((key for key in priority if key in self.pending_tracks), None)
        if self.job:
            if self.job.request is None and priority_pending and track_key(self.job.first) not in priority:
                self.job.requestInterruption()
            return
        if priority_pending is None:
            self.prewarm()
            if self.job:
                return
        key = priority_pending or next(iter(self.pending_tracks), None)
        if key is not None:
            self.start_track_preparation(self.pending_tracks[key])

    def start_track_preparation(self, track):
        job = Preparation(None, track, None, None, 0, self)
        job.track_ready.connect(self.track_ready)
        job.track_failed.connect(self.track_failed)
        self.start_job(job)

    def track_ready(self, track, stamp, grid):
        key = track_key(track)
        if key in self.catalogue:
            self.pending_tracks.pop(key, None)
            self.ready_tracks[key] = stamp
            self.beats[track["fingerprint"]] = grid
            self.track_preparation_changed.emit(key)

    def track_failed(self, track, detail):
        key = track_key(track)
        if key in self.catalogue:
            self.pending_tracks.pop(key, None)
            self.failed_tracks[key] = detail
            self.track_preparation_changed.emit(key)

    def track_assets_changed(self, track):
        key = track_key(track)
        if key in self.catalogue:
            self.ready_tracks.pop(key, None)
            self.prewarm_attempt = None
            self.pending_tracks[key] = self.catalogue[key]
            self.track_preparation_changed.emit(key)

    def pair_ready(self, first, second):
        return track_key(first) in self.ready_tracks and track_key(second) in self.ready_tracks

    @staticmethod
    def ident(track):
        return track["entry"] if track else None

    def neighbour(self, track, step):
        entry = self.ident(track)
        for index, candidate in enumerate(self.queue):
            if candidate["entry"] == entry:
                target = index + step
                if 0 <= target < len(self.queue):
                    return self.queue[target]
                if self.repeat_queue and len(self.queue) > 1:
                    if step < 0:
                        return self.queue[-1]
                    return next((song for song in self.queue if not song.get("queued_once")), None)
        return None

    @property
    def displayed(self):
        if self.phase == "bridge" and self.active.position >= self.bridge.switch:
            return self.committed
        if self.phase == "fade" and self.standby.position >= self.fade_switch:
            return self.committed
        return self.current

    @property
    def following(self):
        if self.committed and self.displayed is self.current:
            return self.committed
        return self.neighbour(self.displayed, 1)

    @property
    def position(self):
        if self.phase == "bridge":
            return self.bridge.source_position(self.active.position, self.displayed is self.committed)
        if self.phase == "fade" and self.displayed is self.committed:
            return self.standby.position
        return self.active.position

    @property
    def duration(self):
        if self.phase == "bridge" or self.displayed is not self.current:
            return round((self.displayed or {}).get("duration", 0) * 1000)
        return self.active.duration() or round((self.current or {}).get("duration", 0) * 1000)

    @property
    def artist(self):
        if self.displayed is self.committed and self.committed:
            return self.standby.artist()
        if self.phase == "bridge":
            return self.bridge_deck.artist()
        return self.active.artist()

    @property
    def status(self):
        if self.error:
            return self.error
        if self.notice:
            return self.notice
        if not self.current:
            if self.mode == "adaptive" and self.job and self.job.request and not self.job.isInterruptionRequested():
                return "Preparing the first Adaptive transition?"
            return ""
        if self.finished:
            return "Queue finished"
        if not self.wants_play:
            return "Paused"
        if self.phase != "original":
            return f"Blending into {self.committed['title']}" if self.displayed is self.current else ""
        if self.active.playbackState() != State.PlayingState:
            return "Opening audio?"
        if (
            self.mode == "adaptive" and self.request and not (self.bridge or self.rejected)
            and self.job and self.job.request and self.job.request[1:3] == self.request[1:3]
            and not self.job.isInterruptionRequested()
        ):
            return "Preparing an Adaptive transition?"
        return ""

    def set_volume(self, volume):
        self.volume = volume
        self.output.volume(volume)

    def set_queue(self, queue):
        before = self.ident(self.neighbour(self.current, 1))
        self.queue = list(queue)
        if self.phase == "original" and before != self.ident(self.neighbour(self.current, 1)):
            self.invalidate()
        if self.current is None and self.job and self.job.request:
            upcoming = tuple(track["fingerprint"] for track in self.queue[:2])
            if self.job.request[-1] != upcoming:
                self.job.requestInterruption()
        self.changed.emit()

    def settings(self, mode, seconds):
        duration = round(seconds * 1000)
        if (mode, duration) == (self.mode, self.fade_ms):
            return
        self.mode, self.fade_ms = mode, duration
        if self.phase == "original":
            self.invalidate()
        self.changed.emit()

    def toggle(self, selected=None):
        if self.wants_play:
            self.wants_play = False
            self.output.pause()
            self.active.pause()
            if self.phase == "fade":
                self.standby.pause()
        elif self.current and not self.error and not self.finished:
            self.wants_play = True
            self.active.play()
            if self.phase == "fade":
                self.standby.play()
        else:
            current = self.current if self.current in self.queue else None
            track = selected or current or (self.queue[0] if self.queue else None)
            if track:
                self.play_entry(track)
        self.changed.emit()

    def clear_playback(self):
        self.output.reset()
        self.active.clear()
        self.phase = "original"
        self.current = self.committed = None
        self.wants_play = self.finished = False
        self.error = ""
        self.invalidate()
        self.changed.emit()

    def wraps_queue(self, outgoing, incoming):
        return bool(self.queue and outgoing is self.queue[-1] and incoming
                    and incoming is self.neighbour(outgoing, 1))

    def play_entry(self, track, position=0, autoplay=True, reset=True):
        if reset:
            self.output.reset()
        self.phase = "original"
        self.current = track
        self.committed = None
        self.wants_play = autoplay
        self.finished = False
        self.error = ""
        self.invalidate()
        self.active.load(
            track["path"], track["entry"], round(track["duration"] * 1000), frames(position)
        )
        if autoplay:
            self.active.play()
        self.changed.emit()

    def skip(self, step):
        track = self.neighbour(self.displayed, step)
        if track:
            if step > 0 and self.phase == "original" and self.standby_at_start(track):
                self.wants_play = self.wants_play or bool(self.error) or self.finished
                length = min(
                    SKIP_FADE_MS, self.duration - self.position,
                    self.standby.duration() - MIN_FADE_MS,
                )
                if (self.mode == "adaptive" and self.wants_play and not self.error
                        and length >= MIN_FADE_MS and not self.tempo_reason(track, self.position, length)):
                    self.start_fade(length, manual=True)
                else:
                    self.committed = track
                    self.finish_handover()
            else:
                wrapped = step > 0 and self.wraps_queue(self.displayed, track)
                self.play_entry(track, autoplay=self.wants_play or bool(self.error) or self.finished)
                if wrapped:
                    self.queue_wrapped.emit()
        elif step < 0 and self.displayed:
            self.seek(0)

    def seek(self, position):
        track = self.displayed
        if not track or self.error:
            return
        position = min(max(0, position), max(0, self.duration - 1))
        if self.phase != "original":
            self.play_entry(track, position, self.wants_play)
        else:
            self.output.reset()
            self.finished = False
            self.active.seek(position)
            self.invalidate()
        self.changed.emit()

    def invalidate(self):
        self.generation += 1
        self.request = None
        self.bridge = None
        self.armed = False
        self.rejected = False
        self.no_overlap_reason = ""
        self.notice = ""
        self.standby.clear()
        self.bridge_deck.clear()
        self.continuation.clear()
        following = self.neighbour(self.current, 1) if self.current else None
        if following:
            self.standby.load(following["path"], following["entry"], round(following["duration"] * 1000))
            for track in (self.current, following):
                if track["fingerprint"] not in self.beats:
                    self.beats[track["fingerprint"]] = cached_grid(track)
            self.request = (
                self.generation, self.ident(self.current), self.ident(following),
                self.mode, self.fade_ms,
                (self.current["fingerprint"], following["fingerprint"]),
            )
        if self.job and self.job.request and (
            not self.request or self.mode != "adaptive" or self.job.request[-1] != self.request[-1]
        ):
            self.job.requestInterruption()

    def request_bridge(self):
        if self.rejected or self.bridge or not self.request or self.mode != "adaptive":
            return
        following = self.neighbour(self.current, 1)
        key = self.request[-1]
        cached = self.cache.get(key)
        if cached is not None:
            if cached.reusable(self.current, following, self.active.position + ADAPTIVE_BUFFER_MS):
                self.cache.move_to_end(key)
                self.attach_bridge(cached)
                return
            del self.cache[key]
        if not self.pair_ready(self.current, following) or self.duration - self.position <= ADAPTIVE_BUFFER_MS:
            return
        if self.job:
            if self.job.request is None:
                self.job.requestInterruption()
            elif self.job.request[-1] != key:
                self.job.requestInterruption()
            return
        self.start_preparation(
            self.request, self.current, following,
            (self.active.position + ADAPTIVE_BUFFER_MS) / 1000,
        )

    def prewarm(self):
        if self.job or self.mode != "adaptive":
            return
        if self.current is None and len(self.queue) >= 2:
            first, second = self.queue[:2]
        elif self.wants_play and self.phase == "original" and self.armed:
            first = self.neighbour(self.current, 1)
            second = self.neighbour(first, 1) if first else None
            if second is None:
                return
        else:
            return
        key = first["fingerprint"], second["fingerprint"]
        attempt = self.generation, self.ident(first), self.ident(second)
        cached = self.cache.get(key)
        if not self.pair_ready(first, second) or self.prewarm_attempt == attempt or (
            cached is not None and cached.plan.get("rules_version") == RULES_VERSION
        ):
            return
        self.prewarm_attempt = attempt
        # Speculative results publish to cache, but can never match a
        # playback generation. The live request checks its own deadline.
        request = (None, self.ident(first), self.ident(second), self.mode, self.fade_ms, key)
        self.start_preparation(request, first, second, 0)

    def start_preparation(self, request, first, second, min_a):
        try:
            if self.folder is None:
                self.folder = TemporaryDirectory(prefix="bsp5-handover-", ignore_cleanup_errors=True)
            target = Path(self.folder.name) / f"{uuid4().hex}.wav"
        except OSError:
            log.exception("Could not create handover working folder")
            self.preparation_failed(request, "Adaptive preparation failed. Playback will continue.")
            return
        job = Preparation(
            request, first, second, target, min_a, self,
            stamps=(self.ready_tracks[track_key(first)], self.ready_tracks[track_key(second)]),
        )
        job.result.connect(self.prepared)
        job.failed.connect(self.preparation_failed)
        job.assets_changed.connect(self.track_assets_changed)
        self.start_job(job)

    def start_job(self, job):
        self.job = job
        job.finished.connect(self.job_finished)
        job.start(QThread.Priority.LowPriority)

    def prepared(self, request, bridge):
        self.cache[request[-1]] = bridge
        self.cache.move_to_end(request[-1])
        if len(self.cache) > 8:
            _, oldest = self.cache.popitem(last=False)
            if oldest is not self.bridge and self.folder and oldest.path.parent == Path(self.folder.name):
                try:
                    oldest.path.unlink(missing_ok=True)
                except OSError:
                    log.debug("Could not remove an unused handover WAV", exc_info=True)
        if request == self.request and self.phase == "original":
            if bridge.reusable(self.current, self.neighbour(self.current, 1), -1):
                self.attach_bridge(bridge)

    def job_finished(self):
        self.job.deleteLater()
        self.job = None
        self.preparation_finished.emit()

    def preparation_failed(self, request, message):
        if request == self.request and self.phase == "original":
            self.reject_bridge("adaptive preparation failed")
            self.notice = message
            self.changed.emit()

    def attach_bridge(self, bridge):
        if self.active.position + ADAPTIVE_BUFFER_MS >= bridge.entry:
            self.reject_bridge("prepared render missed the entry safety window")
            return
        following = self.neighbour(self.current, 1)
        duration = round(following["duration"] * 1000)
        if bridge.resume >= duration:
            self.reject_bridge("incoming original has no tail after this render")
            return
        self.bridge = bridge
        self.bridge_deck.load(bridge.path, duration=round(bridge.plan["rendered_seconds"] * 1000))
        self.continuation.load(following["path"], following["entry"], duration, bridge.resume_frame)

    def reject_bridge(self, reason):
        log.info("Adaptive handover skipped: %s", reason)
        self.rejected = True
        self.bridge = None
        self.armed = False
        self.bridge_deck.clear()
        self.continuation.clear()

    def check_bridge(self, position):
        if not self.bridge:
            return False
        distance = self.bridge.entry - position
        if not self.armed:
            if distance < ADAPTIVE_BUFFER_MS:
                self.reject_bridge("handover media did not buffer before the safety deadline")
            elif self.bridge_deck.loaded and self.continuation.loaded:
                self.armed = True
        elif self.active.cursor >= self.bridge.entry_frame:
            if distance < -ENTRY_TOLERANCE_MS:
                self.reject_bridge("playhead passed the handover entry")
            else:
                self.start_bridge()
                return True
        return False

    def start_bridge(self):
        self.phase = "bridge"
        self.committed = self.neighbour(self.current, 1)
        self.active, self.bridge_deck = self.bridge_deck, self.active
        self.standby, self.continuation = self.continuation, self.standby
        self.continuation.clear()
        log.debug("PCM bridge entry A frame=%d", self.bridge_deck.cursor)
        self.bridge_deck.pause()
        self.active.play()

    def fade_duration(self, position):
        if self.mode == "off" or not self.standby.loaded or self.standby.target is not None:
            return 0
        if self.mode == "crossfade":
            remaining = self.active.length - self.active.cursor
            if frames(MIN_FADE_MS) <= remaining <= self.crossfade_frames():
                return round(remaining * 1000 / SR)
            return 0
        if self.mode == "adaptive" and (self.armed or self.bridge):
            return 0
        length = round(FALLBACK_SECONDS * 1000)
        remaining = self.duration - position
        length = min(length, self.standby.duration() - MIN_FADE_MS, self.duration)
        if remaining > length or min(length, remaining) < MIN_FADE_MS:
            return 0
        if self.mode == "adaptive":
            next_track = self.neighbour(self.current, 1)
            self.no_overlap_reason = self.tempo_reason(next_track, position, remaining)
            if self.no_overlap_reason:
                return 0
        return min(length, remaining)

    def crossfade_frames(self):
        return min(
            frames(self.fade_ms), self.standby.length - frames(MIN_FADE_MS), self.active.length
        )

    def tempo_reason(self, next_track, position, length):
        a = self.beats.get(self.current["fingerprint"], {})
        b = self.beats.get(next_track["fingerprint"], {})
        return fallback_reason(a, b, position / 1000, length / 1000)

    def start_fade(self, length, manual=False):
        self.phase = "fade"
        self.notice = ""
        self.committed = self.neighbour(self.current, 1)
        self.fade_length = length
        self.fade_switch = 0 if manual else length / 2
        self.standby.play()
        if self.mode == "adaptive":
            log.info("Adaptive handover unavailable; using locally tempo-compatible short crossfade")

    def finish_handover(self):
        if self.phase == "bridge":
            log.debug("PCM bridge exit B frame=%d expected=%d", self.standby.cursor, self.bridge.resume_frame)
        wrapped = self.wraps_queue(self.current, self.committed)
        outgoing = self.active
        self.active, self.standby = self.standby, outgoing
        self.phase = "original"
        self.current, self.committed = self.committed, None
        self.error = ""
        self.finished = False
        self.invalidate()
        if wrapped:
            self.queue_wrapped.emit()
        if self.wants_play:
            self.active.play()

    def fail_audio(self, message):
        self.error = message
        self.wants_play = False
        self.changed.emit()

    def advance(self):
        following = self.neighbour(self.current, 1)
        if (following is None and self.repeat_queue and len(self.queue) == 1
                and not self.queue[0].get("queued_once")):
            self.play_entry(self.queue[0], reset=False)
            return
        if self.mode == "adaptive" and following:
            reason = self.no_overlap_reason or "no prepared overlap fit the remaining audio"
            log.info("Playing next original without overlap: %s", reason)
        if following and self.standby_at_start(following):
            self.committed = following
            self.finish_handover()
        elif following:
            wrapped = self.wraps_queue(self.current, following)
            self.play_entry(following, reset=False)
            if wrapped:
                self.queue_wrapped.emit()
        else:
            self.finished = True
            self.wants_play = False
            if self.current and self.current.get("queued_once"):
                self.queue_wrapped.emit()

    def standby_at_start(self, track):
        return (
            self.standby.entry == self.ident(track) and self.standby.loaded
            and self.standby.target is None and self.standby.position <= 25
        )

    def route(self):
        if not self.current:
            return
        if self.wants_play:
            status = self.active.mediaStatus()
            if status == Status.InvalidMedia:
                if self.phase == "bridge":
                    self.notice = "Transition audio unavailable."
                    self.fail_audio(f"Could not play transition to {self.committed['title']}")
                else:
                    self.fail_audio(f"Could not play {self.current['title']}")
            elif self.phase == "bridge":
                if status == Status.EndOfMedia:
                    self.finish_handover()
            elif self.phase == "fade":
                if self.standby.mediaStatus() == Status.InvalidMedia:
                    self.phase, self.committed = "original", None
                    self.invalidate()
                elif status == Status.EndOfMedia:
                    self.finish_handover()
                else:
                    if self.standby.cursor >= frames(self.fade_length):
                        self.finish_handover()
            elif status == Status.EndOfMedia and self.active.target is None:
                self.advance()
            elif self.active.target is None:
                if self.active.loaded and self.active.playbackState() != State.PlayingState:
                    self.active.play()
                position = self.active.position
                if not self.check_bridge(position):
                    duration = self.fade_duration(position)
                    if duration:
                        self.start_fade(duration)
    def read_pcm(self, count):
        """Route on the submitted sample clock, including boundaries inside a block."""
        self.route()
        if not self.wants_play:
            return b""
        if self.phase == "original" and self.armed:
            count = min(count, self.bridge.entry_frame - self.active.cursor)
        elif self.phase == "original" and self.mode == "crossfade" and self.standby.loaded:
            fade_frames = self.crossfade_frames()
            entry = self.active.length - fade_frames
            if fade_frames >= frames(MIN_FADE_MS) and self.active.cursor < entry:
                count = min(count, entry - self.active.cursor)
        elif self.phase == "fade":
            count = min(count, max(1, frames(self.fade_length) - self.standby.cursor))
        if count <= 0:
            return b""
        first = self.active.peek(count)
        if not first:
            return b""
        if self.phase == "fade":
            second = self.standby.peek(len(first) // FRAME_BYTES)
            if not second:
                # A missing B block must not interrupt original A.
                self.phase, self.committed = "original", None
                self.invalidate()
                log.warning("Abandoned fade because the incoming PCM ran out")
            else:
                length = len(second) // FRAME_BYTES
                start = self.standby.cursor
                weights = np.minimum(1, (start + np.arange(length)) / frames(self.fade_length))
                self.standby.consume(length)
                self.active.consume(length)
                return mix_pcm(first[:len(second)], second, weights)
        self.active.consume(len(first) // FRAME_BYTES)
        return first

    def tick(self):
        now = perf_counter()
        if self.wants_play and self.last_tick is not None:
            elapsed = now - self.last_tick
            if elapsed >= 0.10:
                log.debug("Playback callback delayed %.0fms, phase=%s preparing=%s",
                          elapsed * 1000, self.phase, bool(self.job))
        self.last_tick = now
        if self.stopping:
            return
        if self.phase == "original" and not self.finished:
            self.request_bridge()
        if self.wants_play:
            self.output.pump(self)
        self.schedule_track()
        self.ui_ticks += 1
        if self.ui_ticks % 4 == 0:
            self.changed.emit()

    def stop_preparation(self):
        self.stopping = True
        self.clock.stop()
        if self.job:
            self.job.requestInterruption()

    def shutdown(self):
        self.clock.stop()
        self.output.reset()
        for deck in self.decks:
            deck.clear()
        if self.folder:
            self.folder.cleanup()
