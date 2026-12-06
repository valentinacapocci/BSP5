"""Bounded PCM decoding and a single audio output for source joins."""

import json
import logging
from functools import lru_cache
from pathlib import Path
from queue import Empty, Full, Queue
import subprocess
from threading import Event, Thread

import numpy as np
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaPlayer

from audio_engine import SR, WORKING_GAIN

log = logging.getLogger(__name__)
Status = QMediaPlayer.MediaStatus
State = QMediaPlayer.PlaybackState
FRAME_BYTES = 4                     # Stereo, signed 16-bit PCM.
BLOCK = 1024
# Preload roughly 185 ms per decoder. The output has its own device buffer.
BUFFER_BLOCKS = 8
OUTPUT_MS = 120
# Four MP3-sized frames cover the decoder reservoir and resampler startup in
# the measured joins. Decode them ahead of the target, never send them to Qt.
SEEK_PREROLL_FRAMES = 4 * 1152


def frames(milliseconds):
    return round(milliseconds * SR / 1000)


@lru_cache(maxsize=64)
def read_artist(path):
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format_tags=artist,album_artist",
             "-of", "json", str(path)], capture_output=True, timeout=5, check=True,
        )
        tags = json.loads(result.stdout).get("format", {}).get("tags", {})
        tags = {key.lower(): value for key, value in tags.items()}
        return tags.get("artist") or tags.get("album_artist", "")
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""


class DecodedStream:
    def __init__(self, path, start, metadata):
        self.blocks = Queue(BUFFER_BLOCKS * 2)
        self.stop = Event()
        self.done = False
        self.error = False
        self.artist = ""
        self.process = None
        Thread(target=self.decode, args=(path, start, metadata), daemon=True).start()

    def decode(self, path, start, metadata):
        try:
            if self.stop.is_set():
                return
            preroll = min(start, SEEK_PREROLL_FRAMES)
            command = [
                "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "1",
                "-ss", f"{(start - preroll) / SR:.9f}", "-i", str(path), "-map", "0:a:0",
                "-af", f"volume={WORKING_GAIN}",
                "-ac", "2", "-ar", str(SR), "-f", "s16le", "pipe:1",
            ]
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
                self.process = process
                if self.stop.is_set():
                    process.terminate()
                if preroll and not self.stop.is_set():
                    process.stdout.read(preroll * FRAME_BYTES)
                while not self.stop.is_set():
                    block = process.stdout.read(BLOCK * FRAME_BYTES)
                    if not block:
                        break
                    while not self.stop.is_set():
                        try:
                            self.blocks.put(block, timeout=0.05)
                            if metadata:
                                metadata = False
                                def probe():
                                    self.artist = read_artist(path)
                                Thread(target=probe, daemon=True).start()
                            break
                        except Full:
                            pass
                if self.stop.is_set() and process.poll() is None:
                    process.terminate()
                self.error = process.wait() != 0 and not self.stop.is_set()
                if self.error:
                    log.warning("PCM decode failed for %s: %s", path.name,
                                process.stderr.read()[-500:].decode("utf-8", errors="replace").strip())
        except (OSError, ValueError):
            self.error = not self.stop.is_set()
            log.debug("PCM decoder failed: %s", path, exc_info=True)
        finally:
            self.done = True
            self.process = None

    def cancel(self):
        self.stop.set()
        process = self.process
        if process is not None:
            try:
                process.terminate()
            except OSError:
                pass


class Deck:
    """An independently buffered source, with no audio device of its own."""

    def __init__(self):
        self.entry = None
        self.path = None
        self.stream = None
        self.cursor = 0
        self.length = 0
        self.playing = False
        self.head = b""
        self.artist_name = ""
        self.primed = False

    def load(self, path, entry=None, duration=0, start=0, artist=""):
        self.clear()
        self.path = Path(path)
        self.entry = entry
        self.cursor = start
        self.length = frames(duration)
        self.artist_name = artist
        self.stream = DecodedStream(self.path, start, entry is not None)

    def clear(self):
        if self.stream:
            self.stream.cancel()
        self.stream = None
        self.path = None
        self.head = b""
        self.entry = None
        self.cursor = self.length = 0
        self.playing = False
        self.artist_name = ""
        self.primed = False

    @property
    def loaded(self):
        stream = self.stream
        if stream and not stream.error:
            self.primed |= stream.blocks.qsize() >= BUFFER_BLOCKS or bool(
                stream.done and self.available
            )
        return self.primed and bool(stream and not stream.error)

    @property
    def available(self):
        return len(self.head) // FRAME_BYTES or bool(self.stream and not self.stream.blocks.empty())

    @property
    def target(self):
        return self.position if self.stream and not self.loaded and not self.stream.done else None

    @property
    def position(self):
        return self.cursor * 1000 // SR

    def duration(self):
        return round(self.length * 1000 / SR)

    def artist(self):
        return self.artist_name or (self.stream.artist if self.stream else "")

    def seek(self, position):
        self.seek_frame(frames(position))

    def seek_frame(self, target):
        if not self.path or target == self.cursor:
            return
        path, entry, duration, playing, artist = (
            self.path, self.entry, self.duration(), self.playing, self.artist()
        )
        self.load(path, entry, duration, target, artist)
        self.playing = playing

    def play(self):
        self.playing = True

    def pause(self):
        self.playing = False

    def playbackState(self):
        return State.PlayingState if self.playing and (self.available or self.loaded) else State.PausedState

    def mediaStatus(self):
        if not self.stream:
            return Status.NoMedia
        if not self.available and self.stream.done:
            return Status.InvalidMedia if self.stream.error else Status.EndOfMedia
        return Status.BufferedMedia if self.loaded else Status.BufferingMedia

    def peek(self, limit):
        if not self.head and self.stream:
            try:
                self.head = self.stream.blocks.get_nowait()
            except Empty:
                return b""
        return self.head[:limit * FRAME_BYTES]

    def consume(self, count):
        self.head = self.head[count * FRAME_BYTES:]
        self.cursor += count


def mix_pcm(first, second, weights):
    a = np.frombuffer(first, dtype="<i2").reshape(-1, 2)
    b = np.frombuffer(second, dtype="<i2").reshape(-1, 2)
    p = np.asarray(weights).reshape(-1, 1)
    return np.rint(a * (1 - p) + b * p).astype("<i2").tobytes()


class Output:
    """Push PCM only. Queued samples survive original, bridge and track changes."""

    def __init__(self, owner):
        self.owner = owner
        self.sink = None
        self.device = None
        self.pending = b""
        self.started = False
        self.starving = False
        self.last_peak = 0

    def open(self):
        format = QAudioFormat()
        format.setSampleRate(SR)
        format.setChannelCount(2)
        format.setSampleFormat(QAudioFormat.SampleFormat.Int16)
        self.sink = QAudioSink(format, self.owner)
        self.sink.setVolume(self.owner.volume)
        self.sink.setBufferSize(frames(OUTPUT_MS) * FRAME_BYTES)
        self.device = self.sink.start()
        # In push mode Windows can report an underrun while the newly opened
        # output is idle and awaiting its very first write.
        return self.device is not None and self.sink.state() != QAudio.State.StoppedState

    def pump(self, player):
        if not self.device:
            player.route()
            if not player.wants_play:
                return
            if not player.active.loaded:
                return
            if not self.open():
                player.fail_audio("Could not open the audio output.")
                return
        if self.sink.state() == QAudio.State.SuspendedState:
            self.sink.resume()
        if self.sink.state() == QAudio.State.StoppedState:
            player.fail_audio("Audio output stopped. Press Play to retry.")
            return
        if (self.started and not self.starving and player.wants_play
                and self.sink.state() == QAudio.State.IdleState
                and not (player.active.stream and player.active.stream.done
                         and not player.active.available)):
            log.warning("PCM output starved: phase=%s source_ms=%s last_pcm_peak=%s "
                        "decoder_has_samples=%s preparing=%s", player.phase, player.position,
                        self.last_peak, bool(player.active.available), bool(player.job))
            self.starving = True
        while self.sink.bytesFree() >= FRAME_BYTES:
            if not self.pending:
                count = min(BLOCK, self.sink.bytesFree() // FRAME_BYTES)
                self.pending = player.read_pcm(count)
                if not self.pending:
                    if (self.started and player.wants_play
                            and self.sink.state() == QAudio.State.IdleState and not self.starving):
                        log.warning("PCM underrun: phase=%s source_ms=%s last_pcm_peak=%s preparing=%s",
                                    player.phase, player.position, self.last_peak, bool(player.job))
                        self.starving = True
                    return
                samples = np.frombuffer(self.pending, dtype="<i2")
                self.last_peak = int(np.max(np.abs(samples.astype(np.int32))))
            written = self.device.write(self.pending)
            if written < 0:
                player.fail_audio("The audio output stopped accepting samples.")
                return
            if written == 0:
                return
            self.pending = self.pending[written:]
            self.started = True
            if self.starving:
                log.info("PCM output recovered at source_ms=%s", player.position)
                self.starving = False

    def pause(self):
        if self.sink:
            self.sink.suspend()

    def reset(self):
        if self.sink:
            self.sink.reset()
            self.sink.deleteLater()
        self.sink = self.device = None
        self.pending = b""
        self.started = self.starving = False

    def volume(self, value):
        if self.sink:
            self.sink.setVolume(value)
