"""Regression coverage for streamed source joins and musical overlap rules."""

import os
from pathlib import Path
from queue import Queue
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtWidgets import QApplication

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audio_engine import SR, STEMS, filtered_tease, mix_frequency_owned
from pcm_playback import frames
from player import Player, track_key
from queue_playback import Bridge, fallback_reason, source_stamp
from transition_planner import RULES_VERSION, overlap_alignment


def samples(value, count):
    return np.full((count, 2), value, dtype="<i2").tobytes()


def buffered(deck, data, cursor=0):
    blocks = Queue()
    blocks.put(data)
    deck.stream = SimpleNamespace(blocks=blocks, done=True, error=False, cancel=lambda: None)
    deck.cursor = cursor
    deck.length = 10 * SR
    deck.primed = True


class BufferedPlayback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.player = Player()
        self.player.clock.stop()
        self.addCleanup(self.player.shutdown)
        self.a = dict(entry=1, title="A", path="a.wav", duration=10, fingerprint="a")
        self.b = dict(entry=2, title="B", path="b.wav", duration=10, fingerprint="b")
        self.player.queue = [self.a, self.b]
        self.player.ready_tracks = {track_key(track): () for track in self.player.queue}
        self.player.current = self.a
        self.player.wants_play = True
        self.bridge = Bridge(Path("bridge.wav"), {
            "rules_version": RULES_VERSION, "a_start": 2, "blend_seconds": 0.25,
            "a_blend_start": 2, "b_consumed_seconds": 1.25, "rendered_seconds": 0.5,
            "overlap": 0.25, "b_start": 0, "a_switch": 2.25,
            "a_end": 2.25, "rate": 1, "recovery": 0, "loop_seconds": 0,
        })

    def test_original_continues_during_background_preparation(self):
        buffered(self.player.active, samples(17, 160))
        self.player.job = object()
        self.assertEqual(self.player.read_pcm(80), samples(17, 80))
        self.assertEqual(self.player.read_pcm(80), samples(17, 80))
        self.assertEqual(self.player.active.cursor, 160)
        self.assertEqual(self.player.phase, "original")

    def test_preparation_status_only_applies_to_the_current_pair(self):
        engine = self.player
        engine.request = (1, self.a["entry"], self.b["entry"], "adaptive", 5000, ("a", "b"))
        engine.job = SimpleNamespace(request=engine.request, isInterruptionRequested=lambda: False)
        buffered(engine.active, samples(17, 160))
        engine.active.play()
        self.assertEqual(engine.status, "Preparing an Adaptive transition?")

        next_request = (None, self.b["entry"], 3, "adaptive", 5000, ("b", "c"))
        engine.job.request = next_request
        self.assertEqual(engine.status, "")
        engine.wants_play = False
        self.assertEqual(engine.status, "Paused")

    def test_bridge_splits_blocks_and_resumes_at_exact_source_frame(self):
        engine = self.player
        engine.bridge = self.bridge
        engine.armed = True
        engine.continuation.entry = self.b["entry"]
        buffered(engine.active, samples(11, 30), self.bridge.entry_frame - 5)
        buffered(engine.bridge_deck, samples(22, 9))
        buffered(engine.continuation, samples(33, 30), self.bridge.resume_frame)
        self.assertEqual(engine.read_pcm(20), samples(11, 5))
        self.assertEqual(engine.read_pcm(20), samples(22, 9))
        self.assertEqual(engine.read_pcm(20), samples(33, 20))
        self.assertEqual(engine.current, self.b)
        self.assertEqual(engine.active.cursor, self.bridge.resume_frame + 20)

    def test_unbuffered_bridge_keeps_original_audio_and_warm_next_track(self):
        engine = self.player
        engine.bridge = self.bridge
        buffered(engine.active, samples(11, 30), self.bridge.entry_frame - SR // 4)
        buffered(engine.standby, samples(44, 30))
        engine.standby.entry = self.b["entry"]
        self.assertEqual(engine.read_pcm(20), samples(11, 20))
        self.assertTrue(engine.rejected)
        self.assertEqual(engine.phase, "original")
        self.assertTrue(engine.standby_at_start(self.b))

    def test_fixed_crossfade_honours_duration_at_a_partial_block_boundary(self):
        engine = self.player
        engine.mode = "crossfade"
        engine.fade_ms = 500
        buffered(engine.active, samples(1000, 600), 10 * SR - SR // 2 - 5)
        buffered(engine.standby, samples(3000, 600))
        self.assertEqual(engine.read_pcm(512), samples(1000, 5))
        audio = np.frombuffer(engine.read_pcm(512), dtype="<i2")
        self.assertEqual(engine.fade_length, 500)
        self.assertEqual(audio[0], 1000)
        self.assertGreater(audio[-1], 1000)

    def test_fixed_crossfade_starts_at_the_frame_even_when_milliseconds_round_down(self):
        engine = self.player
        engine.mode = "crossfade"
        engine.fade_ms = 500
        end = frames(10002)
        entry = end - frames(engine.fade_ms)
        buffered(engine.active, samples(1000, 800), entry - 5)
        engine.active.length = end
        buffered(engine.standby, samples(3000, 800))
        self.assertEqual(engine.read_pcm(512), samples(1000, 5))
        self.assertEqual(engine.active.cursor, entry)
        engine.read_pcm(512)
        self.assertEqual(engine.phase, "fade")
        self.assertEqual(engine.fade_length, 500)

    def test_off_plays_to_end_then_switches_without_overlap(self):
        engine = self.player
        engine.mode = "off"
        buffered(engine.active, samples(1000, 300), 10 * SR - 300)
        buffered(engine.standby, samples(3000, 600))
        engine.standby.entry = self.b["entry"]

        self.assertEqual(engine.read_pcm(512), samples(1000, 300))
        self.assertEqual(engine.phase, "original")
        self.assertIs(engine.current, self.a)
        self.assertEqual(engine.read_pcm(512), samples(3000, 512))
        self.assertIs(engine.current, self.b)
        self.assertEqual(engine.queue, [self.a, self.b])

    def test_seek_and_reorder_invalidate_old_preparation(self):
        engine = self.player
        with patch.object(engine.standby, "load"):
            engine.invalidate()
            stale = engine.request
            engine.seek(2500)
            self.assertNotEqual(stale, engine.request)
            engine.prepared(stale, self.bridge)
            self.assertIsNone(engine.bridge)
            stale = engine.request
            other = dict(self.b, entry=3, fingerprint="c")
            engine.set_queue([self.a, other, self.b])
            engine.prepared(stale, self.bridge)
            self.assertIsNone(engine.bridge)
            self.assertEqual(engine.following, other)

    def test_queue_change_prioritizes_the_new_next_track_without_invalidating_later_edits(self):
        engine = self.player
        third = dict(self.b, path="c.wav", entry=3, fingerprint="c")
        fourth = dict(self.b, path="d.wav", entry=4, fingerprint="d")
        engine.set_library([self.a, self.b, third, fourth])
        with patch.object(engine.standby, "load"):
            engine.set_queue([self.a, self.b, third, fourth])
            engine.invalidate()
            live_request = engine.request
            engine.set_queue([self.a, self.b, fourth, third, self.b])
            self.assertEqual(engine.request, live_request)
            engine.set_queue([self.a, third, self.b, fourth])
            self.assertNotEqual(engine.request, live_request)
        unrelated = SimpleNamespace(request=None, first=fourth, requestInterruption=Mock())
        engine.job = unrelated
        with patch.object(engine, "start_track_preparation") as start:
            engine.schedule_track()
            unrelated.requestInterruption.assert_called_once()
            start.assert_not_called()
            engine.job = None
            engine.schedule_track()
            start.assert_called_once_with(third)
        with patch.object(engine, "start_preparation") as start:
            engine.request_bridge()
            start.assert_not_called()
            engine.track_ready(third, (), {})
            engine.request_bridge()
            start.assert_called_once()
            self.assertEqual(start.call_args.args[1:3], (self.a, third))

    def test_prefetch_only_starts_the_next_pair_and_cannot_arm_a_live_request(self):
        engine = self.player
        engine.current = None
        engine.wants_play = False
        third = dict(self.b, entry=3, fingerprint="c")
        engine.queue.append(third)
        engine.ready_tracks[track_key(third)] = ()
        with patch.object(engine, "start_preparation") as start:
            engine.prewarm()
            engine.prewarm()
            start.assert_called_once()
            speculative, first, second, _ = start.call_args.args
            self.assertIsNone(speculative[0])
            self.assertEqual((first, second), (self.a, self.b))
            engine.current = self.a
            engine.request = (1, 1, 2, "adaptive", 5000, ("a", "b"))
            engine.prepared(speculative, self.bridge)
            self.assertIsNone(engine.bridge)
            engine.wants_play = True
            engine.armed = True
            engine.prewarm()
            self.assertEqual(start.call_count, 2)
            self.assertEqual(start.call_args.args[1:3], (self.b, third))

    def test_cached_bridge_is_reused_only_when_its_entry_is_still_ahead(self):
        engine = self.player
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            for track in (self.a, self.b):
                track["path"] = folder / track["path"]
                track["path"].touch()
                engine.ready_tracks[track_key(track)] = source_stamp(track)
            path = folder / "bridge.wav"
            path.touch()
            bridge = Bridge(path, self.bridge.plan, (source_stamp(self.a), source_stamp(self.b)))
            engine.request = (1, 1, 2, "adaptive", 5000, ("a", "b"))
            engine.cache[engine.request[-1]] = bridge
            buffered(engine.active, samples(1, 90))
            with patch.object(engine, "attach_bridge") as attach, patch.object(engine, "start_preparation") as start:
                engine.request_bridge()
                attach.assert_called_once_with(bridge)
                start.assert_not_called()

                engine.active.cursor = bridge.entry_frame
                engine.request_bridge()
                attach.assert_called_once()
                start.assert_called_once()
                self.assertGreater(start.call_args.args[-1], bridge.entry / 1000)

    def test_obsolete_plan_cannot_be_reused(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "audio.wav"
            path.touch()
            track = {"path": path}
            stamp = source_stamp(track)
            bridge = Bridge(path, dict(self.bridge.plan, rules_version=RULES_VERSION - 1), (stamp, stamp))
            self.assertFalse(bridge.reusable(track, track, 0))

    def test_cached_bridge_rejects_an_edited_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "source.wav"
            path.touch()
            track = {"path": path}
            before = source_stamp(track)
            bridge = Bridge(path, self.bridge.plan, (before, before))
            self.assertTrue(bridge.reusable(track, track, 0))
            path.write_bytes(b"source replaced")
            self.assertFalse(bridge.reusable(track, track, 0))

    def test_speculative_preparation_uses_a_distinct_output_path(self):
        engine = self.player
        with patch("player.Preparation") as preparation:
            engine.start_preparation((1,), self.a, self.b, 0)
            engine.start_preparation((None,), self.b, self.a, 0)
            first, second = [call.args[3] for call in preparation.call_args_list]
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, second.parent)


class MusicalOverlap(unittest.TestCase):
    def test_matching_endpoints_cannot_hide_internal_beat_drift(self):
        plan = {
            "tempo_interpretation": 1, "ramp_seconds": 0, "overlap": 2,
            "a_start": 0, "a_blend_start": 0, "a_switch": 2,
            "b_start": 0, "b_cue": 2, "rate": 1, "loop_seconds": 0,
            "grid_reliability": 1,
        }
        a = {"beats": [0, 0.5, 1, 1.5, 2], "downbeats": [0, 2]}
        b = dict(a, beats=[0, 0.55, 1.08, 1.53, 2])
        result = overlap_alignment(a, b, plan)
        self.assertEqual(result["downbeat_error_seconds"], 0)
        self.assertGreater(result["drift_seconds"], result["tolerance_seconds"])
        self.assertFalse(result["sustained"])
        self.assertTrue(overlap_alignment(a, a, plan)["sustained"])

    def test_low_end_is_owned_across_stems_and_reconstructs(self):
        t = np.arange(SR // 2) / SR
        tone = np.repeat(np.sin(2 * np.pi * 48 * t)[:, None], 2, axis=1).astype(np.float32)
        zero = np.zeros_like(tone)
        a = dict(vocals=zero, drums=0.6 * tone, bass=0.3 * tone, other=0.1 * tone)
        b = dict(vocals=zero, drums=0.2 * tone, bass=0.1 * tone, other=0.7 * tone)
        level = np.ones(len(t))
        opening = np.linspace(0, 1, len(t))
        ga = {stem: 1 - opening for stem in STEMS}
        gb = {stem: opening for stem in STEMS}
        mixed, metrics = mix_frequency_owned(a, b, ga, gb, level, level)
        np.testing.assert_allclose(mixed, tone, atol=2e-7)
        self.assertGreater(metrics["low_exchange_rms"], 0)
        opposite = {stem: -signal for stem, signal in b.items()}
        mitigated, metrics = mix_frequency_owned(a, opposite, ga, gb, level, level)
        self.assertTrue(metrics["low_exchange_shortened"])
        near_centre = slice(SR // 4 - SR // 40, SR // 4 + SR // 40)
        self.assertGreater(np.linalg.norm(mitigated[near_centre]),
                           0.7 * np.linalg.norm(tone[near_centre]))

        # Open B's drums and accompaniment while A still owns the low band.
        silent_a = dict.fromkeys(STEMS, zero)
        ga = dict.fromkeys(STEMS, np.zeros_like(t))
        ga["bass"] = level
        gb = dict.fromkeys(STEMS, level)
        gb["bass"] = np.zeros_like(t)
        leakage, _ = mix_frequency_owned(silent_a, b, ga, gb, level, level)
        interior = slice(SR // 10, -SR // 10)
        fraction = np.linalg.norm(leakage[interior]) / np.linalg.norm(tone[interior])
        self.assertLess(fraction, 0.02)

    def test_teaser_obeys_pitched_and_percussion_restrictions(self):
        time = np.arange(SR) / SR
        signal = np.ones((SR, 2), dtype=np.float32)
        incoming = {"other": signal, "drums": signal}
        tease = dict(enabled=True, start_seconds=0.5, mode="melodic", gain_db=-12,
                     lowpass_hz=900, highpass_hz=180)
        plan = dict(tease=tease, overlap=0.9, melodic_overlap=False, keys_compatible=None)
        self.assertEqual(filtered_tease(incoming, plan, time), {})
        plan.update(melodic_overlap=True, keys_compatible=True)
        _, weight = filtered_tease(incoming, plan, time)["other"]
        self.assertTrue(np.all(weight[(time <= 0.5) | (time >= 0.9)] == 0))
        self.assertGreater(float(weight.max()), 0)
        tease["mode"] = "percussion"
        plan["rhythm_overlap"] = False
        self.assertEqual(filtered_tease(incoming, plan, time), {})

    def test_local_tonal_conflict_is_distinct_from_key_uncertainty_and_drum_compatibility(self):
        from audio_engine import introduction_layers

        duration = 3
        time = np.arange(SR * duration) / SR

        def tone(freq, amplitude):
            return np.repeat((amplitude * np.sin(2 * np.pi * freq * time))[:, None], 2, axis=1)

        noise = np.random.default_rng(12).normal(size=len(time))
        percussion = np.repeat((0.25 * noise * (time % 0.5 < 0.10))[:, None], 2, axis=1)
        zero = tone(100, 0)
        a = dict(drums=percussion, other=tone(440, 0.16), bass=tone(55, 0.16), vocals=zero)
        b = dict(a, other=tone(440, 0.12))
        plan = {"overlap": duration, "vocal_a_end_seconds": 0,
                "vocal_b_entry_seconds": duration, "keys_compatible": None,
                "layer_opportunity": {"start_seconds": 0, "percussion": "shared"}}
        level = np.ones(len(time))
        supported = introduction_layers(plan, a, b, level, level)["layers"]
        self.assertEqual(supported["other"]["kind"], "instrumental")
        self.assertGreater(supported["other"]["median_pitch_peak_share"], .4)
        self.assertIn("drums", supported)

        plan["keys_compatible"] = False
        b["other"] = tone(466.16, 0.12)
        clashing = introduction_layers(plan, a, b, level, level)["layers"]
        self.assertNotIn("other", clashing)
        self.assertIn("drums", clashing)
        b["drums"] = tone(466.16, 0.12)
        self.assertNotIn("drums", introduction_layers(plan, a, b, level, level)["layers"])

    def test_staged_percussion_exchanges_without_silencing_shared_texture(self):
        from audio_engine import apply_introduction

        time = np.arange(3 * SR) / SR
        ga = {stem: np.ones(len(time)) for stem in STEMS}
        gb = {stem: np.zeros(len(time)) for stem in STEMS}
        # Bass and vocals are handled by the existing envelopes.
        ga["vocals"].fill(.25)
        gb["bass"].fill(.15)
        plan = {"overlap": 2.5}
        intro = {"layers": {
            "drums": {"kind": "staged", "start_seconds": 1.3, "level": .70},
            "other": {"kind": "instrumental", "start_seconds": .3, "level": .65},
        }}
        apply_introduction(plan, intro, ga, gb, {}, time)
        self.assertFalse(np.any((ga["drums"] > 1e-9) & (gb["drums"] > 1e-9)))
        stage = round(1.8 * SR)
        self.assertGreater(gb["drums"][stage], .5)
        self.assertGreater(gb["other"][stage], .5)
        self.assertGreater(ga["other"][stage], .5)
        self.assertLess(ga["other"][stage], .8)
        self.assertTrue(np.all(ga["vocals"] == .25))
        self.assertTrue(np.all(gb["bass"] == .15))

    def test_equal_bpm_does_not_make_an_unaligned_fallback_safe(self):
        beats = np.arange(0.1, 20, 0.5)
        a = {"beats": beats, "downbeats": beats[::4]}
        b = {"beats": beats + 0.08, "downbeats": beats[::4] + 0.08}
        self.assertIsNone(fallback_reason(a, a, 4, 1.5))
        self.assertIsNotNone(fallback_reason(a, b, 4, 1.5))
