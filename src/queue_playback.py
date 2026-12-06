"""Prepare just one adaptive handover and map it back to the original songs."""

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from analyzer import PreparationCancelled, load_prepared, source_stamp
from audio_engine import SR, WORKING_GAIN, render_checked, source_at_output
from structure import beat_alignment_tolerance, local_tempo
from transition_planner import RULES_VERSION, STAGED_RULES, choose


# Require a consistent local beat grid and a tempo match within 5%, including
# plausible half/double-time interpretations. The fallback never stretches audio.
FALLBACK_RELIABILITY = 0.85
FALLBACK_TEMPO_RATIO = 1.05
FALLBACK_SECONDS = 1.5
FALLBACK_BPM_RANGE = (40, 260)
SKIP_FADE_MS = 240
ADAPTIVE_BUFFER_MS = 450
ENTRY_TOLERANCE_MS = 100
MIN_FADE_MS = 180


def cached_grid(track):
    try:
        analysis = json.loads(track.get("analysis") or "{}")
        return {key: analysis.get(key, []) for key in ("beats", "downbeats", "vocal_regions")}
    except (ValueError, AttributeError):
        return {}


def fallback_reason(grid_a, grid_b, position_a, length):
    """Check unstretched audible beat/accents and projected drift at the join."""
    vocals_a = [
        (left - position_a, right - position_a)
        for left, right in grid_a.get("vocal_regions", [])
        if left < position_a + length and right > position_a
    ]
    vocals_b = [(left, right) for left, right in grid_b.get("vocal_regions", []) if left < length]
    if any(
        max(0, left_a, left_b) < min(length, right_a, right_b)
        for left_a, right_a in vocals_a
        for left_b, right_b in vocals_b
    ):
        return "the available overlap contains two detected lead-vocal regions"
    beats_a, beats_b = grid_a.get("beats", []), grid_b.get("beats", [])
    bpm_a, confidence_a = local_tempo(beats_a, position_a)
    bpm_b, confidence_b = local_tempo(beats_b, 2.5)
    if not bpm_a or not bpm_b or min(confidence_a, confidence_b) < FALLBACK_RELIABILITY:
        return "local tempo was missing or unreliable"
    low, high = FALLBACK_BPM_RANGE
    if not (low <= bpm_a <= high and low <= bpm_b <= high):
        return "local tempo was outside the plausible range"
    factor = min((0.5, 1, 2), key=lambda scale: abs(math.log(bpm_b * scale / bpm_a)))
    ratio = bpm_b * factor / bpm_a
    if abs(math.log(ratio)) > math.log(FALLBACK_TEMPO_RATIO):
        return "local tempos differed by more than 5% after half/double-time matching"
    tolerance = beat_alignment_tolerance(max(60 / bpm_a, 60 / bpm_b))
    if length * abs(1 - ratio) > tolerance:
        return "the unstretched pulses would drift apart"
    aa = [beat - position_a for beat in beats_a if position_a <= beat < position_a + length]
    bb = [beat for beat in beats_b if 0 <= beat < length]
    # Subdivision can explain the tempo but cannot establish accent agreement.
    if factor == 2:
        aa = min((aa[::2], aa[1::2]), key=lambda seq: phase_cost(seq, bb))
    elif factor == 0.5:
        bb = min((bb[::2], bb[1::2]), key=lambda seq: phase_cost(aa, seq))
    if len(aa) < 2 or len(aa) != len(bb) or phase_cost(aa, bb) > tolerance:
        return "too little matching beat-phase evidence in the available audio"
    down_a = [t - position_a for t in grid_a.get("downbeats", []) if position_a <= t < position_a + length]
    down_b = [t for t in grid_b.get("downbeats", []) if 0 <= t < length]
    if (factor != 1 and not down_a) or (down_a or down_b) and phase_cost(down_a, down_b) > tolerance:
        return "downbeat accents could not be matched"
    return None


def phase_cost(a, b):
    if not len(a) or len(a) != len(b):
        return math.inf
    offsets = np.subtract(a, b)
    return max(float(np.max(np.abs(offsets))), float(np.ptp(offsets)))


@dataclass(frozen=True)
class Bridge:
    path: Path
    plan: dict
    source_stamps: tuple = ()

    def reusable(self, first, second, earliest_entry):
        if (self.plan.get("rules_version") != RULES_VERSION
                or self.entry <= earliest_entry or not self.path.is_file()):
            return False
        try:
            return self.source_stamps == (source_stamp(first), source_stamp(second))
        except OSError:
            return False

    @property
    def entry(self):
        return round(self.plan["a_start"] * 1000)

    @property
    def entry_frame(self):
        return self.plan.get("a_entry_frame", round(self.plan["a_start"] * SR))

    @property
    def resume_frame(self):
        return self.plan.get("b_resume_frame", round(self.plan["b_consumed_seconds"] * SR))

    @property
    def switch(self):
        return round(self.plan["overlap"] * 1000)

    @property
    def resume(self):
        return round(self.plan["b_consumed_seconds"] * 1000)

    def source_position(self, elapsed, incoming):
        """Translate rendered time to the displayed track's source position."""
        plan = self.plan
        seconds = elapsed / 1000
        modern = plan.get("rules_version") in STAGED_RULES
        ramp = plan.get("ramp_seconds", 0) if modern else 0
        if not incoming:
            rate = plan.get("a_tempo_rate", 1) if modern else 1
            if ramp and seconds < ramp:
                u = seconds / ramp
                delta = seconds + (rate - 1) * ramp * (u**3 - 0.5 * u**4)
                return round((plan["a_start"] + delta) * 1000)
            if modern:
                return round((plan["a_blend_start"] + (seconds - ramp) * rate) * 1000)
            return self.entry + elapsed

        delay = plan.get("b_delay_seconds", 0)
        hold = (
            plan["blend_seconds"] - delay if modern
            else plan["overlap"] + plan["a_end"] - plan["a_switch"]
        )
        audible = max(0, seconds - ramp - delay)
        source = float(source_at_output(
            audible, plan["rate"], hold, plan["recovery"]
        ))
        loop = plan.get("loop_seconds", 0)
        if source < loop:
            length = plan["loop_end"] - plan["loop_start"]
            return round((plan["loop_start"] + source % length) * 1000)
        return min(self.resume, round((plan["b_start"] + source - loop) * 1000))


class TrackAssetsChanged(Exception):
    def __init__(self, track):
        self.track = track


def prepare_bridge(first, second, target, report, cancelled=lambda: False, *, min_a=0, expected_stamps):
    def check_cancelled():
        if cancelled():
            raise PreparationCancelled()

    def check_source(track, expected):
        try:
            if source_stamp(track) == expected:
                return
        except OSError:
            pass
        raise TrackAssetsChanged(track)

    check_cancelled()
    tracks = (first, second)
    prepared = {}
    for track, expected in zip(tracks, expected_stamps):
        check_source(track, expected)
        key = track["fingerprint"]
        if key not in prepared:
            analysis = load_prepared(track)
            if analysis is None:
                raise TrackAssetsChanged(track)
            prepared[key] = analysis

    a, b = (prepared[track["fingerprint"]] for track in tracks)
    check_cancelled()
    plan = choose(a, b, min_a=min_a)
    if plan["strategy"] == "crossfade":
        raise ValueError("Insufficient rhythmic evidence for a live Adaptive bridge.")
    samples, actual = render_checked(a, b, plan, report)
    check_cancelled()
    for track, expected in zip(tracks, expected_stamps):
        check_source(track, expected)
    # PCM decoding applies the same working headroom to originals and bridges.
    # Additional bridge attenuation is only needed for a peak above that budget.
    peak = float(np.max(np.abs(samples)))
    if peak * WORKING_GAIN > 0.97:
        samples *= 0.97 / (peak * WORKING_GAIN)
    sf.write(target, samples, SR, subtype="FLOAT")
    return Bridge(target, actual, expected_stamps)
