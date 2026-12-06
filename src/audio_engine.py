"""Offline stereo rendering: independent stem envelopes and temporary tempo curves."""
from functools import lru_cache
from pathlib import Path
import json
import math
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, sosfiltfilt

from structure import smooth, activity
from transition_planner import RULES_VERSION, STAGED_RULES, choose, overlap_alignment, validate

SR = 44100
STEMS = ("vocals", "drums", "bass", "other")
WORKING_GAIN = 0.65


def check_ffmpeg():
    executable = shutil.which("ffmpeg")
    if not executable:
        raise RuntimeError("FFmpeg is not on PATH.")

    stat = Path(executable).stat()
    _check_filters(executable, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=4)
def _check_filters(executable, _size, _modified, _changed):
    """Probe once per installed FFmpeg binary. Failed probes can be retried."""
    result = subprocess.run(
        [executable, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
    )

    if "rubberband" not in result.stdout:
        raise RuntimeError(
            "This FFmpeg build lacks Rubber Band. Use the full Gyan build."
        )


def read_audio(path, start=0.0, end=None):
    with sf.SoundFile(path) as file:
        if file.samplerate != SR or file.channels != 2:
            raise ValueError(f"Expected 44.1 kHz stereo cache: {path}")

        first = max(0, round(start * SR))
        last = (
            len(file)
            if end is None
            else min(len(file), round(end * SR))
        )

        if first >= last:
            return np.zeros((0, 2), np.float32)

        file.seek(first)
        x = file.read(
            last - first,
            dtype="float32",
            always_2d=True,
        )

    if not np.isfinite(x).all():
        raise ValueError("Audio contains non-finite samples.")

    return x


def fit(x, length):
    return np.pad(
        x[:length],
        ((0, max(0, length - len(x))), (0, 0)),
    )


def source_at_output(t, rate, hold, recovery):
    """Integrate the speed curve to find the corresponding source position."""
    t = np.asarray(t, dtype=float)

    if recovery <= 0:
        return (
            rate * np.minimum(t, hold)
            + np.maximum(0, t - hold)
        )

    r = np.clip(t - hold, 0, recovery)
    u = r / recovery

    return (
        rate * np.minimum(t, hold)
        + rate * r
        + (1 - rate) * recovery * (u**3 - 0.5 * u**4)
        + np.maximum(0, t - hold - recovery)
    )


def output_at_source(source, rate, hold, recovery):
    times = np.linspace(0, hold + recovery + 10, 4000)

    return float(
        np.interp(
            source,
            source_at_output(times, rate, hold, recovery),
            times,
        )
    )


def tempo_prefix(x, rate, hold, recovery):
    """Process B's opening, then append its untouched original tail."""
    if abs(rate - 1) < 0.001:
        return x.copy(), 0.0

    check_ffmpeg()

    end_output = hold + recovery
    source_end = float(
        source_at_output(end_output, rate, hold, recovery)
    )

    join = round(0.05 * SR)
    source_sample = round(source_end * SR)

    if len(x) < source_sample + SR // 2:
        raise ValueError(
            "Incoming audio is too short for tempo recovery."
        )

    commands = []

    for delta in np.linspace(
        0,
        recovery,
        max(2, round(recovery / 0.025) + 1),
    ):
        speed = rate + (1 - rate) * float(
            smooth(delta / recovery)
        )

        timestamp = float(
            source_at_output(
                hold + delta,
                rate,
                hold,
                recovery,
            )
        )

        commands.append(
            f"{timestamp:.8f} rubberband@tempo tempo {speed:.9f}"
        )

    graph = (
        "asendcmd=c='"
        + ";".join(commands)
        + "',"
        + f"rubberband@tempo=tempo={rate:.9f}"
        + ":pitch=1:channels=together"
    )

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "in.wav"
        target = Path(directory) / "out.wav"

        sf.write(
            source,
            x[:source_sample + SR // 2],
            SR,
            subtype="FLOAT",
        )

        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(source),
                "-af", graph,
                "-c:a", "pcm_f32le",
                str(target),
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode:
            raise RuntimeError(
                "Tempo rendering failed: " + result.stderr[-1500:]
            )

        warped, sr = sf.read(
            target,
            dtype="float32",
            always_2d=True,
        )

    required = round(end_output * SR)

    if (
        sr != SR
        or len(warped) < required
        or not np.isfinite(warped).all()
    ):
        raise RuntimeError("Tempo filter returned incomplete audio.")

    # Join processed audio to the matching original source position.
    out = warped[:required].copy()
    tail = x[source_sample - join:]

    f = smooth(
        np.linspace(0, 1, join)
    ).astype(np.float32)[:, None]

    out[-join:] = (
        out[-join:] * (1 - f)
        + tail[:join] * f
    )

    return (
        np.concatenate([out, tail[join:]]),
        end_output,
    )


def looped_input(b, plan, source_end):
    arrays = []

    for name in (*STEMS, "original"):
        path = (
            b["decoded"]
            if name == "original"
            else b["stems"][name]
        )

        x = read_audio(path, plan["b_start"], source_end)

        if plan["loop_seconds"] > 0:
            loop = read_audio(
                path,
                plan["loop_start"],
                plan["loop_end"],
            )

            wanted = round(plan["loop_seconds"] * SR)

            if len(loop) < SR // 10:
                raise ValueError("Instrumental loop is too short.")

            repeats = math.ceil(wanted / len(loop))
            intro = np.tile(loop, (repeats, 1))[:wanted].copy()

            # Repair seams without changing the bar length.
            seam = min(round(0.008 * SR), len(loop) // 4)

            f = smooth(
                np.linspace(0, 1, seam)
            ).astype(np.float32)[:, None]

            for boundary in range(
                len(loop),
                len(intro) + 1,
                len(loop),
            ):
                if boundary <= len(intro):
                    next_sample = (
                        x[:1]
                        if boundary == len(intro)
                        else intro[boundary:boundary + 1]
                    )

                    next_part = np.repeat(
                        next_sample,
                        seam,
                        axis=0,
                    )

                    if len(next_part) == seam:
                        intro[boundary - seam:boundary] = (
                            intro[boundary - seam:boundary] * (1 - f)
                            + next_part * f
                        )

            x = np.concatenate([intro, x])

        arrays.append(x)

    lengths = [len(x) for x in arrays]

    if max(lengths) - min(lengths) > 2:
        raise ValueError("Incoming stems have unequal lengths.")

    # Put separation residuals into "other" so the restored stems sum
    # back to the original decoded mixture.
    original = arrays.pop()
    count = min(min(lengths), len(original))
    arrays = [x[:count] for x in arrays]
    arrays[3] += original[:count] - sum(arrays)

    # All eight channels share one timing operation.
    return np.concatenate(
        [x[:min(lengths)] for x in arrays],
        axis=1,
    )


def legacy_envelopes(plan, length, vocal_handover=None):
    """Envelopes for the basic fallback and older plan format."""
    t = np.arange(length) / SR
    pre = plan["overlap"]
    post = plan["a_end"] - plan["a_switch"]
    end = pre + post
    p = np.clip(t / end, 0, 1)
    a, b = {}, {}

    if plan["strategy"] == "crossfade":
        for stem in STEMS:
            a[stem] = np.cos(smooth(p) * np.pi / 2)
            b[stem] = np.sin(smooth(p) * np.pi / 2)

        return a, b

    if plan["strategy"] == "beat_blend":
        drum = smooth(
            (t - pre * 0.35)
            / max(0.1, pre * 0.65 + post)
        )
    else:
        drum = smooth((t - (pre - 0.025)) / 0.05)

    a["drums"] = np.sqrt(1 - drum)
    b["drums"] = np.sqrt(drum)

    bass = smooth((t - (pre - 0.12)) / 0.24)
    a["bass"], b["bass"] = 1 - bass, bass

    clash = (
        plan.get("harmony") is not None
        and plan["harmony"] < 0.65
    )

    if clash:
        melodic_a = smooth(t / max(0.1, pre * 0.60))
        melodic_b = smooth(
            (t - pre * 0.45) / max(0.1, pre * 0.55)
        )
    else:
        melodic_a = melodic_b = smooth(p)

    a["other"] = np.cos(melodic_a * np.pi / 2)
    b["other"] = np.sin(melodic_b * np.pi / 2)

    hand = (
        pre
        if vocal_handover is None
        else vocal_handover
    )

    a["vocals"] = 1 - smooth(
        (t - (hand - 0.16)) / 0.16
    )
    b["vocals"] = smooth(
        (t - max(0.0, hand - 0.025)) / 0.025
    )

    return a, b


def legacy_transition_audio(a, b, plan):
    """Render the explicit basic fallback or an older plan."""
    validate(plan, a, b)

    pre = plan["overlap"]
    post = plan["a_end"] - plan["a_switch"]
    hold = pre + post
    requested = hold + max(plan["recovery"], 8.0) + 2.0

    source_needed = float(
        source_at_output(
            requested,
            plan["rate"],
            hold,
            plan["recovery"],
        )
    )

    loop = plan["loop_seconds"]

    source_end = min(
        b["duration"],
        plan["b_start"]
        + max(0.0, source_needed - loop)
        + 0.6,
    )

    combined = looped_input(b, plan, source_end)

    combined, recovered = tempo_prefix(
        combined,
        plan["rate"],
        hold,
        plan["recovery"],
    )

    length = min(len(combined), round(requested * SR))

    if length < round(hold * SR):
        raise ValueError("Incoming track ends during the overlap.")

    combined = combined[:length]

    incoming = {
        stem: combined[:, index * 2:(index + 1) * 2]
        for index, stem in enumerate(STEMS)
    }

    outgoing = {
        stem: fit(
            read_audio(
                a["stems"][stem],
                plan["a_start"],
                plan["a_end"],
            ),
            length,
        )
        for stem in STEMS
    }

    original_a = fit(
        read_audio(
            a["decoded"],
            plan["a_start"],
            plan["a_end"],
        ),
        length,
    )

    outgoing["other"] += original_a - sum(outgoing.values())

    entries = [
        max(start, plan["b_start"])
        for start, end in b["vocal_regions"]
        if end > plan["b_start"]
    ]

    vocal_handover = None

    if entries:
        position = entries[0] - plan["b_start"] + loop

        vocal_handover = output_at_source(
            position,
            plan["rate"],
            hold,
            plan["recovery"],
        )

        vocal_handover = min(vocal_handover, hold)

    env_a, env_b = legacy_envelopes(
        plan,
        length,
        vocal_handover,
    )

    a_ref = sum(outgoing.values())[
        max(0, round((pre - 4) * SR)):
        max(1, round(pre * SR))
    ]

    b_ref = sum(incoming.values())[
        round(pre * SR):
        min(length, round((pre + 4) * SR))
    ]

    rms_a = float(np.sqrt(np.mean(a_ref.astype(float) ** 2)))
    rms_b = float(np.sqrt(np.mean(b_ref.astype(float) ** 2)))

    difference = 20 * math.log10(
        max(rms_a, 1e-6) / max(rms_b, 1e-6)
    )

    gain_a_db = min(0.0, max(-6.0, -difference))
    gain_b_db = min(0.0, max(-6.0, difference))

    t = np.arange(length) / SR

    gain_a = 10 ** (
        gain_a_db
        * smooth(t / max(pre * 0.5, 0.1))
        / 20
    )

    gain_seconds = max(
        0.05,
        min(8.0, length / SR - hold - 0.05),
    )

    recovery_gain = 1 - smooth(
        (t - hold) / gain_seconds
    )
    gain_b = 10 ** (gain_b_db * recovery_gain / 20)

    mixed = np.zeros((length, 2), np.float32)

    for stem in STEMS:
        mixed += (
            outgoing[stem]
            * (env_a[stem] * gain_a)[:, None]
        )
        mixed += (
            incoming[stem]
            * (env_b[stem] * gain_b)[:, None]
        )

    if abs(plan["rate"] - 1) < 0.001:
        consumed_samples = length - round(loop * SR)
    else:
        end_output = hold + plan["recovery"]

        source_join = round(
            float(
                source_at_output(
                    end_output,
                    plan["rate"],
                    hold,
                    plan["recovery"],
                )
            ) * SR
        )

        consumed_samples = (
            source_join
            + length
            - round(end_output * SR)
            - round(loop * SR)
        )

    actual = dict(
        plan,
        rendered_seconds=length / SR,
        b_consumed_seconds=(
            round(plan["b_start"] * SR) + consumed_samples
        ) / SR,
        normal_speed_seconds=recovered,
        vocal_handover_seconds=vocal_handover,
        gain_a_db=gain_a_db,
        gain_b_db=gain_b_db,
        engine_notes=[
            "Tempo commands are frame-timed; "
            "beat alignment is not sample-exact.",
            "Vocal activity and section boundaries "
            "are estimates requiring listening.",
        ],
    )

    if not np.isfinite(mixed).all():
        raise ValueError("Non-finite mixed samples.")

    return mixed, actual


class RenderRejected(ValueError):
    """A rendering check failed; try another planned candidate."""


def tempo_exit(x, rate, ramp, output_seconds):
    """Move A from original speed to the shared transition speed."""
    required = round(output_seconds * SR)

    if abs(rate - 1) < 0.001:
        return fit(x, required)

    check_ffmpeg()

    if ramp <= 0:
        raise ValueError(
            "An outgoing tempo change needs a lead-in ramp."
        )

    commands = []

    for t in np.linspace(
        0,
        ramp,
        max(2, round(ramp / 0.025) + 1),
    ):
        u = t / ramp
        source = t + (rate - 1) * ramp * (
            u**3 - 0.5 * u**4
        )
        speed = 1 + (rate - 1) * float(smooth(u))

        commands.append(
            f"{source:.8f} rubberband@exit tempo {speed:.9f}"
        )

    graph = (
        "asendcmd=c='"
        + ";".join(commands)
        + "',rubberband@exit=tempo=1:pitch=1:channels=together"
    )

    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "in.wav"
        target = Path(directory) / "out.wav"

        sf.write(source, x, SR, subtype="FLOAT")

        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-i", str(source),
                "-af", graph,
                "-t", f"{required / SR:.9f}",
                "-c:a", "pcm_f32le",
                str(target),
            ],
            capture_output=True,
            text=True,
        )

        if result.returncode:
            raise RuntimeError(
                "Outgoing tempo bridge failed: "
                + result.stderr[-1500:]
            )

        warped, sr = sf.read(
            target,
            dtype="float32",
            always_2d=True,
        )

    if (
        sr != SR
        or len(warped) < required
        or not np.isfinite(warped).all()
    ):
        raise RenderRejected(
            "Outgoing stretch returned incomplete/non-finite audio."
        )

    out = warped[:required].copy()
    join = min(round(0.04 * SR), len(out), len(x))
    f = smooth(np.linspace(0, 1, join))[:, None]

    out[:join] = x[:join] * (1 - f) + out[:join] * f

    return out


def filter_reveal(x, progress, low=900.0, highpass=180.0):
    """Open filtered bands into dry audio, ending at the exact dry signal."""
    hp = sosfilt(
        butter(
            2,
            highpass,
            btype="highpass",
            fs=SR,
            output="sos",
        ),
        x,
        axis=0,
    )

    low_band = sosfilt(
        butter(
            2,
            low,
            btype="lowpass",
            fs=SR,
            output="sos",
        ),
        hp,
        axis=0,
    )

    middle = sosfilt(
        butter(
            2,
            3500,
            btype="lowpass",
            fs=SR,
            output="sos",
        ),
        hp,
        axis=0,
    )

    p = np.asarray(progress)
    first = smooth(p / 0.65)[:, None]
    last = smooth((p - 0.3) / 0.7)[:, None]

    return (
        (low_band * (1 - first) + middle * first)
        * (1 - last)
        + x * last
    )


def envelopes(plan, length, vocal_handover=None):
    version = plan.get("rules_version")
    if version in (4, RULES_VERSION) and plan.get("strategy") != "crossfade":
        return staged_envelopes(plan, length)
    if version not in STAGED_RULES or plan.get("strategy") == "crossfade":
        return legacy_envelopes(
            plan,
            length,
            vocal_handover,
        )

    t = np.arange(length) / SR
    ramp = plan["ramp_seconds"]
    blend = plan["blend_seconds"]
    end = plan["overlap"]
    progress = np.clip((t - ramp) / blend, 0, 1)

    beat = (
        60
        / max(plan.get("bpm_b") or 120, 1)
        / plan["rate"]
    )

    a, b = {}, {}

    if plan["rhythm_overlap"]:
        drums = smooth((progress - 0.2) / 0.8)
    else:
        duration = (
            min(beat * 0.5, 0.3)
            if plan["strategy"] == "beat_blend"
            else 0.05
        )

        drums = smooth(
            (t - (end - duration)) / duration
        )

    a["drums"] = np.sqrt(1 - drums)
    b["drums"] = np.sqrt(drums)

    bass_duration = min(beat * 0.5, 0.3) if plan["rhythm_overlap"] else 0.05

    bass = smooth(
        (t - (end - bass_duration)) / bass_duration
    )

    a["bass"], b["bass"] = 1 - bass, bass

    melodic_overlap = plan.get(
        "melodic_overlap",
        plan.get("keys_compatible") is True,
    )

    if melodic_overlap:
        a["other"] = np.cos(smooth(progress) * np.pi / 2)
        b["other"] = np.sin(smooth(progress) * np.pi / 2)
    else:
        a["other"] = np.cos(
            smooth(progress / 0.65) * np.pi / 2
        )
        b["other"] = np.sin(
            smooth((progress - 0.5) / 0.5) * np.pi / 2
        )

    other_end = plan.get("a_layer_exits", {}).get("other", end)
    if other_end < end:
        width = min(beat / 2, other_end)
        if width > 0:
            release = 1 - smooth((t - (other_end - width)) / width)
            a["other"] = np.minimum(a["other"], release)
        else:
            a["other"].fill(0)

    a_end = plan["vocal_a_end_seconds"]
    a["vocals"] = 1 - smooth(
        (t - max(0, a_end - 0.08)) / 0.08
    )

    entry = plan["vocal_b_entry_seconds"]
    b["vocals"] = smooth(
        (t - max(0, entry - 0.025)) / 0.025
    )

    # The per-layer curves determine the exits. Remove floating-point residue
    # at the accompaniment's own endpoint.
    a["other"] = np.where(t >= other_end, 0.0, a["other"])
    for stem in STEMS:
        if stem != "vocals":
            b[stem] = np.where(t >= end, 1.0, b[stem])

    return a, b


def staged_envelopes(plan, length):
    """Introduce selected high-band layers before exchanging the low end."""
    t = np.arange(length) / SR
    end = plan["overlap"]
    entries = plan["b_layer_entries"]
    exits = plan["a_layer_exits"]
    beat = 60 / max(plan.get("bpm_b") or 120, 1) / plan["rate"]

    def rise(start, stop):
        return smooth((t - start) / max(stop - start, 1 / SR))

    def entrance(start, shared, early_level):
        if not shared:
            return rise(start, max(end, start + 0.008))
        established = min(end, start + beat)
        stage = early_level * rise(start, established)
        return stage + (1 - early_level) * rise(max(established, end - beat), end)

    drum_release = min(beat, end - entries["drums"]) if plan["rhythm_overlap"] else 0.05
    bass = rise(end - plan["bass_exchange_seconds"], end)
    opening = plan.get("b_delay_seconds", 0) > 0
    other_release = min(beat * 0.5, 0.26) if plan["melodic_overlap"] else 0.10
    a_vocal_end = exits["vocals"]
    b_vocal_entry = entries["vocals"]

    a = {
        "drums": 1 - rise(end - drum_release, end),
        "bass": 1 - bass,
        "other": 1 - rise(exits["other"] - other_release, exits["other"]),
        "vocals": (1 - rise(max(0, a_vocal_end - 0.08), a_vocal_end))
        if a_vocal_end > 0 else 1 - rise(0, 0.025),
    }
    b = {
        "drums": entrance(entries["drums"], plan["rhythm_overlap"], 0.58),
        "bass": rise(end, end + 0.008) if opening else bass,
        "other": entrance(entries["other"], plan["melodic_overlap"], 0.46),
        "vocals": (rise(end, end + 0.008) if opening
                   else rise(max(0, b_vocal_entry - 0.025), b_vocal_entry)),
    }
    return a, b


def stem_profile(samples, cutoff=180):
    """Estimate level, pitch-class peaks and tonality of the actual stem window."""
    window = np.hanning(len(samples))
    frequencies = np.fft.rfftfreq(len(window), 1 / SR)
    power = np.mean(np.abs(np.fft.rfft(samples * window[:, None], axis=0)) ** 2, axis=1)
    band = (frequencies >= cutoff) & (frequencies < 6500)
    total = float(power[band].sum())
    peaks = np.flatnonzero(
        band & (frequencies < 2800) & (power > np.roll(power, 1)) & (power > np.roll(power, -1))
    )
    strongest = peaks[np.argsort(power[peaks])[-8:]]
    notes = np.rint(69 + 12 * np.log2(frequencies[strongest] / 440)).astype(int) % 12
    chroma = np.bincount(notes, weights=power[strongest], minlength=12).astype(float, copy=False)
    chroma /= max(float(np.linalg.norm(chroma)), 1e-12)
    level = math.sqrt(2 * total / (len(window) * np.sum(window ** 2)))
    return level, float(power[strongest].sum()) / max(total, 1e-12), chroma


def pitch_conflict(a, b):
    """Require strong nearby competing pitches before treating a window as a clash."""
    a_level, a_tone, a_chroma = a
    b_level, b_tone, b_chroma = b
    if min(a_tone, b_tone) < 0.24 or a_level < max(0.008, 0.35 * b_level):
        return False
    common = float(a_chroma @ b_chroma)
    adjacent = max(float(a_chroma @ np.roll(b_chroma, offset)) for offset in (-1, 1, 6))
    return adjacent >= 0.54 and adjacent - common >= 0.28


def introduction_layers(plan, outgoing, incoming, gain_a, gain_b):
    """Qualify available pre-arrival material against the time-warped stems."""
    end = plan["overlap"]
    window_start = plan["layer_opportunity"]["start_seconds"]
    # Leave the final smoothing period out of the audibility evaluation.
    finish = end - 0.16
    duration = finish - window_start
    result = {"available_seconds": max(0.0, end - window_start), "layers": {}, "restrictions": []}
    if duration < 0.76:
        result["restrictions"].append("Insufficient playable B material before the preserved arrival.")
        return result

    beat = 60 / max(plan.get("bpm_b") or 120, 1) / plan.get("rate", 1)
    count = max(2, math.ceil(duration / 0.42))
    edges = np.linspace(window_start, finish, count + 1)
    choices = {"instrumental": [], "texture": [], "drums": []}
    # Levels refer to the high-band stem after the planned source gain.
    for left, right in zip(edges, edges[1:]):
        region = slice(round(left * SR), round(right * SR))
        a = {stem: payload[region] for stem, payload in outgoing.items()}
        b = {stem: payload[region] for stem, payload in incoming.items()}
        a_gain, b_gain = float(np.mean(gain_a[region])), float(np.mean(gain_b[region]))
        a_other = stem_profile(a["other"])
        a_voice = stem_profile(a["vocals"])
        # Judge percussion on a little more than a beat so a normally
        # spaced kick or clap between profile boundaries is not missed.
        drum_region = slice(round(max(window_start, left - beat * 0.55) * SR),
                            round(min(finish, right + beat * 0.55) * SR))
        a_drum = stem_profile(outgoing["drums"][drum_region])
        references = [a_other]
        if left < plan["vocal_a_end_seconds"]:
            references.append(a_voice)
        reference = max(0.008, a_other[0], a_voice[0], a_drum[0]) * a_gain
        drum = stem_profile(incoming["drums"][drum_region])
        other = stem_profile(b["other"])
        texture = stem_profile(b["other"], cutoff=550)
        b_voice = b["vocals"]
        voice_norm = float(np.linalg.norm(b_voice))
        bleed = (
            left < min(plan["vocal_b_entry_seconds"], plan["vocal_a_end_seconds"])
            and voice_norm > 0.008 * math.sqrt(b_voice.size)
            and abs(float(np.vdot(b["other"], b_voice))) > 0.42 * voice_norm * np.linalg.norm(b["other"])
        )

        for kind, profile, cap in (("instrumental", other, 0.80), ("texture", texture, 0.72),
                                   ("drums", drum, 0.85)):
            level, tonal, _ = profile
            room = level * b_gain
            comparison = [*references, a_drum] if kind == "drums" else references
            clashes = any(pitch_conflict(ref, profile) for ref in comparison)
            if kind == "instrumental" and tonal >= 0.24:
                competing = [ref for ref in references if ref[0] >= 0.35 * level and ref[1] >= 0.24]
                if competing:
                    common = max(float(ref[2] @ profile[2]) for ref in competing)
                    clashes |= plan.get("busy_melodies", False) and common < 0.30
                    clashes |= plan.get("keys_compatible") is False and common < 0.55
            if kind == "texture":
                clashes |= tonal >= 0.24  # Keep this route for broad-band material.
            gain = min(cap, max(0.52, 0.45 * reference / max(room, 1e-9)))
            audible = room * gain >= max(0.0035, 0.13 * reference)
            choices[kind].append((audible and not clashes and (kind == "drums" or not bleed), gain, tonal))

    def supported(kind, minimum, maximum):
        evidence = choices[kind]
        # Use a continuous passage into the final exchange. Starting before
        # an intervening unsafe window would imply advancing and retracting B.
        begin = len(evidence)
        while begin and evidence[begin - 1][0]:
            begin -= 1
        start = max(float(edges[begin]), finish - maximum)
        if finish - start < minimum:
            return None
        measured = [(gain, tonal) for allowed, gain, tonal in evidence[begin:] if allowed]
        gain, tonality = np.median(measured, axis=0)
        return {"kind": kind, "start_seconds": start, "level": float(gain),
                "median_pitch_peak_share": float(tonality)}

    uncertain = plan.get("keys_compatible") is not True
    instrumental = supported("instrumental", 0.76, 2.0 if uncertain else 8.0)
    texture = supported("texture", 0.9, 3.5)
    candidates = [layer for layer in (instrumental, texture) if layer]
    if candidates:
        result["layers"]["other"] = min(candidates, key=lambda cue: cue["start_seconds"])
    else:
        result["restrictions"].append("No sustained audible instrumental window cleared the local pitch and vocal-bleed checks.")
    rhythm = plan["layer_opportunity"]["percussion"]
    if rhythm == "arrival_only":
        result["restrictions"].append("Percussion waits for arrival because the shared beat or groove evidence is insufficient.")
    else:
        staged = rhythm == "staged"
        drums = supported("drums", 0.65, 1.10 if staged else 8.0)
        if drums and (not staged or "other" in result["layers"]):
            drums["kind"] = rhythm
            result["layers"]["drums"] = drums
        else:
            result["restrictions"].append("No safe, audible early percussion passage was found in B's drum stem.")
    return result


def apply_introduction(plan, introduction, ga, gb, incoming, time):
    layers = introduction["layers"]
    end = plan["overlap"]

    def rise(start, stop):
        return smooth((time - start) / max(stop - start, 1 / SR))

    filters = {}
    for stem in ("other", "drums"):
        settings = layers.get(stem)
        finish = end - (0.25 if stem == "other" else 0.09)
        if not settings:
            # Retain the short exchange, with no sustained unverified layer.
            gb[stem] = rise(finish, end)
            ga[stem] = np.minimum(ga[stem], 1 - rise(finish - 0.12, end))
            continue
        start = settings["start_seconds"]
        reach = start + min(0.48, (finish - start) * 0.50)
        establish = rise(start, reach)
        presence = settings["level"] * establish
        gb[stem] = presence + (1 - presence) * rise(finish, end)
        if stem == "other":
            ga[stem] = np.minimum(ga[stem], (1 - 0.36 * establish) * (1 - rise(finish, end)))
            if settings["kind"] == "texture":
                highpass = butter(2, 550, btype="highpass", fs=SR, output="sos")
                filtered = sosfiltfilt(highpass, incoming[stem], axis=0)
                filters[stem] = filtered, (1 - rise(finish, end))[:, None]
        elif settings["kind"] == "staged":
            ga[stem] = np.minimum(ga[stem], 1 - rise(start - 0.12, start))
        else:
            ga[stem] = np.minimum(ga[stem], (1 - 0.27 * establish) * (1 - rise(finish, end)))
        settings["established_seconds"] = reach
    return filters


def filtered_tease(incoming, plan, time):
    """Return a replacement high-band layer, without changing overlap gain."""
    tease = plan["tease"]
    end = plan["overlap"]
    start = tease.get("start_seconds", end)
    if not tease["enabled"] or start >= end:
        return {}
    if tease["mode"] == "percussion":
        if not plan["rhythm_overlap"]:
            return {}
        layer = "drums"
    else:
        if not plan["melodic_overlap"] or plan.get("keys_compatible") is not True:
            return {}
        layer = "other"
    reveal = np.clip((time - start) / (end - start), 0, 1)
    dry = incoming[layer]
    if layer == "drums":
        high = sosfilt(butter(2, 2500, btype="highpass", fs=SR, output="sos"), dry, axis=0)
        opened = smooth(reveal)[:, None]
        filtered = high * (1 - opened) + dry * opened
    else:
        filtered = filter_reveal(dry, reveal, tease["lowpass_hz"], tease["highpass_hz"])
    target_gain = 10 ** (tease["gain_db"] / 20)
    # Join the filter without a step at the beat or at the dry arrival.
    amount = (smooth(reveal * 4) * (1 - smooth(reveal)))[:, None]
    return {layer: (filtered * target_gain, amount)}


# This crossover covers kick/bass energy leaking into any stem. The offline
# zero-phase pass avoids leaving a phase-rotation residual in the high band.
# Subtract it from dry so a fully open source reconstructs exactly.
LOW_CROSSOVER_HZ = 140
ENERGY_HOLE_RATIO = 0.28
ENERGY_REFERENCE_FLOOR = 0.008


def mix_frequency_owned(outgoing, incoming, ga, gb, gain_a, gain_b, teaser=None, *,
                        introduction=None, arrival=None):
    crossover = butter(2, LOW_CROSSOVER_HZ, fs=SR, output="sos")
    mixed = np.zeros_like(outgoing["other"])
    lows = []
    measured_layers = {}
    a_high = None
    for stems, envelope, level in ((outgoing, ga, gain_a), (incoming, gb, gain_b)):
        source_low = np.zeros_like(mixed)
        for stem in STEMS:
            dry = stems[stem]
            low = sosfiltfilt(crossover, dry, axis=0).astype(np.float32)
            if stems is incoming and teaser and stem in teaser:
                filtered, amount = teaser[stem]
                filtered_high = filtered - sosfiltfilt(crossover, filtered, axis=0)
                high = (dry - low) * (1 - amount) + filtered_high * amount
            else:
                high = dry - low
            contribution = high * (envelope[stem] * level)[:, None]
            mixed += contribution
            if introduction and stems is incoming and stem in introduction["layers"]:
                measured_layers[stem] = contribution[:round(arrival * SR)]
            if stem == "vocals":
                voice = low * level[:, None]
            else:
                source_low += low * level[:, None]
        lows.append((source_low, voice, envelope["vocals"]))
        if introduction and introduction["layers"] and stems is outgoing:
            a_high = mixed[:round(arrival * SR)].copy()

    def owned(owner_a, owner_b):
        return [
            music * owner[:, None] + voice * np.minimum(owner, vocal)[:, None]
            for (music, voice, vocal), owner in zip(lows, (owner_a, owner_b))
        ]

    owner_a, owner_b = ga["bass"], gb["bass"]
    exchange = (owner_a > 0) & (owner_b > 0)
    low_sources = owned(owner_a, owner_b)
    shortened = False
    # Opposite-phase lows can cancel despite complementary ownership.
    # Check the midpoint over one crossover-frequency cycle and shorten
    # only the low exchange if it hits the existing energy-hole floor.
    period = round(SR / LOW_CROSSOVER_HZ)
    indices = np.flatnonzero(exchange)
    if len(indices) > period:
        centre = indices[np.argmin(np.abs(owner_a[indices] - owner_b[indices]))]
        start = int(np.clip(centre - period // 2, indices[0], indices[-1] - period + 1))
        region = slice(start, start + period)
        reference = np.sqrt(sum(float(np.mean(x[region] ** 2)) for x in low_sources))
        combined = low_sources[0][region] + low_sources[1][region]
        if (reference > ENERGY_REFERENCE_FLOOR
                and np.sqrt(np.mean(combined ** 2)) < reference * ENERGY_HOLE_RATIO):
            ramp = smooth((np.arange(len(mixed)) - start) / period)
            owner_b = np.where(exchange, ramp, owner_b)
            low_sources = owned(1 - owner_b, owner_b)
            shortened = True
    low_mix = low_sources[0] + low_sources[1]
    mixed += low_mix
    if measured_layers:
        outgoing_mix = a_high + low_sources[0][:len(a_high)]
        for stem, contribution in measured_layers.items():
            settings = introduction["layers"][stem]
            start, end = round(settings["start_seconds"] * SR), round((arrival - 0.16) * SR)
            step = SR // 4
            levels = []
            consecutive = longest = 0
            for offset in range(start, end - step + 1, step):
                region = slice(offset, offset + step)
                level_a = float(np.sqrt(np.mean(outgoing_mix[region] ** 2)))
                level_a_high = float(np.sqrt(np.mean(a_high[region] ** 2)))
                level_b = float(np.sqrt(np.mean(contribution[region] ** 2)))
                # Compare B to A in the same band. A's retained sub-bass is
                # separately included in its minimum listening level.
                if (
                    min(level_a, level_b) >= 0.0035 and level_a_high >= 0.0035
                    and 0.12 <= level_b / level_a_high <= 1.8
                ):
                    levels.append(20 * math.log10(level_b / level_a_high))
                    consecutive += 1
                    longest = max(longest, consecutive)
                else:
                    consecutive = 0
            settings.update(shared_audible_seconds=len(levels) * step / SR,
                            longest_shared_seconds=longest * step / SR,
                            median_b_relative_db=float(np.median(levels)) if levels else None)
    reference = np.sqrt(sum(float(np.mean(x[exchange] ** 2)) for x in low_sources)) if np.any(exchange) else 0
    measured = float(np.sqrt(np.mean(low_mix[exchange] ** 2))) if np.any(exchange) else 0
    return mixed, {
        "low_exchange_rms": measured,
        "low_exchange_shortened": shortened,
        "low_exchange_interference_db": (
            float(20 * np.log10(max(measured, 1e-9) / reference)) if reference > 1e-9 else None
        ),
    }


def level_window(samples):
    if not len(samples):
        return None
    low = sosfilt(butter(2, LOW_CROSSOVER_HZ, fs=SR, output="sos"), samples, axis=0)
    return {
        "rms": float(np.sqrt(np.mean(samples.astype(float) ** 2))),
        "low_rms": float(np.sqrt(np.mean(low ** 2))),
        "peak": float(np.max(np.abs(samples))),
    }


def join_levels(a, b, plan, mixed, consumed):
    window = 0.4  # Same time scale as a momentary loudness window.
    size = round(window * SR)
    before = read_audio(a["decoded"], max(0, plan["a_start"] - window), plan["a_start"])
    after = read_audio(b["decoded"], consumed, consumed + window)
    entry_source = read_audio(a["decoded"], plan["a_start"], plan["a_start"] + 1 / SR)
    exit_source = read_audio(b["decoded"], max(0, consumed - 1 / SR), consumed)
    arrival = round(plan["overlap"] * SR)
    return {
        "a_original": level_window(before),
        "bridge_entry": level_window(mixed[:size]),
        "before_arrival": level_window(mixed[max(0, arrival - size):arrival]),
        "after_arrival": level_window(mixed[arrival:arrival + size]),
        "bridge_exit": level_window(mixed[-size:]),
        "b_original": level_window(after),
        "a_join_sample_delta": float(np.max(np.abs(mixed[0] - before[-1]))) if len(before) else None,
        "b_join_sample_delta": float(np.max(np.abs(after[0] - mixed[-1]))) if len(after) else None,
        "a_source_endpoint_error": float(np.max(np.abs(mixed[0] - entry_source[0]))) if len(entry_source) else None,
        "b_source_endpoint_error": float(np.max(np.abs(mixed[-1] - exit_source[-1]))) if len(exit_source) else None,
    }


def energy_gate(mixed, outgoing, incoming, plan):
    """Reject sustained energy holes introduced by the mix envelopes."""
    values, step = activity(mixed, SR, 0.10)
    ra, _ = activity(sum(outgoing.values()), SR, 0.10)
    rb, _ = activity(sum(incoming.values()), SR, 0.10)

    t = np.arange(len(values)) * step

    progress = np.clip(
        (t - plan["ramp_seconds"])
        / max(plan["blend_seconds"], 0.1),
        0,
        1,
    )

    reference = (1 - progress) * ra + progress * rb
    if plan.get("b_delay_seconds", 0):
        reference = np.where(t < plan["overlap"], ra, rb)

    bad = (
        (values < reference * ENERGY_HOLE_RATIO)
        & (reference > ENERGY_REFERENCE_FLOOR)
        & (t < plan["overlap"])
    )

    longest = 0
    run = 0

    for flag in bad:
        run = run + 1 if flag else 0
        longest = max(longest, run)

    if longest * step > 0.4:
        raise RenderRejected(
            "Envelope-induced energy hole longer than 0.4 seconds."
        )

    audible = reference > ENERGY_REFERENCE_FLOOR

    return {
        "minimum_relative_rms": (
            float(np.min(values[audible] / reference[audible]))
            if np.any(audible)
            else None
        ),
        "longest_energy_hole_seconds": longest * step,
    }


def transient_retention(original, warped):
    """A conservative severe-smearing proxy, not a listening judgement."""
    x, _ = activity(original, SR, 0.005)
    y, _ = activity(warped, SR, 0.005)

    ox = (
        float(np.percentile(np.maximum(0, np.diff(x)), 99))
        if len(x) > 2
        else 0.0
    )

    oy = (
        float(np.percentile(np.maximum(0, np.diff(y)), 99))
        if len(y) > 2
        else 0.0
    )

    return oy / ox if ox > 0.002 else None


def vocal_echo(vocals, envelope, plan):
    result = np.zeros_like(vocals)

    if not plan["echo"]["enabled"]:
        return result

    length = len(vocals)
    t = np.arange(length) / SR
    voice_end = plan["vocal_a_end_seconds"]

    source = (
        vocals
        * envelope[:, None]
        * smooth((t - (voice_end - 0.4)) / 0.15)[:, None]
    )

    limit = min(
        plan["vocal_b_entry_seconds"] - 0.05,
        plan["overlap"],
    )

    for repeat in range(1, plan["echo"]["repeats"] + 1):
        delay = round(
            plan["echo"]["delay_seconds"] * repeat * SR
        )

        if 0 < delay < length:
            echo = np.pad(
                source[:-delay],
                ((delay, 0), (0, 0)),
            ) * (plan["echo"]["feedback"] ** repeat)

            echo *= (
                1 - smooth((t - (limit - 0.1)) / 0.1)
            )[:, None]

            result += echo

    return result


def transition_audio(a, b, plan):
    if plan.get("rules_version") not in STAGED_RULES or plan["strategy"] == "crossfade":
        return legacy_transition_audio(a, b, plan)

    validate(plan, a, b)
    if plan.get("rules_version") in (4, RULES_VERSION) and plan["strategy"] == "beat_blend":
        measured = overlap_alignment(a, b, plan)
        if not measured or not measured["sustained"]:
            raise RenderRejected("Detected beats do not align throughout the proposed blend.")

    ramp = plan["ramp_seconds"]
    delay = plan.get("b_delay_seconds", 0)
    blend = plan["blend_seconds"] - delay
    end = plan["overlap"]

    requested = end + max(8.0, plan["recovery"]) + 2.0
    b_seconds = requested - ramp - delay

    source_needed = float(
        source_at_output(
            b_seconds,
            plan["rate"],
            blend,
            plan["recovery"],
        )
    )

    source_end = min(
        b["duration"],
        plan["b_start"]
        + source_needed
        - plan["loop_seconds"]
        + 0.6,
    )

    combined = looped_input(b, plan, source_end)
    original_b_drums = combined[:, 2:4].copy()

    combined, recovered = tempo_prefix(
        combined,
        plan["rate"],
        blend,
        plan["recovery"],
    )

    b_retention = transient_retention(
        original_b_drums,
        combined[:, 2:4],
    )

    if (
        b_retention is not None
        and b_retention < 0.15
        and abs(plan["rate"] - 1) > 0.001
    ):
        raise RenderRejected(
            "Incoming stretch lost most measured drum attack strength."
        )

    main_length = min(
        len(combined),
        round(b_seconds * SR),
    )

    offset = round((ramp + delay) * SR)
    length = offset + main_length

    if length < round((end + 0.5) * SR):
        raise RenderRejected(
            "Not enough incoming material to complete the arrival."
        )

    incoming = {
        stem: np.pad(
            combined[:main_length, index * 2:(index + 1) * 2],
            ((offset, 0), (0, 0)),
        )
        for index, stem in enumerate(STEMS)
    }

    # Guard audio gives the offline stretcher material beyond A's exit.
    guard_end = min(
        a["duration"],
        plan["a_switch"] + 0.7,
    )

    originals = {
        stem: read_audio(
            a["stems"][stem],
            plan["a_start"],
            guard_end,
        )
        for stem in STEMS
    }

    original_mix = read_audio(
        a["decoded"],
        plan["a_start"],
        guard_end,
    )

    common = min(
        len(x)
        for x in [original_mix, *originals.values()]
    )

    originals = {
        stem: x[:common]
        for stem, x in originals.items()
    }

    originals["other"] += (
        original_mix[:common] - sum(originals.values())
    )

    together = np.concatenate(
        [originals[stem] for stem in STEMS],
        axis=1,
    )

    stretched = tempo_exit(
        together,
        plan["a_tempo_rate"],
        ramp,
        end,
    )

    outgoing = {
        stem: fit(
            stretched[:, index * 2:(index + 1) * 2],
            length,
        )
        for index, stem in enumerate(STEMS)
    }

    retention = transient_retention(
        originals["drums"],
        outgoing["drums"][:len(stretched)],
    )

    if (
        retention is not None
        and retention < 0.15
        and abs(plan["a_tempo_rate"] - 1) > 0.001
    ):
        raise RenderRejected(
            "Outgoing stretch lost most measured drum attack strength."
        )

    ga, gb = envelopes(plan, length)
    t = np.arange(length) / SR
    teaser = filtered_tease(incoming, plan, t)

    a_ref = sum(outgoing.values())[
        max(0, round((end - 3) * SR)):
        round(end * SR)
    ]

    b_ref = sum(incoming.values())[
        round(end * SR):
        min(length, round((end + 3) * SR))
    ]

    rms_a = float(np.sqrt(np.mean(a_ref.astype(float) ** 2)))
    rms_b = float(np.sqrt(np.mean(b_ref.astype(float) ** 2)))

    difference = 20 * math.log10(
        max(rms_a, 1e-6) / max(rms_b, 1e-6)
    )

    gain_a_db = min(0.0, max(-6.0, -difference))
    gain_b_db = min(0.0, max(-6.0, difference))
    if plan.get("rules_version") in (4, RULES_VERSION):
        # Preserve a lift already in B. Smooth any additional large level change
        # introduced by joining two sources with different local levels.
        arrival_frame = round(end * SR)
        window = round(0.4 * SR)
        a_local = a_ref[-window:]
        b_after = b_ref[:window]
        b_before = sum(incoming.values())[max(0, arrival_frame - window):arrival_frame]
        local_a, local_b, native_before = (
            float(np.sqrt(np.mean(part.astype(float) ** 2)))
            for part in (a_local, b_after, b_before)
        )
        if local_a > 0.015 and local_b > 0.015:
            native_lift = local_b / native_before if native_before > 0.015 else 1.0
            allowed = 20 * math.log10(max(2.0, native_lift) * local_a / local_b)
            gain_b_db = min(max(-4.0, gain_b_db), max(-8.0, allowed))

    gain_a = 10 ** (
        gain_a_db
        * smooth(t / max(end * 0.5, 0.1))
        / 20
    )

    gain_seconds = max(
        0.05,
        min(8.0, length / SR - end - 0.05),
    )

    gain_b = 10 ** (
        gain_b_db
        * (1 - smooth((t - end) / gain_seconds))
        / 20
    )

    introduction = None
    if plan.get("rules_version") == RULES_VERSION and "layer_opportunity" in plan:
        introduction = introduction_layers(plan, outgoing, incoming, gain_a, gain_b)
        if introduction["available_seconds"] >= 0.92:
            teaser = apply_introduction(plan, introduction, ga, gb, incoming, t)

    def mix(ga, gb, teaser):
        mixed, low_metrics = mix_frequency_owned(
            outgoing, incoming, ga, gb, gain_a, gain_b, teaser,
            introduction=introduction, arrival=end,
        )
        mixed += vocal_echo(outgoing["vocals"], ga["vocals"], plan)
        if not np.isfinite(mixed).all():
            raise RenderRejected("Non-finite mixed samples.")
        return mixed, low_metrics, energy_gate(mixed, outgoing, incoming, plan)

    def retry_without(stems, reason):
        introduction["restrictions"].append(reason)
        for stem in stems:
            del introduction["layers"][stem]
        base_a, base_b = envelopes(plan, length)
        filters = apply_introduction(plan, introduction, base_a, base_b, incoming, t)
        return mix(base_a, base_b, filters), filters

    try:
        mixed, low_metrics, metrics = mix(ga, gb, teaser)
        while introduction and introduction["layers"]:
            layers = introduction["layers"]
            weak = [stem for stem, layer in layers.items() if layer["shared_audible_seconds"] < 0.5]
            if not weak:
                break
            if "other" in weak and layers.get("drums", {}).get("kind") == "staged" and "drums" not in weak:
                weak.append("drums")
            (mixed, low_metrics, metrics), teaser = retry_without(
                weak, "Removed early layers without a measured shared passage: " + ", ".join(weak) + ".",
            )
    except RenderRejected as error:
        if not introduction or not introduction["layers"]:
            raise
        # Preserve both source cues if the optional overlap fails the rendered
        # energy check. The already warped source windows can be reused.
        (mixed, low_metrics, metrics), teaser = retry_without(
            tuple(introduction["layers"]), f"Early layers removed at the same cues: {error}",
        )

    # Keep the original-source cursor exact when joining B's tail.
    if abs(plan["rate"] - 1) < 0.001:
        consumed = (
            main_length
            - round(plan["loop_seconds"] * SR)
        )
    else:
        recovery_end = blend + plan["recovery"]

        consumed = (
            round(
                float(
                    source_at_output(
                        recovery_end,
                        plan["rate"],
                        blend,
                        plan["recovery"],
                    )
                ) * SR
            )
            + main_length
            - round(recovery_end * SR)
            - round(plan["loop_seconds"] * SR)
        )

    resume = (round(plan["b_start"] * SR) + consumed) / SR
    actual = dict(
        plan,
        rendered_seconds=length / SR,
        b_consumed_seconds=resume,
        normal_speed_seconds=(
            ramp + delay + recovered if recovered else ramp + delay
        ),
        vocal_handover_seconds=plan["vocal_b_entry_seconds"],
        gain_a_db=gain_a_db,
        gain_b_db=gain_b_db,
        tease_applied=bool(teaser) if introduction is None else False,
        introduction=introduction,
        quality_checks=dict(
            metrics,
            **low_metrics,
            join_levels=join_levels(a, b, plan, mixed, resume),
            drum_transient_retention_a=retention,
            drum_transient_retention_b=b_retention,
        ),
        engine_notes=[
            "Tempo curves are frame-timed; arrival alignment "
            "has finite filter timing accuracy.",
            "Phrase gaps, keys, groove and drops are signal "
            "estimates, not listening certification.",
        ],
    )

    return mixed, actual


def render_checked(a, b, plan, report=print):
    failures = []

    for candidate in [
        plan,
        *plan.get("alternatives", []),
    ]:
        try:
            mixed, actual = transition_audio(
                a,
                b,
                candidate,
            )

            actual["rejected_renders"] = failures
            return mixed, actual

        except RenderRejected as error:
            failures.append(str(error))
            report("Trying another cue: " + str(error))

    raise ValueError(
        "No candidate passed rendering checks: "
        + "; ".join(failures)
    )


def write_segment(writer, path, start, end, gain=WORKING_GAIN):
    with sf.SoundFile(path) as file:
        file.seek(
            min(len(file), max(0, round(start * SR)))
        )

        remaining = max(
            0,
            min(len(file), round(end * SR)) - file.tell(),
        )

        while remaining:
            block = file.read(
                min(remaining, SR * 8),
                dtype="float32",
                always_2d=True,
            )

            writer.write(block * gain)
            remaining -= len(block)


def finalise(raw, target):
    """Apply shared attenuation if necessary to protect sample peaks."""
    peak = 0.0

    with sf.SoundFile(raw) as file:
        for block in file.blocks(
            blocksize=SR * 8,
            dtype="float32",
            always_2d=True,
        ):
            peak = max(
                peak,
                float(np.max(np.abs(block))),
            )

    gain = min(1.0, 0.97 / max(peak, 1e-12))

    with (
        sf.SoundFile(raw) as file,
        sf.SoundFile(
            target,
            "w",
            SR,
            2,
            subtype="PCM_24",
        ) as out,
    ):
        for block in file.blocks(
            blocksize=SR * 8,
            dtype="float32",
            always_2d=True,
        ):
            out.write(block * gain)

    return {
        "sample_peak_before_attenuation": peak,
        "output_gain_db": 20 * math.log10(gain),
    }


def render_pair(a, b, plan, folder, report=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    report("Rendering stem transition and tempo recovery")

    mixed, actual = render_checked(
        a,
        b,
        plan,
        report,
    )

    plan = actual
    lead = min(8.0, plan["a_start"])
    start = plan["a_start"] - lead
    raw = folder / "preview-working.wav"

    with sf.SoundFile(
        raw,
        "w",
        SR,
        2,
        subtype="FLOAT",
    ) as out:
        write_segment(
            out,
            a["decoded"],
            start,
            plan["a_start"],
        )

        out.write(mixed * WORKING_GAIN)

        tail_end = min(
            b["duration"],
            actual["b_consumed_seconds"] + 8,
        )

        write_segment(
            out,
            b["decoded"],
            actual["b_consumed_seconds"],
            tail_end,
        )

    adaptive = folder / "adaptive.wav"
    actual.update(finalise(raw, adaptive))
    raw.unlink()

    actual["working_headroom_db"] = 20 * math.log10(WORKING_GAIN)
    actual["preview_overlap_seconds"] = lead
    actual["preview_switch_seconds"] = lead + plan["overlap"]
    actual["preview_a_source_start"] = start

    # Conventional five-second comparison at the same source cues.
    baseline = folder / "fixed-crossfade.wav"

    fade = min(
        5.0,
        plan["a_switch"] - start,
        b["duration"] - plan["b_start"],
    )

    aa = read_audio(
        a["decoded"],
        start,
        plan["a_switch"],
    )

    bb = read_audio(
        b["decoded"],
        plan["b_start"],
        min(
            b["duration"],
            plan["b_start"] + len(mixed) / SR + 8,
        ),
    )

    n = min(round(fade * SR), len(aa), len(bb))
    p = np.linspace(0, 1, n, dtype=np.float32)[:, None]

    baseline_audio = np.concatenate([
        aa[:-n],
        aa[-n:] * (1 - p) + bb[:n] * p,
        bb[n:],
    ]) * WORKING_GAIN

    raw = folder / "baseline-working.wav"
    sf.write(raw, baseline_audio, SR, subtype="FLOAT")
    finalise(raw, baseline)
    raw.unlink()

    (folder / "plan.json").write_text(
        json.dumps(actual, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    report(f"Preview ready: {adaptive.name}")

    return str(adaptive), str(baseline), actual


def render_queue(
    analyses,
    target,
    report=print,
    bars=2,
    style="auto",
    pair_options=None,
):
    """Stream a prepared queue in the selected song order."""
    if len(analyses) < 2:
        raise ValueError("Add at least two songs to the queue.")

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = target.with_suffix(".working.wav")
    plans = []
    cursor = 0.0

    try:
        with sf.SoundFile(
            raw,
            "w",
            SR,
            2,
            subtype="FLOAT",
        ) as out:
            for index, (a, b) in enumerate(
                zip(analyses, analyses[1:])
            ):
                report(
                    f"Preparing transition "
                    f"{index + 1}/{len(analyses) - 1}: "
                    f'{a["title"]} ÃƒÂ¢Ã¢â‚¬Â Ã¢â‚¬â„¢ {b["title"]}'
                )

                options = {
                    "bars": bars,
                    "style": style,
                }

                options.update(
                    (pair_options or {}).get(index, {})
                )

                plan = choose(
                    a,
                    b,
                    min_a=cursor + 1.0,
                    **options,
                )

                mixed, actual = render_checked(
                    a,
                    b,
                    plan,
                    report,
                )

                plan = actual

                write_segment(
                    out,
                    a["decoded"],
                    cursor,
                    plan["a_start"],
                )

                actual["queue_overlap_seconds"] = out.tell() / SR
                actual["queue_switch_seconds"] = (
                    out.tell() / SR + plan["overlap"]
                )

                out.write(mixed * WORKING_GAIN)
                cursor = actual["b_consumed_seconds"]
                plans.append(actual)

            write_segment(
                out,
                analyses[-1]["decoded"],
                cursor,
                analyses[-1]["duration"],
            )

        metrics = finalise(raw, target)

    finally:
        raw.unlink(missing_ok=True)

    target.with_suffix(".json").write_text(
        json.dumps(
            {"transitions": plans, **metrics},
            indent=2,
            allow_nan=False,
        )
    )

    return str(target)
