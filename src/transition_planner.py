"""Choose an arrival, protect vocals, then plan the mix backwards."""

import math
import numpy as np

from structure import (
    harmony,
    local_tempo,
    phrase_endings,
    keys_compatible,
    groove_similarity,
    beat_alignment,
    pitched_overlap_evidence,
)

RULES_VERSION = 5
STAGED_RULES = (3, 4, RULES_VERSION)
MIN_RATE, MAX_RATE = 0.88, 1.12


def nearest_descriptor(analysis, time):
    values = analysis.get("descriptors", [])

    if not values:
        return {"chroma": [0.0] * 12, "rms": 0.0}

    return min(
        values,
        key=lambda descriptor: abs(descriptor["time"] - time),
    )


def boundary_strength(analysis, time):
    return max(
        (
            boundary["strength"]
            * max(0.0, 1 - abs(boundary["time"] - time) / 2)
            for boundary in analysis["boundaries"]
        ),
        default=0.0,
    )


def a_output_at_source(plan, source):
    """Convert A's source time to time within the rendered transition."""
    ramp = plan.get("ramp_seconds", 0.0)
    rate = plan.get("a_tempo_rate", 1.0)
    begin = plan.get("a_blend_start", plan["a_start"])

    if source >= begin or ramp <= 0:
        return ramp + (source - begin) / rate

    times = np.linspace(0, ramp, 1000)
    u = times / ramp

    positions = (
        plan["a_start"]
        + times
        + (rate - 1) * ramp * (u ** 3 - 0.5 * u ** 4)
    )

    return float(np.interp(source, positions, times))


def overlap_alignment(a, b, plan):
    """Compare detected beats in the actual constant-rate part of the curves."""
    factor = plan["tempo_interpretation"]
    ramp = plan["ramp_seconds"]
    arrival = plan["overlap"]

    def mapped(grid, incoming, subdivision):
        start = plan["b_start"] if incoming else plan["a_blend_start"]
        end = plan["b_cue"] if incoming else plan["a_switch"]
        # No detector evidence for the rendered loop accents or filter latency.
        selected = [beat for beat in grid if start - 0.001 <= beat <= end + 0.001]
        selected = selected[::-subdivision][::-1]
        if incoming:
            return [ramp + (beat - start) / plan["rate"] for beat in selected]
        return [a_output_at_source(plan, beat) for beat in selected]

    if plan["loop_seconds"] or plan["grid_reliability"] < 0.85:
        return None
    step_a, step_b = (2 if factor == 2 else 1), (2 if factor == 0.5 else 1)
    aa = mapped(a["beats"], False, step_a)
    bb = mapped(b["beats"], True, step_b)
    da = mapped(a["downbeats"], False, step_a)
    db = mapped(b["downbeats"], True, step_b)
    # Compare the whole proposed overlap, including the arrival downbeat.
    if not da or not db or max(abs(da[-1] - arrival), abs(db[-1] - arrival)) > 0.005:
        return None
    beat = float(np.median(np.diff(aa))) if len(aa) >= 2 else 0
    return beat_alignment(aa, bb, da, db, beat)


def shared_rates(ratio):
    """Prefer 70% of the tempo gap, constrained by both source rates."""
    low = max(MIN_RATE, MIN_RATE * ratio)
    high = min(MAX_RATE, MAX_RATE * ratio)
    if low > high:
        return None
    a_rate = min(high, max(low, 1 + 0.70 * (ratio - 1)))
    return a_rate, min(MAX_RATE, max(MIN_RATE, a_rate / ratio))


def tempo_rules(bpm_a, bpm_b, reliability, style):
    if (
        not bpm_a
        or not bpm_b
        or reliability < 0.85
        or style == "handover"
    ):
        if style == "blend":
            raise ValueError("Beat blending needs a reliable local beat grid.")
        return (
            "stem_handover",
            1.0,
            1.0,
            1.0,
            "No confident shared pulse: use a protected instrument handover.",
        )

    # Check half/double-time interpretations before choosing speed changes.
    factor = min(
        (0.5, 1.0, 2.0),
        key=lambda value: abs(
            math.log((bpm_b * value) / bpm_a)
        ),
    )

    ratio = bpm_b * factor / bpm_a

    rates = shared_rates(ratio)
    if rates is not None:
        return (
            "beat_blend", *rates, factor,
            "Use a shared pulse biased toward B, then recover to B's original tempo.",
        )

    if style == "blend":
        raise ValueError(
            "This tempo gap cannot be bridged within Â±12% per track."
        )

    return (
        "stem_handover",
        1.0,
        1.0,
        1.0,
        "Tempo gap exceeds the bridge limit: "
        "avoid overlapping unmatched drums.",
    )


def safe_vocal_end(a, plan, deadline):
    source_start = plan["a_start"]
    source_end = plan["a_switch"]
    regions = a.get("vocal_regions", [])

    has_vocals = any(
        left < source_end and right > source_start
        for left, right in regions
    )

    if not has_vocals:
        return source_start, 0.0

    endings = a.get(
        "phrase_endings",
        phrase_endings(regions, a["duration"]),
    )

    choices = []

    for ending in endings:
        source = ending["time"]

        if source_start <= source <= source_end:
            finish = a_output_at_source(plan, source) + 0.10

            if finish <= deadline - 0.025 and not any(
                left < source_end and right > source + 0.001
                for left, right in regions
            ):
                choices.append((source, finish))

    if not choices:
        return None, None

    return max(choices, key=lambda choice: choice[0])


def validate(plan, a, b):
    numbers = [
        "a_start",
        "a_switch",
        "a_end",
        "b_start",
        "b_cue",
        "overlap",
        "rate",
        "recovery",
        "loop_seconds",
    ]

    if not all(math.isfinite(plan[key]) for key in numbers):
        raise ValueError("Plan contains a non-finite number.")

    if not (
        0 <= plan["a_start"]
        < plan["a_switch"]
        <= plan["a_end"]
        <= a["duration"]
    ):
        raise ValueError("Outgoing transition is outside the track.")

    if not (
        0 <= plan["b_start"]
        <= plan["b_cue"]
        < b["duration"]
    ):
        raise ValueError("Incoming cue is outside the track.")

    rates = (
        plan["rate"],
        plan.get("a_tempo_rate", 1.0),
    )

    if any(not 0.88 <= rate <= 1.12 for rate in rates):
        raise ValueError("Tempo adjustment exceeds Â±12% per track.")

    if (
        plan["overlap"] <= 0
        or min(plan["recovery"], plan["loop_seconds"]) < 0
    ):
        raise ValueError("Invalid overlap/recovery length.")

    if plan["loop_seconds"] > 0:
        if not (
            0 <= plan["loop_start"]
            < plan["loop_end"]
            <= plan["b_cue"]
        ):
            raise ValueError("Loop is outside the incoming intro.")

        contains_vocals = any(
            left < plan["loop_end"]
            and right > plan["loop_start"]
            for left, right in b.get("vocal_regions", [])
        )

        if contains_vocals:
            raise ValueError(
                "The proposed intro loop contains vocal activity."
            )

    if plan.get("rules_version") in STAGED_RULES and plan["strategy"] != "crossfade":
        for key in (
            "ramp_seconds",
            "blend_seconds",
            "vocal_a_end_seconds",
            "vocal_b_entry_seconds",
        ):
            if not math.isfinite(plan[key]) or plan[key] < 0:
                raise ValueError(f"Invalid {key}.")

        vocal_deadline = min(
            plan["vocal_b_entry_seconds"],
            plan["overlap"],
        )

        if plan["vocal_a_end_seconds"] > vocal_deadline + 0.001:
            raise ValueError(
                "Vocal handover would overlap the two lead vocals."
            )

        stages = plan["ramp_seconds"] + plan["blend_seconds"]

        if abs(plan["overlap"] - stages) > 0.001:
            raise ValueError("Transition stages do not add up.")

        b_arrival = (
            plan["b_cue"]
            - plan["b_start"]
            + plan["loop_seconds"]
        ) / plan["rate"]

        if abs(b_arrival + plan.get("b_delay_seconds", 0) - plan["blend_seconds"]) > 0.005:
            raise ValueError(
                "B arrival does not align with the planned switch."
            )

        if plan.get("rules_version") in (4, RULES_VERSION):
            delay = plan["b_delay_seconds"]
            if not 0 <= delay <= plan["blend_seconds"]:
                raise ValueError("Incoming lead time is outside the transition.")
            if plan["strategy"] == "beat_blend" and not (plan["beat_alignment"] or {}).get("sustained"):
                raise ValueError("Beat alignment must hold throughout a beat blend.")
            if any(left < plan["b_start"] < right for left, right in b.get("vocal_regions", [])):
                raise ValueError("Incoming introduction cuts a detected vocal beginning.")
            if any(left < plan["a_switch"] and right > plan["vocal_a_end_source"] + 0.001
                   for left, right in a.get("vocal_regions", [])):
                raise ValueError("Outgoing layers cut a detected vocal phrase.")

    return plan


def arrival_evidence(track, cue, descriptor):
    """Describe an arrival using existing section, energy, bass and repetition evidence."""
    novelty = boundary_strength(track, cue)
    drop = next((item for item in track.get("drops", []) if abs(item["time"] - cue) < 0.08), None)
    before = nearest_descriptor(track, max(0, cue - 3))["rms"]
    lift = min(1.0, max(0.0, math.log2((descriptor["rms"] + 0.002) / (before + 0.002))))
    repeats = sum(
        (harmony(descriptor["chroma"], other["chroma"]) or 0) >= 0.85
        and other["rms"] >= 0.55 * descriptor["rms"]
        for other in track.get("descriptors", [])
        if 12 <= abs(other["time"] - cue) <= 100
    ) if novelty >= 0.3 else 0
    vocal_pickup = any(abs(start - cue) <= 0.45 for start, _ in track.get("vocal_regions", []))
    if cue == 0:
        intro = [
            energy for time, energy in zip(track.get("energy_times", []), track.get("energy", []))
            if time < 2
        ]
        sounding = min(1.0, (sum(intro) / len(intro) if intro else descriptor["rms"]) / 0.055)
        return "original_opening", 0.22 + 0.45 * sounding, None
    if drop:
        return "estimated_drop", 0.50 * novelty + 0.70 * drop["strength"] + 0.20 * lift, drop
    strength = 0.65 * novelty + 0.20 * lift + 0.12 * vocal_pickup
    if repeats >= 3 and (lift > 0.2 or vocal_pickup):
        return "repeated_section_candidate", strength + 0.22, None
    return "section_entry", strength, None


def layer_opportunity(plan):
    """Describe the fixed pre-arrival window and rhythm evidence for the renderer."""
    start = plan["ramp_seconds"] + plan["b_delay_seconds"]
    alignment = plan.get("beat_alignment")
    groove = plan.get("groove_similarity")
    rhythm = "arrival_only"
    if alignment and alignment["sustained"] and groove is not None:
        if groove >= 0.55:
            rhythm = "shared"
        elif groove >= 0.42:
            rhythm = "staged"
    return {"start_seconds": start, "percussion": rhythm}


def choose(
    a,
    b,
    near_a=None,
    near_b=None,
    bars=2,
    style="auto",
    min_a=0.0,
):
    if (
        bars not in (1, 2, 4)
        or style not in ("auto", "blend", "handover")
    ):
        raise ValueError(
            "Choose 1/2/4 bars and Auto/Beat blend/Stem handover."
        )

    for value, data in ((near_a, a), (near_b, b)):
        if value is not None and (
            not math.isfinite(value)
            or not 0 <= value < data["duration"]
        ):
            raise ValueError("Requested cue is outside the track.")

    da = np.asarray(a["downbeats"])
    db = np.asarray(b["downbeats"])

    if len(da) < 4 or len(db) < 3:
        if style == "blend":
            raise ValueError(
                "Beat blending needs a reliable beat/downbeat grid."
            )

        return fallback(a, b, near_a, near_b, min_a)

    end = min(a["duration"], a["active_end"])
    target_a = near_a if near_a is not None else end
    exits = da[(da > min_a + 4) & (da < end - 0.1)]
    entrances = db[db < b["duration"] - 4]
    arrivals = {
        float(cue): arrival_evidence(b, float(cue), nearest_descriptor(b, cue))
        for cue in (*entrances, 0.0)
    }

    endings_a = a.get("phrase_endings") or phrase_endings(a.get("vocal_regions", []), a["duration"])
    phrase_exits = {
        ending["time"] + 0.17 for ending in endings_a
        if min_a + 0.5 < ending["time"] + 0.17 < end - 0.03
        and (near_a is None or abs(ending["time"] + 0.17 - near_a) <= 8)
    }
    if near_a is None:
        phrase_exits = set(sorted(phrase_exits)[-8:]) | {end - 0.06}
    if near_a is not None:
        candidates_a = exits[abs(exits - near_a) <= 8]
    else:
        # Bound the pair search while giving measured section exits and the
        # natural tail independent chances to win.
        structural = sorted(exits, key=lambda t: (boundary_strength(a, t), t), reverse=True)
        candidates_a = sorted(set(structural[:8]) | set(exits[-8:]))

    if near_b is not None:
        candidates_b = entrances[abs(entrances - near_b) <= 5]
    else:
        structural = sorted(
            entrances,
            key=lambda t: (arrivals[t][1], -t),
            reverse=True,
        )
        candidates_b = sorted(set(structural[:10]) | set(entrances[:8]))
    if near_b is None or near_b < 0.5:
        candidates_b = [0.0, *candidates_b]

    candidates = []
    rejected_vocals = 0
    grid_exits = set(candidates_a)
    candidates_a = sorted(grid_exits | phrase_exits)

    tempos_a = {cue: local_tempo(a["beats"], cue) for cue in candidates_a}
    for cue_b in candidates_b:
        bpm_b, reliability_b = local_tempo(b["beats"], cue_b)
        for cue_a in candidates_a:
            bpm_a, reliability_a = tempos_a[cue_a]
            reliability = min(reliability_a, reliability_b)

            try:
                (
                    mode,
                    a_rate,
                    b_rate,
                    factor,
                    tempo_reason,
                ) = tempo_rules(
                    bpm_a,
                    bpm_b,
                    reliability,
                    style,
                )
            except ValueError:
                continue

            desc_a = nearest_descriptor(a, cue_a)
            desc_b = nearest_descriptor(b, cue_b)

            key_a = desc_a.get("key", {"confidence": 0.0})
            key_b = desc_b.get("key", {"confidence": 0.0})
            compatible = keys_compatible(key_a, key_b)

            busy_melodies = min(
                desc_a.get("melody_attack_rate", 0),
                desc_b.get("melody_attack_rate", 0),
            ) > 3.0

            melodic_overlap = (
                compatible is True
                and not busy_melodies
                and pitched_overlap_evidence(desc_a["chroma"], desc_b["chroma"])
            )

            groove = groove_similarity(
                desc_a.get("groove", [0.0] * 16),
                desc_b.get("groove", [0.0] * 16),
            )

            rhythm_overlap = (
                mode == "beat_blend"
                and groove is not None
                and groove >= 0.55
            )

            opening = cue_b == 0
            modes = [mode]
            if cue_a not in grid_exits:
                modes = [] if style == "blend" else ["stem_handover"]
            if style == "auto" and mode == "beat_blend" and cue_a in grid_exits:
                modes.append("stem_handover")
            if opening:
                modes = [] if style == "blend" else ["stem_handover"]

            for mode in modes:
                if mode == "beat_blend":
                    lengths = {bars, 1, 2}
                    if rhythm_overlap and melodic_overlap and reliability >= 0.9:
                        lengths.add(4)
                    if factor == 2:
                        lengths -= {1}
                else:
                    lengths = {1} if opening else {1, 2}
                for main_bars in sorted(lengths):
                    ia = int(np.argmin(abs(da - cue_a)))
                    ib = int(np.argmin(abs(db - cue_b)))

                    if ia < main_bars and not opening:
                        continue

                    a_begin = float(da[max(0, ia - main_bars)])

                    interpretation = factor if mode == "beat_blend" else 1.0
                    needed_bars = max(1, round(main_bars / interpretation))
                    b_delay = 0.0
                    a_rate = b_rate = 1.0
                    b_index = max(0, ib - needed_bars)
                    b_start = float(db[b_index])

                    loop_start = 0.0
                    loop_end = 0.0
                    loop_seconds = 0.0

                    missing = 0 if opening else needed_bars - (ib - b_index)

                    if missing > 0:
                        # Extend the intro only with a clean vocal-free bar.
                        clean_bar = (
                            b_index + 1 < len(db)
                            and db[b_index + 1] <= cue_b
                            and not any(
                                left < db[b_index + 1]
                                and right > b_start
                                for left, right in b.get("vocal_regions", [])
                            )
                        )

                        if not clean_bar:
                            continue

                        loop_start = b_start
                        loop_end = float(db[b_index + 1])
                        loop_seconds = (
                            loop_end - loop_start
                        ) * missing

                    if opening:
                        b_start = 0.0
                        # A short A-only lead ends at B's first original sample.
                        b_delay = min(0.7, float(cue_a) - a_begin)
                    source_b = float(cue_b) - b_start + loop_seconds

                    if source_b < 0.5 and not opening:
                        continue

                    source_a = float(cue_a) - a_begin

                    if mode == "beat_blend":
                        # Match actual bar endpoints, not rounded BPM alone.
                        ratio = source_a / source_b

                        rates = shared_rates(ratio)
                        if rates is None or loop_seconds:
                            continue
                        a_rate, b_rate = rates
                        blend = source_b / b_rate

                    else:
                        blend = source_b + b_delay
                        a_begin = float(cue_a) - blend

                    ramp_start = a_begin
                    ramp = 0.0

                    if (
                        mode == "beat_blend"
                        and abs(a_rate - 1) > 0.001
                    ):
                        ramp_index = max(
                            0,
                            ia - main_bars - min(main_bars, 2),
                        )

                        ramp_start = float(da[ramp_index])

                        if ramp_start >= a_begin:
                            continue

                        ramp = (
                            2 * (a_begin - ramp_start)
                            / (1 + a_rate)
                        )

                    if ramp_start < min_a or ramp_start < 0:
                        continue

                    overlap = ramp + blend
                    recovery = 0.0
                    if abs(b_rate - 1) > 0.001:
                        recovery = min(8.0, 2 * (b["duration"] - cue_b - 0.65) / (1 + b_rate))
                        if recovery < 2.5:
                            continue

                    plan = {
                        "rules_version": RULES_VERSION,
                        "strategy": mode,
                        "a_start": ramp_start,
                        "a_blend_start": a_begin,
                        "a_switch": float(cue_a),
                        "a_end": float(cue_a),
                        "b_start": b_start,
                        "b_cue": float(cue_b),
                        "overlap": overlap,
                        "blend_seconds": blend,
                        "b_delay_seconds": b_delay,
                        "intro_bars": 0 if opening else main_bars,
                        "ramp_seconds": ramp,
                        "a_tempo_rate": float(a_rate),
                        "rate": float(b_rate),
                        "recovery": recovery,
                        "tempo_interpretation": interpretation,
                        "shared_bpm": bpm_a * a_rate if mode == "beat_blend" else None,
                        "loop_start": loop_start,
                        "loop_end": loop_end,
                        "loop_seconds": loop_seconds,
                        "bpm_a": bpm_a,
                        "bpm_b": bpm_b,
                        "grid_reliability": reliability,
                        "chroma_similarity": harmony(
                            desc_a["chroma"],
                            desc_b["chroma"],
                        ),
                        "key_a": key_a,
                        "key_b": key_b,
                        "keys_compatible": compatible,
                        "groove_similarity": groove,
                        "rhythm_overlap": False,
                        "melodic_overlap": melodic_overlap,
                        "busy_melodies": busy_melodies,
                    }

                    alignment = overlap_alignment(a, b, plan)
                    plan["beat_alignment"] = alignment
                    if mode == "beat_blend" and not (alignment and alignment["sustained"]):
                        continue
                    shared_drums = bool(mode == "beat_blend" and rhythm_overlap)
                    shared_texture = melodic_overlap and not opening
                    plan["rhythm_overlap"] = shared_drums
                    plan["melodic_overlap"] = shared_texture

                    # Retain an incoming vocal region from its beginning.
                    entries = [
                        left
                        for left, right in b.get("vocal_regions", [])
                        if left >= b_start - 0.001
                    ]

                    b_voice = entries[0] if entries else b["duration"]

                    crossing = any(
                        left < b_start < right
                        for left, right in b.get("vocal_regions", [])
                    )

                    if crossing:
                        continue

                    b_voice_time = (
                        ramp + b_delay
                        + (b_voice - b_start + loop_seconds) / b_rate
                    )

                    plan["vocal_b_entry_source"] = b_voice
                    plan["vocal_b_entry_seconds"] = max(
                        0.0,
                        min(overlap, b_voice_time),
                    )

                    deadline = min(
                        overlap - 0.01,
                        b_voice_time - 0.05,
                    )

                    voice_source, voice_end = safe_vocal_end(
                        a,
                        plan,
                        deadline,
                    )

                    if voice_source is None:
                        rejected_vocals += 1
                        continue

                    beat = 60 / max(bpm_b or 120, 1) / b_rate
                    percussion_start = ramp if shared_drums else overlap - 0.05
                    if shared_texture:
                        other_start = ramp + min(beat, blend * 0.30)
                        other_exit = min(overlap, max(other_start + 0.12, b_voice_time))
                    else:
                        other_start = overlap - min(0.16, beat * 0.30)
                        other_exit = max(0.05, min(other_start, b_voice_time))
                    if opening:
                        percussion_start = other_start = overlap
                        other_exit = overlap

                    plan.update(
                        vocal_a_end_source=voice_source,
                        vocal_a_end_seconds=voice_end,
                        a_layer_exits={"vocals": voice_end, "other": other_exit,
                                       "drums": overlap, "bass": overlap},
                        b_layer_entries={"drums": percussion_start, "other": other_start,
                                         "vocals": plan["vocal_b_entry_seconds"]},
                        bass_exchange_seconds=min(0.14, beat * 0.23) if not opening else 0.06,
                    )

                    energy_db = 20 * math.log10(
                        max(desc_b["rms"], 1e-6)
                        / max(desc_a["rms"], 1e-6)
                    )

                    arrival_type, strength, drop = arrivals[cue_b]
                    novelty_a = boundary_strength(a, cue_a)
                    phrase = max((
                        ending["confidence"] * max(0.0, 1 - (cue_a - ending["time"]) / 2.5)
                        for ending in endings_a if 0 <= cue_a - ending["time"] <= 2.5
                    ), default=0.0)
                    distance = (
                        3 * abs(cue_a - target_a) / 8 if near_a is not None
                        else (end - cue_a) / 32 + (end - cue_a) / max(end - min_a, 1)
                    )
                    incoming_distance = (
                        2 * abs(cue_b - near_b) / 5 if near_b is not None
                        else b_start / 30 + cue_b / 85
                    )
                    timing = (max(alignment["max_error_seconds"], alignment["drift_seconds"],
                                  alignment["downbeat_error_seconds"] or 0) / alignment["tolerance_seconds"]
                              if alignment and mode == "beat_blend" else 0)
                    intro_cost = 0.0 if opening else 0.18 * abs(main_bars - bars)
                    if main_bars > 2 and shared_drums and shared_texture:
                        intro_cost -= 0.58 * min(strength, 1)
                    if not (shared_drums or shared_texture) and not opening:
                        intro_cost += 0.17 * (main_bars - 1)
                        if overlap - b_voice_time < beat:
                            intro_cost += 0.34

                    score = (distance + incoming_distance + 0.38 * timing
                             + 0.32 * min(abs(energy_db), 18) / 18 + intro_cost
                             + (0.20 if mode == "stem_handover" else 0)
                             + (0.13 if loop_seconds else 0)
                             - 0.48 * novelty_a - 0.38 * phrase - 1.05 * strength
                             - (0.10 if shared_drums else 0.0))
                    if opening and near_b is None:
                        score += 0.55 if strength >= 0.48 else 0.75
                    if cue_a not in grid_exits and not opening:
                        score += 0.10

                    plan.update(
                        score=float(score),
                        ranking=(score, -strength, bool(loop_seconds)),
                        energy_difference_db=energy_db,
                        arrival_type=arrival_type,
                        arrival_strength=strength,
                        outgoing_phrase_support=phrase,
                        drop_evidence=drop,
                        tease={"enabled": False},
                        echo={"enabled": False},
                        reasons=[
                            tempo_reason if mode == "beat_blend"
                            else "Use a short stem handover without stretching.",
                            "Reject cues that would cut a detected outgoing "
                            "vocal region; use a sustained gap.",
                            "Exchange low-frequency ownership at the arrival.",
                            "A ends when B reaches its selected arrival; "
                            "plan timing backwards from that point.",
                        ],
                        warnings=[],
                    )

                    if busy_melodies:
                        plan["reasons"].append(
                            "Both melodic parts have frequent attacks: "
                            "shorten full-melody overlap even if keys agree."
                        )

                    if compatible is not True:
                        plan["reasons"].append(
                            "Key evidence is uncertain or conflicting: "
                            "restrict simultaneous melodies."
                        )

                    if shared_drums:
                        plan["reasons"].append("Introduce B percussion before the low-frequency exchange.")
                    if shared_texture:
                        plan["reasons"].append("Introduce compatible instrumental texture ahead of arrival.")
                    if not shared_drums:
                        plan["reasons"].append("Exchange percussion near arrival.")
                    if opening:
                        plan["reasons"].append("Preserve B's original opening from source time zero.")

                    if drop:
                        plan["reasons"].append(
                            "Measured energy/bass return supports an "
                            "estimated drop at B arrival."
                        )

                    if loop_seconds:
                        plan["reasons"].append(
                            "A clean vocal-free intro bar extends the overlap."
                        )

                    plan["warnings"].append(
                        "Vocal-gap, key and drop decisions are estimates; "
                        "verify by listening."
                    )

                    plan["layer_opportunity"] = layer_opportunity(plan)
                    candidates.append(validate(plan, a, b))

    if not candidates:
        if style == "auto" and near_a is None and near_b is None:
            return fallback(a, b, near_a, near_b, min_a)
        raise ValueError(
            f"No safe transition found near these cues "
            f"({rejected_vocals} vocal-cut candidates rejected). "
            "Try another exit/arrival or leave cue boxes blank; "
            "the app will not force a bad vocal cut."
        )

    ordered = sorted(
        candidates,
        key=lambda candidate: candidate["ranking"],
    )

    plan = ordered[0]

    for candidate in ordered:
        candidate.update(
            a_title=a["title"],
            b_title=b["title"],
        )

    alternatives = ordered[1:5]
    for test in (
        lambda item: item["strategy"] != plan["strategy"],
        lambda item: item["arrival_type"] == "original_opening",
    ):
        candidate = next((item for item in ordered[1:] if test(item) and item not in alternatives), None)
        if candidate is not None:
            alternatives.append(candidate)
    plan["alternatives"] = alternatives

    return plan


def fallback(a, b, near_a, near_b, min_a=0.0):
    end = min(a["duration"], a["active_end"])

    target = min(
        end - 0.05,
        near_a if near_a is not None else end - 0.4,
    )

    endings = phrase_endings(
        a.get("vocal_regions", []),
        a["duration"],
    )

    active = any(
        left < target
        and right > max(min_a, target - 3)
        for left, right in a.get("vocal_regions", [])
    )

    if active:
        safe = [
            ending["time"] + 0.12
            for ending in endings
            if (
                min_a + 0.5
                < ending["time"] + 0.12
                < end
                and abs(ending["time"] - target) < 8
            )
        ]

        if not safe:
            raise ValueError(
                "No reliable beats and no safe outgoing "
                "vocal gap near this cue."
            )

        target = min(
            safe,
            key=lambda time: abs(time - target),
        )

    cue_b = min(
        b["duration"] - 0.1,
        near_b if near_b is not None else 2.0,
    )

    overlap = min(
        2.0,
        target - min_a,
        cue_b if cue_b > 0 else b["duration"] / 2,
    )

    start_b = max(0.0, cue_b - overlap)
    for left, right in b.get("vocal_regions", []):
        if left < start_b < right:
            start_b = left
            break
    cue_b = start_b + overlap
    outgoing_start = target - overlap
    if any(
        max(0, left_a - outgoing_start, left_b - start_b)
        < min(overlap, right_a - outgoing_start, right_b - start_b)
        for left_a, right_a in a.get("vocal_regions", [])
        for left_b, right_b in b.get("vocal_regions", [])
    ):
        raise ValueError("The fallback overlap would compete with a detected lead vocal.")

    plan = {
        "strategy": "crossfade",
        "rules_version": RULES_VERSION,
        "a_start": target - overlap,
        "a_switch": target,
        "a_end": target,
        "b_start": start_b,
        "b_cue": cue_b,
        "overlap": overlap,
        "rate": 1.0,
        "recovery": 0.0,
        "loop_seconds": 0.0,
        "loop_start": 0.0,
        "loop_end": 0.0,
        "harmony": None,
        "energy_difference_db": 0.0,
        "grid_reliability": 0.0,
        "score": None,
        "a_title": a["title"],
        "b_title": b["title"],
        "alternatives": [],
        "reasons": [
            "Insufficient rhythmic evidence: "
            "overlap at a protected outgoing gap."
        ],
        "warnings": [
            "No confident beat/phrase alignment. "
            "This fallback is not a DJ blend."
        ],
    }

    if overlap < 0.1:
        raise ValueError("Not enough audio for a safe fallback.")

    return validate(plan, a, b)
