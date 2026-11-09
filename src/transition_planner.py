"""Choose an arrival, protect vocals, then plan the mix backwards."""

import math
import numpy as np

from structure import (
    harmony,
    local_tempo,
    phrase_endings,
    keys_compatible,
    groove_similarity,
)

RULES_VERSION = 3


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


def tempo_rules(bpm_a, bpm_b, reliability, style):
    if (
        not bpm_a
        or not bpm_b
        or reliability < 0.85
        or style == "handover"
    ):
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

    # Prefer changing only A's ending.
    if 0.88 <= ratio <= 1.12:
        return (
            "beat_blend",
            ratio,
            1.0,
            factor,
            "Move A toward B; B enters at its original tempo.",
        )

    # Share a moderate change between A and B.
    shared = math.sqrt(ratio)

    if (
        0.88 <= shared <= 1.12
        and 0.88 <= 1 / shared <= 1.12
    ):
        return (
            "beat_blend",
            shared,
            1 / shared,
            factor,
            "Share the tempo bridge; B recovers to normal after arrival.",
        )

    if style == "blend":
        raise ValueError(
            "This tempo gap cannot be bridged within ±12% per track."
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

            if finish <= deadline - 0.025:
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
        raise ValueError("Tempo adjustment exceeds ±12% per track.")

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

    if plan.get("rules_version") == RULES_VERSION:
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

        if abs(b_arrival - plan["blend_seconds"]) > 0.005:
            raise ValueError(
                "B arrival does not align with the planned switch."
            )

    return plan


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
    target_a = near_a if near_a is not None else end * 0.80

    window = (
        8.0
        if near_a is not None
        else max(12.0, end * 0.20)
    )

    candidates_a = da[
        (abs(da - target_a) <= window)
        & (da > min_a + 4)
        & (da < end - 0.1)
    ]

    first_voice = next(
        (
            region[0]
            for region in b.get("vocal_regions", [])
            if region[0] >= db[0]
        ),
        None,
    )

    target_b = (
        near_b
        if near_b is not None
        else (
            first_voice
            if first_voice is not None
            else db[min(4, len(db) - 1)]
        )
    )

    drops = b.get("drops", [])

    # A drop needs measured evidence, not just a downbeat label.
    candidates_b = db[
        (abs(db - target_b) <= (
            5 if near_b is not None else 16
        ))
        & (db < b["duration"] - 4)
    ]

    candidates = []
    rejected_vocals = 0

    for cue_a in candidates_a:
        bpm_a, reliability_a = local_tempo(a["beats"], cue_a)

        for cue_b in candidates_b:
            bpm_b, reliability_b = local_tempo(b["beats"], cue_b)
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
                compatible is True and not busy_melodies
            )

            groove = groove_similarity(
                desc_a.get("groove", [0.0] * 16),
                desc_b.get("groove", [0.0] * 16),
            )

            rhythm_overlap = (
                mode == "beat_blend"
                and groove is not None
                and groove >= 0.55
                and factor == 1.0
            )

            main_bars = bars

            different_tempos = (
                bpm_a
                and bpm_b
                and abs(bpm_b * factor / bpm_a - 1) > 0.05
            )

            if mode != "beat_blend" or different_tempos:
                main_bars = min(main_bars, 2)

            if factor == 2:
                main_bars = max(2, main_bars)

            ia = int(np.argmin(abs(da - cue_a)))
            ib = int(np.argmin(abs(db - cue_b)))

            if ia < main_bars:
                continue

            a_begin = float(da[ia - main_bars])

            needed_bars = max(1, round(main_bars / factor))
            b_index = max(0, ib - needed_bars)
            b_start = float(db[b_index])

            loop_start = 0.0
            loop_end = 0.0
            loop_seconds = 0.0

            missing = needed_bars - (ib - b_index)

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

            source_b = float(cue_b) - b_start + loop_seconds

            if source_b < 0.5:
                continue

            source_a = float(cue_a) - a_begin

            if mode == "beat_blend":
                # Match actual bar endpoints, not rounded BPM alone.
                ratio = source_a / source_b

                if 0.88 <= ratio <= 1.12:
                    a_rate = ratio
                    b_rate = 1.0
                else:
                    a_rate = math.sqrt(ratio)
                    b_rate = 1 / math.sqrt(ratio)

                if (
                    not 0.88 <= a_rate <= 1.12
                    or not 0.88 <= b_rate <= 1.12
                ):
                    continue

                blend = source_b / b_rate

            else:
                blend = source_b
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
                "ramp_seconds": ramp,
                "a_tempo_rate": float(a_rate),
                "rate": float(b_rate),
                "recovery": (
                    8.0 if abs(b_rate - 1) > 0.001 else 0.0
                ),
                "tempo_interpretation": factor,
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
                "rhythm_overlap": rhythm_overlap,
                "melodic_overlap": melodic_overlap,
                "busy_melodies": busy_melodies,
            }

            # Retain an incoming vocal region from its beginning.
            entries = [
                left
                for left, right in b.get("vocal_regions", [])
                if left >= b_start - 0.001
            ]

            b_voice = entries[0] if entries else b["duration"]

            crossing = any(
                left < b_start < right and right > cue_b
                for left, right in b.get("vocal_regions", [])
            )

            if crossing:
                continue

            b_voice_time = (
                ramp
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

            plan.update(
                vocal_a_end_source=voice_source,
                vocal_a_end_seconds=voice_end,
            )

            energy_db = 20 * math.log10(
                max(desc_b["rms"], 1e-6)
                / max(desc_a["rms"], 1e-6)
            )

            drop = next(
                (
                    candidate
                    for candidate in drops
                    if abs(candidate["time"] - cue_b) < 0.08
                ),
                None,
            )

            novelty_a = boundary_strength(a, cue_a)
            novelty_b = boundary_strength(b, cue_b)

            distance = (
                (3 if near_a is not None else 1)
                * abs(cue_a - target_a)
                / max(window, 1)
            )

            score = (
                distance
                + abs(cue_b - target_b) / 10
                - 1.5 * novelty_a
                - novelty_b
                - (2 * drop["strength"] if drop else 0)
                + min(abs(energy_db), 18) / 18
                + (0.8 if mode == "stem_handover" else 0)
            )

            tease_mode = (
                "melodic"
                if compatible is True
                else (
                    "percussion"
                    if compatible is False
                    else "texture"
                )
            )

            plan.update(
                score=float(score),
                energy_difference_db=energy_db,
                arrival_type=(
                    "estimated_drop" if drop else "section_entry"
                ),
                drop_evidence=drop,
                tease={
                    "enabled": (
                        compatible is not False or rhythm_overlap
                    ),
                    "mode": tease_mode,
                    "gain_db": (
                        -12.0 if compatible is True else -18.0
                    ),
                    "lowpass_hz": (
                        900.0
                        if compatible is True
                        else (
                            7000.0
                            if compatible is False
                            else 1600.0
                        )
                    ),
                    "highpass_hz": (
                        180.0
                        if compatible is True
                        else (
                            2500.0
                            if compatible is False
                            else 500.0
                        )
                    ),
                    "source_start": b_start,
                    "source_end": min(
                        float(cue_b),
                        b_start
                        + (
                            db[min(b_index + 1, len(db) - 1)]
                            - b_start
                        ),
                    ),
                },
                echo={
                    "enabled": False,
                    "delay_seconds": (
                        60 / max(bpm_b or 120, 1) / 2
                    ),
                    "feedback": 0.3,
                    "repeats": 2,
                },
                reasons=[
                    tempo_reason,
                    "Reject cues that would cut a detected outgoing "
                    "vocal region; use a sustained gap.",
                    "Tease incoming material quietly, then reveal it; "
                    "one bass line remains dominant.",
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

            if not plan["tease"]["enabled"]:
                plan["reasons"].append(
                    "No safe pitched tease or shared groove: "
                    "suppress the teaser for this candidate."
                )

            if not rhythm_overlap:
                plan["reasons"].append(
                    "Groove evidence does not justify a long "
                    "dual-drum layer; exchange percussion near arrival."
                )

            if drop:
                plan["reasons"].append(
                    "Measured energy/bass return supports an "
                    "estimated drop at B arrival."
                )
            else:
                plan["warnings"].append(
                    "B arrival is a section/downbeat candidate, "
                    "not a confirmed drop."
                )

            if loop_seconds:
                plan["reasons"].append(
                    "A clean vocal-free intro bar extends the overlap."
                )

            # Echo only when it clears before B's vocal pickup.
            echo_length = (
                plan["echo"]["delay_seconds"] * 2 + 0.12
            )

            if (
                b_voice_time - voice_end > echo_length + 0.15
                and voice_end > 0.4
            ):
                plan["echo"]["enabled"] = True
                plan["reasons"].append(
                    "A short half-beat vocal echo fits wholly "
                    "before B vocals."
                )

            plan["warnings"].append(
                "Vocal-gap, key and drop decisions are estimates; "
                "verify by listening."
            )

            candidates.append(validate(plan, a, b))

    if not candidates:
        raise ValueError(
            f"No safe transition found near these cues "
            f"({rejected_vocals} vocal-cut candidates rejected). "
            "Try another exit/arrival or leave cue boxes blank; "
            "the app will not force a bad vocal cut."
        )

    ordered = sorted(
        candidates,
        key=lambda candidate: candidate["score"],
    )

    plan = ordered[0]

    for candidate in ordered:
        candidate.update(
            a_title=a["title"],
            b_title=b["title"],
        )

    plan["alternatives"] = ordered[1:7]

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
    cue_b = start_b + overlap

    plan = {
        "strategy": "crossfade",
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