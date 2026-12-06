"""Measured musical features, not semantic verse/chorus recognition."""

import numpy as np
from scipy.ndimage import (
    gaussian_filter1d,
    binary_closing,
    binary_opening,
    percentile_filter,
)
from scipy.signal import find_peaks


def smooth(value):
    x = np.clip(value, 0, 1)
    return x * x * (3 - 2 * x)


def activity(audio, sr, step=0.05):
    hop = max(1, round(sr * step))

    if len(audio) < hop:
        return np.array([0.0]), step

    frames = audio[:len(audio) // hop * hop].reshape(
        -1, hop, audio.shape[1]
    )

    rms = np.sqrt(
        np.mean(frames.astype(np.float64) ** 2, axis=(1, 2))
    )

    return rms, hop / sr


def vocal_regions(audio, sr):
    """Estimate vocal activity from the separated vocal stem."""
    rms, step = activity(audio, sr)

    if np.max(rms) < 0.001:
        return []

    # Use a local reference because vocal levels vary throughout a song.
    local = percentile_filter(
        rms,
        percentile=80,
        size=max(3, round(6 / step)),
        mode="nearest",
    )

    threshold = np.maximum(
        max(0.004, float(np.percentile(rms, 85)) * 0.06),
        local * 0.28,
    )

    mask = rms > threshold

    # Fill very short gaps and remove isolated activity.
    mask = binary_closing(
        mask,
        structure=np.ones(2),
        border_value=0,
    )
    mask = binary_opening(mask, structure=np.ones(2))

    edges = np.diff(
        np.r_[False, mask, False].astype(int)
    )

    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)

    return [
        [round(start * step, 3), round(end * step, 3)]
        for start, end in zip(starts, ends)
        if (end - start) * step >= 0.25
    ]


def boundaries(y, sr, downbeats):
    """Find sustained changes in spectral and harmonic features."""
    import librosa

    hop = 512

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        hop_length=hop,
        n_mels=32,
    )

    feature = librosa.power_to_db(mel, ref=np.max)

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr,
        hop_length=hop,
    )

    feature = np.vstack([feature / 40, chroma * 2])

    # Compare several seconds on either side of each potential boundary.
    width = max(1, round(2.5 * sr / hop))
    novelty = np.zeros(feature.shape[1])

    for index in range(width, feature.shape[1] - width):
        left = np.mean(
            feature[:, index - width:index],
            axis=1,
        )
        right = np.mean(
            feature[:, index:index + width],
            axis=1,
        )

        novelty[index] = np.linalg.norm(left - right)

    novelty = gaussian_filter1d(
        novelty,
        max(1, 0.2 * sr / hop),
    )

    scale = max(
        float(np.percentile(novelty, 95)),
        1e-6,
    )

    peaks, _ = find_peaks(
        novelty,
        distance=max(1, round(5 * sr / hop)),
        prominence=scale * 0.12,
    )

    result = []

    for index in peaks:
        time = index * hop / sr

        if downbeats:
            nearest = min(
                downbeats,
                key=lambda beat: abs(beat - time),
            )

            if abs(nearest - time) <= 1.2:
                time = nearest

        result.append({
            "time": float(time),
            "strength": float(
                min(1.0, novelty[index] / scale)
            ),
        })

    return result


def window_descriptor(y, sr, start, end):
    """Describe a short window for candidate comparison."""
    import librosa

    clip = y[
        max(0, round(start * sr)):
        min(len(y), round(end * sr))
    ]

    if len(clip) < 2048 or np.max(np.abs(clip)) < 1e-5:
        return {
            "chroma": [0.0] * 12,
            "rms": 0.0,
        }

    frames = librosa.feature.chroma_stft(
        y=clip,
        sr=sr,
    )
    chroma = np.mean(frames, axis=1)

    changes = np.sum(
        np.abs(np.diff(frames, axis=1)),
        axis=0,
    )

    peaks, _ = find_peaks(
        changes,
        prominence=max(
            0.05,
            float(np.std(changes)) * 0.5,
        ),
        distance=max(1, round(0.10 * sr / 512)),
    )

    attack_rate = len(peaks) / (len(clip) / sr)
    norm = np.linalg.norm(chroma)
    normalized = chroma / max(norm, 1e-9)

    return {
        "chroma": normalized.tolist(),
        "rms": float(np.sqrt(np.mean(clip ** 2))),
        "key": estimate_key(normalized),
        "melody_attack_rate": attack_rate,
    }


def harmony(a, b):
    """Chroma similarity; this is not proof of compatible keys."""
    a = np.asarray(a)
    b = np.asarray(b)

    if not a.any() or not b.any():
        return None

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    return float(
        np.clip(np.dot(a, b) / denominator, 0, 1)
    )


def local_tempo(beats, time, width=12):
    local = np.asarray([
        beat
        for beat in beats
        if abs(beat - time) <= width / 2
    ])

    intervals = np.diff(local)

    if len(intervals) < 5:
        return None, 0.0

    median = float(np.median(intervals))

    if median <= 0:
        return None, 0.0

    good = np.abs(intervals - median) <= 0.12 * median
    reliability = float(np.mean(good))
    bpm = 60 / float(np.mean(intervals[good]))

    return bpm, reliability


def estimate_key(chroma):
    """Major/minor profile correlation with a heuristic confidence score."""
    notes = np.asarray(chroma, dtype=float)

    if (
        notes.size != 12
        or not np.isfinite(notes).all()
        or np.std(notes) < 0.02
    ):
        return {
            "tonic": None,
            "mode": None,
            "name": "Unknown",
            "confidence": 0.0,
        }

    # Krumhansl-Kessler profiles: evidence, not certainty.
    profiles = {
        "major": [
            6.35, 2.23, 3.48, 2.33,
            4.38, 4.09, 2.52, 5.19,
            2.39, 3.66, 2.29, 2.88,
        ],
        "minor": [
            6.33, 2.68, 3.52, 5.38,
            2.60, 3.53, 2.54, 4.75,
            3.98, 2.69, 3.34, 3.17,
        ],
    }

    scores = []

    for mode, profile in profiles.items():
        for tonic in range(12):
            correlation = float(
                np.corrcoef(
                    notes,
                    np.roll(profile, tonic),
                )[0, 1]
            )

            scores.append((correlation, tonic, mode))

    scores.sort(reverse=True)
    score, tonic, mode = scores[0]

    confidence = float(
        np.clip(
            (score - scores[1][0]) / 0.15,
            0,
            1,
        )
        * max(0, score)
    )

    names = [
        "C", "C#", "D", "Eb",
        "E", "F", "F#", "G",
        "Ab", "A", "Bb", "B",
    ]

    return {
        "tonic": tonic,
        "mode": mode,
        "name": names[tonic] + " " + mode,
        "confidence": confidence,
    }


def keys_compatible(a, b):
    if min(
        a.get("confidence", 0),
        b.get("confidence", 0),
    ) < 0.35:
        return None

    if a["mode"] == b["mode"]:
        return (a["tonic"] - b["tonic"]) % 12 in (0, 5, 7)

    major, minor = (
        (a, b)
        if a["mode"] == "major"
        else (b, a)
    )

    return (minor["tonic"] - major["tonic"]) % 12 == 9


def phrase_endings(regions, duration, min_gap=0.20):
    """Vocal-gap proxies, not recognition of completed lyrics."""
    endings = []

    for index, (start, end) in enumerate(regions):
        following = (
            regions[index + 1][0]
            if index + 1 < len(regions)
            else duration
        )

        gap = following - end

        if gap >= min_gap:
            endings.append({
                "time": end,
                "gap": gap,
                "confidence": min(1.0, gap / 0.8),
            })

    return endings


def groove_descriptor(drums, sr, beats, time):
    """Average onset strength at 16 subdivisions of a predicted beat."""
    import librosa

    mono = (
        drums.mean(axis=1)
        if drums.ndim == 2
        else drums
    )

    start = max(0.0, time - 4)
    end = min(len(mono) / sr, time + 4)

    clip = mono[round(start * sr):round(end * sr)]

    if len(clip) < sr or np.max(abs(clip)) < 0.0001:
        return [0.0] * 16

    hop = 256

    envelope = librosa.onset.onset_strength(
        y=clip,
        sr=sr,
        hop_length=hop,
    )

    relative = (
        np.arange(len(envelope)) * hop / sr + start
    )

    selected = np.asarray([
        beat
        for beat in beats
        if start <= beat <= end
    ])

    sums = np.zeros(16)
    counts = np.zeros(16)

    for left, right in zip(selected, selected[1:]):
        mask = (relative >= left) & (relative < right)

        positions = np.clip(
            (
                (relative[mask] - left)
                / (right - left)
                * 16
            ).astype(int),
            0,
            15,
        )

        np.add.at(sums, positions, envelope[mask])
        np.add.at(counts, positions, 1)

    values = sums / np.maximum(counts, 1)
    norm = np.linalg.norm(values)

    return (values / max(norm, 1e-9)).tolist()


def groove_similarity(a, b):
    x = np.asarray(a)
    y = np.asarray(b)

    if not x.any() or not y.any():
        return None

    # Do not shift patterns arbitrarily to manufacture a match.
    denominator = max(
        np.linalg.norm(x) * np.linalg.norm(y),
        1e-9,
    )

    return float(np.dot(x, y) / denominator)


def pitched_overlap_evidence(a, b):
    """Compare coincident pitch classes with semitone neighbours, without transposition."""
    a, b = np.asarray(a), np.asarray(b)
    shared = harmony(a, b)
    if shared is None:
        return False
    adjacent = max(harmony(a, np.roll(b, shift)) for shift in (-1, 1))
    return shared > adjacent


def beat_alignment(a, b, down_a, down_b, beat_seconds):
    """Compare ordered beat intervals and accents in rendered time.

    A sixteenth of a beat is half the spacing of a 32nd note. Requiring
    agreement inside that window leaves room for detector/renderer error,
    while rejecting discrepancies large enough to become separate attacks.
    """
    if beat_seconds <= 0:
        return None
    tolerance = beat_alignment_tolerance(beat_seconds)
    a, b = np.asarray(a), np.asarray(b)
    if len(a) < 3 or len(a) != len(b):
        return None
    offsets = a - b
    peak = float(np.max(np.abs(offsets)))
    drift = float(np.ptp(offsets))
    accents = len(down_a) >= 2 and len(down_a) == len(down_b)
    downbeat_error = float(np.max(np.abs(np.subtract(down_a, down_b)))) if accents else None
    return {
        "max_error_seconds": peak,
        "drift_seconds": drift,
        "downbeat_error_seconds": downbeat_error,
        "tolerance_seconds": tolerance,
        "sustained": accents and max(peak, drift, downbeat_error) <= tolerance,
    }


def beat_alignment_tolerance(beat_seconds):
    return beat_seconds / 16


def drop_candidates(
    energy_times,
    energy,
    drum_energy,
    bass_energy,
    downbeats,
    changes,
):
    """Require a sustained return/lift plus structural evidence."""
    times = np.asarray(energy_times)
    result = []

    def average(values, left, right):
        selected = np.asarray(values)[
            (times >= left) & (times < right)
        ]

        return (
            float(np.mean(selected))
            if len(selected)
            else 0.0
        )

    for time in downbeats:
        if time < 2 or time > times[-1] - 2:
            continue

        before = average(energy, time - 2, time - 0.2)
        after = average(energy, time + 0.1, time + 2)

        drums_before = average(
            drum_energy, time - 2, time - 0.2
        )
        drums_after = average(
            drum_energy, time + 0.1, time + 2
        )

        bass_before = average(
            bass_energy, time - 2, time - 0.2
        )
        bass_after = average(
            bass_energy, time + 0.1, time + 2
        )

        lift = 20 * np.log10(
            max(after, 1e-6) / max(before, 1e-6)
        )
        bass_lift = 20 * np.log10(
            max(bass_after, 1e-6)
            / max(bass_before, 1e-6)
        )
        drum_lift = 20 * np.log10(
            max(drums_after, 1e-6)
            / max(drums_before, 1e-6)
        )

        novelty = max(
            (
                change["strength"]
                for change in changes
                if abs(change["time"] - time) < 1.0
            ),
            default=0.0,
        )

        suitable = (
            novelty >= 0.35
            and drums_after > 0.004
            and (
                lift >= 2.5
                or (bass_lift >= 5 and drum_lift >= 2)
            )
        )

        if suitable:
            strength = min(
                1.0,
                0.4 * novelty
                + 0.3 * max(lift, 0) / 6
                + 0.3 * max(bass_lift, 0) / 10,
            )

            result.append({
                "time": float(time),
                "strength": float(strength),
                "energy_lift_db": float(lift),
                "bass_lift_db": float(bass_lift),
                "type": "estimated_drop",
            })

    return result
