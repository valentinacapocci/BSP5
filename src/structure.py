"""Measured structure-change candidates, not semantic verse/chorus recognition."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, binary_closing, binary_opening
from scipy.signal import find_peaks


def smooth(value):
    x = np.clip(value, 0, 1)
    return x * x * (3 - 2 * x)


def activity(audio, sr, step=.05):
    hop = max(1, round(sr * step))
    if len(audio) < hop:
        return np.array([0.]), step
    frames = audio[:len(audio)//hop*hop].reshape(-1, hop, audio.shape[1])
    rms = np.sqrt(np.mean(frames.astype(np.float64)**2, axis=(1, 2)))
    return rms, hop / sr


def vocal_regions(audio, sr):
    """Energy on the separated vocal stem; leakage can cause false positives."""
    rms, step = activity(audio, sr)
    if np.max(rms) < .001:
        return []
    threshold = max(.004, float(np.percentile(rms, 85)) * .16)
    mask = rms > threshold
    # Fill brief word gaps, keep sustained phrases rather than single transients.
    mask = binary_closing(mask, structure=np.ones(5), border_value=0)
    mask = binary_opening(mask, structure=np.ones(3))
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return [[round(a*step, 3), round(b*step, 3)]
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            if (b-a)*step >= .25]


def boundaries(y, sr, downbeats):
    import librosa
    hop = 512
    mel = librosa.feature.melspectrogram(y=y, sr=sr, hop_length=hop, n_mels=32)
    feature = librosa.power_to_db(mel, ref=np.max)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
    feature = np.vstack([feature / 40, chroma * 2])
    # Compare several seconds either side: a quiet frame alone is not a section.
    width = max(1, round(2.5*sr/hop))
    novelty = np.zeros(feature.shape[1])
    for i in range(width, feature.shape[1]-width):
        left = np.mean(feature[:, i-width:i], axis=1)
        right = np.mean(feature[:, i:i+width], axis=1)
        novelty[i] = np.linalg.norm(left-right)
    novelty = gaussian_filter1d(novelty, max(1, .2*sr/hop))
    scale = max(float(np.percentile(novelty, 95)), 1e-6)
    peaks, _ = find_peaks(novelty, distance=max(1, round(5*sr/hop)), prominence=scale*.12)
    result = []
    for index in peaks:
        time = index * hop / sr
        if downbeats:
            nearest = min(downbeats, key=lambda beat: abs(beat-time))
            if abs(nearest-time) <= 1.2:
                time = nearest
        result.append({'time': float(time), 'strength': float(min(1., novelty[index]/scale))})
    return result


def window_descriptor(y, sr, start, end):
    import librosa
    clip = y[max(0, round(start*sr)):min(len(y), round(end*sr))]
    if len(clip) < 2048 or np.max(np.abs(clip)) < 1e-5:
        return {'chroma': [0.]*12, 'rms': 0.}
    chroma = np.mean(librosa.feature.chroma_stft(y=clip, sr=sr), axis=1)
    norm = np.linalg.norm(chroma)
    return {'chroma': (chroma/max(norm, 1e-9)).tolist(),
            'rms': float(np.sqrt(np.mean(clip**2)))}


def harmony(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if not a.any() or not b.any():
        return None
    # Chroma cosine is a clash proxy, not a key/confidence classifier.
    return float(np.clip(np.dot(a, b)/(np.linalg.norm(a)*np.linalg.norm(b)), 0, 1))


def local_tempo(beats, time, width=12):
    local = np.asarray([b for b in beats if abs(b-time) <= width/2])
    intervals = np.diff(local)
    if len(intervals) < 5:
        return None, 0.
    median = float(np.median(intervals))
    if median <= 0:
        return None, 0.
    good = np.abs(intervals-median) <= .12*median
    reliability = float(np.mean(good))
    return 60/float(np.mean(intervals[good])), reliability


def vocal_cost(regions, time, margin=.12):
    return float(any(a-margin < time < b+margin for a, b in regions))
