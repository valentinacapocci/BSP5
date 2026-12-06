"""CPU-only pretrained Beat This + Demucs, with versioned disk caching."""
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

import numpy as np
import soundfile as sf

from database import CACHE, save_analysis
from importer import fingerprint
from structure import (
    activity,
    boundaries,
    vocal_regions,
    window_descriptor,
    phrase_endings,
    groove_descriptor,
    drop_candidates,
)

VERSION = 2
FEATURE_VERSION = 4
STEMS = ("vocals", "drums", "bass", "other")


def decode(path, target, sr=44100):
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(path),
            "-vn", "-ar", str(sr), "-ac", "2",
            "-c:a", "pcm_f32le", str(target),
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"Could not decode {Path(path).name}: {result.stderr[-1500:]}"
        )


class PreparationCancelled(Exception):
    """Background work stopped at a checkpoint."""


def source_stamp(track):
    stat = Path(track["path"]).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def cache_folder(track):
    return CACHE / f'{track["fingerprint"][:24]}-v{VERSION}'


def read_json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_json(path, data):
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        staged.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        staged.replace(path)


def audio_frames(path):
    try:
        info = sf.info(path)
        if info.samplerate == 44100 and info.channels == 2:
            return info.frames
    except (OSError, ValueError, sf.LibsndfileError):
        pass
    return 0


def valid_stems(paths, frames):
    sizes = [audio_frames(paths[stem]) for stem in STEMS]
    return bool(frames) and all(size > 0 and abs(size - frames) <= 2 for size in sizes)


def load_prepared(track):
    """Read the versioned completion record and verify the referenced audio assets."""
    result = read_json(cache_folder(track) / "analysis.json")
    if (
        result.get("version") == VERSION
        and result.get("feature_version") == FEATURE_VERSION
        and result.get("fingerprint") == track["fingerprint"]
        and isinstance(result.get("duration"), (float, int))
        and all(isinstance(result.get(key), list) for key in (
            "beats", "downbeats", "vocal_regions", "descriptors", "boundaries",
        ))
    ):
        try:
            frames = audio_frames(result["decoded"])
            if abs(frames - round(result["duration"] * 44100)) <= 2 and valid_stems(result["stems"], frames):
                return result
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
    return None


def separate(decoded, target, report, checkpoint):
    # Float files without per-stem rescaling preserve relative levels.
    command = [
        sys.executable, "-m", "demucs", "-n", "htdemucs", "-d", "cpu",
        "--shifts", "1", "--float32", "--clip-mode", "none", "-j", "1",
        "-o", str(target), str(decoded),
    ]
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONIOENCODING="utf-8")
    lines = deque(maxlen=12)
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", env=env, bufsize=1,
    ) as process:
        try:
            for line in process.stdout:
                checkpoint()
                if line.strip():
                    lines.append(line.rstrip())
                    report(line.strip())
            if process.wait():
                raise RuntimeError("Stem separation failed:\n" + "\n".join(lines))
        finally:
            if process.poll() is None:
                process.terminate()


def prepare(track, report=print, cancelled=lambda: False):
    """Reuse verified assets and publish only complete analysis and audio files."""
    def checkpoint():
        if cancelled():
            raise PreparationCancelled()

    checkpoint()
    path = Path(track["path"])
    stamp = source_stamp(track)
    if fingerprint(path) != track["fingerprint"] or source_stamp(track) != stamp:
        raise ValueError(f"{path.name} changed. Import it again to refresh its catalogue entry.")

    folder = cache_folder(track)
    folder.mkdir(parents=True, exist_ok=True)
    result_file = folder / "analysis.json"
    result = load_prepared(track)
    if result is not None:
        checkpoint()
        save_analysis(track["id"], result)
        report(f'Using cached analysis: {track["title"]}')
        return result

    decoded = folder / "audio.wav"
    frames = audio_frames(decoded)
    if frames < 44100 or frames / 44100 < track.get("duration", 0) - 0.25:
        report(f'Decoding {track["title"]}')
        with TemporaryDirectory(dir=folder) as temporary:
            staged = Path(temporary) / "audio.wav"
            decode(path, staged)
            if audio_frames(staged) < 44100:
                raise ValueError("Audio is too short or the decode is incomplete.")
            if source_stamp(track) != stamp:
                raise ValueError("Source audio changed during decoding.")
            staged.replace(decoded)
    checkpoint()
    audio, sr = sf.read(decoded, dtype="float32", always_2d=True)
    if len(audio) < sr or not np.isfinite(audio).all():
        raise ValueError("Audio is too short or contains non-finite samples.")

    stems_folder = folder / "htdemucs" / "audio"
    stem_paths = {stem: stems_folder / f"{stem}.wav" for stem in STEMS}
    if not valid_stems(stem_paths, len(audio)):
        checkpoint()
        report(f'Separating {track["title"]}: first use may download model weights')
        with TemporaryDirectory(dir=folder) as temporary:
            stage = Path(temporary)
            separate(decoded, stage, report, checkpoint)
            staged = stage / "htdemucs" / "audio"
            if not valid_stems({stem: staged / f"{stem}.wav" for stem in STEMS}, len(audio)):
                raise ValueError("Stem separation returned incomplete audio.")
            if not valid_stems(stem_paths, len(audio)):
                stems_folder.parent.mkdir(exist_ok=True)
                if stems_folder.exists():
                    stems_folder.rename(stage / "previous")
                staged.rename(stems_folder)

    checkpoint()
    grid_file = folder / "beats.json"

    grid = read_json(grid_file)
    if isinstance(grid.get("beats"), list) and isinstance(grid.get("downbeats"), list):
        report(f'Loading cached ML beat grid: {track["title"]}')

    else:
        report(f'Detecting ML beats and downbeats: {track["title"]}')

        from beat_this.inference import Audio2Beats
        import torch

        torch.set_num_threads(4)

        tracker = Audio2Beats(
            checkpoint_path="final0",
            device="cpu",
            dbn=False,
        )

        # Direct samples avoid torchaudio/TorchCodec file-loading issues.
        beats, downbeats = tracker(audio.mean(axis=1), sr)

        grid = {
            "beats": np.asarray(beats).tolist(),
            "downbeats": np.asarray(downbeats).tolist(),
        }

        write_json(grid_file, grid)
        del tracker

    checkpoint()
    return finish_analysis(
        track, audio, sr, stems_folder, grid, result_file, report, checkpoint
    )


def finish_analysis(
    track,
    audio,
    sr,
    stems_folder,
    grid,
    result_file=None,
    report=print,
    checkpoint=lambda: None,
):
    """Calculate measured features from decoded audio and cached ML outputs."""
    import librosa

    duration = len(audio) / sr

    beats = sorted(
        float(time)
        for time in grid["beats"]
        if 0 <= time < duration
    )

    downbeats = sorted(
        float(time)
        for time in grid["downbeats"]
        if 0 <= time < duration
    )

    if any(right <= left for left, right in zip(beats, beats[1:])):
        raise ValueError("Beat timestamps must increase strictly.")

    invalid_downbeats = (
        len(downbeats) > len(beats)
        or any(
            min((abs(time - beat) for beat in beats), default=999) > 0.06
            for time in downbeats
        )
    )

    if invalid_downbeats:
        raise ValueError(
            "Downbeats must be a subset of the beat grid. "
            "Check the model adapter."
        )

    report("Measuring vocal activity, energy and structure changes")

    voice, voice_sr = sf.read(
        Path(stems_folder) / "vocals.wav",
        dtype="float32",
        always_2d=True,
    )

    if voice_sr != sr or abs(len(voice) - len(audio)) > 2:
        raise ValueError("Stems and decoded track have different timing.")

    mono = librosa.resample(
        audio.mean(axis=1),
        orig_sr=sr,
        target_sr=22050,
    )

    regions = vocal_regions(voice, sr)
    changes = boundaries(mono, 22050, downbeats)
    rms, step = activity(audio, sr, 0.25)

    active = np.flatnonzero(
        rms > max(0.0005, float(np.percentile(rms, 80)) * 0.02)
    )

    active_end = (
        min(duration, float((active[-1] + 1) * step))
        if len(active)
        else duration
    )

    # Reuse expensive ML outputs when upgrading the measured feature rules.
    drums, drum_sr = sf.read(
        Path(stems_folder) / "drums.wav",
        dtype="float32",
        always_2d=True,
    )

    bass, bass_sr = sf.read(
        Path(stems_folder) / "bass.wav",
        dtype="float32",
        always_2d=True,
    )

    other, other_sr = sf.read(
        Path(stems_folder) / "other.wav",
        dtype="float32",
        always_2d=True,
    )

    wrong_rate = any(
        rate != sr for rate in (drum_sr, bass_sr, other_sr)
    )
    wrong_length = any(
        len(stem) != len(audio) for stem in (drums, bass, other)
    )

    if wrong_rate or wrong_length:
        raise ValueError(
            "Stem timing or sample rate differs from the decoded source."
        )

    harmonic = librosa.resample(
        (other + bass).mean(axis=1),
        orig_sr=sr,
        target_sr=22050,
    ) 

    drums_mono = librosa.resample(
        drums.mean(axis=1),
        orig_sr=sr,
        target_sr=22050,
    )

    descriptors = []

    for time in downbeats:
        checkpoint()
        descriptor = window_descriptor(
            harmonic, 22050, time - 4, time + 4
        )

        start = max(0, round((time - 2) * 22050))
        end = min(len(mono), round((time + 4) * 22050))

        descriptor["rms"] = float(
            np.sqrt(np.mean(mono[start:end] ** 2))
        )

        descriptors.append({
            "time": time,
            **descriptor,
            "groove": groove_descriptor(
                drums_mono, 22050, beats, time
            ),
        })

    drum_energy, _ = activity(drums, sr, 0.25)
    bass_energy, _ = activity(bass, sr, 0.25)
    times = (np.arange(len(rms)) * step).tolist()

    drops = drop_candidates(
        times,
        rms,
        drum_energy,
        bass_energy,
        downbeats,
        changes,
    )

    result = {
        "version": VERSION,
        "feature_version": FEATURE_VERSION,
        "path": track["path"],
        "title": track["title"],
        "fingerprint": track["fingerprint"],
        "duration": duration,
        "active_end": active_end,
        "beats": beats,
        "downbeats": downbeats,
        "vocal_regions": regions,
        "boundaries": changes,
        "phrase_endings": phrase_endings(regions, duration),
        "drops": drops,
        "descriptors": descriptors,
        "energy_times": times,
        "energy": rms.tolist(),
        "stems": {
            stem: str(
                (Path(stems_folder) / f"{stem}.wav").resolve()
            )
            for stem in STEMS
        },
        "decoded": str(
            (Path(stems_folder).parents[1] / "audio.wav").resolve()
        ),
        "provenance": grid.get(
            "provenance",
            "Beat This final0 + HTDemucs pretrained inference",
        ),
        "limitations": [
            "Structure changes are candidates, not recognised verse/chorus labels.",
            "Vocal gaps are phrase-ending proxies, not lyric recognition.",
            "Drop and key confidence are heuristic evidence, not calibrated probabilities.",
        ],
    }

    if result_file:
        checkpoint()
        write_json(Path(result_file), result)
        save_analysis(track["id"], result)

    return result
