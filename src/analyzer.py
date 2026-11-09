"""CPU-only pretrained Beat This + Demucs, with versioned disk caching."""
from pathlib import Path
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


def prepare(track, report=print):
    """Reuse cached ML results and refresh measured features when needed."""
    path = Path(track["path"])

    if not path.is_file():
        raise FileNotFoundError(f"Music moved or missing: {path}")

    key = fingerprint(path)

    if key != track["fingerprint"]:
        raise ValueError(
            f"{path.name} changed. Import it again to refresh its catalogue entry."
        )

    folder = CACHE / f"{key[:24]}-v{VERSION}"
    folder.mkdir(parents=True, exist_ok=True)
    result_file = folder / "analysis.json"

    if result_file.exists():
        result = json.loads(result_file.read_text(encoding="utf-8"))

        cache_valid = (
            result.get("feature_version") == FEATURE_VERSION
            and all(Path(result["stems"][stem]).is_file() for stem in STEMS)
        )

        if cache_valid:
            save_analysis(track["id"], result)
            report(f'Using cached analysis: {track["title"]}')
            return result

    report(f'Decoding {track["title"]}')
    decoded = folder / "audio.wav"

    if not decoded.exists():
        decode(path, decoded)

    audio, sr = sf.read(decoded, dtype="float32", always_2d=True)

    if len(audio) < sr or not np.isfinite(audio).all():
        raise ValueError("Audio is too short or contains non-finite samples.")

    stems_folder = folder / "htdemucs" / "audio"

    if not all((stems_folder / f"{stem}.wav").exists() for stem in STEMS):
        report(
            f'Separating {track["title"]}: first use may download model weights'
        )

        # Float files without per-stem rescaling preserve relative levels.
        command = [
            sys.executable, "-m", "demucs",
            "-n", "htdemucs",
            "-d", "cpu",
            "--shifts", "1",
            "--float32",
            "--clip-mode", "none",
            "-j", "1",
            "-o", str(folder),
            str(decoded),
        ]

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "4"
        env["MKL_NUM_THREADS"] = "4"
        env["PYTHONIOENCODING"] = "utf-8"

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            bufsize=1,
        )

        lines = []

        for line in process.stdout:
            if line.strip():
                lines.append(line.rstrip())
                report(line.strip())

        if process.wait():
            raise RuntimeError(
                "Stem separation failed:\n" + "\n".join(lines[-12:])
            )

    grid_file = folder / "beats.json"

    if grid_file.exists():
        report(f'Loading cached ML beat grid: {track["title"]}')
        grid = json.loads(grid_file.read_text(encoding="utf-8"))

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

        grid_file.write_text(json.dumps(grid), encoding="utf-8")
        del tracker

    return finish_analysis(
        track, audio, sr, stems_folder, grid, result_file, report
    )


def finish_analysis(
    track,
    audio,
    sr,
    stems_folder,
    grid,
    result_file=None,
    report=print,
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
        target = Path(result_file)
        temporary = target.with_suffix(".tmp")

        temporary.write_text(
            json.dumps(result, allow_nan=False),
            encoding="utf-8",
        )

        temporary.replace(target)
        save_analysis(track["id"], result)

    return result