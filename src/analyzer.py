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
from structure import activity, boundaries, vocal_regions, window_descriptor

VERSION = 2
STEMS = ('vocals', 'drums', 'bass', 'other')


def decode(path, target, sr=44100):
    result = subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(path),
        '-vn', '-ar', str(sr), '-ac', '2', '-c:a', 'pcm_f32le', str(target)],
        capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'Could not decode {Path(path).name}: {result.stderr[-1500:]}')


def prepare(track, report=print):
    """Never silently substitute classic beat tracking when the ML model fails."""
    path = Path(track['path'])
    if not path.is_file():
        raise FileNotFoundError(f'Music moved or missing: {path}')
    key = fingerprint(path)
    if key != track['fingerprint']:
        raise ValueError(f'{path.name} changed. Import it again to refresh its catalogue entry.')
    folder = CACHE / f'{key[:24]}-v{VERSION}'
    folder.mkdir(parents=True, exist_ok=True)
    result_file = folder / 'analysis.json'
    if result_file.exists():
        result = json.loads(result_file.read_text(encoding='utf-8'))
        if all(Path(result['stems'][s]).is_file() for s in STEMS):
            save_analysis(track['id'], result)
            report(f'Using cached analysis: {track["title"]}')
            return result
    report(f'Decoding {track["title"]}')
    decoded = folder / 'audio.wav'
    if not decoded.exists():
        decode(path, decoded)
    audio, sr = sf.read(decoded, dtype='float32', always_2d=True)
    if len(audio) < sr or not np.isfinite(audio).all():
        raise ValueError('Audio is too short or contains non-finite samples.')
    stems_folder = folder / 'htdemucs' / 'audio'
    if not all((stems_folder/f'{s}.wav').exists() for s in STEMS):
        report(f'Separating {track["title"]}: first use may download model weights')
        # Float files and no per-stem rescaling preserve relative instrument levels.
        command = [sys.executable, '-m', 'demucs', '-n', 'htdemucs', '-d', 'cpu',
                   '--shifts', '1', '--float32', '--clip-mode', 'none',
                   '-j', '1', '-o', str(folder), str(decoded)]
        env = os.environ.copy()
        env['OMP_NUM_THREADS'] = '4'
        env['MKL_NUM_THREADS'] = '4'
        env['PYTHONIOENCODING'] = 'utf-8'
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding='utf-8', errors='replace', env=env, bufsize=1)
        lines = []
        for line in process.stdout:
            if line.strip():
                lines.append(line.rstrip())
                report(line.strip())
        if process.wait():
            raise RuntimeError('Stem separation failed:\n'+'\n'.join(lines[-12:]))
    report(f'Detecting ML beats and downbeats: {track["title"]}')
    grid_file = folder / 'beats.json'
    if grid_file.exists():
        grid = json.loads(grid_file.read_text())
    else:
        from beat_this.inference import Audio2Beats
        import torch
        torch.set_num_threads(4)
        tracker = Audio2Beats(checkpoint_path='final0', device='cpu', dbn=False)
        # Use decoded samples directly: avoids torchaudio/TorchCodec file loaders.
        beats, downbeats = tracker(audio.mean(axis=1), sr)
        grid = {'beats': np.asarray(beats).tolist(), 'downbeats': np.asarray(downbeats).tolist()}
        grid_file.write_text(json.dumps(grid), encoding='utf-8')
        del tracker
    return finish_analysis(track, audio, sr, stems_folder, grid, result_file, report)


def finish_analysis(track, audio, sr, stems_folder, grid, result_file=None, report=print):
    """Also usable with previously computed model results; provenance stays explicit."""
    import librosa
    beats = sorted(float(t) for t in grid['beats'] if 0 <= t < len(audio)/sr)
    downbeats = sorted(float(t) for t in grid['downbeats'] if 0 <= t < len(audio)/sr)
    if any(b <= a for a, b in zip(beats, beats[1:])):
        raise ValueError('Beat timestamps must increase strictly.')
    if len(downbeats) > len(beats) or any(min((abs(t-q) for q in beats),default=999) > .06 for t in downbeats):
        raise ValueError('Downbeats must be a subset of the beat grid. Check the model adapter.')
    report('Measuring vocal activity, energy and structure changes')
    voice, voice_sr = sf.read(Path(stems_folder)/'vocals.wav', dtype='float32', always_2d=True)
    if voice_sr != sr or abs(len(voice)-len(audio)) > 2:
        raise ValueError('Stems and decoded track have different timing.')
    mono = librosa.resample(audio.mean(axis=1), orig_sr=sr, target_sr=22050)
    regions = vocal_regions(voice, sr)
    changes = boundaries(mono, 22050, downbeats)
    rms, step = activity(audio, sr, .25)
    active = np.flatnonzero(rms > max(.0005, float(np.percentile(rms, 80))*.02))
    active_end = min(len(audio)/sr, float((active[-1]+1)*step)) if len(active) else len(audio)/sr
    # Descriptors at each downbeat make candidate search cheap after first analysis.
    descriptors = [{'time': t, **window_descriptor(mono, 22050, t-2, t+6)} for t in downbeats]
    result = dict(version=VERSION, path=track['path'], title=track['title'],
        fingerprint=track['fingerprint'], duration=len(audio)/sr, active_end=active_end,
        beats=beats, downbeats=downbeats, vocal_regions=regions, boundaries=changes,
        descriptors=descriptors, energy_times=(np.arange(len(rms))*step).tolist(),
        energy=rms.tolist(), stems={s: str((Path(stems_folder)/f'{s}.wav').resolve()) for s in STEMS},
        decoded=str((Path(stems_folder).parents[1]/'audio.wav').resolve()),
        provenance=grid.get('provenance', 'Beat This final0 + HTDemucs pretrained inference'),
        limitations=['Structure changes are candidates, not recognised verse/chorus labels.',
                     'Separated vocal energy can include leakage; no lyric transcription.'])
    if result_file:
        target = Path(result_file)
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
        temporary.replace(target)
        save_analysis(track['id'], result)
    return result
