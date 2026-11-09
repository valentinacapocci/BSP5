# BSP5 — Adaptive Music Transition System

A clean local Python application for preparing transitions in a chosen song order.
The project contains **nine application Python files**, one test file, and one
entry point. Your existing project and music files are not modified.

## Start on your Windows computer

1. Extract this folder to a new location, for example `C:\BSP5-clean`.
   Prefer a normal local folder outside OneDrive. Do not merge it into the old project.
2. Open PowerShell in the extracted folder and run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```

   Setup creates a separate Python 3.11 environment. It installs a compatible CPU
   Torch/TorchAudio pair, the application packages, then checks imports and FFmpeg.
   It does not change system Python packages or permanently change execution policy.
   Your existing full FFmpeg installation must include `ffprobe` and `rubberband`.
3. Double-click `start.bat`, or run:

   ```powershell
   .\.venv\Scripts\python.exe main.py
   ```

An internet connection is needed for installation and the first model downloads.
After the pretrained weights are cached, analysis and rendering work locally.
No music is uploaded by the application. It does not use streaming services.
CPU processing takes time; cached tracks skip this work on later runs.

## Use it

1. **Import audio**: select your own MP3, WAV, FLAC, M4A, OGG, AAC or AIFF files.
   Files are referenced in place. Keep them at their original locations.
2. Select songs in **Your music**, then **Add to queue**. Use the arrows to set order.
   Repeated songs are allowed. The queue is saved between sessions.
3. Select A in the queue; the next row becomes B.
4. Click **Prepare selected pair**. First use separates the full songs and detects
   beats/downbeats. The status panel shows progress. Windows stays responsive.
5. Use **Hear adaptive**, then **Hear fixed crossfade** to compare. The baseline is
   a conventional five-second crossfade at the same selected A switch cue; it does
   not use stem separation, tempo matching or adaptive envelopes.
6. To refine the result, enter approximate A/B arrival cues as `2:20`, `0:09` or
   seconds, choose 1/2/4 intro bars and a style, then prepare the pair again.
   Cues search nearby downbeats; they are not exact cut commands. Decisions and
   warnings explain the actual chosen times. A field left blank means automatic.
7. After a successful preview, the pair's settings are saved. **Prepare full queue**
   honours saved pair settings, renders one continuous WAV, and starts playback.
   Queue preparation is offline, not live inference during playback.
8. **Rate this version** stores a 1–5 score plus a note for your evaluation.

For your earlier example, import `ALaise.mp3` and `ToutRecommencer.mp3`, choose that
order, and try A near `2:20`, B near `0:09`, two bars, Auto. Those settings are an
adjustable starting point, not hardcoded special treatment for these songs.

`data/music.db` stores imported tracks, analysis, queue order, pair settings and
listening scores. `data/cache/` holds decoded audio, stems and analysis. `output/`
holds pair previews, plan JSON files, and `queue-mix.wav`. These folders are created
on first use and ignored by Git. Your old database is not required.

## What the system actually implements

| Component | Implementation |
|---|---|
| Pretrained ML | Beat This `final0` predicts beats/downbeats; HTDemucs separates vocals, drums, bass, other. CPU inference; no training. |
| Structural cues | Multi-second mel/chroma feature changes, smoothed novelty peaks, proximity to predicted downbeats. Candidate section changes, not named verse/chorus recognition. |
| Vocal timing | Sustained energy regions from the separated vocal stem; brief gaps are merged. A useful activity estimate, not lyric recognition or a dedicated singing detector. |
| Cue choice | Search outgoing late-song candidates and early incoming candidates; rank structure evidence, vocal activity near the switch, distance to requested cues and energy difference. |
| Beat blend | Reliable local beat intervals and a required B tempo change within ±12%. B holds the matched tempo through the overlap, then recovers along an eight-second smooth curve. |
| Stem handover | When grids or tempos do not justify beat blending: retain source tempo, overlap instruments, and exchange drums at the switch over 50 ms. This avoids two unmatched drum grids. |
| Melody | Separate melodic envelopes. Low local chroma similarity reduces simultaneous melodic material. No automatic pitch shifting or claim of perfect key classification. |
| Bass | Complementary 240 ms bass exchange around the switch. |
| Vocals | A fades immediately before B's first retained vocal activity, subject to A's available audio. Review flagged cuts by ear. No arbitrary word recognition. |
| Intro extension | Repeat a measured vocal-free intro bar only when the requested overlap needs more space and such a bar is available. Tiny seam repair retains bar length. |
| Level control | Compare local RMS, attenuate the louder material by at most 6 dB, and restore B's source level after the handover. RMS is not perceptual LUFS normalization. |
| Headroom | Shared working attenuation and a final shared attenuation when needed to keep exported sample peaks below 0.97. Not a true-peak mastering limiter. |
| Fallback | If reliable grid/cue evidence is absent, use an actual overlapping short crossfade and say why. No silent switch to a different beat detector. |

The user chooses the songs. Candidate search chooses transition parameters for
that pair; it does **not** recommend or reorder songs.

## How the code fits together

| File | Responsibility |
|---|---|
| `main.py` | One entry point; GUI or repeatable CLI commands. |
| `src/gui.py` | Import, queue, cue refinement, preview comparison and ratings. |
| `src/player.py` | Playback, pause, seeking and output volume using Qt. |
| `src/database.py` | SQLite catalogue, analysis references, queue and evaluation. |
| `src/importer.py` | Read metadata, hash files and register originals. |
| `src/analyzer.py` | Decode, run pretrained models, save/reuse analysis. |
| `src/structure.py` | Feature changes, energy, vocal activity and tempo reliability. |
| `src/transition_planner.py` | Candidate ranking, strategies and parameter validation. |
| `src/audio_engine.py` | Stem envelopes, loop preparation, temporary tempo, previews and queue export. |

The GUI coordinates analysis → planning → rendering in a background worker.
The player reads the prepared WAV. SQLite connections are explicitly closed so
Windows can release the database file. Source hashes invalidate changed audio.

Rubber Band runs through your existing FFmpeg full build. It changes tempo without
intentionally changing pitch. All eight stem channels share the same tempo map.
Only the opening is processed; after recovery, the original decoded audio resumes.
The engine reconciles the separation residual with the `other` stem, so restored
full-level stems reproduce the original mixture. Filter commands are frame-timed:
this implementation does **not** claim sample-exact beat warping or a professional
transient-preserving mastering result for every pair.

## Tests and reproducible commands

```powershell
.\.venv\Scripts\python.exe main.py doctor
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py import "C:\Music\ALaise.mp3" "C:\Music\ToutRecommencer.mp3"
.\.venv\Scripts\python.exe main.py list
.\.venv\Scripts\python.exe main.py pair 1 2 --a-cue 140 --b-cue 9 --bars 2
```

Tests cover cue bounds, unreliable grids, silence, rate limits, intentional overlap,
intro looping, pitch preservation during recovery, untouched original tails,
finite audio, sample peaks, full queue ordering, import deduplication and database
handle closure. See `VALIDATION.md` for the actual results and remaining limits.
The tests generate synthetic audio in temporary directories; they do not need
model downloads. The real-audio validation separately runs the actual ML pipeline.

## Listening evaluation for your report

Use multiple club/pop/rap pairs: similar tempos, different tempos, vocal-heavy
intros, instrumental intros, compatible and clashing harmony. Keep the chosen
songs and cues constant between adaptive and fixed-crossfade versions. Randomise
listening order outside the UI if doing a blind study. Rate continuity, rhythm,
vocal interference, energy and overall quality on 1–5 scales. Retain negative
results and notes; passing engineering tests does not establish DJ quality.
The app records an overall score and free-text note; use that note for the separate
criteria if collecting them in-app.

## Research and pretrained models

These inform the implementation; thresholds and ranking weights here are our
explicit heuristics, not a reproduction of the papers or Apple's private system.

- [Beat This](https://github.com/CPJKU/beat_this): pretrained beat/downbeat tracker.
- [Demucs](https://github.com/adefossez/demucs): pretrained source separation.
- [Automatic Detection of Cue Points for DJ Mixing](https://arxiv.org/abs/2007.08411):
  novelty, musical boundaries and separate pre-switch/switch/post-switch stages.
- [Automatic DJ transitions with raw audio](https://link.springer.com/article/10.1186/s13636-018-0134-8):
  structural alignment and complementary EQ/fader strategies; genre-specific results.
- [Mosaikbox](https://github.com/robaerd/mosaikbox): separation of instruments,
  vocal interference, structure and compatibility in automatic mixing.
- [DJ TechTools: How to Mix Pop Music](https://djtechtools.com/2014/04/20/dj-tips-how-to-mix-pop-music/):
  looped instrumental introductions beneath an outgoing song.
- [Pioneer DJ genre techniques](https://blog.pioneerdj.com/djtips/we-uncover-the-mixing-techniques-behind-every-major-genre/):
  phrase choice, loops and deliberate transitions in hip-hop/open-format material.
- [Rubber Band](https://breakfastquay.com/rubberband/): time stretching via FFmpeg.

Libraries and pretrained weights retain their respective upstream licences. No
third-party source code, model weights or music files are bundled in the project
archive. This implementation does not use an LLM to pretend to listen to or certify
its own renders. DJ quality remains a listening target, not a verified universal
property. Candidate section detection and vocal leakage are the main remaining
sources of musical mistakes, and the interface exposes cue refinement for them.
