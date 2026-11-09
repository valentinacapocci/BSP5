# Validation — 9 November 2026

## Completed

- 19 automated tests passed (`python -m unittest discover -s tests -v`, 7.15 s on
  the build machine). Tests cover cue and rate validation, reliable/unreliable
  beat grids, actual instrument overlap, intro looping, smooth recovery, pitch
  preservation, unchanged source tails, finite stereo exports, sample peaks,
  queue order, cache reuse, duplicate imports and explicit SQLite closure.
- Real full-length `ALaise.mp3` and `ToutRecommencer.mp3` were decoded and processed
  with the actual pretrained HTDemucs and Beat This final0 models on CPU.
  The examples do not use the earlier hand-entered beat fixtures or old stems.
- Both songs were cached and successfully reused in subsequent CLI/GUI runs.
- The actual model adapter was checked against its returned arrays. Beat This
  returns `(beats, downbeats)`; downbeats are checked to be a subset of beats.
  The upstream File2File wrapper's local variable names are misleading, so the
  subset validation and regression test guard against that integration error.
- Qt window construction and rendering, queue selection, threaded preparation,
  results/timeline display, and WAV loading were exercised offscreen.
  Qt recognised the preview as 44.1 kHz stereo 24-bit PCM and read its 30.94 s
  duration without a playback error.
- Windows 64-bit / Python 3.11 binary dependency resolution succeeded for the
  pinned application packages and Torch 2.11.0+cpu / TorchAudio 2.11.0+cpu.
  The setup script uses the CPU package index explicitly.

## Real-audio outputs

Using approximate user cues A=140 s and B=9 s, Auto, two intro bars:

| Measurement | Result |
|---|---|
| Chosen switch in A | 140.14 s |
| Chosen arrival in B | 9.34 s |
| B source entry | 4.90 s |
| Instrument overlap before the switch | 4.44 s |
| Local BPM A / B | 126.98 / 108.11 |
| Strategy | Instrument handover; original tempos retained |
| Reason for no beat blend | Required B speed-up exceeds the ±12% limit |
| A level adjustment near the transition | −0.72 dB |
| Adaptive preview | 30.94 s, sample peak 0.8231 |
| Fixed-crossfade preview | 30.38 s, sample peak 0.7399 |
| Full ordered two-song mix | 302.140 s, sample peak 0.8231 |

All three outputs contained finite stereo samples. The two previews and the
corresponding plan are included in `example/`. The full queue WAV and model/audio
caches are excluded to keep the download small. You can regenerate them locally.
The plan flags vocal activity near A's cue; listen for any unfinished outgoing
word. The cue is not certified as a lyric/phrase boundary.

## What remains unverified

The build machine runs Linux / Python 3.12, not your Windows laptop. Dependency
resolution checks Windows wheel availability; it does not execute Windows DLLs,
the PowerShell setup script or the physical sound device. No physical audio device
is available in the build environment. The application loaded the WAV correctly,
but this does not constitute an audition of its sound.

These checks establish that the software and pretrained inference pipeline run.
They do **not** establish that every transition sounds professional. No listener
study or claim of universal DJ quality has been completed. Structural change
candidates are not semantic verse/chorus labels; vocal activity is not lyric
transcription; model separation can leave leakage. More than one real song pair
must be assessed by listening before making a quality claim in the project report.
The interface supports cue refinement and recording those listening results.
