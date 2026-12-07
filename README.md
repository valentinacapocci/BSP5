# BSP5 Adaptive Music Transition System

BSP5 plays local audio in a user-chosen queue. The built-in Adaptive engine analyses the tracks, plans the handover, and renders a short bridge in the background while the player streams the original track.

## Start on Windows

1. Install Python 3.11 and put a full FFmpeg build on PATH. The build needs FFprobe and the Rubber Band audio filter.
2. From the project directory, run:

   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1
   ```

3. Double-click `start.bat`, or run `.\.venv\Scripts\python.exe main.py`.

Setup creates the local Python environment and installs CPU Torch and TorchAudio. An internet connection is needed for installation and the initial Beat This and Demucs checkpoint downloads. With the packages and model weights cached, analysis and rendering run locally.

## Play a queue

Click a song title in Library to start from that song in the current search
and sort order. During playback, clicking a song switches to it. Use the song's
menu to **Add to queue** after songs already added for the current turn, or
**Play next** to put it first.

Queue shows the upcoming songs through the end of the current pass. When the
source list loops, songs added to the queue drop out and the Library or
playlist order resumes. Drag upcoming rows to reorder them with Shuffle off.
Shuffle is beside the playback controls. The queue is cleared between launches.

Open **Playlists** to browse the covers. **New playlist** starts empty.
Open a playlist to add songs, play it, or set a cover image from its menu.
Hearting a song adds it to the built-in **Favorites** playlist and lets you
filter for it in Library. Delete a track through its Library menu to remove
it from playlists and the catalogue while preserving the original audio file.
Click the song or artwork in the playback bar to open Now Playing. From
Now Playing, click the song or artwork to return to its source.

**Song info** in the song's menu shows its artwork, source, estimated
tempo, and adaptive readiness. Title, artist credits, album or single, and
release date can be edited. Later imports keep saved corrections, and local
files can supply album and date tags when present.

- **Adaptive** starts playing the original immediately. Once both tracks have ready assets, a background job selects cues with the BSP planner and renders the handover using the BSP audio engine. When the bridge and the incoming continuation are buffered in time, the player joins them on the PCM sample clock. If preparation misses the entry or a pair has insufficient musical evidence, the player uses a short overlap only when its local beat and vocal checks pass. Otherwise it advances to the next original at the track boundary.
- **Crossfade** overlaps adjacent originals for the configured duration.
- **Off** plays each original through and advances at the track boundary.

Open **Import** from the sidebar or choose **Import songs** in Library. Use
**Choose audio files** for local tracks, or paste individual video URLs, one per
line, and choose **Import YouTube links**. Downloads
and catalogue lookups happen in the background. BSP5 searches MusicBrainz using
the title, artist, and duration from either source, plus the album tag when
available. A match can supply artist credits, the album or other release, and
its release date. BSP5 tries the Cover Art Archive for the release's cover or
the cover for another edition of the same release group. If lookup fails or
the match is ambiguous, BSP5 keeps the available metadata and imports the
audio. Imported titles omit labels such as “Official Music Video”. Search
accepts titles, artists, and release names. Click an artist below a song title
to see that artist’s tracks in the library.

Use links you have permission to download. YouTube extraction may require a
supported JavaScript runtime such as Deno on PATH. The batch reports individual
failures and continues with subsequent links. Import progress counts songs saved
to the catalogue.

Imported tracks appear in the library as soon as they are catalogued. The library shows **Preparing** while reusable Beat This and HTDemucs assets are queued or being built, and **Ready** after the completed assets have been verified. **Failed** shows the reason on hover. Reimporting the file retries a failure. Unfinished work is queued again on the next launch, and prepared assets are reused. Playback remains available during preparation.

A single background worker handles track preparation and Adaptive pair rendering. The playing track and its next entry get priority. The worker can also render the first ready pair before Play and the next ready pair while a bridge is armed. Now Playing shows when the first or current transition is rendering.

Seeking invalidates the current handover request. The player can reuse a completed bridge during the session if the source files still match and there is time to buffer it before the entry. After a seek past the entry, the planner can look for a later handover. A cache hit still buffers the bridge WAV and the incoming original at its continuation frame.

## Files and caches

When upgrading an older catalogue, BSP5 backs up the database to `data/music.db.pre-migration-*.bak` before removing the obsolete queue, ratings, and pair settings tables.

| Path | Contents |
|---|---|
| `data/music.db` | Imported track references, analysed metadata, and track preparation failures. |
| `data/imports/`, `data/covers/` | Imported MP3s and release artwork. |
| `data/cache/` | Reusable decoded audio, Demucs stems, beat grids, and measured track features. |
| System temporary directory | Session WAVs for live Adaptive bridges. The player clears its working directory on close. |
| `output/` | CLI previews and evaluation artifacts. Historical audio is available for listening separately from the playback queue. |

Playback mode and crossfade duration are stored through Qt settings. See the [database schema](docs/database_schema.svg).

## Tests and repeatable evaluation

```powershell
.\.venv\Scripts\python.exe main.py doctor
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe main.py import "C:\Music\ALaise.mp3" "C:\Music\ToutRecommencer.mp3"
.\.venv\Scripts\python.exe main.py list
.\.venv\Scripts\python.exe main.py pair 1 2 --a-cue 140 --b-cue 9 --bars 2
```

The `pair` command renders an Adaptive preview and a fixed-crossfade baseline, plus `plan.json`, under `output/pair-<a>-<b>/`. Cue arguments guide the planner towards nearby musical boundaries. They can differ from the automatic cues chosen during live playback.

The tests cover playback routing, frame-accurate continuation, seek invalidation, queue and preferences, transition rules, audio rendering, import, and database handling. They use synthetic fixtures and do not require downloading model weights.

## Architecture and source layout

![BSP5 architecture and audio flow](docs/architecture.svg)


- `main.py` launches the GUI and provides the import, list, doctor, and pair commands.
- `src/gui.py` owns the library, queue, and playback controls. `src/database.py` stores the catalogue. `src/importer.py` probes and fingerprints originals.
- `src/analyzer.py` decodes tracks, separates stems, and records beat and audio features. `src/structure.py` measures the structure and rhythmic evidence used by the planner.
- `src/transition_planner.py` selects cues, tempo, and overlap rules. `src/audio_engine.py` applies stem envelopes, Rubber Band tempo processing, and render checks.
- `src/player.py` manages navigation, background jobs, and handovers. `src/queue_playback.py` assembles Adaptive bridges and maps their playback time to the original tracks. `src/pcm_playback.py` buffers FFmpeg decoder streams and sends stereo PCM to a single Qt audio sink.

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

Libraries and pretrained weights retain their upstream licences. Musical cues and quality checks are signal estimates. Listening evaluation is still needed to judge transition quality.
