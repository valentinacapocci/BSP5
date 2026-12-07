"""Import local audio by reference; originals are never moved or changed."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
from database import DATA, put_track
from music_metadata import online_metadata, video_song_details

EXTENSIONS = {'.mp3', '.wav', '.flac', '.m4a', '.ogg', '.aac', '.aiff'}


def fingerprint(path):
    # Full content hash also invalidates analysis when a file is replaced.
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def import_audio(paths, report=print, imported=lambda _: None, *, source=None):
    if not shutil.which('ffprobe'):
        raise RuntimeError('FFprobe is missing. Install the full FFmpeg build on PATH.')
    ids = []
    for value in paths:
        path = Path(value).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            raise ValueError(f'Unsupported or missing audio: {path}')
        report(f'Importing {path.name}')
        command = ['ffprobe', '-v', 'error', '-show_format', '-show_streams',
                   '-of', 'json', str(path)]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        metadata = json.loads(result.stdout)
        if not any(s.get('codec_type') == 'audio' for s in metadata.get('streams', [])):
            raise ValueError(f'No audio stream in {path.name}')
        duration = float(metadata['format']['duration'])
        if not 0 < duration < 24 * 3600:
            raise ValueError('Audio duration must be between zero and 24 hours.')
        tags = {k.lower(): v for k, v in metadata['format'].get('tags', {}).items()}
        album = tags.get("album", "").strip()
        file_artist = tags.get("artist", "").strip() or None
        release = {
            "title": album, "date": tags.get("date") or tags.get("year"),
            "artist": tags.get("album_artist") or tags.get("albumartist") or file_artist,
        } if album else None
        title = (source or {}).get('title') or tags.get('title') or path.stem
        enriched = source
        if source is None:
            lookup_title, artist_hint = video_song_details({
                "track": tags.get("title"), "title": path.stem.replace("_", " "), "artist": file_artist,
            })
            report(f"Looking up song details for {lookup_title}…")
            enriched = online_metadata(lookup_title, artist_hint, album, duration, DATA / "covers")
            title = enriched.get("title") or title
        track_id = put_track(path, title,
                             fingerprint(path), duration, source=enriched,
                             file_artist=file_artist, file_release=release)
        ids.append(track_id)
        imported(track_id)
    return ids
