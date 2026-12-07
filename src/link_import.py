"""Import individual YouTube links and look up matching recording credits."""
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from urllib.parse import parse_qs, urlsplit

import database
from importer import import_audio
from music_metadata import online_metadata, video_song_details

log = logging.getLogger(__name__)


def video_id(link):
    url = urlsplit(link.strip())
    if url.scheme not in ("https", "http"):
        raise ValueError("Paste a full YouTube video URL.")
    if url.hostname == "youtu.be":
        candidate = url.path.strip("/")
    elif url.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        if url.path == "/watch":
            candidate = parse_qs(url.query).get("v", [""])[0]
        elif url.path.startswith(("/shorts/", "/live/")):
            candidate = url.path.split("/")[2]
        else:
            candidate = ""
    else:
        candidate = ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", candidate):
        raise ValueError("Use an individual YouTube video link.")
    return candidate


def import_links(links, report, imported, cancelled):
    folder = database.DATA / "imports"
    folder.mkdir(parents=True, exist_ok=True)
    seen = set()
    errors = []
    count = 0
    for line, link in enumerate(links, 1):
        if cancelled():
            break
        try:
            key = video_id(link)
            if key in seen:
                continue
            with TemporaryDirectory(dir=folder) as temporary:
                stage = Path(temporary)
                command = [
                    sys.executable, "-m", "yt_dlp", "--ignore-config", "--no-playlist",
                    "--socket-timeout", "15", "--retries", "1", "--no-progress",
                    "--extract-audio", "--audio-format", "mp3", "--audio-quality", "0",
                    "--write-info-json", "-o", str(stage / "audio.%(ext)s"),
                    f"https://www.youtube.com/watch?v={key}",
                ]
                report(f"Importing link {line} of {len(links)}…")
                result = subprocess.run(command, capture_output=True, timeout=180)
                if result.returncode:
                    detail = result.stderr.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(detail.splitlines()[-1] if detail else "Audio download failed.")
                info = json.loads((stage / "audio.info.json").read_text(encoding="utf-8"))
                title, artist = video_song_details(info)
                source = {"youtube_id": key, "artist_hint": artist, "title": title or key}
                report(f"Looking up song details for {title or key}…")
                source.update(online_metadata(
                    title, artist, info.get("album"), info.get("duration"),
                    database.DATA / "covers", video=True,
                ))
                destination = folder / f"{key}.mp3"
                if not destination.exists():
                    (stage / "audio.mp3").replace(destination)
                import_audio([destination], log.debug, imported, source=source)
            seen.add(key)
            count += 1
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            log.debug("Import failed for link %s", line, exc_info=True)
            errors.append(f"Link {line}: {error}")
        if line < len(links):
            sleep(1)
    return "\n".join([f"Imported {count} track(s).", *errors])
