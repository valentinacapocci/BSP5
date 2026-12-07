"""Import individual YouTube links and look up matching recording credits."""
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

import database
from importer import import_audio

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


def fetch(url, limit):
    request = Request(url, headers={"User-Agent": "BSP5/1.0 (https://github.com/valentinacapocci/BSP5)"})
    with urlopen(request, timeout=8) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Metadata response exceeded the size limit.")
    return payload


def normalise(value):
    return " ".join(re.findall(r"\w+", value.casefold()))


def video_song_details(info):
    title = info.get("track") or info.get("title") or ""
    suffix = r"\s*[\[(](?:official\s+)?(?:(?:music|lyric)\s+)?(?:video|audio|lyrics?|visuali[sz]er)[\])]\s*$"
    previous = None
    while title != previous:
        previous = title
        title = re.sub(suffix, "", title, flags=re.IGNORECASE).strip()
    artist = info.get("artist")
    if not info.get("track"):
        parts = re.split(r"\s+[-–—]\s+", title, maxsplit=1)
        if len(parts) == 2 and all(parts):
            artist = artist or parts[0]
            title = parts[1]
    return title, artist


def recording_metadata(info, cover_folder):
    title, artist = video_song_details(info)
    if not (title and artist):
        return {}
    if not info.get("duration"):
        return {}
    escape = lambda value: re.sub(r'([\\"])', r'\\\1', value)
    query = f'recording:"{escape(title)}" AND artist:"{escape(artist)}"'
    params = urlencode({"query": query, "fmt": "json", "limit": 15})
    response = json.loads(fetch(f"https://musicbrainz.org/ws/2/recording?{params}", 1_000_000))
    matches = [
        item for item in response.get("recordings", [])
        if normalise(item["title"]) == normalise(title)
        and abs((item.get("length") or 0) / 1000 - info["duration"]) <= 5
        and any(normalise(credit["name"]) == normalise(artist)
                for credit in item.get("artist-credit", []))
    ]
    if len(matches) != 1:
        return {}
    recording, = matches
    metadata = {
        "title": recording["title"],
        "artists": [{"id": credit["artist"]["id"], "name": credit["artist"]["name"]}
                    for credit in recording["artist-credit"]],
    }
    releases = [release for release in recording.get("releases", [])
                if release.get("date") and release.get("status", "").casefold() == "official"]
    if info.get("album"):
        releases = [release for release in releases
                    if normalise(release["title"]) == normalise(info["album"])]
    if not releases:
        return metadata
    release = min(releases, key=lambda item: (item["date"], item["id"]))
    cover_folder.mkdir(parents=True, exist_ok=True)
    cover = cover_folder / f'{release["id"]}.jpg'
    if not cover.exists():
        try:
            image = fetch(f'https://coverartarchive.org/release/{release["id"]}/front-250', 2_000_000)
            if image.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
                with TemporaryDirectory(dir=cover_folder) as temporary:
                    staged = Path(temporary) / cover.name
                    staged.write_bytes(image)
                    staged.replace(cover)
        except (OSError, ValueError):
            log.debug("Cover lookup failed for %s", release["id"], exc_info=True)
    metadata["release"] = dict(release, cover_path=str(cover) if cover.exists() else None)
    return metadata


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
                source = {"youtube_id": key, "artist_hint": artist}
                try:
                    source.update(recording_metadata(info, database.DATA / "covers"))
                except (OSError, ValueError, KeyError, TypeError):
                    log.debug("Recording lookup failed for %s", key, exc_info=True)
                source.setdefault("title", title or key)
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
