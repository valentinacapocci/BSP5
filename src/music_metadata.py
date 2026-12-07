"""Look up track credits, releases, and cover art during import."""
import json
import logging
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from threading import Lock
from time import monotonic, sleep
from unicodedata import normalize
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import UUID

log = logging.getLogger(__name__)
_request_lock = Lock()
_next_request = 0.0


def fetch(url, limit):
    request = Request(url, headers={"User-Agent": "BSP5/1.0 (https://github.com/valentinacapocci/BSP5)"})
    with urlopen(request, timeout=8) as response:
        payload = response.read(limit + 1)
    if len(payload) > limit:
        raise ValueError("Metadata response exceeded the size limit.")
    return payload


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


def musicbrainz(resource, **params):
    global _next_request
    query = urlencode({"fmt": "json", **params})
    with _request_lock:
        sleep(max(0, _next_request - monotonic()))
        _next_request = monotonic() + 1.05
        return json.loads(fetch(f"https://musicbrainz.org/ws/2/{resource}?{query}", 4_000_000))


def normalise(value):
    return "".join(char for char in normalize("NFKD", value.casefold()) if char.isalnum())


def search_phrase(field, value):
    escaped = re.sub(r'([\\"])', r'\\\1', value)
    return f'{field}:"{escaped}"'


def recording_credits(recording):
    return recording.get("artist-credit", [])


def artist_matches(recording, artist):
    credits = recording_credits(recording)
    names = {normalise(name) for credit in credits
             for name in (credit["artist"]["name"], credit["name"])}
    full_credit = "".join(credit["name"] + credit.get("joinphrase", "") for credit in credits)
    return normalise(artist) in names | {normalise(full_credit)}


def release_rank(release):
    group = release.get("release-group") or {}
    kind = (group.get("primary-type") or "").casefold()
    return (
        bool(group.get("secondary-types")),
        {"album": 0, "ep": 1, "single": 2}.get(kind, 3),
        release.get("date") or "9999",
        release["id"],
    )


def cover_path(release, folder):
    release_id = str(UUID(release["id"]))
    cover = folder / f"{release_id}.jpg"
    if cover.is_file():
        return str(cover)
    endpoints = [f"release/{release_id}"]
    group_id = (release.get("release-group") or {}).get("id")
    if group_id:
        endpoints.append(f"release-group/{UUID(group_id)}")
    for endpoint in endpoints:
        try:
            if download_cover(f"https://coverartarchive.org/{endpoint}/front-250", cover):
                return str(cover)
        except (OSError, ValueError):
            log.debug("Cover lookup failed for %s", endpoint, exc_info=True)
    return None


def download_cover(url, cover):
    if cover.is_file():
        return True
    image = fetch(url, 2_000_000)
    if not image.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
        return False
    cover.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cover.parent) as temporary:
        staged = Path(temporary) / cover.name
        staged.write_bytes(image)
        staged.replace(cover)
    return True


def search_cover(title, artist, album, folder):
    params = urlencode({"term": f"{artist} {title}", "entity": "song", "limit": 50})
    response = json.loads(fetch(f"https://itunes.apple.com/search?{params}", 2_000_000))
    matches = [
        item for item in response.get("results", [])
        if item.get("kind") == "song"
        and normalise(item.get("trackName") or "") == normalise(title)
        and normalise(item.get("artistName") or "") == normalise(artist)
        and item.get("collectionName")
        and (not album or normalise(item["collectionName"]) == normalise(album))
    ]
    if not album:
        albums = [item for item in matches
                  if not re.search(r" - (?:single|ep)$", item["collectionName"], re.IGNORECASE)]
        matches = albums or matches
    if len({normalise(item["collectionName"]) for item in matches}) != 1:
        return {}
    for item in matches:
        url = item.get("artworkUrl100") or ""
        host = urlsplit(url).hostname or ""
        collection = str(item.get("collectionId") or "")
        if not (url.startswith("https://") and host.endswith(".mzstatic.com")
                and collection.isascii() and collection.isdecimal()):
            continue
        cover = folder / f"apple-{collection}.jpg"
        try:
            if download_cover(url, cover):
                return {"title": item["collectionName"], "artist": item["artistName"],
                        "cover_path": str(cover)}
        except (OSError, ValueError):
            log.debug("Apple artwork download failed for collection %s", collection, exc_info=True)
    return {}


def online_metadata(title, artist, album, duration, folder, *, video=False):
    if not title or not normalise(title) or (video and not artist):
        return {}
    metadata = {}
    try:
        metadata = find_metadata(title, artist, album, duration, folder, video=video)
    except (OSError, ValueError, KeyError, TypeError):
        log.debug("Metadata lookup failed for %r", title, exc_info=True)
    release = metadata.get("release") or {}
    if artist and not release.get("cover_path"):
        try:
            cover = search_cover(title, artist, release.get("title") or album, folder)
            if cover:
                if release:
                    release["cover_path"] = cover["cover_path"]
                else:
                    metadata["release"] = cover
        except (OSError, ValueError, KeyError, TypeError):
            log.debug("Fallback cover search failed for %r", title, exc_info=True)
    return metadata


def find_metadata(title, artist, album, duration, folder, *, video):
    title_query = search_phrase("recording", title)
    queries = [title_query]
    if artist:
        queries.insert(0, title_query + " AND " + search_phrase("artist", artist))
    for query in queries:
        response = musicbrainz("recording", query=query, limit=50)
        candidates = [
            recording for recording in response.get("recordings", [])
            if normalise(recording["title"]) == normalise(title)
            and recording_credits(recording)
            and not recording.get("video")
            and (not artist or artist_matches(recording, artist))
        ]
        if candidates:
            break
    album_matches = [
        recording for recording in candidates
        if album and any(normalise(release["title"]) == normalise(album)
                         for release in recording.get("releases", []))
    ]
    candidates = album_matches or candidates
    close = [
        recording for recording in candidates
        if duration and recording.get("length")
        and abs(recording["length"] / 1000 - duration) <= 5
    ]
    matches = close or (candidates if video and artist else [])
    identities = {
        tuple(credit["artist"]["id"] for credit in recording_credits(recording))
        for recording in matches
    }
    if len(identities) != 1:
        return {}

    recording = matches[0]
    metadata = {
        "title": recording["title"],
        "artists": [{"id": credit["artist"]["id"], "name": credit["name"]}
                    for credit in recording_credits(recording)],
    }
    releases = [release for item in matches for release in item.get("releases", [])]
    if not any((release.get("release-group") or {}).get("primary-type") for release in releases):
        try:
            response = musicbrainz(f'recording/{UUID(recording["id"])}', inc="releases+release-groups")
            releases = response.get("releases") or releases
        except (OSError, ValueError):
            log.debug("Release lookup failed for %r", title, exc_info=True)
    releases = [release for release in releases
                if (release.get("status") or "").casefold() == "official"
                and (not album or normalise(release["title"]) == normalise(album))]
    if releases:
        release = min(releases, key=release_rank)
        metadata["release"] = dict(release, cover_path=cover_path(release, folder))
    return metadata
