"""Small SQLite catalogue. Connections are always closed, including on Windows."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CACHE = DATA / 'cache'
OUTPUT = ROOT / 'output'
DB = DATA / 'music.db'
OBSOLETE_TABLES = ('queue', 'ratings', 'pair_settings')


def obsolete_tables(con):
    return set(OBSOLETE_TABLES).intersection(
        name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
    )


def migrate(con):
    # The caller holds the writer lock while a second connection backs up.
    tables = obsolete_tables(con)
    if not tables:
        return
    with NamedTemporaryFile(
        dir=DB.parent, prefix=f'{DB.name}.pre-migration-', suffix='.bak', delete=False
    ) as file:
        backup = Path(file.name)
    try:
        with closing(sqlite3.connect(DB)) as source, closing(sqlite3.connect(backup)) as target:
            source.backup(target)
    except BaseException:
        backup.unlink(missing_ok=True)
        raise

    for table in sorted(tables):
        con.execute(f'DROP TABLE {table}')


LINK_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS artists (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, musicbrainz_id TEXT UNIQUE NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS releases (
        id INTEGER PRIMARY KEY, title TEXT NOT NULL, release_date TEXT,
        musicbrainz_id TEXT UNIQUE NOT NULL, cover_path TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS track_sources (
        track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
        youtube_id TEXT UNIQUE NOT NULL, release_id INTEGER REFERENCES releases(id), artist_hint TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS track_artists (
        track_id INTEGER REFERENCES tracks(id) ON DELETE CASCADE,
        artist_id INTEGER REFERENCES artists(id),
        position INTEGER NOT NULL,
        PRIMARY KEY (track_id, position)
    )""",
)


def initialise():
    for folder in (DATA, CACHE, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as con, con:
        columns = {row[1] for row in con.execute('PRAGMA table_info(tracks)')}
        if ({'preparation_error', 'file_artist'} <= columns and not obsolete_tables(con)
                and "artist_hint" in {row[1] for row in con.execute("PRAGMA table_info(track_sources)")}):
            return
        con.execute('BEGIN IMMEDIATE')
        migrate(con)
        con.execute('''
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL, fingerprint TEXT NOT NULL,
                duration REAL NOT NULL, analysis TEXT, preparation_error TEXT
            );
        ''')
        if 'preparation_error' not in {row[1] for row in con.execute('PRAGMA table_info(tracks)')}:
            con.execute('ALTER TABLE tracks ADD COLUMN preparation_error TEXT')
        if 'file_artist' not in {row[1] for row in con.execute('PRAGMA table_info(tracks)')}:
            con.execute('ALTER TABLE tracks ADD COLUMN file_artist TEXT')
        for statement in LINK_SCHEMA:
            con.execute(statement)
        if "artist_hint" not in {row[1] for row in con.execute("PRAGMA table_info(track_sources)")}:
            con.execute("ALTER TABLE track_sources ADD COLUMN artist_hint TEXT")


def tracks():
    initialise()
    with closing(sqlite3.connect(DB)) as con:
        con.row_factory = sqlite3.Row
        songs = [dict(row) for row in con.execute("""
            SELECT tracks.*, releases.title AS release_title, releases.release_date,
                   releases.cover_path, track_sources.youtube_id, track_sources.artist_hint,
                   (SELECT json_group_array(name) FROM (
                       SELECT artists.name FROM track_artists
                       JOIN artists ON artists.id=track_artists.artist_id
                       WHERE track_id=tracks.id ORDER BY position
                   )) AS artist_names
            FROM tracks LEFT JOIN track_sources ON track_sources.track_id=tracks.id
            LEFT JOIN releases ON releases.id=track_sources.release_id ORDER BY tracks.id
        """)]
    for song in songs:
        song["artist_names"] = json.loads(song["artist_names"])
        fallback_artist = song["artist_hint"] or song["file_artist"]
        if not song["artist_names"] and fallback_artist:
            song["artist_names"] = [fallback_artist]
        song["artist"] = ", ".join(song["artist_names"]) or None
    return songs


def put_track(path, title, fingerprint, duration, *, source=None, file_artist=None):
    initialise()
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute('PRAGMA foreign_keys=ON')
        con.execute('''INSERT INTO tracks(path,title,fingerprint,duration,file_artist) VALUES(?,?,?,?,?)
            ON CONFLICT(path) DO UPDATE SET title=excluded.title,
            duration=excluded.duration, file_artist=excluded.file_artist,
            analysis=CASE WHEN fingerprint=excluded.fingerprint THEN analysis ELSE NULL END,
            preparation_error=NULL, fingerprint=excluded.fingerprint''', (str(path), title, fingerprint, duration, file_artist))
        track_id = con.execute('SELECT id FROM tracks WHERE path=?', (str(path),)).fetchone()[0]
        if source is not None:
            save_source(con, track_id, source)
        return track_id


def save_source(con, track_id, source):
    release_id = None
    release = source.get("release")
    if release:
        release_id = con.execute("""
            INSERT INTO releases(title,release_date,musicbrainz_id,cover_path) VALUES(?,?,?,?)
            ON CONFLICT(musicbrainz_id) DO UPDATE SET title=excluded.title,
              release_date=excluded.release_date,
              cover_path=COALESCE(excluded.cover_path,releases.cover_path)
            RETURNING id
        """, (release["title"], release.get("date"), release["id"], release.get("cover_path"))).fetchone()[0]
    con.execute("""
        INSERT INTO track_sources(track_id,youtube_id,release_id,artist_hint) VALUES(?,?,?,?)
        ON CONFLICT(track_id) DO UPDATE SET youtube_id=excluded.youtube_id,
          release_id=COALESCE(excluded.release_id,track_sources.release_id),
          artist_hint=COALESCE(excluded.artist_hint,track_sources.artist_hint)
    """, (track_id, source["youtube_id"], release_id, source.get("artist_hint")))
    artists = source.get("artists", [])
    if artists:
        con.execute("DELETE FROM track_artists WHERE track_id=?", (track_id,))
    for position, artist in enumerate(artists):
        artist_id = con.execute("""
            INSERT INTO artists(name,musicbrainz_id) VALUES(?,?)
            ON CONFLICT(musicbrainz_id) DO UPDATE SET name=excluded.name RETURNING id
        """, (artist["name"], artist["id"])).fetchone()[0]
        con.execute("INSERT INTO track_artists VALUES(?,?,?)", (track_id, artist_id, position))


def save_analysis(track_id, result):
    with closing(sqlite3.connect(DB)) as con, con:
        fingerprint = result.get('fingerprint')
        con.execute(
            """UPDATE tracks SET analysis=?, preparation_error=NULL
               WHERE id=? AND (? IS NULL OR fingerprint=?)""",
            (json.dumps(result, allow_nan=False), track_id, fingerprint, fingerprint),
        )


def save_preparation_error(track, error):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute('UPDATE tracks SET preparation_error=? WHERE id=? AND fingerprint=?',
                    (error, track['id'], track['fingerprint']))
