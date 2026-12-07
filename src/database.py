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


ARTISTS_SCHEMA = """CREATE TABLE IF NOT EXISTS artists (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL, musicbrainz_id TEXT UNIQUE
)"""
RELEASES_SCHEMA = """CREATE TABLE IF NOT EXISTS releases (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, release_date TEXT,
    musicbrainz_id TEXT UNIQUE, cover_path TEXT, local_key TEXT UNIQUE
)"""
SOURCES_SCHEMA = """CREATE TABLE IF NOT EXISTS track_sources (
    track_id INTEGER PRIMARY KEY REFERENCES tracks(id) ON DELETE CASCADE,
    youtube_id TEXT UNIQUE NOT NULL, artist_hint TEXT
)"""
LINK_SCHEMA = (
    ARTISTS_SCHEMA, RELEASES_SCHEMA, SOURCES_SCHEMA,
    """CREATE TABLE IF NOT EXISTS track_artists (
        track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
        artist_id INTEGER NOT NULL REFERENCES artists(id),
        position INTEGER NOT NULL CHECK(position >= 0),
        PRIMARY KEY (track_id, position)
    )""",
    """CREATE TABLE IF NOT EXISTS playlists (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, cover BLOB
    )""",
    """CREATE TABLE IF NOT EXISTS playlist_items (
        playlist_id INTEGER NOT NULL REFERENCES playlists(id) ON DELETE CASCADE,
        position INTEGER NOT NULL CHECK(position >= 0),
        track_id INTEGER NOT NULL REFERENCES tracks(id) ON DELETE CASCADE,
        PRIMARY KEY (playlist_id, position)
    )""",
)


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys=ON")
    return con


def columns(con, table):
    return {row[1]: row for row in con.execute(f"PRAGMA table_info({table})")}


def rebuild(con, table, schema, fields):
    """Replace a legacy table while retaining IDs used by its dependents."""
    replacement = f"{table}_new"
    con.execute(schema.replace(table, replacement, 1))
    con.execute(f"INSERT INTO {replacement} ({fields}) SELECT {fields} FROM {table}")
    con.execute(f"DROP TABLE {table}")
    con.execute(f"ALTER TABLE {replacement} RENAME TO {table}")


def initialise():
    for folder in (DATA, CACHE, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)
    # SQLite requires enforcement to be off while replacing referenced tables.
    # Run foreign_key_check before committing any schema changes.
    with closing(sqlite3.connect(DB)) as con, con:
        if con.execute("PRAGMA user_version").fetchone()[0] >= 2 and not obsolete_tables(con):
            return
        con.execute("BEGIN IMMEDIATE")
        migrate(con)
        if con.execute("PRAGMA user_version").fetchone()[0] >= 1:
            if "cover" not in columns(con, "playlists"):
                con.execute("ALTER TABLE playlists ADD COLUMN cover BLOB")
            con.execute("PRAGMA user_version=2")
            return

        con.execute("""
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL, fingerprint TEXT NOT NULL,
                duration REAL NOT NULL, analysis TEXT
            )
        """)
        track_columns = columns(con, "tracks")
        for field, definition in (
            ("preparation_error", "TEXT"),
            ("file_artist", "TEXT"),
            ("release_id", "INTEGER REFERENCES releases(id)"),
            ("metadata_edited", "INTEGER NOT NULL DEFAULT 0 CHECK(metadata_edited IN (0, 1))"),
            ("favorite", "INTEGER NOT NULL DEFAULT 0 CHECK(favorite IN (0, 1))"),
        ):
            if field not in track_columns:
                con.execute(f"ALTER TABLE tracks ADD COLUMN {field} {definition}")

        for statement in LINK_SCHEMA:
            con.execute(statement)
        if columns(con, "artists")["musicbrainz_id"][3]:
            rebuild(con, "artists", ARTISTS_SCHEMA, "id, name, musicbrainz_id")
        if "local_key" not in columns(con, "releases"):
            rebuild(con, "releases", RELEASES_SCHEMA, "id, title, release_date, musicbrainz_id, cover_path")
        source_columns = columns(con, "track_sources")
        if "artist_hint" not in source_columns:
            con.execute("ALTER TABLE track_sources ADD COLUMN artist_hint TEXT")
        if "release_id" in source_columns:
            con.execute("""
                UPDATE tracks SET release_id=(
                    SELECT release_id FROM track_sources WHERE track_id=tracks.id
                ) WHERE release_id IS NULL
            """)
            rebuild(con, "track_sources", SOURCES_SCHEMA, "track_id, youtube_id, artist_hint")

        con.execute("CREATE INDEX IF NOT EXISTS playlist_tracks ON playlist_items(track_id)")
        if con.execute("PRAGMA foreign_key_check").fetchone():
            raise sqlite3.IntegrityError("Catalogue contains an invalid relationship.")
        if "cover" not in columns(con, "playlists"):
            con.execute("ALTER TABLE playlists ADD COLUMN cover BLOB")
        con.execute("PRAGMA user_version=2")


def tracks():
    initialise()
    with closing(connect()) as con:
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
            LEFT JOIN releases ON releases.id=tracks.release_id ORDER BY tracks.id
        """)]
    for song in songs:
        song["artist_names"] = json.loads(song["artist_names"])
        fallback_artist = song["artist_hint"] or song["file_artist"]
        if not song["metadata_edited"] and not song["artist_names"] and fallback_artist:
            song["artist_names"] = [fallback_artist]
        song["artist"] = ", ".join(song["artist_names"]) or None
    return songs


def put_track(path, title, fingerprint, duration, *, source=None, file_artist=None, file_release=None):
    initialise()
    with closing(connect()) as con, con:
        track_id, edited = con.execute("""
            INSERT INTO tracks(path,title,fingerprint,duration,file_artist) VALUES(?,?,?,?,?)
            ON CONFLICT(path) DO UPDATE SET
                title=CASE WHEN metadata_edited THEN title ELSE excluded.title END,
                duration=excluded.duration, file_artist=excluded.file_artist,
                analysis=CASE WHEN fingerprint=excluded.fingerprint THEN analysis ELSE NULL END,
                preparation_error=NULL, fingerprint=excluded.fingerprint
            RETURNING id, metadata_edited
        """, (str(path), title, fingerprint, duration, file_artist)).fetchone()
        if source and source.get("youtube_id"):
            con.execute("""
                INSERT INTO track_sources(track_id,youtube_id,artist_hint) VALUES(?,?,?)
                ON CONFLICT(track_id) DO UPDATE SET youtube_id=excluded.youtube_id,
                  artist_hint=COALESCE(excluded.artist_hint,track_sources.artist_hint)
            """, (track_id, source["youtube_id"], source.get("artist_hint")))
        if not edited:
            metadata = source or {}
            release = metadata.get("release") or file_release
            if release and release.get("cover_path") and not release.get("id"):
                previous = con.execute("""
                    SELECT releases.title, release_date, musicbrainz_id
                    FROM tracks JOIN releases ON releases.id=tracks.release_id
                    WHERE tracks.id=?
                """, (track_id,)).fetchone()
                if previous and previous[0].casefold() == release["title"].casefold():
                    release = dict(release, title=previous[0], date=previous[1], id=previous[2])
                elif file_release and file_release["title"].casefold() == release["title"].casefold():
                    release = dict(release, date=file_release.get("date"))
            if release:
                release_id = store_release(con, release)
                con.execute("UPDATE tracks SET release_id=? WHERE id=?", (release_id, track_id))
            artists = metadata.get("artists") or ([{"name": file_artist}] if file_artist and not metadata.get("youtube_id") else [])
            if artists:
                store_credits(con, track_id, artists)
        return track_id


def store_release(con, release):
    if release.get("id"):
        return con.execute("""
            INSERT INTO releases(title,release_date,musicbrainz_id,cover_path) VALUES(?,?,?,?)
            ON CONFLICT(musicbrainz_id) DO UPDATE SET title=excluded.title,
              release_date=excluded.release_date,
              cover_path=COALESCE(excluded.cover_path,releases.cover_path)
            RETURNING id
        """, (release["title"], release.get("date"), release["id"], release.get("cover_path"))).fetchone()[0]

    title, date = release["title"], release.get("date")
    artist = release.get("artist")
    key = json.dumps([title.casefold(), date or "", artist.casefold()]) if artist else None
    return con.execute("""
        INSERT INTO releases(title,release_date,local_key,cover_path) VALUES(?,?,?,?)
        ON CONFLICT(local_key) DO UPDATE SET
          cover_path=COALESCE(excluded.cover_path,releases.cover_path)
        RETURNING id
    """, (title, date, key, release.get("cover_path"))).fetchone()[0]


def store_credits(con, track_id, artists):
    con.execute("DELETE FROM track_artists WHERE track_id=?", (track_id,))
    for position, artist in enumerate(artists):
        name = artist["name"]
        if artist.get("id"):
            artist_id = con.execute("""
                INSERT INTO artists(name,musicbrainz_id) VALUES(?,?)
                ON CONFLICT(musicbrainz_id) DO UPDATE SET name=excluded.name RETURNING id
            """, (name, artist["id"])).fetchone()[0]
        else:
            local = next(((ident,) for ident, existing in con.execute(
                "SELECT id,name FROM artists WHERE musicbrainz_id IS NULL"
            ) if existing.casefold() == name.casefold()), None)
            artist_id = (local or con.execute("INSERT INTO artists(name) VALUES(?) RETURNING id",
                                              (name,)).fetchone())[0]
        con.execute("INSERT INTO track_artists VALUES(?,?,?)", (track_id, artist_id, position))


def edit_track(track_id, title, artist_names, release_title, release_date):
    title = title.strip()
    if not title:
        raise ValueError("Enter a song title.")
    artist_names = [name.strip() for name in artist_names if name.strip()]
    release_title = release_title.strip()
    release_date = release_date.strip() or None
    if release_date and not release_title:
        raise ValueError("Enter an album or single name for the release date.")
    with closing(connect()) as con, con:
        con.execute("BEGIN IMMEDIATE")
        row = con.execute("""
            SELECT tracks.release_id, releases.title, releases.release_date
            FROM tracks LEFT JOIN releases ON releases.id=tracks.release_id WHERE tracks.id=?
        """, (track_id,)).fetchone()
        if not row:
            raise ValueError("This song is no longer in the library.")
        release_id, old_title, old_date = row
        if not release_title:
            release_id = None
        elif (release_title, release_date) != (old_title, old_date):
            release_id = store_release(con, {
                "title": release_title, "date": release_date,
                "artist": artist_names[0] if artist_names else None,
            })
        current = con.execute("""
            SELECT artists.name, artists.musicbrainz_id FROM track_artists
            JOIN artists ON artists.id=track_artists.artist_id WHERE track_id=? ORDER BY position
        """, (track_id,)).fetchall()
        credits = {name: provider_id for name, provider_id in current}
        if artist_names != [name for name, _ in current]:
            store_credits(con, track_id, [{"name": name, "id": credits.get(name)} for name in artist_names])
        con.execute("UPDATE tracks SET title=?, release_id=?, metadata_edited=1 WHERE id=?",
                    (title, release_id, track_id))


def set_favorite(track_id, favorite):
    with closing(connect()) as con, con:
        con.execute("UPDATE tracks SET favorite=? WHERE id=?", (int(favorite), track_id))


def delete_track(track_id):
    with closing(connect()) as con, con:
        con.execute("DELETE FROM tracks WHERE id=?", (track_id,))


def set_playlist_cover(playlist_id, cover):
    with closing(connect()) as con, con:
        con.execute("UPDATE playlists SET cover=? WHERE id=?", (cover, playlist_id))


def list_playlists():
    with closing(connect()) as con:
        return con.execute("SELECT id,name,cover FROM playlists ORDER BY name COLLATE NOCASE,id").fetchall()


def create_playlist(name, track_ids=()):
    name = name.strip()
    if not name:
        raise ValueError("Enter a playlist name.")
    with closing(connect()) as con, con:
        playlist_id = con.execute("INSERT INTO playlists(name) VALUES(?) RETURNING id", (name,)).fetchone()[0]
        con.executemany("INSERT INTO playlist_items VALUES(?,?,?)",
                        ((playlist_id, index, track_id) for index, track_id in enumerate(track_ids)))
        return playlist_id


def add_playlist_track(playlist_id, track_id):
    with closing(connect()) as con, con:
        con.execute("""
            INSERT INTO playlist_items(playlist_id,position,track_id)
            SELECT ?, COALESCE(MAX(position),-1)+1, ? FROM playlist_items WHERE playlist_id=?
            HAVING COUNT(CASE WHEN track_id=? THEN 1 END)=0
        """, (playlist_id, track_id, playlist_id, track_id))


def remove_playlist_item(playlist_id, position):
    with closing(connect()) as con, con:
        con.execute("DELETE FROM playlist_items WHERE playlist_id=? AND position=?", (playlist_id, position))


def playlist_items(playlist_id):
    with closing(connect()) as con:
        return con.execute("""
            SELECT position,track_id FROM playlist_items WHERE playlist_id=? ORDER BY position
        """, (playlist_id,)).fetchall()


def delete_playlist(playlist_id):
    with closing(connect()) as con, con:
        con.execute("DELETE FROM playlists WHERE id=?", (playlist_id,))


def track_analysis(track_id):
    with closing(connect()) as con:
        result = con.execute("SELECT analysis FROM tracks WHERE id=?", (track_id,)).fetchone()
    return result[0] if result else None


def save_analysis(track_id, result):
    with closing(connect()) as con, con:
        fingerprint = result.get('fingerprint')
        con.execute(
            """UPDATE tracks SET analysis=?, preparation_error=NULL
               WHERE id=? AND (? IS NULL OR fingerprint=?)""",
            (json.dumps(result, allow_nan=False), track_id, fingerprint, fingerprint),
        )


def save_preparation_error(track, error):
    with closing(connect()) as con, con:
        con.execute('UPDATE tracks SET preparation_error=? WHERE id=? AND fingerprint=?',
                    (error, track['id'], track['fingerprint']))
