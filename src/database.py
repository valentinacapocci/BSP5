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


def initialise():
    for folder in (DATA, CACHE, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as con, con:
        columns = {row[1] for row in con.execute('PRAGMA table_info(tracks)')}
        if 'preparation_error' in columns and not obsolete_tables(con):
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


def tracks():
    initialise()
    with closing(sqlite3.connect(DB)) as con:
        con.row_factory = sqlite3.Row
        return [dict(row) for row in con.execute('SELECT * FROM tracks ORDER BY id')]


def put_track(path, title, fingerprint, duration):
    initialise()
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute('''INSERT INTO tracks(path,title,fingerprint,duration) VALUES(?,?,?,?)
            ON CONFLICT(path) DO UPDATE SET title=excluded.title,
            duration=excluded.duration,
            analysis=CASE WHEN fingerprint=excluded.fingerprint THEN analysis ELSE NULL END,
            preparation_error=NULL, fingerprint=excluded.fingerprint''', (str(path), title, fingerprint, duration))
        return con.execute('SELECT id FROM tracks WHERE path=?', (str(path),)).fetchone()[0]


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
