"""Small SQLite catalogue. Connections are always closed, including on Windows."""
from contextlib import closing
from pathlib import Path
import json
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CACHE = DATA / 'cache'
OUTPUT = ROOT / 'output'
DB = DATA / 'music.db'


def initialise():
    for folder in (DATA, CACHE, OUTPUT):
        folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as con, con:
        con.executescript('''
            CREATE TABLE IF NOT EXISTS tracks (
                id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL, fingerprint TEXT NOT NULL,
                duration REAL NOT NULL, analysis TEXT
            );
            CREATE TABLE IF NOT EXISTS queue (position INTEGER PRIMARY KEY, track_id INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS pair_settings (a_id INTEGER, b_id INTEGER, settings TEXT NOT NULL,
                PRIMARY KEY(a_id,b_id));
            CREATE TABLE IF NOT EXISTS ratings (
                id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP,
                pair TEXT NOT NULL, mode TEXT NOT NULL,
                score INTEGER NOT NULL CHECK(score BETWEEN 1 AND 5), note TEXT
            );
        ''')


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
            fingerprint=excluded.fingerprint''', (str(path), title, fingerprint, duration))
        return con.execute('SELECT id FROM tracks WHERE path=?', (str(path),)).fetchone()[0]


def save_analysis(track_id, result):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute('UPDATE tracks SET analysis=? WHERE id=?',
                    (json.dumps(result, allow_nan=False), track_id))


def rate(pair, mode, score, note):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute('INSERT INTO ratings(pair,mode,score,note) VALUES(?,?,?,?)',
                    (pair, mode, score, note))


def save_queue(ids):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute('DELETE FROM queue')
        con.executemany('INSERT INTO queue VALUES(?,?)',enumerate(ids))


def load_queue():
    with closing(sqlite3.connect(DB)) as con:
        return [r[0] for r in con.execute('SELECT track_id FROM queue ORDER BY position')]


def save_pair(a_id,b_id,settings):
    with closing(sqlite3.connect(DB)) as con, con:
        con.execute('INSERT OR REPLACE INTO pair_settings VALUES(?,?,?)',
                    (a_id,b_id,json.dumps(settings,allow_nan=False)))


def load_pair(a_id,b_id):
    with closing(sqlite3.connect(DB)) as con:
        row=con.execute('SELECT settings FROM pair_settings WHERE a_id=? AND b_id=?',(a_id,b_id)).fetchone()
        return json.loads(row[0]) if row else {}
