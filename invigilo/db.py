"""SQLite storage. Times are Unix timestamps in seconds."""
import sqlite3
from contextlib import contextmanager

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, name TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'proctor', 'candidate')),
    password TEXT NOT NULL, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS logins (
    token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
    expires_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS exams (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, instructions TEXT NOT NULL DEFAULT '',
    duration_min INTEGER NOT NULL, opens_at REAL, closes_at REAL,
    published INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY, exam_id INTEGER NOT NULL REFERENCES exams ON DELETE CASCADE,
    position INTEGER NOT NULL, kind TEXT NOT NULL CHECK (kind IN ('choice', 'text')),
    prompt TEXT NOT NULL, options TEXT NOT NULL DEFAULT '[]', correct INTEGER,
    points REAL NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS enrolments (
    exam_id INTEGER NOT NULL REFERENCES exams ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users ON DELETE CASCADE,
    PRIMARY KEY (exam_id, user_id));
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY, exam_id INTEGER NOT NULL REFERENCES exams,
    user_id INTEGER NOT NULL REFERENCES users,
    status TEXT NOT NULL DEFAULT 'ready'
        CHECK (status IN ('ready', 'active', 'submitted', 'terminated')),
    consent_at REAL NOT NULL, started_at REAL, deadline REAL, ended_at REAL, end_reason TEXT,
    outcome TEXT, review_note TEXT, reviewed_by INTEGER REFERENCES users, reviewed_at REAL,
    UNIQUE (exam_id, user_id));
CREATE TABLE IF NOT EXISTS answers (
    attempt_id INTEGER NOT NULL REFERENCES attempts ON DELETE CASCADE,
    question_id INTEGER NOT NULL REFERENCES questions ON DELETE CASCADE,
    value TEXT NOT NULL, points REAL, saved_at REAL NOT NULL,
    PRIMARY KEY (attempt_id, question_id));
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, attempt_id INTEGER NOT NULL REFERENCES attempts ON DELETE CASCADE,
    kind TEXT NOT NULL, start REAL NOT NULL, end REAL,
    snapshot TEXT, clip TEXT, decision TEXT, note TEXT,
    decided_by INTEGER REFERENCES users, decided_at REAL);
CREATE INDEX IF NOT EXISTS events_attempt ON events (attempt_id, start);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, attempt_id INTEGER NOT NULL REFERENCES attempts ON DELETE CASCADE,
    sender_id INTEGER NOT NULL REFERENCES users, body TEXT NOT NULL, created_at REAL NOT NULL);
"""


class Database:
    def __init__(self, path):
        self.path = str(path)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode = WAL')
            db.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        """One transaction: commits if the block succeeds and rolls back if it raises."""
        conn = sqlite3.connect(self.path, timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute('PRAGMA foreign_keys = ON')
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def one(self, sql, *args):
        with self.connect() as db:
            row = db.execute(sql, args).fetchone()
        return dict(row) if row else None

    def all(self, sql, *args):
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql, args)]

    def run(self, sql, *args):
        """Execute one write. Returns (last inserted id, number of rows changed)."""
        with self.connect() as db:
            cur = db.execute(sql, args)
            return cur.lastrowid, cur.rowcount
