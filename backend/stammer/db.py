"""SQLite storage for the profile, sessions, events and labelled clips."""
from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterable

from .config import DB_PATH

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS sessions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kind TEXT NOT NULL,                 -- therapy | roleplay | practice | baseline
  created_at TEXT NOT NULL,
  ended_at TEXT,
  language TEXT,
  technique TEXT,
  persona TEXT,
  difficulty INTEGER,
  plan_json TEXT,
  summary_json TEXT,
  stopped_early INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS recordings (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  session_id INTEGER REFERENCES sessions(id),
  kind TEXT NOT NULL,                 -- reading | speech | free_talk | therapy_item | roleplay_turn | baseline_* | upload
  title TEXT,
  prompt_text TEXT,                   -- text the user was asked to read, if any
  language TEXT,                      -- en | ur | pothwari
  situation TEXT, listener TEXT, topic TEXT, emotion TEXT,
  technique TEXT,
  duration REAL, speech_seconds REAL, syllables INTEGER,
  status TEXT NOT NULL,               -- queued | processing | done | error
  stage TEXT,
  error TEXT,
  audio_path TEXT,                    -- full recording; deleted after analysis unless saved
  metrics_json TEXT,
  transcript_json TEXT,
  feedback_json TEXT,
  detector_version TEXT,
  speaker_check TEXT
);

CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  recording_id INTEGER NOT NULL REFERENCES recordings(id) ON DELETE CASCADE,
  start REAL NOT NULL, end REAL NOT NULL,
  label TEXT NOT NULL,
  prob REAL,
  word TEXT, sound TEXT, word_position TEXT,
  source TEXT NOT NULL DEFAULT 'model',  -- model | user
  status TEXT NOT NULL DEFAULT 'active', -- active | rejected
  clip_id INTEGER
);

CREATE TABLE IF NOT EXISTS clips (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  recording_id INTEGER,
  start REAL, end REAL,
  path TEXT NOT NULL,
  language TEXT,
  model_probs_json TEXT,
  labels_json TEXT,                  -- {"block":0/1,...}; NULL until labelled
  source TEXT,                       -- correction | confirm | auto_confident | window
  uncertainty REAL,
  asked_at TEXT,
  holdout INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS self_reports (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  session_id INTEGER,
  recording_id INTEGER,
  kind TEXT NOT NULL,                -- checkin | reflection
  mood TEXT, tension INTEGER,
  avoided_words TEXT, swapped_words TEXT, note TEXT
);

CREATE TABLE IF NOT EXISTS roleplay_turns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id INTEGER NOT NULL REFERENCES sessions(id),
  idx INTEGER NOT NULL,
  role TEXT NOT NULL,                -- user | ai | coach
  text TEXT,
  recording_id INTEGER,
  audio_path TEXT,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  kind TEXT NOT NULL,                -- personal
  path TEXT NOT NULL,
  metrics_json TEXT,
  n_user_clips INTEGER,
  active INTEGER DEFAULT 0,
  note TEXT
);

CREATE TABLE IF NOT EXISTS profile_snapshots (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at TEXT NOT NULL,
  profile_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_rec ON events(recording_id);
CREATE INDEX IF NOT EXISTS idx_rec_created ON recordings(created_at);
CREATE INDEX IF NOT EXISTS idx_clips_labels ON clips(labels_json);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    con.execute("PRAGMA journal_mode=WAL")
    return con


@contextmanager
def tx():
    with _lock:
        con = _connect()
        try:
            yield con
            con.commit()
        finally:
            con.close()


def init() -> None:
    with tx() as con:
        con.executescript(SCHEMA)


def q(sql: str, params: Iterable[Any] = ()) -> list[dict]:
    with tx() as con:
        return [dict(r) for r in con.execute(sql, tuple(params)).fetchall()]


def one(sql: str, params: Iterable[Any] = ()) -> dict | None:
    rows = q(sql, params)
    return rows[0] if rows else None


def ex(sql: str, params: Iterable[Any] = ()) -> int:
    with tx() as con:
        cur = con.execute(sql, tuple(params))
        return cur.lastrowid


def insert(table: str, data: dict) -> int:
    cols = ", ".join(data)
    qs = ", ".join("?" for _ in data)
    return ex(f"INSERT INTO {table} ({cols}) VALUES ({qs})", list(data.values()))


def update(table: str, row_id: int, data: dict) -> None:
    if not data:
        return
    sets = ", ".join(f"{k}=?" for k in data)
    ex(f"UPDATE {table} SET {sets} WHERE id=?", [*data.values(), row_id])


def jget(row: dict | None, key: str, default: Any = None) -> Any:
    if not row or row.get(key) in (None, ""):
        return default
    return json.loads(row[key])


def jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def get_setting(key: str, default: Any = None) -> Any:
    r = one("SELECT value FROM settings WHERE key=?", (key,))
    return json.loads(r["value"]) if r else default


def set_setting(key: str, value: Any) -> None:
    ex("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
       (key, jdump(value)))
