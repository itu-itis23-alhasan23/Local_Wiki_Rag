"""SQLite-backed multi-turn chat history, keyed by session_id."""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from . import config


_DDL = """
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    sources_json TEXT,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session_idx ON messages(session_id, id);
"""


@dataclass
class Message:
    role: str
    content: str
    sources_json: Optional[str] = None


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = Path(path) if path else config.SQLITE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    conn.executescript(_DDL)
    return conn


def append(session_id: str, role: str, content: str,
           sources_json: Optional[str] = None,
           path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, sources_json, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, role, content, sources_json, time.time()),
        )
        conn.commit()
    finally:
        conn.close()


def recent(session_id: str, n: int = 3,
           path: Optional[Path] = None) -> List[Message]:
    """Return up to ``n`` user/assistant *pairs* in chronological order."""
    conn = _connect(path)
    try:
        rows = conn.execute(
            "SELECT role, content, sources_json FROM messages "
            "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, n * 2),
        ).fetchall()
    finally:
        conn.close()
    rows.reverse()
    return [Message(role=r[0], content=r[1], sources_json=r[2]) for r in rows]


def last_user_message(session_id: str,
                      path: Optional[Path] = None) -> Optional[str]:
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT content FROM messages WHERE session_id = ? AND role = 'user' "
            "ORDER BY id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


def clear(session_id: Optional[str] = None,
          path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        if session_id is None:
            conn.execute("DELETE FROM messages")
        else:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        conn.commit()
    finally:
        conn.close()
