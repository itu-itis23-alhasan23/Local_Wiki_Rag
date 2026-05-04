"""SQLite-backed response cache.

Key = sha256(normalized_query + model + top_k). Hits return the stored
answer + sources verbatim and bypass retrieval + LLM.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Optional

from . import config


_DDL = """
CREATE TABLE IF NOT EXISTS query_cache (
    key        TEXT PRIMARY KEY,
    answer     TEXT NOT NULL,
    sources    TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def _connect(path: Optional[Path] = None) -> sqlite3.Connection:
    p = Path(path) if path else config.SQLITE_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    conn.execute(_DDL)
    return conn


def _normalize(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower())


def cache_key(query: str, model: str, top_k: int) -> str:
    payload = f"{_normalize(query)}|{model}|{top_k}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached(key: str, path: Optional[Path] = None) -> Optional[dict]:
    conn = _connect(path)
    try:
        row = conn.execute(
            "SELECT answer, sources FROM query_cache WHERE key = ?", (key,)
        ).fetchone()
        if not row:
            return None
        return {"answer": row[0], "sources": json.loads(row[1])}
    finally:
        conn.close()


def set_cached(key: str, answer: str, sources: list,
               path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO query_cache (key, answer, sources, created_at) "
            "VALUES (?, ?, ?, ?)",
            (key, answer, json.dumps(sources), time.time()),
        )
        conn.commit()
    finally:
        conn.close()


def clear(path: Optional[Path] = None) -> None:
    conn = _connect(path)
    try:
        conn.execute("DELETE FROM query_cache")
        conn.commit()
    finally:
        conn.close()
