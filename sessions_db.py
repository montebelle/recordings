"""SQLite persistence layer for chat sessions and messages."""

from __future__ import annotations

import os
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

_state_dir = Path(os.environ.get("RECORDINGS_STATE_DIR", Path(__file__).parent))
DB_PATH = _state_dir / "sessions.db"

_conn: sqlite3.Connection | None = None
_lock = Lock()


def _get_conn() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        _conn.execute("PRAGMA journal_mode=WAL")
        _conn.execute("PRAGMA foreign_keys=ON")
        _conn.row_factory = sqlite3.Row
        _init_tables(_conn)
    return _conn


def _init_tables(conn: sqlite3.Connection) -> None:
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          TEXT PRIMARY KEY,
            title       TEXT NOT NULL,
            model       TEXT,
            temperature REAL DEFAULT 0.3,
            top_k       INTEGER DEFAULT 7,
            think       INTEGER DEFAULT 0,
            summary     TEXT,
            tokens      INTEGER DEFAULT 0,
            created_at  TEXT NOT NULL,
            updated_at  TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS messages (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
            role       TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
            content    TEXT NOT NULL,
            created_at TEXT NOT NULL,
            ordinal    INTEGER NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_messages_session
            ON messages(session_id, ordinal);
    """)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _row_to_dict(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    return dict(row)


# ---------------------------------------------------------------------------
# Sessions CRUD
# ---------------------------------------------------------------------------

def create_session(
    title: str = "New Chat",
    model: str | None = None,
    temperature: float = 0.3,
    top_k: int = 7,
    think: bool = False,
) -> dict:
    conn = _get_conn()
    sid = uuid.uuid4().hex
    now = _now()
    with _lock:
        conn.execute(
            """INSERT INTO sessions (id, title, model, temperature, top_k, think, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (sid, title, model, temperature, top_k, int(think), now, now),
        )
        conn.commit()
    return {
        "id": sid, "title": title, "model": model,
        "temperature": temperature, "top_k": top_k,
        "think": bool(think), "summary": None, "tokens": 0,
        "created_at": now, "updated_at": now,
    }


def get_session(session_id: str) -> dict | None:
    conn = _get_conn()
    row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        return None
    d = dict(row)
    d["think"] = bool(d["think"])
    return d


def list_sessions(limit: int = 50, offset: int = 0) -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        """SELECT s.*, COUNT(m.id) AS message_count
           FROM sessions s
           LEFT JOIN messages m ON m.session_id = s.id
           GROUP BY s.id
           ORDER BY s.updated_at DESC
           LIMIT ? OFFSET ?""",
        (limit, offset),
    ).fetchall()
    result = []
    for row in rows:
        d = dict(row)
        d["think"] = bool(d["think"])
        result.append(d)
    return result


def update_session(session_id: str, **fields) -> dict | None:
    if not fields:
        return get_session(session_id)
    conn = _get_conn()
    # Convert bool think to int
    if "think" in fields:
        fields["think"] = int(fields["think"])
    fields["updated_at"] = _now()
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [session_id]
    with _lock:
        cur = conn.execute(
            f"UPDATE sessions SET {set_clause} WHERE id = ?", values,
        )
        conn.commit()
    if cur.rowcount == 0:
        return None
    return get_session(session_id)


def delete_session(session_id: str) -> bool:
    conn = _get_conn()
    with _lock:
        cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
    return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Messages CRUD
# ---------------------------------------------------------------------------

def add_message(session_id: str, role: str, content: str) -> dict:
    conn = _get_conn()
    now = _now()
    with _lock:
        row = conn.execute(
            "SELECT COALESCE(MAX(ordinal), -1) + 1 AS next_ord FROM messages WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        ordinal = row["next_ord"]
        conn.execute(
            """INSERT INTO messages (session_id, role, content, created_at, ordinal)
               VALUES (?, ?, ?, ?, ?)""",
            (session_id, role, content, now, ordinal),
        )
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id),
        )
        conn.commit()
    return {
        "session_id": session_id, "role": role, "content": content,
        "created_at": now, "ordinal": ordinal,
    }


def get_messages(session_id: str) -> list[dict]:
    conn = _get_conn()
    rows = conn.execute(
        "SELECT * FROM messages WHERE session_id = ? ORDER BY ordinal ASC",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def replace_messages_after_compact(
    session_id: str,
    messages: list[dict],
    summary: str,
    tokens: int = 0,
) -> None:
    """Replace all messages for a session with the compacted set."""
    conn = _get_conn()
    now = _now()
    with _lock:
        conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
        for i, msg in enumerate(messages):
            conn.execute(
                """INSERT INTO messages (session_id, role, content, created_at, ordinal)
                   VALUES (?, ?, ?, ?, ?)""",
                (session_id, msg["role"], msg["content"], now, i),
            )
        conn.execute(
            "UPDATE sessions SET summary = ?, tokens = ?, updated_at = ? WHERE id = ?",
            (summary, tokens, now, session_id),
        )
        conn.commit()
