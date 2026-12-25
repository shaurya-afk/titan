"""Session list (title, project, model). Messages live in the LangGraph checkpointer."""

import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path


class SessionStore:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self._run(
            "CREATE TABLE IF NOT EXISTS sessions ("
            "id TEXT PRIMARY KEY, project TEXT, title TEXT, model TEXT, updated REAL)"
        )

    def _run(self, sql: str, args: tuple = ()) -> list[tuple]:
        with closing(sqlite3.connect(self.db_path)) as connection, connection:
            return connection.execute(sql, args).fetchall()

    def new_id(self) -> str:
        return uuid.uuid4().hex[:8]

    def save(self, session_id: str, project: str, title: str, model: str) -> None:
        """Insert, or update model and time. The first title is kept."""
        self._run(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(id) DO UPDATE SET model = excluded.model, updated = excluded.updated",
            (session_id, project, title[:60], model, time.time()),
        )

    def recent(self, project: str, limit: int = 20) -> list[tuple]:
        return self._run(
            "SELECT id, title, model, updated FROM sessions "
            "WHERE project = ? ORDER BY updated DESC LIMIT ?",
            (project, limit),
        )

    def exists(self, session_id: str, project: str) -> bool:
        return bool(self._run(
            "SELECT 1 FROM sessions WHERE id = ? AND project = ?",
            (session_id, project),
        ))
