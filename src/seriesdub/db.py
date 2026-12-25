"""Queue, events and exceptions in SQLite: what the TUI reads.

state.json stays the record of finished work. Losing this database loses history and
resolved marks, not results.
"""

import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path

from .models import Flag

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    series TEXT NOT NULL,
    episode TEXT NOT NULL,
    status TEXT NOT NULL,            -- pending | running | done | attention | failed
    current_pass TEXT NOT NULL DEFAULT '',
    progress REAL NOT NULL DEFAULT 0, -- of the current pass, 0..1
    message TEXT NOT NULL DEFAULT '',
    updated_at REAL NOT NULL,
    PRIMARY KEY (series, episode)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    series TEXT NOT NULL,
    episode TEXT NOT NULL,
    pass TEXT NOT NULL,
    message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS exceptions (
    id INTEGER PRIMARY KEY,
    at REAL NOT NULL,
    series TEXT NOT NULL,
    episode TEXT NOT NULL,
    pass TEXT NOT NULL,
    kind TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    at_s REAL,
    resolved INTEGER NOT NULL DEFAULT 0,
    UNIQUE (series, episode, pass, kind, message)
);
"""


class JobDB:
    """Open one per thread. WAL lets the TUI read while the orchestrator writes."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._c = sqlite3.connect(path, timeout=30, isolation_level=None)
        self._c.row_factory = sqlite3.Row
        self._c.execute("PRAGMA journal_mode=WAL")
        self._c.executescript(_SCHEMA)

    def close(self) -> None:
        self._c.close()

    def set_job(
        self,
        series: str,
        episode: str,
        status: str,
        current_pass: str = "",
        progress: float = 0.0,
        message: str = "",
    ) -> None:
        self._c.execute(
            "INSERT INTO jobs VALUES (?,?,?,?,?,?,?) ON CONFLICT (series, episode) DO UPDATE SET "
            "status=excluded.status, current_pass=excluded.current_pass, "
            "progress=excluded.progress, message=excluded.message, updated_at=excluded.updated_at",
            (series, episode, status, current_pass, progress, message, time.time()),
        )

    def jobs(self, series: str | None = None) -> list[sqlite3.Row]:
        return self._c.execute(
            "SELECT * FROM jobs WHERE ?1 IS NULL OR series = ?1 ORDER BY series, episode",
            (series,),
        ).fetchall()

    def add_event(self, series: str, episode: str, pass_name: str, message: str) -> None:
        self._c.execute(
            "INSERT INTO events (at, series, episode, pass, message) VALUES (?,?,?,?,?)",
            (time.time(), series, episode, pass_name, message),
        )

    def events(self, limit: int = 100) -> list[sqlite3.Row]:
        rows = self._c.execute("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))
        return rows.fetchall()[::-1]

    def replace_flags(
        self, series: str, episode: str, pass_name: str, flags: Iterable[Flag]
    ) -> None:
        """Make this pass's exceptions exactly `flags`; one already resolved stays resolved."""
        flags = list(flags)
        key = (series, episode, pass_name)
        self._c.execute("BEGIN IMMEDIATE")
        try:
            keep = {(f.kind, f.message) for f in flags}
            for row in self._c.execute(
                "SELECT id, kind, message FROM exceptions WHERE series=? AND episode=? AND pass=?",
                key,
            ).fetchall():
                if (row["kind"], row["message"]) not in keep:
                    self._c.execute("DELETE FROM exceptions WHERE id=?", (row["id"],))
            self._c.executemany(
                "INSERT INTO exceptions "
                "(at, series, episode, pass, kind, severity, message, at_s) "
                "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO UPDATE "
                "SET severity=excluded.severity, at_s=excluded.at_s",
                [(time.time(), *key, f.kind, f.severity, f.message, f.at_s) for f in flags],
            )
            self._c.execute("COMMIT")
        except BaseException:
            self._c.execute("ROLLBACK")
            raise

    def exceptions(self, include_resolved: bool = False) -> list[sqlite3.Row]:
        return self._c.execute(
            "SELECT * FROM exceptions WHERE resolved = 0 OR ? ORDER BY id", (include_resolved,)
        ).fetchall()

    def needs_attention(self, series: str, episode: str) -> bool:
        row = self._c.execute(
            "SELECT 1 FROM exceptions WHERE series=? AND episode=? AND resolved=0 "
            "AND severity != 'info' LIMIT 1",
            (series, episode),
        ).fetchone()
        return row is not None

    def resolve(self, exception_id: int) -> bool:
        """Mark as seen. The episode's job turns to done when this was the last open one."""
        row = self._c.execute(
            "UPDATE exceptions SET resolved=1 WHERE id=? RETURNING series, episode",
            (exception_id,),
        ).fetchone()
        if row is None:
            return False
        if not self.needs_attention(*row):
            self._c.execute(
                "UPDATE jobs SET status='done' WHERE series=? AND episode=? AND status='attention'",
                tuple(row),
            )
        return True
