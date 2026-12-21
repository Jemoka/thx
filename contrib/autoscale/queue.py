"""SQLite action submissions and their scheduling metadata."""

from contextlib import nullcontext
import sqlite3
import time

from contrib.autoscale.action.base import Action


class ActionQueue:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection

    def enqueue(
        self, action: Action, *, schedule: str | None = None, delay: float = 0
    ) -> int:
        """Named schedules survive restart. Anonymous submissions are independent."""
        now = time.time()
        with nullcontext() if self.connection.in_transaction else self.connection:
            row = self.connection.execute(
                """INSERT INTO actions (action, schedule, created_at, available_at)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(schedule) DO UPDATE SET action = excluded.action
                   RETURNING id""",
                (action.model_dump_json(), schedule, now, now + delay),
            ).fetchone()
        return int(row[0])

    def recover(self) -> None:
        """Replay interrupted actions with the original instructions."""
        with self.connection:
            self.connection.execute(
                """UPDATE actions SET started_at = NULL
                   WHERE started_at IS NOT NULL AND finished_at IS NULL
                     AND json_extract(action, '$.type') IN ('status', 'provision', 'submit', 'execute', 'monitor', 'stop')"""
            )

    def claim(self) -> tuple[int, str] | None:
        """Commit the oldest eligible claim before any external I/O."""
        now = time.time()
        with self.connection:
            row = self.connection.execute(
                """UPDATE actions SET started_at = ?, attempts = attempts + 1
                   WHERE id = (
                       SELECT id FROM actions
                       WHERE started_at IS NULL AND finished_at IS NULL AND available_at <= ?
                       ORDER BY available_at, id LIMIT 1
                   ) RETURNING id, action""",
                (now, now),
            ).fetchone()
        return None if row is None else (row[0], row[1])

    def finish(
        self, row_id: int, backoff: float | None, error: str | None = None
    ) -> None:
        """Keep completed one-shots and reuse recurring rows, including on poll errors."""
        now = time.time()
        if backoff is None:
            self.connection.execute(
                "UPDATE actions SET finished_at = ?, error = ? WHERE id = ?",
                (now, error, row_id),
            )
        else:
            self.connection.execute(
                """UPDATE actions SET started_at = NULL, available_at = ?, error = ?
                   WHERE id = ?""",
                (now + backoff, error, row_id),
            )
