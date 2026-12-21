"""Transactional migrations for the autoscale ledger."""

import re
import sqlite3
from pathlib import Path

MIGRATIONS = Path(__file__).parent


def _execute_script(connection: sqlite3.Connection, path: Path) -> None:
    script = path.read_text(encoding="utf-8")
    # sqlite3.executescript would commit the transaction holding our writer lock.
    start = 0
    for match in re.finditer(";", script):
        statement = script[start : match.end()]
        if sqlite3.complete_statement(statement):
            connection.execute(statement)
            start = match.end()
    if script[start:].strip():
        connection.execute(script[start:])


def migrate(connection: sqlite3.Connection, target: int | None = None) -> None:
    """Move to an applied migration count. Default startup only upgrades."""
    steps = sorted(path for path in MIGRATIONS.glob("[0-9]*") if path.is_dir())
    for index, step in enumerate(steps):
        if not step.name.startswith(f"{index:04d}-"):
            raise ValueError(f"Expected migration {index:04d}, found {step.name}")
        for name in ("up.sqlite", "down.sqlite"):
            if not (step / name).is_file():
                raise FileNotFoundError(step / name)

    with connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute("PRAGMA user_version").fetchone()[0]
        if not 0 <= current <= len(steps):
            raise ValueError(f"Unsupported ledger version {current}")
        if target is None:
            target = len(steps)
        if not 0 <= target <= len(steps):
            raise ValueError(f"Invalid migration target {target}")

        if current == target:
            return
        for step in steps[current:target]:
            _execute_script(connection, step / "up.sqlite")
        for step in reversed(steps[target:current]):
            _execute_script(connection, step / "down.sqlite")
        connection.execute(f"PRAGMA user_version = {target}")
