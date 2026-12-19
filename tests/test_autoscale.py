"""Autoscale startup and migration recovery."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from typer.testing import CliRunner

from contrib.autoscale.migrations import runner
from contrib.autoscale.cli.app import app


def test_daemon_preserves_ledger_on_restart(tmp_path: Path) -> None:
    database = tmp_path / "state" / "ledger.sqlite"
    args = ["daemon", "--once", "--database", str(database)]
    runner = CliRunner()
    assert runner.invoke(app, args).exit_code == 0
    with closing(sqlite3.connect(database)) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()
        assert version[0] >= 1
        assert runner.invoke(app, args).exit_code == 0
        assert connection.execute("PRAGMA user_version").fetchone() == version
        connection.execute("PRAGMA user_version = 9999")
        assert runner.invoke(app, args).exit_code != 0
        assert connection.execute("PRAGMA user_version").fetchone() == (9999,)


def test_migration_failure_retry_and_reverse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = tmp_path / "0000-test"
    initial.mkdir()
    (initial / "up.sqlite").write_text("CREATE TABLE sample (value TEXT);")
    (initial / "down.sqlite").write_text("DROP TABLE sample;")
    monkeypatch.setattr(runner, "MIGRATIONS", tmp_path)
    step = tmp_path / "0001-test"
    step.mkdir()
    up = step / "up.sqlite"
    insert = "INSERT INTO sample VALUES ('a;b');"
    up.write_text(insert + " SELECT * FROM missing;")
    (step / "down.sqlite").write_text("DELETE FROM sample;")

    with closing(sqlite3.connect(":memory:")) as connection:
        with pytest.raises(sqlite3.OperationalError, match="missing"):
            runner.migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        assert connection.execute("SELECT name FROM sqlite_master").fetchall() == []

        up.write_text(insert)
        runner.migrate(connection)
        assert connection.execute("SELECT value FROM sample").fetchall() == [("a;b",)]
        runner.migrate(connection, target=0)
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        assert connection.execute("SELECT name FROM sqlite_master").fetchall() == []
