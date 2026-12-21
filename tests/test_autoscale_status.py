"""Read-only CLI views of queued requests, resources and jobs."""

from contextlib import closing
import json
import sqlite3

import pytest
from typer.testing import CliRunner

from contrib.autoscale.cli.app import app
from contrib.autoscale.migrations.runner import migrate


def status(path, *args):
    return CliRunner().invoke(app, ["status", *args, "--database", str(path)])


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "status #1.sqlite"
    with closing(sqlite3.connect(path)) as db:
        migrate(db)
        provider = dict(name="training", project="demo", zone="us-east5-a", start_policy="spot")
        request = dict(type="provision", allocation_id="train-01", provider=provider,
                       count=4, chip={"name": "tpu-v6e"}, single_use=True)
        handle = dict(request, zone=provider["zone"], project="demo", vm_count=1)
        dispatch = dict(name="pretrain", group="trial", project="research", nonce="abc123",
                        job={"private": "do-not-display"})
        pending = dict(type="submit", allocation_id="train-02", storage="cache",
                       dispatch=dict(dispatch, nonce="def456"))
        with db:
            db.execute("INSERT INTO resources VALUES ('tpu', 'train-01', ?, 'terminating')",
                       (json.dumps(handle),))
            db.execute("""INSERT INTO jobs (allocation_id, storage, dispatch, state, started_at,
                          preemptions, attempt_log_dir, error) VALUES ('train-01','shared',?,
                          'failed',100,2,'/mnt/logs/current','[worker] exit code 7')""",
                       (json.dumps(dispatch),))
            db.executemany("""INSERT INTO actions (action, created_at, available_at, finished_at, error)
                              VALUES (?, 100, 100, ?, ?)""", [
                (json.dumps(request), 101, None),
                (json.dumps(dict(request, allocation_id="train-02")), None, None),
                (json.dumps(dict(request, allocation_id="denied")), 102, "quota exhausted"),
                (json.dumps(pending), None, None),
                (json.dumps(dict(pending, dispatch=dict(dispatch, name="blocked"))), 104, "no capacity"),
            ])
    return path


def test_status_overview(ledger):
    before = ledger.read_bytes()
    result = status(ledger)
    assert result.exit_code == 0, result.output
    for word in ["Allocations · 3", "Runs · 3", "terminating", "failed", "rejected",
                 "queued", "train-01", "pretrain", "4 × tpu-v6e", "us-east5-a"]:
        assert word in result.stdout
    assert "do-not-display" not in result.stdout
    assert ledger.read_bytes() == before


def test_status_drill_down(ledger):
    result = status(ledger, "allocation", "train-01")
    assert result.exit_code == 0, result.output
    assert "training" in result.stdout and "spot" in result.stdout
    assert "abc123" in result.stdout and "def456" not in result.stdout
    assert "quota exhausted" in status(ledger, "allocation", "denied").stdout
    assert "no capacity" in status(ledger, "run", "blocked").stdout
    result = status(ledger, "run", "pretrain", "--nonce", "abc123")
    assert result.exit_code == 0, result.output
    for word in ["[worker] exit code 7", "research", "trial", "shared", "/mnt/logs/current"]:
        assert word in result.stdout
    assert "do-not-display" not in result.stdout and "def456" not in result.stdout
    filtered = status(ledger, "run", "-a", "train-02")
    assert "train-01" not in filtered.stdout and "train-02" in filtered.stdout
    assert "Runs · 2" in filtered.stdout
    assert status(ledger, "allocation", "missing").exit_code == 2


def test_status_empty_and_missing(tmp_path):
    path = tmp_path / "ledger.sqlite"
    assert status(path).exit_code == 2
    assert not path.exists()
    with closing(sqlite3.connect(path)) as db:
        migrate(db)
    assert "No allocations" in status(path).stdout
    assert "No runs" in status(path).stdout


def test_watch_refreshes_read_only_snapshot(ledger, monkeypatch):
    from unittest.mock import Mock

    from contrib.autoscale.cli import status as command

    def refresh(seconds):
        assert seconds == 2
        if sleep.call_count > 1:
            raise KeyboardInterrupt
        with closing(sqlite3.connect(ledger)) as db, db:
            db.execute("UPDATE resources SET state = 'ended'")

    sleep = Mock(side_effect=refresh)
    monkeypatch.setattr(command, "time", Mock(sleep=sleep))
    result = status(ledger, "allocation", "train-01", "-w")
    assert result.exit_code == 0, result.output
    assert "ended" in result.stdout
    assert sleep.call_count == 2


def test_status_real_request_before_daemon_start(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("""compute:
  training:
    type: tpu
    project: demo
    zone: us-east5-a
    chip: tpu-v6e
    topologies: [2x2]
    start_policy: spot
""")
    path = tmp_path / "ledger.sqlite"
    result = CliRunner().invoke(app, ["provision", "train-01", "training", "tpu-v6e", "4",
                                      "--single-use", "--config", str(config), "--database", str(path)])
    assert result.exit_code == 0, result.output
    view = status(path, "allocation", "train-01")
    assert view.exit_code == 0, view.output
    for word in ("queued", "training", "spot", "4 × tpu-v6e", "once", "No runs"):
        assert word in view.stdout


def test_status_hides_completed_history_except_named_views(ledger):
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE resources SET state = 'ended'")
        db.execute("UPDATE jobs SET state = 'done', error = NULL")
    view = status(ledger)
    assert view.exit_code == 0, view.output
    assert "train-01" not in view.stdout and "done" not in view.stdout
    assert "rejected" in view.stdout
    assert "ended" in status(ledger, "--all").stdout
    assert "done" in status(ledger, "run", "--all").stdout
    assert "done" in status(ledger, "run", "pretrain").stdout
    assert "ended" in status(ledger, "alloc", "train-01").stdout
    assert "done" in status(ledger, "alloc", "train-01").stdout
    assert status(ledger, "alloc").stdout == status(ledger, "allocation").stdout


def delete(path, *args):
    return CliRunner().invoke(app, ["delete", *args, "--database", str(path)])


def test_delete_finished_and_rejected_records(ledger):
    assert delete(ledger, "run", "pretrain").exit_code == 2
    assert delete(ledger, "alloc", "train-01").exit_code == 0
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE resources SET state = 'ended'")
    assert delete(ledger, "alloc", "train-01").exit_code == 2
    result = delete(ledger, "run", "pretrain", "--nonce", "abc123")
    assert result.exit_code == 0, result.output
    assert "def456" in status(ledger, "run", "pretrain").stdout
    assert delete(ledger, "alloc", "train-01").exit_code == 0
    assert delete(ledger, "alloc", "train-01").exit_code == 2
    assert delete(ledger, "allocation", "denied").exit_code == 0
    assert delete(ledger, "run", "blocked").exit_code == 0
    result = status(ledger, "--all")
    assert "rejected" not in result.stdout and "train-01" not in result.stdout
    assert "train-02" in result.stdout


def test_delete_done_preserves_live_compute_and_other_runs(ledger):
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE resources SET state = 'ready'")
        db.execute("UPDATE jobs SET state = 'running'")
    assert delete(ledger, "run", "pretrain", "-a", "train-01").exit_code == 2
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE jobs SET state = 'done'")
    assert delete(ledger, "run", "pretrain", "-a", "train-01").exit_code == 0
    assert "train-01" in status(ledger, "alloc", "train-01").stdout
    assert "def456" in status(ledger, "run", "pretrain").stdout
