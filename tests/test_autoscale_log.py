"""Read current-attempt logs from a real ledger and local worker shells."""

from contextlib import closing
import json
import sqlite3
import subprocess
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from contrib.autoscale.cli.app import app
from contrib.autoscale.compute.tpu.capacity import TPUProvisionedCompute
from contrib.autoscale.migrations.runner import migrate
from theseus.base.chip import SUPPORTED_CHIPS
from theseus.execute.provider.utils import RunResult


def log(database, *args):
    return CliRunner().invoke(app, ["log", "train", "--database", str(database), *args])


@pytest.fixture
def ledger(tmp_path):
    path = tmp_path / "test #1.sqlite"
    with closing(sqlite3.connect(path)) as db, db:
        migrate(db)
        for number, state in enumerate(["running", "done"]):
            name = f"slice-{number}"
            handle = TPUProvisionedCompute(
                project="demo", zone="us-east5-a", owner="owner", vm_count=2,
                allocation_id=name, chip=SUPPORTED_CHIPS["tpu-v6e"], count=8,
            )
            db.execute("INSERT INTO resources VALUES ('tpu', ?, ?, 'ready')",
                       (name, handle.model_dump_json(exclude={"state"})))
            directory = tmp_path / f"worker's logs {number}"
            directory.mkdir()
            dispatch = dict(project="p/q", group="g", name="train", nonce=f"abc{number}")
            db.execute("""INSERT INTO jobs (allocation_id, storage, dispatch, state, attempt_log_dir)
                          VALUES (?, 'shared', ?, ?, ?)""", (name, json.dumps(dispatch), state, str(directory)))
            for rank in range(2):
                (directory / f"p_q-g-train-abc{number}.{rank}.log").write_text(
                    f"start {number}\n[bold] rank {rank}\n"
                )
    return path


@pytest.fixture
def workers(monkeypatch):
    def execute(compute, script):
        results = []
        for rank in range(compute.vm_count):
            proc = subprocess.run(["bash", "-se"], text=True, capture_output=True,
                                  input=f"export THESEUS_MACHINE_INDEX={rank}\n{script}")
            results.append(RunResult(proc.returncode, proc.stdout, proc.stderr))
        return results

    monkeypatch.setattr(TPUProvisionedCompute, "execute", execute)


def test_log_reads_running_attempt_in_rank_order(ledger, workers):
    before = ledger.read_bytes()
    result = log(ledger)
    assert result.exit_code == 0, result.output
    assert result.stdout == "==> worker 0 <==\nstart 0\n[bold] rank 0\n==> worker 1 <==\nstart 0\n[bold] rank 1\n"
    assert log(ledger, "--rank", "1", "-n", "1").stdout == "[bold] rank 1\n"
    assert log(ledger, "-r", "2").exit_code == 2
    assert log(ledger, "--tail", "-1").exit_code == 2
    assert ledger.read_bytes() == before


def test_log_disambiguates_running_jobs(ledger, workers):
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE jobs SET state='running'")
    assert "Multiple runs" in log(ledger).output
    assert log(ledger, "--nonce", "abc1", "-r", "0").stdout.startswith("start 1")
    assert log(ledger, "-a", "slice-0", "-r", "1").stdout.startswith("start 0")
    assert log(ledger, "-a", "slice-0", "--nonce", "abc1").exit_code == 2


def test_log_preserves_other_ranks_on_missing_file(ledger, workers):
    (ledger.parent / "worker's logs 0" / "p_q-g-train-abc0.1.log").unlink()
    result = log(ledger)
    assert result.exit_code == 1
    assert "rank 0" in result.stdout
    assert "Rank 1" in result.stderr and "No such file" in result.stderr
    assert log(ledger, "-r", "0").exit_code == 0


def test_log_unavailable(ledger, monkeypatch):
    remote = Mock(side_effect=RuntimeError("provider unavailable"))
    monkeypatch.setattr(TPUProvisionedCompute, "execute", remote)
    missing = ledger.with_name("absent.sqlite")
    assert log(missing).exit_code == 2
    assert not missing.exists()
    assert "No running job" in log(ledger, "--nonce", "abc1").output
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE resources SET state='failed'")
    assert "Logs unavailable" in log(ledger).output
    remote.assert_not_called()
    with closing(sqlite3.connect(ledger)) as db, db:
        db.execute("UPDATE resources SET state='ready'")
    result = log(ledger)
    assert result.exit_code == 1
    assert "provider unavailable" in result.stderr
