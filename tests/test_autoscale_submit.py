"""Offline execution, attachment and preemption through the autoscale CLI."""

from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import subprocess
from unittest.mock import Mock

from omegaconf import OmegaConf
import pytest
from typer.testing import CliRunner

from contrib.autoscale.action.execute import ExecuteAction
from contrib.autoscale.action.monitor import MonitorAction
from contrib.autoscale.cli.app import app
from contrib.autoscale.compute.tpu.capacity import TPUProvisionedCompute
from contrib.autoscale.daemon import Daemon
from contrib.autoscale.status import ComputeLifecycleState as State
from contrib.autoscale.storage.juicefs import JuiceFSStorageProvider
from theseus.base.chip import SUPPORTED_CHIPS
from theseus.config import field
from theseus.execute import Combobulator, DispatchSpec
from theseus.execute.provider import RunHandle, SSHRunHandle
from theseus.job import BasicJob


@dataclass
class ExampleConfig:
    value: int = field("fixture/value", default=3)


class ExampleJob(BasicJob[ExampleConfig]):
    @classmethod
    def config(cls):
        return ExampleConfig


@pytest.fixture
def worker(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("storage:\n  data:\n    type: juicefs\n    metadata_url: redis://localhost/1\n")
    with closing(sqlite3.connect(tmp_path / "ledger.sqlite")) as db:
        worker = Daemon(db, config_path=config)
        worker.tick()
        handle = TPUProvisionedCompute(
            project="demo", zone="us-east5-a", owner="owner", vm_count=1,
            allocation_id="train", chip=SUPPORTED_CHIPS["tpu-v6e"], count=4,
        )
        with db:
            db.execute("INSERT INTO resources VALUES ('tpu', 'train', ?, 'admitted')",
                       (handle.model_dump_json(exclude={"state"}),))
        yield worker


@pytest.fixture
def command(tmp_path):
    path = tmp_path / "job.yaml"
    execution = Combobulator().run(ExampleJob).gpu(4).chip("tpu-v6e")
    OmegaConf.save(execution.serialize(), path)
    return ["submit", "first", "train", "data", str(path), "fixture.value=12",
            "-p", "project", "-g", "group", "--database", str(tmp_path / "ledger.sqlite")]


def submit(worker, command):
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, (result.output, result.exception)
    worker.tick()
    assert worker.connection.execute(
        "SELECT error FROM actions WHERE schedule IS NULL ORDER BY id DESC LIMIT 1"
    ).fetchone() == (None,)


@pytest.fixture
def launch(monkeypatch):
    monkeypatch.setattr(JuiceFSStorageProvider, "attach", Mock())
    monkeypatch.setattr(TPUProvisionedCompute, "status", Mock(return_value=[State.READY]))
    monkeypatch.setattr(RunHandle, "restore", Mock(return_value=Mock(exists=Mock(return_value=True))))
    handle = SSHRunHandle(host="mock", pid=1, bootstrap="a", dispatch="b")
    run = Mock(return_value=Mock(ok=True, run_handle=handle))
    monkeypatch.setattr(TPUProvisionedCompute, "run", run)
    return run


def test_submit_snapshot_and_dispatch(worker, command, launch, monkeypatch):
    db = worker.connection
    original = OmegaConf.load(command[4]).execution.nonce
    preview = CliRunner().invoke(app, [*command, "--fresh", "--dry-run"])
    assert preview.exit_code == 0, preview.output
    assert json.loads(preview.stdout)["dispatch"]["nonce"] != original
    assert not db.execute("SELECT * FROM jobs").fetchall()
    submit(worker, command)
    ExecuteAction().execute(worker)
    launch.assert_not_called()
    payload, = db.execute("SELECT dispatch FROM jobs").fetchone()
    assert "redis://" not in payload
    assert "log_dir" not in json.loads(payload)
    worker.config_path.write_text(worker.config_path.read_text().replace("localhost", "rotated"))
    events = []
    def attach(storage, compute):
        assert storage.metadata_url.get_secret_value() == "redis://rotated/1"
        assert not db.in_transaction
        events.append("attach")
    monkeypatch.setattr(JuiceFSStorageProvider, "attach", attach)
    monkeypatch.setattr(JuiceFSStorageProvider, "setup", Mock(side_effect=AssertionError))
    with db:
        db.execute("UPDATE resources SET state = 'ready'")
        db.execute("UPDATE actions SET available_at = 0 WHERE schedule = 'execute'")
    worker.tick()
    assert events == ["attach"]
    dispatch = launch.call_args.args[0]
    assert launch.call_args.kwargs["log_dir"].startswith("/mnt/theseus/root/logs/")
    assert isinstance(dispatch, DispatchSpec)
    assert (dispatch.name, dispatch.project, dispatch.group) == ("first", "project", "group")
    assert dispatch.job.config.fixture.value == 12
    assert dispatch.nonce == dispatch.job.nonce == original
    assert db.execute("SELECT state FROM jobs").fetchone() == ("running",)
    assert db.execute("SELECT state FROM resources").fetchone() == ("ready",)


def test_setup_only_when_needed(worker, command, launch, monkeypatch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    storage = Mock(ready=False)
    monkeypatch.setattr("contrib.autoscale.action.execute.AutoscaleConfig.load",
                        Mock(return_value=Mock(storage={"data": storage})))
    ExecuteAction().execute(worker)
    storage.setup.assert_called_once()
    storage.attach.assert_not_called()
    launch.assert_not_called()
    storage.ready = True
    ExecuteAction().execute(worker)
    storage.setup.assert_called_once()
    storage.attach.assert_called_once()
    launch.assert_called_once()


def test_preemption_keeps_order_and_nonce_across_restart(worker, command, launch, monkeypatch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    action = ExecuteAction()
    action.execute(worker)
    first = launch.call_args.args[0]
    submit(worker, ["submit", "second", *command[2:]])
    action.execute(worker)
    launch.assert_called_once()
    drain = Mock(side_effect=[False, True])
    restore = Mock()
    proof = Mock(return_value=False)
    monkeypatch.setattr(TPUProvisionedCompute, "preempted", proof)
    monkeypatch.setattr(TPUProvisionedCompute, "drain", drain)
    monkeypatch.setattr(TPUProvisionedCompute, "restore", restore)
    with db:
        db.execute("UPDATE resources SET state = 'failed'")
    action.execute(worker)
    drain.assert_not_called()
    proof.return_value = True
    action.execute(worker)
    restore.assert_not_called()
    worker = Daemon(db, config_path=worker.config_path)
    action.execute(worker)
    assert db.execute("SELECT preemptions, consecutive_preemptions FROM jobs ORDER BY id").fetchall() == [(1, 1), (0, 0)]
    restore.assert_called_once()
    assert db.execute("SELECT state FROM resources").fetchone() == ("admitted",)
    launch.assert_called_once()
    with db:
        db.execute("UPDATE resources SET state = 'ready'")
    action.execute(worker)
    assert launch.call_count == 2
    assert launch.call_args.kwargs["log_dir"] != launch.call_args_list[0].kwargs["log_dir"]
    assert launch.call_args.args[0].nonce == first.nonce
    assert launch.call_args.args[0].name == "first"
    with db:
        db.execute("UPDATE jobs SET state = 'done' WHERE state = 'running'")
    action.execute(worker)
    assert launch.call_args.args[0].name == "second"


@pytest.mark.parametrize("prior, runtime, streak, delay", [
    (0, 10, 1, 0), (1, 299, 2, 15), (2, 20, 3, 30), (3, 20, 4, 60),
    (1024, 10, 1025, 60), (4, 300, 0, 0), (4, 3600, 0, 0),
])
def test_only_consecutive_short_preemptions_back_off(
    worker, command, monkeypatch, prior, runtime, streak, delay
):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'failed'")
        db.execute("""UPDATE jobs SET state = 'running', started_at = ?,
                      preemptions = 2000, consecutive_preemptions = ?""", (5000 - runtime, prior))
    clock = Mock(time=Mock(return_value=5000))
    restore = Mock()
    monkeypatch.setattr(TPUProvisionedCompute, "preempted", Mock(return_value=True))
    monkeypatch.setattr(TPUProvisionedCompute, "drain", Mock(side_effect=[False, True]))
    monkeypatch.setattr(TPUProvisionedCompute, "restore", restore)
    monkeypatch.setattr("contrib.autoscale.action.execute.time", clock)
    action = ExecuteAction()
    action.execute(worker)
    clock.time.return_value = 5500
    action.execute(worker)
    assert db.execute("SELECT state, preemptions, consecutive_preemptions FROM jobs").fetchone() == (
        "ready", 2001, streak
    )
    if delay:
        restore.assert_not_called()
        assert db.execute("SELECT retry_at FROM jobs").fetchone() == (5500 + delay,)
        worker = Daemon(db, config_path=worker.config_path)
        clock.time.return_value += delay
        action.execute(worker)
    restore.assert_called_once()
    assert db.execute("SELECT retry_at FROM jobs").fetchone() == (None,)


def test_rejection_is_terminal_and_ended_compute_never_retries(worker, command, launch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    launch.return_value = Mock(ok=False, remote=Mock(stderr="rejected"))
    ExecuteAction().execute(worker)
    ExecuteAction().execute(worker)
    launch.assert_called_once()
    assert db.execute("SELECT state, error FROM jobs").fetchone() == ("failed", "rejected")
    submit(worker, ["submit", "second", *command[2:]])
    with db:
        db.execute("UPDATE resources SET state = 'ended'")
    MonitorAction().execute(worker)
    launch.assert_called_once()
    assert db.execute("SELECT state FROM jobs").fetchall() == [("failed",), ("failed",)]
    assert CliRunner().invoke(app, command).exit_code == 2


def test_invalid_allocation_and_shape(worker, command):
    assert CliRunner().invoke(app, ["submit", "job", "unknown", *command[3:]]).exit_code == 2
    document = OmegaConf.load(command[4])
    document.execution.gpus = 8
    OmegaConf.save(document, command[4])
    assert CliRunner().invoke(app, command).exit_code == 2
    assert not worker.connection.execute("SELECT * FROM jobs").fetchall()


def test_launch_uncertainty_blocks_duplicate_dispatch(worker, command, launch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    launch.side_effect = TimeoutError("lost reply")
    ExecuteAction().execute(worker)
    recovered = Daemon(db, config_path=worker.config_path)
    ExecuteAction().execute(recovered)
    launch.assert_called_once()
    assert db.execute("SELECT state, error FROM jobs").fetchone() == ("running", "lost reply")


def test_missing_storage_waits_and_reloads(worker, command, launch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    config = worker.config_path.read_text()
    worker.config_path.write_text("{}")
    ExecuteAction().execute(worker)
    launch.assert_not_called()
    assert db.execute("SELECT state, error FROM jobs").fetchone() == ("ready", "Unknown storage root 'data'")
    worker.config_path.write_text(config)
    ExecuteAction().execute(worker)
    launch.assert_called_once()
    assert db.execute("SELECT state, error FROM jobs").fetchone() == ("running", None)


def test_no_success_inferred_from_absent_process(worker, command, launch, monkeypatch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    ExecuteAction().execute(worker)
    monkeypatch.setattr(RunHandle, "restore", Mock(return_value=Mock(exists=Mock(return_value=False))))
    monkeypatch.setattr(TPUProvisionedCompute, "execute", Mock(return_value=[]))
    monitor = MonitorAction()
    monitor.execute(worker)
    assert db.execute("SELECT state FROM jobs").fetchone() == ("running",)
    with db:
        db.execute("UPDATE jobs SET missing_since = 1")
    monitor.execute(worker)
    assert db.execute("SELECT state, error FROM jobs").fetchone() == (
        "failed", "Run ended without a confirmed exit status"
    )
    launch.assert_called_once()


def test_submit_behind_pending_provision(worker, command):
    from contrib.autoscale.action.provision import ProvisionAction
    from contrib.autoscale.compute.tpu.provider import TPUComputeProvider

    provider = TPUComputeProvider.model_validate(dict(
        name="east", project="demo", zone="us-east5-a", chip=SUPPORTED_CHIPS["tpu-v6e"],
        topologies=["2x2"], start_policy="spot",
    ))
    worker.queue.enqueue(ProvisionAction(
        allocation_id="pending", provider=provider, chip=provider.chip, count=4
    ))
    result = CliRunner().invoke(app, ["submit", "job", "pending", *command[3:]])
    assert result.exit_code == 0, result.output
    assert worker.connection.execute(
        "SELECT json_extract(action, '$.type') FROM actions WHERE schedule IS NULL ORDER BY id"
    ).fetchall() == [("provision",), ("submit",)]


def test_daemon_logging_and_schedule_recovery(worker, tmp_path):
    db = worker.connection
    with db:
        db.execute("UPDATE actions SET started_at = 1, available_at = 0 WHERE schedule = 'execute'")
    result = CliRunner().invoke(app, ["daemon", "--once", "-v", "--database", str(tmp_path / "ledger.sqlite")])
    assert result.exit_code == 0, result.output
    assert "DAEMON | serving" in result.output
    assert "DAEMON | executing execute" in result.output
    assert db.execute("SELECT attempts, started_at FROM actions WHERE schedule = 'execute'").fetchall() == [(1, None)]


@pytest.fixture
def run_command(command, tmp_path):
    config = tmp_path / "run.yaml"
    config.write_text("""compute:
  east:
    type: tpu
    project: demo
    zone: us-east5-a
    chip: tpu-v6e
    topologies: [2x2]
    start_policy: spot
storage:
  data:
    type: juicefs
    metadata_url: redis://localhost/1
""")
    return ["run", "first", "once", "east", "tpu-v6e", "4", *command[3:], "--config", str(config)]


def test_run_single_use(worker, run_command, launch, monkeypatch):
    from contrib.autoscale.compute.tpu.provider import TPUComputeProvider

    db = worker.connection
    handle = TPUProvisionedCompute(
        project="demo", zone="us-east5-a", owner="owner", vm_count=1,
        allocation_id="once", chip=SUPPORTED_CHIPS["tpu-v6e"], count=4, single_use=True,
    )
    provision = Mock(return_value=handle)
    monkeypatch.setattr(TPUComputeProvider, "provision", provision)
    result = CliRunner().invoke(app, run_command)
    assert result.exit_code == 0, result.output
    provision.assert_not_called()
    assert db.execute(
        "SELECT json_extract(action, '$.type') FROM actions WHERE schedule IS NULL ORDER BY id"
    ).fetchall() == [("provision",), ("submit",)]
    worker.tick()
    worker.tick()
    provision.assert_called_once_with("once", chip=handle.chip, count=4, single_use=True)
    assert db.execute("SELECT allocation_id, storage FROM jobs").fetchall() == [("once", "data")]
    with db:
        db.execute("UPDATE resources SET state = 'ready' WHERE identity = 'once'")
    ExecuteAction().execute(worker)
    dispatch = launch.call_args.args[0]
    assert launch.call_args.kwargs["log_dir"].startswith("/mnt/theseus/root/logs/")
    assert (dispatch.name, dispatch.project, dispatch.group) == ("first", "project", "group")
    assert dispatch.job.config.fixture.value == 12
    assert CliRunner().invoke(app, run_command).exit_code == 2


def test_run_preview_and_validation(run_command, tmp_path):
    runner = CliRunner()
    result = runner.invoke(app, [*run_command, "--dry-run", "--fresh"])
    assert result.exit_code == 0, result.output
    request, submission = map(json.loads, result.stdout.splitlines())
    assert request["single_use"] is True
    assert submission["dispatch"]["nonce"] != OmegaConf.load(run_command[7]).execution.nonce
    assert "redis://" not in result.stdout
    document = OmegaConf.load(run_command[7])
    document.execution.gpus = 8
    OmegaConf.save(document, run_command[7])
    assert runner.invoke(app, run_command).exit_code == 2
    assert not (tmp_path / "ledger.sqlite").exists()
    for invalid in ("execution: [", "[]"):
        with open(run_command[7], "w") as stream:
            stream.write(invalid)
        assert runner.invoke(app, run_command).exit_code == 2
        assert not (tmp_path / "ledger.sqlite").exists()


@pytest.mark.parametrize("single_use", [False, True])
@pytest.mark.parametrize("code, outcome", [(0, "done"), (9, "failed")])
def test_monitor_ranked_exit_and_cleanup(
    worker, command, launch, monkeypatch, tmp_path, single_use, code, outcome
):
    from theseus.execute.provider.utils import RunResult

    db = worker.connection
    with db:
        db.execute("""UPDATE resources SET state = 'ready',
                      handle = json_set(handle, '$.single_use', ?, '$.vm_count', 2)""", (single_use,))
    submit(worker, command)
    monkeypatch.setattr("contrib.autoscale.action.execute.LOG_DIR", tmp_path / "worker's logs")
    ExecuteAction().execute(worker)
    dispatch = launch.call_args.args[0]
    directory = Path(launch.call_args.kwargs["log_dir"])
    directory.mkdir(parents=True)
    for rank, status in enumerate((0, code)):
        (directory / f"project-group-first-{dispatch.nonce}.{rank}.log").write_text(
            f"[bootstrap] dispatch nonce={dispatch.nonce} log=...\n"
            f"[bootstrap] cleanup started with exit code {status}\n"
        )

    def read_logs(compute, script):
        assert not db.in_transaction
        results = []
        for rank in range(compute.vm_count):
            proc = subprocess.run(["bash", "-se"], input=f"export THESEUS_MACHINE_INDEX={rank}\n{script}",
                                  capture_output=True, text=True)
            results.append(RunResult(proc.returncode, proc.stdout, proc.stderr))
        return results

    monkeypatch.setattr(TPUProvisionedCompute, "execute", read_logs)
    terminate = Mock(side_effect=[RuntimeError("partial cleanup"), None])
    monkeypatch.setattr(TPUProvisionedCompute, "terminate", terminate)
    monitor = MonitorAction()
    monitor.execute(worker)
    assert db.execute("SELECT state FROM jobs").fetchone() == ("running",)
    terminate.assert_not_called()
    monkeypatch.setattr(RunHandle, "restore", Mock(return_value=Mock(exists=Mock(return_value=False))))
    monitor.execute(worker)
    assert db.execute("SELECT state FROM jobs").fetchone() == (outcome,)
    if not single_use:
        terminate.assert_not_called()
        assert db.execute("SELECT state FROM resources").fetchone() == ("ready",)
        return
    terminate.assert_called_once()
    assert db.execute("SELECT state FROM resources").fetchone() == ("terminating",)
    assert CliRunner().invoke(app, command).exit_code == 2
    with db:
        db.execute("UPDATE actions SET started_at = 1, available_at = 0 WHERE schedule = 'monitor'")
    restarted = Daemon(db, config_path=worker.config_path)
    restarted.tick()
    assert db.execute("SELECT state FROM resources").fetchone() == ("ended",)
    monitor.execute(restarted)
    assert terminate.call_count == 2


def test_single_use_rejection_records_retirement_before_deletion(worker, command, launch, monkeypatch):
    db = worker.connection
    with db:
        db.execute("UPDATE resources SET state = 'ready', handle = json_set(handle, '$.single_use', 1)")
    submit(worker, command)
    launch.side_effect = NotImplementedError("no transport")
    ExecuteAction().execute(worker)
    assert db.execute("SELECT state, error FROM jobs").fetchone() == ("failed", "no transport")
    assert db.execute("SELECT state FROM resources").fetchone() == ("terminating",)
    terminate = Mock()
    monkeypatch.setattr(TPUProvisionedCompute, "terminate", terminate)
    MonitorAction().execute(worker)
    terminate.assert_called_once()
    assert db.execute("SELECT state FROM resources").fetchone() == ("ended",)


def test_monitor_defers_to_preemption_recovery(worker, command, launch, monkeypatch):
    from theseus.execute.provider.utils import RunResult

    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready', handle = json_set(handle, '$.single_use', 1)")
    submit(worker, command)
    ExecuteAction().execute(worker)
    monkeypatch.setattr(RunHandle, "restore", Mock(return_value=Mock(exists=Mock(return_value=False))))
    tail = RunResult(0, "[bootstrap] cleanup started with exit code 1\n", "")
    monkeypatch.setattr(TPUProvisionedCompute, "execute", Mock(return_value=[tail]))
    monkeypatch.setattr(TPUProvisionedCompute, "status", Mock(return_value=[State.FAILED]))
    terminate = Mock()
    monkeypatch.setattr(TPUProvisionedCompute, "terminate", terminate)
    MonitorAction().execute(worker)
    terminate.assert_not_called()
    assert db.execute("SELECT state FROM jobs").fetchone() == ("running",)


def test_exit_codes_ignore_prior_bootstrap_and_propagate_transport_errors(worker, command):
    from contrib.autoscale.action.monitor import exit_codes
    from theseus.execute.provider.utils import RunResult

    submit(worker, command)
    db = worker.connection
    with db:
        db.execute("UPDATE jobs SET attempt_log_dir = '/logs/attempt'")
    cursor = db.execute("SELECT * FROM jobs")
    job = sqlite3.Row(cursor, cursor.fetchone())
    compute = Mock()
    compute.execute.return_value = [RunResult(0, (
        "[bootstrap] cleanup started with exit code 0\n"
        "[bootstrap] dispatch nonce=abc123 log=worker.log\n"
    ), "")]
    assert exit_codes(compute, job) == [None]
    compute.execute.return_value = [RunResult(1, "", "unreachable")]
    with pytest.raises(RuntimeError, match="unreachable"):
        exit_codes(compute, job)


@pytest.mark.parametrize("single_use", [False, True])
def test_stop_signals_only_selected_run_then_monitor_handles_exit(
    worker, command, launch, monkeypatch, single_use
):
    db = worker.connection
    with db:
        db.execute("UPDATE resources SET state = 'ready', handle = json_set(handle, '$.single_use', ?)",
                   (single_use,))
    submit(worker, command)
    ExecuteAction().execute(worker)
    if not single_use:
        submit(worker, ["submit", "second", *command[2:]])
    handle = Mock(exists=Mock(return_value=True))
    monkeypatch.setattr(RunHandle, "restore", Mock(return_value=handle))
    monkeypatch.setattr(TPUProvisionedCompute, "execute", Mock(return_value=[]))
    terminate = Mock()
    monkeypatch.setattr(TPUProvisionedCompute, "terminate", terminate)
    result = CliRunner().invoke(app, ["delete", "run", "first", *command[-2:]])
    assert result.exit_code == 0, result.output
    handle.terminate.assert_not_called()
    assert worker.queue.claim() is not None
    worker = Daemon(db, config_path=worker.config_path)
    worker.tick()
    handle.terminate.assert_called_once()
    MonitorAction().execute(worker)
    ExecuteAction().execute(worker)
    launch.assert_called_once()
    assert db.execute("SELECT state FROM jobs ORDER BY id").fetchone() == ("running",)
    handle.exists.return_value = False
    MonitorAction().execute(worker)
    terminate.assert_not_called()
    with db:
        db.execute("UPDATE jobs SET missing_since = 1 WHERE state = 'running'")
    MonitorAction().execute(worker)
    assert db.execute("SELECT state FROM jobs ORDER BY id").fetchone() == ("failed",)
    if single_use:
        terminate.assert_called_once()
        assert db.execute("SELECT state FROM resources").fetchone() == ("ended",)
    else:
        terminate.assert_not_called()
        ExecuteAction().execute(worker)
        assert launch.call_args.args[0].name == "second"


def test_delete_allocation_stops_compute_instead_of_individual_handles(worker, command, launch, monkeypatch):
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    submit(worker, command)
    ExecuteAction().execute(worker)
    submit(worker, ["submit", "second", *command[2:]])
    terminate = Mock()
    monkeypatch.setattr(TPUProvisionedCompute, "terminate", terminate)
    result = CliRunner().invoke(app, ["delete", "alloc", "train", *command[-2:]])
    assert result.exit_code == 0, result.output
    assert db.execute("SELECT state FROM resources").fetchone() == ("terminating",)
    MonitorAction().execute(worker)
    terminate.assert_called_once()
    RunHandle.restore.assert_not_called()
    assert db.execute("SELECT state FROM jobs").fetchall() == [("failed",), ("failed",)]
    assert db.execute("SELECT state FROM resources").fetchone() == ("ended",)


def test_delete_before_launch_blocks_dispatch(worker, command, launch):
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    assert CliRunner().invoke(app, command).exit_code == 0
    result = CliRunner().invoke(app, ["delete", "run", "first", *command[-2:]])
    assert result.exit_code == 0, result.output
    worker.tick()
    ExecuteAction().execute(worker)
    worker.tick()
    launch.assert_not_called()
    assert db.execute("SELECT state, error FROM jobs").fetchone() == ("failed", "Stopped before launch")


def test_execute_dispatches_to_allocated_mig(worker, command, monkeypatch):
    from theseus.execute.provider import TPURunHandle
    from theseus.execute.provider.tpu import provider
    from contrib.autoscale.compute.tpu.gcloud import ComputeResource

    submit(worker, command)
    db = worker.connection
    with db:
        db.execute("UPDATE resources SET state = 'ready'")
    monkeypatch.setattr(JuiceFSStorageProvider, "attach", Mock())
    monkeypatch.setattr(ComputeResource, "describe", lambda self: {"targetSize": 1})
    instance = {"instance": "instances/train-a", "instanceStatus": "RUNNING", "currentAction": "NONE"}
    monkeypatch.setattr(ComputeResource, "command", lambda self, action: json.dumps([instance]))
    monkeypatch.setattr(provider, "generate", lambda: "bootstrap")
    uploaded = []

    def gcloud(argv, **kwargs):
        assert argv[:2] == ["gcloud", "compute"]
        assert "--project=demo" in argv and "--zone=us-east5-a" in argv
        if argv[2] == "scp":
            assert argv[5].startswith("train-a:")
            uploaded.append(DispatchSpec.model_validate_json((Path(argv[4]) / "dispatch.json").read_text()))
        else:
            assert argv[2:4] == ["ssh", "train-a"]
            assert uploaded[0].hardware.hosts[0].cluster.log_dir in kwargs["input"]
        return subprocess.CompletedProcess(argv, 0, "123", "")

    monkeypatch.setattr(subprocess, "run", gcloud)
    ExecuteAction().execute(worker)
    state, payload, logs = db.execute("SELECT state, run_handle, attempt_log_dir FROM jobs").fetchone()
    assert state == "running"
    handle = RunHandle.restore(payload)
    assert isinstance(handle, TPURunHandle)
    assert handle.processes == {"train-a": 123}
    dispatch, = uploaded
    assert "log_dir" not in dispatch.model_dump()
    assert dispatch.hardware.hosts[0].cluster.log_dir == logs
    machine, = dispatch.hardware.hosts
    assert machine.name == "train" and machine.instance == "train-a"
    assert machine.cluster.work == "/mnt/theseus/work"
    assert machine.env["UV_CACHE_DIR"] == "/mnt/theseus/work/.uv-cache"
    assert machine.cluster.root == "/mnt/theseus/root"
    assert machine.resources == {SUPPORTED_CHIPS["tpu-v6e"]: 4}


def test_unready_slice_cannot_launch():
    from unittest.mock import patch
    from contrib.autoscale.compute.tpu.gcloud import ComputeResource

    handle = TPUProvisionedCompute(
        project="demo", zone="us-east5-a", owner="owner", vm_count=1,
        allocation_id="train", chip=SUPPORTED_CHIPS["tpu-v6e"], count=4,
    )
    spec = DispatchSpec(name="job", project="p", group="g", job=Combobulator().run(ExampleJob))
    group = {"targetSize": 1, "status": {"appliedAcceleratorTopologies": [{"state": "REACTIVATING"}]}}
    vm = {"instance": "train-a", "instanceStatus": "RUNNING", "currentAction": "NONE"}
    with patch.object(ComputeResource, "describe", return_value=group), \
         patch.object(ComputeResource, "command", return_value=json.dumps([vm])), \
         pytest.raises(RuntimeError, match="expected ready"):
        handle.run(spec)


@pytest.mark.parametrize("single_use", [False, True])
@pytest.mark.parametrize("phase", ["running", "draining", "backoff"])
def test_stop_survives_preemption_and_restart(worker, command, launch, monkeypatch, single_use, phase):
    db = worker.connection
    with db:
        db.execute("UPDATE resources SET state = 'ready', handle = json_set(handle, '$.single_use', ?)", (single_use,))
    submit(worker, command)
    execute = ExecuteAction()
    execute.execute(worker)
    restore = Mock()
    drain = Mock(return_value=True)
    monkeypatch.setattr(TPUProvisionedCompute, "preempted", Mock(return_value=True))
    monkeypatch.setattr(TPUProvisionedCompute, "drain", drain)
    monkeypatch.setattr(TPUProvisionedCompute, "restore", restore)
    with db:
        db.execute("UPDATE resources SET state = 'failed'")
        if phase == "draining":
            db.execute("UPDATE jobs SET retry_at = 0")
        elif phase == "backoff":
            db.execute("UPDATE jobs SET state = 'ready', run_handle = NULL, retry_at = 9999999999")
    result = CliRunner().invoke(app, ["delete", "run", "first", *command[-2:]])
    assert result.exit_code == 0, result.output
    worker.tick()
    assert db.execute("SELECT stop_requested FROM jobs").fetchone() == (1,)
    restarted = Daemon(db, config_path=worker.config_path)
    execute.execute(restarted)
    execute.execute(restarted)
    launch.assert_called_once()
    assert db.execute("SELECT state FROM jobs").fetchone() == ("failed",)
    assert db.execute("SELECT state FROM resources").fetchone() == ("terminating" if single_use else "admitted",)
    assert restore.call_count == (0 if single_use else 1)
    assert drain.call_count == (0 if single_use or phase == "backoff" else 1)


def test_release_during_drain_prevents_restore(worker, command, launch, monkeypatch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'failed'")
    restore = Mock()
    monkeypatch.setattr(TPUProvisionedCompute, "restore", restore)
    monkeypatch.setattr(TPUProvisionedCompute, "preempted", Mock(return_value=True))
    release = CliRunner()
    def drain(compute):
        result = release.invoke(app, ["delete", "alloc", compute.allocation_id, *command[-2:]])
        assert result.exit_code == 0, result.output
        return True

    monkeypatch.setattr(TPUProvisionedCompute, "drain", drain)
    ExecuteAction().execute(worker)
    assert db.execute("SELECT state FROM resources").fetchone() == ("terminating",)
    restore.assert_not_called()
    launch.assert_not_called()


def test_run_publishes_both_actions_or_neither(worker, run_command):
    db = worker.connection
    db.execute("""CREATE TRIGGER reject_submit BEFORE INSERT ON actions
                  WHEN json_extract(new.action, '$.type') = 'submit'
                  BEGIN SELECT RAISE(ABORT, 'submission rejected'); END""")
    runner = CliRunner()
    result = runner.invoke(app, run_command)
    assert result.exit_code == 2 and "submission rejected" in result.output
    assert not db.execute("SELECT 1 FROM actions WHERE schedule IS NULL").fetchall()
    db.execute("DROP TRIGGER reject_submit")
    assert runner.invoke(app, run_command).exit_code == 0
    duplicate = runner.invoke(app, [*run_command, "--fresh"])
    assert duplicate.exit_code == 2 and "already queued" in duplicate.output
    assert db.execute("SELECT count(*) FROM actions WHERE schedule IS NULL").fetchone() == (2,)


def test_submit_keeps_nonce_unambiguous(worker, command):
    runner = CliRunner()
    assert runner.invoke(app, command).exit_code == 0
    assert runner.invoke(app, command).exit_code == 2
    worker.tick()
    assert runner.invoke(app, command).exit_code == 2
    assert runner.invoke(app, [*command, "--fresh"]).exit_code == 0


def test_monitor_transient_probe_failure_and_returning_process(worker, command, launch, monkeypatch):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")
    ExecuteAction().execute(worker)
    handle = Mock(exists=Mock(side_effect=[False, RuntimeError("transport down"), True]))
    monkeypatch.setattr(RunHandle, "restore", Mock(return_value=handle))
    monkeypatch.setattr(TPUProvisionedCompute, "execute", Mock(return_value=[]))
    monitor = MonitorAction()
    monitor.execute(worker)
    since, = db.execute("SELECT missing_since FROM jobs").fetchone()
    assert since is not None
    monitor.execute(worker)
    assert db.execute("SELECT state, missing_since FROM jobs").fetchone() == ("running", since)
    monitor.execute(worker)
    assert db.execute("SELECT state, missing_since FROM jobs").fetchone() == ("running", None)
    launch.assert_called_once()


@pytest.mark.parametrize("interrupted", [True, False])
def test_normal_launch_does_not_report_a_failure(worker, command, launch, interrupted):
    submit(worker, command)
    with worker.connection as db:
        db.execute("UPDATE resources SET state = 'ready'")

    def inspect_launch(dispatch, *, log_dir):
        with closing(sqlite3.connect(command[-1])) as client:
            assert client.execute("SELECT state, error FROM jobs").fetchone() == ("running", None)
        if interrupted:
            raise KeyboardInterrupt
        return Mock(ok=True, run_handle=None)

    launch.side_effect = inspect_launch
    if interrupted:
        with pytest.raises(KeyboardInterrupt):
            ExecuteAction().execute(worker)
        worker = Daemon(db, config_path=worker.config_path)
    else:
        ExecuteAction().execute(worker)
    ExecuteAction().execute(worker)
    launch.assert_called_once()
    assert db.execute("SELECT state, error FROM jobs").fetchone() == ("running", "Launch outcome unknown")
