"""Run identity and cancellation after restoring a saved dispatch handle."""

import json
import shlex
import subprocess
from unittest.mock import Mock

import pytest

from theseus.execute.provider import RunHandle, SSHRunHandle, SlurmRunHandle, VolcanoRunHandle
from theseus.execute.provider.utils import RunResult


def test_ssh_checks_process_identity_before_signalling(tmp_path, monkeypatch):
    bootstrap = tmp_path / "worker's bootstrap.sh"
    bootstrap.write_text("read -r line\n")
    dispatch = str(tmp_path / "dispatch.json")

    def local(command, host, **kwargs):
        assert host == "worker"
        result = subprocess.run(["bash", "-c", command], capture_output=True, text=True)
        return RunResult(result.returncode, result.stdout, result.stderr)

    monkeypatch.setattr("theseus.execute.provider.ssh.run", local)
    with subprocess.Popen(["bash", str(bootstrap), dispatch], stdin=subprocess.PIPE) as process:
        original = SSHRunHandle(
            host="worker", pid=process.pid, bootstrap=str(bootstrap), dispatch=dispatch,
        )
        try:
            handle = RunHandle.restore(original.model_dump_json())
            assert handle == original
            stale = original.model_copy(update={"dispatch": "/different/dispatch.json"})
            assert not stale.exists()
            assert not stale.terminate()
            assert handle.exists()
            assert handle.terminate()
            assert process.wait(timeout=5) == -15
            assert not handle.exists()
            assert not handle.terminate()
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.parametrize("state", ["PENDING", "RUNNING", "SUSPENDED", "COMPLETING"])
def test_slurm_cancel(monkeypatch, state):
    original = SlurmRunHandle(host="login", job_id=123, job_name="train-abc")
    handle = RunHandle.restore(original.model_dump_json())
    assert handle == original
    active = RunResult(0, f"321|RUNNING\n123|{state}\n", "")
    remote = Mock(side_effect=[
        active, active, RunResult(0, "", ""), RunResult(0, "123|COMPLETED\n", ""),
        RunResult(0, "321|RUNNING\n", ""),
    ])
    monkeypatch.setattr("theseus.execute.provider.slurm.provider.run", remote)
    assert handle.exists()
    assert handle.terminate()
    assert not handle.exists()
    assert not handle.terminate()
    commands = [shlex.split(call.args[0]) for call in remote.call_args_list]
    assert [cmd for cmd in commands if cmd[0] == "scancel"] == [
        ["scancel", "--quiet", "--name=train-abc", "123"]
    ]
    assert all(call.args[1] == "login" for call in remote.call_args_list)


@pytest.fixture
def volcano():
    original = VolcanoRunHandle(
        name="train-abc", namespace="training", context="dev",
        kubeconfig="/config", uid="abc",
    )
    handle = RunHandle.restore(original.model_dump_json())
    assert handle == original
    return handle


@pytest.mark.parametrize("phase", ["Pending", "Running", "Restarting", "Completed", "Terminated", "Aborted", "Failed"])
def test_volcano_cancel(monkeypatch, volcano, phase):
    payload = json.dumps({
        "metadata": {"uid": "abc"},
        "status": {"state": {"phase": phase}},
    })
    remote = Mock(return_value=RunResult(0, payload, ""))
    monkeypatch.setattr("theseus.execute.provider.volcano.kubectl", remote)
    active = phase in {"Pending", "Running", "Restarting"}
    assert volcano.exists() is active
    assert volcano.terminate() is active
    assert [c.args[0] for c in remote.call_args_list] == ["get", "get"] + (["delete"] if active else [])
    for call in remote.call_args_list:
        assert call.args[1:3] == ("jobs.batch.volcano.sh", "train-abc")
        assert call.kwargs == dict(namespace="training", context="dev", kubeconfig="/config")


def test_volcano_missing_or_replaced(monkeypatch, volcano):
    replaced = '{"metadata":{"uid":"other"}}'
    remote = Mock(side_effect=[RunResult(0, "", ""), RunResult(0, replaced, "")])
    monkeypatch.setattr("theseus.execute.provider.volcano.kubectl", remote)
    assert not volcano.exists()
    assert not volcano.terminate()
    assert all(c.args[0] == "get" for c in remote.call_args_list)


def test_lookup_errors_are_inconclusive(monkeypatch, volcano):
    for target, handle in [
        ("ssh.run", SSHRunHandle(host="worker", pid=123, bootstrap="b", dispatch="d")),
        ("slurm.provider.run", SlurmRunHandle(host="login", job_id=123, job_name="x")),
        ("volcano.kubectl", volcano),
    ]:
        remote = Mock(return_value=RunResult(1, "", "backend unavailable"))
        monkeypatch.setattr(f"theseus.execute.provider.{target}", remote)
        with pytest.raises(RuntimeError, match="backend unavailable"):
            handle.exists()
        with pytest.raises(RuntimeError, match="backend unavailable"):
            handle.terminate()
        assert remote.call_count == 2


def test_scheduler_cancellation_errors_reach_caller(monkeypatch, volcano):
    slurm = SlurmRunHandle(host="login", job_id=123, job_name="train-abc")
    for target, handle, active in [
        ("slurm.provider.run", slurm, "123|RUNNING"),
        ("volcano.kubectl", volcano, '{"metadata":{"uid":"abc"}}'),
    ]:
        remote = Mock(side_effect=[
            RunResult(0, active, ""),
            RunResult(1, "", "cancellation denied"),
        ])
        monkeypatch.setattr(f"theseus.execute.provider.{target}", remote)
        with pytest.raises(RuntimeError, match="cancellation denied"):
            handle.terminate()
        assert remote.call_count == 2
