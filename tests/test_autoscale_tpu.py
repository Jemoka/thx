"""Exercise the public TPU lifecycle with an offline gcloud double."""

from contextlib import closing
import json
import sqlite3
import subprocess

import pytest
from typer.testing import CliRunner

from contrib.autoscale.action.provision import ProvisionAction
from contrib.autoscale.cli.app import app
from contrib.autoscale.daemon import Daemon

from contrib.autoscale.compute.tpu.capacity import TPUProvisionedCompute
from contrib.autoscale.compute.tpu.provider import TPUComputeProvider
from contrib.autoscale.status import ComputeLifecycleState as State
from theseus.base.chip import SUPPORTED_CHIPS


class Compute:
    def __init__(self):
        self.resources = {}
        self.instances = []
        self.calls = []
        self.ssh = []
        self.booting = set()
        self.reject = None
        self.lose_response = False

    def __call__(self, argv, **kwargs):
        assert argv[:2] == ["gcloud", "compute"]
        if argv[2] == "ssh":
            self.ssh.append((argv, kwargs["input"]))
            if self.reject == ("ssh", argv[3]):
                return subprocess.CompletedProcess(argv, 1, "", "ssh failed")
            output = "" if argv[3] in self.booting else "ready\n"
            return subprocess.CompletedProcess(argv, 0, output, "")
        assert "--quiet" in argv and "--format=json" in argv
        assert "--project=demo" in argv
        self.calls.append(argv)
        collection = argv[2]
        action = argv[4 if collection == "instance-groups" else 3]
        name = argv[next(i for i, arg in enumerate(argv) if arg.startswith("--")) - 1]
        flags = dict(arg.split("=", 1) for arg in argv if "=" in arg)
        key = collection, name
        if (collection, action) == self.reject:
            return subprocess.CompletedProcess(argv, 1, "", "Permission denied")
        if collection == "operations":
            return subprocess.CompletedProcess(argv, 0, json.dumps(self.operations), "")
        if action == "list":
            groups = [
                dict(data, name=resource)
                for (kind, resource), data in self.resources.items()
                if kind == collection and resource in flags["--filter"]
            ]
            return subprocess.CompletedProcess(argv, 0, json.dumps(groups), "")
        if action == "create":
            assert key not in self.resources
            self.resources[key] = {
                "description": flags["--description"],
                "targetSize": int(flags.get("--size", 0)),
            }
            if self.lose_response and collection == "instance-groups":
                raise subprocess.TimeoutExpired(argv, 300)
        elif key not in self.resources:
            return subprocess.CompletedProcess(argv, 1, "", f"The resource 'projects/demo/{collection}/{name}' was not found")
        elif action == "resize":
            self.resources[key]["targetSize"] = int(flags["--size"])
        elif action == "delete":
            del self.resources[key]
        elif action == "list-instances":
            rows = [dict(vm, instance=f"zones/us-east5-a/instances/{name}-{i}") for i, vm in enumerate(self.instances)]
            return subprocess.CompletedProcess(argv, 0, json.dumps(rows), "")
        else:
            assert action == "describe"
        return subprocess.CompletedProcess(argv, 0, json.dumps(self.resources.get(key)), "")


@pytest.fixture
def compute(monkeypatch):
    cloud = Compute()
    monkeypatch.setattr(subprocess, "run", cloud)
    return cloud


@pytest.fixture
def provider():
    return TPUComputeProvider.model_validate(dict(
        project="demo", zone="us-east5-a", chip=SUPPORTED_CHIPS["tpu-v6e"],
        start_policy="flex-start", topologies=["2x2", "2x4", "8x8"],
    ))


@pytest.mark.parametrize("count,vms", [(4, 1), (8, 2), (64, 16)])
def test_mig_lifecycle(compute, provider, count, vms):
    handle = provider.provision("attempt", chip=provider.chip, count=count, single_use=True)
    assert handle.allocation_id == "attempt"
    assert handle.vm_count == vms
    template, *policies, group = [args for args in compute.calls if "create" in args]
    assert "--instance-template-region=us-east5" in template
    assert "--machine-type=ct6e-standard-4t" in template
    assert "--provisioning-model=FLEX_START" in template
    assert "--instance-termination-action=DELETE" in template
    assert "--max-run-duration=4h" in template
    assert ("--no-restart-on-failure" in template) == (vms == 1)
    assert "--zone=us-east5-a" in group
    assert "--base-instance-name=attempt" in group
    assert {name for _, name in compute.resources} == {"attempt"}
    assert f"--size={vms}" in group
    assert f"--template=projects/demo/regions/us-east5/instanceTemplates/{handle.allocation_id}" in group
    assert ("--target-size-policy-mode=bulk" in group) == (vms > 1)
    if vms > 1:
        policy, = policies
        assert "--region=us-east5" in policy and "--type=high-throughput" in policy
        assert f"--workload-policy=projects/demo/regions/us-east5/resourcePolicies/{handle.allocation_id}" in group
        assert f"--accelerator-topology={ '2x4' if count == 8 else '8x8' }" in policy
    else:
        assert not policies
        assert not any(arg.startswith("--workload-policy=") for arg in group)
    assert TPUProvisionedCompute.status([handle]) == [State.ADMITTED]
    compute.instances = [{"instanceStatus": "PROVISIONING", "currentAction": "CREATING"}]
    assert TPUProvisionedCompute.status([handle]) == [State.PROVISIONING]
    compute.instances = [{"instanceStatus": "RUNNING", "currentAction": "NONE"}] * vms
    assert TPUProvisionedCompute.status([handle]) == [State.READY]
    compute.instances[0] = {"instanceStatus": "TERMINATED"}
    assert TPUProvisionedCompute.status([handle]) == [State.FAILED]
    restored = TPUProvisionedCompute.model_validate_json(handle.model_dump_json())
    restored.terminate()
    restored.terminate()
    assert not compute.resources
    assert [args[2] for args in compute.calls if "delete" in args] == [
        "instance-groups", *(["resource-policies"] if vms > 1 else []), "instance-templates",
    ]


@pytest.mark.parametrize("policy,model", [("spot", "SPOT"), ("on-demand", "STANDARD"), ("reserved", "STANDARD")])
def test_template_options(compute, provider, policy, model):
    config = provider.model_dump()
    config.update(start_policy=policy, service_account="test@example.org", network="net", subnetwork="sub")
    if policy == "reserved":
        config["reservation"] = "demo-reservation"
    TPUComputeProvider.model_validate(config).provision("test", chip=provider.chip, count=4)
    template = next(args for args in compute.calls if "create" in args)
    assert f"--provisioning-model={model}" in template
    assert {"--service-account=test@example.org", "--network=net", "--subnet=sub", "--region=us-east5"} <= set(template)
    assert ("--reservation=demo-reservation" in template) == (policy == "reserved")
    assert not any(arg.startswith("--max-run-duration=") for arg in template)


def test_lost_response_and_retry(compute, provider):
    compute.lose_response = True
    capacity = provider.provision("lost", chip=provider.chip, count=4)
    assert provider.provision("lost", chip=provider.chip, count=4) == capacity
    with pytest.raises(RuntimeError, match="unrelated"):
        provider.provision("lost", chip=provider.chip, count=8)
    assert len(compute.resources) == 2
    compute.resources["instance-groups", capacity.allocation_id]["description"] = "someone else"
    with pytest.raises(RuntimeError, match="unrelated"):
        capacity.terminate()
    assert not any("delete" in args for args in compute.calls)


@pytest.mark.parametrize("resource", ["instance-templates", "resource-policies", "instance-groups"])
def test_rejected_create_cleans_up(compute, provider, resource):
    compute.reject = resource, "create"
    with pytest.raises(RuntimeError, match="Permission denied"):
        provider.provision("bad", chip=provider.chip, count=8)
    assert not compute.resources


def test_inconclusive_lookup_and_invalid_size(compute, provider):
    with pytest.raises(ValueError, match="topology"):
        provider.provision("bad", chip=provider.chip, count=24)
    assert not compute.calls
    compute.reject = "instance-groups", "describe"
    with pytest.raises(RuntimeError, match="Permission denied"):
        provider.provision("unknown", chip=provider.chip, count=4)
    assert len(compute.calls) == 1


@pytest.mark.parametrize(
    "family,shape,count,machine,vms",
    [
        ("tpu-v6e", "1x1", 1, "ct6e-standard-1t", 1),
        ("tpu-v5e", "2x4", 8, "ct5lp-hightpu-8t", 1),
        ("tpu-v5e", "4x8", 32, "ct5lp-hightpu-4t", 8),
        ("tpu-v5p", "2x2x1", 4, "ct5p-hightpu-4t", 1),
        ("tpu-v5p", "16x16x24", 6144, "ct5p-hightpu-4t", 1536),
    ],
)
def test_machine_layout(compute, provider, family, shape, count, machine, vms):
    config = provider.model_dump()
    config.update(chip=SUPPORTED_CHIPS[family], topologies=[shape], max_run_hours=168)
    tpu = TPUComputeProvider.model_validate(config)
    handle = tpu.provision("layout", chip=tpu.chip, count=count)
    template = next(args for args in compute.calls if "create" in args)
    assert f"--machine-type={machine}" in template
    assert "--max-run-duration=168h" in template
    assert handle.allocation_id == "layout"
    assert handle.vm_count == vms


def test_resume_partial_creation_and_cleanup(compute, provider):
    handle = provider.provision("restart", chip=provider.chip, count=8)
    del compute.resources["instance-groups", handle.allocation_id]
    compute.calls.clear()
    assert provider.provision("restart", chip=provider.chip, count=8) == handle
    assert [args[2] for args in compute.calls if "create" in args] == ["instance-groups"]
    compute.reject = "resource-policies", "delete"
    with pytest.raises(RuntimeError, match="Permission denied"):
        handle.terminate()
    assert ("instance-templates", handle.allocation_id) in compute.resources
    compute.reject = None
    handle.terminate()
    assert not compute.resources


def test_original_error_survives_cleanup_failure(compute, provider, monkeypatch):
    compute.reject = "instance-groups", "create"
    from unittest.mock import Mock

    monkeypatch.setattr(
        TPUProvisionedCompute, "terminate", Mock(side_effect=RuntimeError("cleanup denied"))
    )
    with pytest.raises(RuntimeError) as caught:
        provider.provision("failure", chip=provider.chip, count=4)
    assert str(caught.value) == "Permission denied"
    assert "cleanup denied" in caught.value.__notes__[0]


def test_instance_error_reaches_caller(compute, provider):
    handle = provider.provision("pending", chip=provider.chip, count=4)
    compute.instances = [
        {"currentAction": "CREATING", "lastAttempt": {"errors": {
            "errors": [{"message": "TPU quota exceeded"}]
        }}}
    ]
    with pytest.raises(RuntimeError, match="^TPU quota exceeded$"):
        TPUProvisionedCompute.status([handle])
    compute.instances[0].update(instanceStatus="RUNNING", currentAction="NONE")
    assert TPUProvisionedCompute.status([handle]) == [State.READY]


def test_bulk_status_preserves_order_and_state(compute, provider):
    small = provider.provision("small", chip=provider.chip, count=4)
    big = provider.provision("big", chip=provider.chip, count=8)
    finished = small.model_copy(update={"state": State.ENDED})
    compute.calls.clear()
    assert TPUProvisionedCompute.status([]) == []
    assert TPUProvisionedCompute.status([finished]) == [State.ENDED]
    assert not compute.calls
    compute.instances = [{"instanceStatus": "RUNNING", "currentAction": "NONE"}]
    states = TPUProvisionedCompute.status([big, finished, small])
    assert states == [State.PROVISIONING, State.ENDED, State.READY]
    assert small.state is State.ADMITTED and small.poll_interval == 10
    assert [args[4] for args in compute.calls] == ["list", "list-instances", "list-instances"]
    assert "--zones=us-east5-a" in compute.calls[0]
    ready = big.model_copy(update={"state": State.READY})
    assert TPUProvisionedCompute.status([ready]) == [State.FAILED]


def test_inconclusive_item_and_batch_failure(compute, provider):
    a = provider.provision("a", chip=provider.chip, count=4)
    b = provider.provision("b", chip=provider.chip, count=4)
    compute.resources["instance-groups", a.allocation_id]["description"] = "unrelated"
    assert TPUProvisionedCompute.status([a, b]) == [None, State.ADMITTED]
    compute.reject = "instance-groups", "list"
    with pytest.raises(RuntimeError, match="Permission denied"):
        TPUProvisionedCompute.status([a, b])
    other = provider.model_copy(update={"zone": "us-east5-b"}).provision(
        "other", chip=provider.chip, count=4
    )
    assert TPUProvisionedCompute.status([a, other, b]) == [None, State.ADMITTED, None]


@pytest.mark.parametrize(
    "topology,expected",
    [
        ("FAILED", State.FAILED),
        ("REACTIVATING", State.PROVISIONING),
        ("ACTIVATING", State.PROVISIONING),
        ("ACTIVE", State.READY),
    ],
)
def test_slice_state_overrides_running_vms(compute, provider, topology, expected):
    handle = provider.provision("slice", chip=provider.chip, count=8)
    group = compute.resources["instance-groups", handle.allocation_id]
    group["status"] = {"appliedAcceleratorTopologies": [{"state": topology}]}
    compute.instances = [{"instanceStatus": "RUNNING", "currentAction": "NONE"}] * 2
    assert TPUProvisionedCompute.status([handle]) == [expected]


def test_spot_preemption_leaves_group(compute, provider):
    spot = TPUComputeProvider.model_validate(dict(provider.model_dump(), start_policy="spot"))
    handle = spot.provision("spot", chip=spot.chip, count=4)
    template, group = [args for args in compute.calls if "create" in args]
    assert not any(arg.startswith("--instance-termination-action") for arg in template)
    assert "--default-action-on-vm-failure=do-nothing" in group
    compute.instances = [{"currentAction": "NONE"}]
    assert TPUProvisionedCompute.status([handle]) == [State.PROVISIONING]
    ready = handle.model_copy(update={"state": State.READY})
    assert TPUProvisionedCompute.status([ready]) == [State.FAILED]
    assert ("instance-groups", handle.allocation_id) in compute.resources


def test_slice_recovery_keeps_same_attempt(compute, provider):
    handle = provider.provision("recover", chip=provider.chip, count=8)
    ready = handle.model_copy(update={"state": State.READY})
    group = compute.resources["instance-groups", handle.allocation_id]
    group["status"] = {"appliedAcceleratorTopologies": [{"state": "REACTIVATING"}]}
    assert TPUProvisionedCompute.status([ready]) == [State.PROVISIONING]
    repairing = ready.model_copy(update={"state": State.PROVISIONING})
    group["status"] = {"appliedAcceleratorTopologies": [{"state": "ACTIVE"}]}
    compute.instances = [{"instanceStatus": "RUNNING", "currentAction": "NONE"}] * 2
    assert TPUProvisionedCompute.status([repairing]) == [State.READY]


@pytest.mark.parametrize("prior", [State.ADMITTED, State.PROVISIONING, State.READY, State.FAILED])
def test_confirmed_group_deletion_starts_retirement(compute, provider, prior):
    a = provider.provision("a", chip=provider.chip, count=4).model_copy(update={"state": prior})
    b = provider.provision("b", chip=provider.chip, count=4)
    del compute.resources["instance-groups", a.allocation_id]
    compute.reject = "instance-groups", "describe"
    assert TPUProvisionedCompute.status([a, b]) == [None, State.ADMITTED]
    compute.reject = None
    assert TPUProvisionedCompute.status([a, b]) == [State.TERMINATING, State.ADMITTED]


def test_failed_group_stays_failed_until_deleted(compute, provider):
    handle = provider.provision("lost", chip=provider.chip, count=4)
    failed = handle.model_copy(update={"state": State.FAILED})
    compute.instances = [{"instanceStatus": "RUNNING", "currentAction": "NONE"}]
    assert TPUProvisionedCompute.status([failed]) == [State.FAILED]
    failed.terminate()
    assert TPUProvisionedCompute.status([failed]) == [State.TERMINATING]


@pytest.fixture
def inventory(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        """compute:
  east:
    type: tpu
    project: demo
    zone: us-east5-a
    chip: tpu-v6e
    topologies: [2x2, 2x4]
    start_policy: spot
storage:
  private:
    type: juicefs
    metadata_url: redis://private/1
"""
    )
    return path


def test_cli_queues_snapshot_before_daemon_start(compute, inventory, tmp_path):
    path = tmp_path / "ledger.sqlite"
    runner = CliRunner()
    options = ["--database", str(path)]
    result = runner.invoke(app, [
        "provision", "my-run", "east", "tpu-v6e", "8", "--single-use", "--config", str(inventory), *options
    ])
    assert result.exit_code == 0, result.output
    assert result.output == (
        "Queued my-run\n"
        "8 tpu-v6e chips in us-east5-a (spot)\n"
    )
    assert not compute.calls
    inventory.unlink()
    result = runner.invoke(app, ["daemon", "--once", *options])
    assert result.exit_code == 0, result.output
    with closing(sqlite3.connect(path)) as db:
        payload, error = db.execute(
            "SELECT action, error FROM actions WHERE schedule IS NULL"
        ).fetchone()
        assert error is None
        assert "redis" not in payload and "private" not in payload
        assert json.loads(payload)["provider"]["name"] == "east"
        identity, handle, state = db.execute("SELECT identity, handle, state FROM resources").fetchone()
        assert identity == json.loads(payload)["allocation_id"] == json.loads(handle)["allocation_id"] == "my-run"
        assert json.loads(handle)["single_use"] is True
        assert json.loads(handle)["zone"] == "us-east5-a"
        assert state == State.ADMITTED
        template = next(args for args in compute.calls if "create" in args)
        assert "--no-restart-on-failure" in template
        compute.instances = [{"instanceStatus": "RUNNING", "currentAction": "NONE"}] * 2
        Daemon(db).tick()
        assert db.execute("SELECT state FROM resources").fetchone() == (State.READY,)


@pytest.mark.parametrize("args", [
    ["unknown", "tpu-v6e", "4"], ["east", "bogus", "4"],
    ["east", "h100", "4"], ["east", "tpu-v6e", "16"], ["east", "tpu-v6e", "0"],
])
def test_rejected_cli_request_never_queues(compute, inventory, tmp_path, args):
    path = tmp_path / "ledger.sqlite"
    result = CliRunner().invoke(app, [
        "provision", "my-run", *args, "--config", str(inventory), "--database", str(path)
    ])
    assert result.exit_code == 2
    assert not path.exists() and not compute.calls


@pytest.mark.parametrize("saved", [False, True])
def test_resume_interrupted_submission(compute, provider, saved):
    action = ProvisionAction(
        allocation_id="my-run",
        provider=provider.model_copy(update={"name": "east"}), chip=provider.chip, count=4,
    )
    with closing(sqlite3.connect(":memory:")) as db:
        worker = Daemon(db)
        worker.tick()
        worker.queue.enqueue(action)
        assert worker.queue.claim() is not None
        if saved:
            action.execute(worker)
            db.rollback()  # Simulate a crash before action completion.
        else:
            provider.provision("my-run", chip=provider.chip, count=4)
        compute.calls.clear()
        worker = Daemon(db)
        worker.tick()
        assert not any("create" in args for args in compute.calls)
        assert all("describe" in args for args in compute.calls)
        assert db.execute("SELECT identity FROM resources").fetchall() == [("my-run",)]
        assert db.execute("SELECT attempts, error FROM actions WHERE schedule IS NULL").fetchall() == [(2, None)]
        compute.calls.clear()
        row = worker.queue.enqueue(action)
        worker.tick()
        assert db.execute("SELECT error FROM actions WHERE id = ?", (row,)).fetchone() == (
            "Allocation 'my-run' already exists",
        )
        assert not compute.calls


def test_daemon_preserves_provision_error(compute, provider):
    compute.reject = "instance-templates", "create"
    with closing(sqlite3.connect(":memory:")) as db:
        worker = Daemon(db)
        worker.tick()
        request = ProvisionAction(
            allocation_id="my-run",
            provider=provider.model_copy(update={"name": "east"}), chip=provider.chip, count=4,
        )
        row = worker.queue.enqueue(request)
        worker.tick()
        assert db.execute(
            "SELECT error, finished_at IS NOT NULL FROM actions WHERE id = ?", (row,)
        ).fetchone() == ("Permission denied", 1)
        assert db.execute("SELECT * FROM resources").fetchall() == []


@pytest.mark.parametrize("allocation_id", ["", "Bad", "a_b", "-bad", "bad-", "1bad", "a" * 59])
def test_invalid_allocation_id_never_reaches_cloud(compute, provider, allocation_id):
    with pytest.raises(ValueError, match="allocation_id"):
        provider.provision(allocation_id=allocation_id, chip=provider.chip, count=4)
    assert not compute.calls


def test_duplicate_allocation_is_rejected_before_provisioning(compute, inventory, tmp_path):
    args = [
        "provision", "a" * 58, "east", "tpu-v6e", "4",
        "--config", str(inventory), "--database", str(tmp_path / "queue.sqlite"),
    ]
    runner = CliRunner()
    assert runner.invoke(app, args).exit_code == 0
    assert runner.invoke(app, args).exit_code == 0
    with closing(sqlite3.connect(tmp_path / "queue.sqlite")) as db:
        worker = Daemon(db)
        worker.tick()
        compute.calls.clear()
        worker.tick()
        assert "already exists" in db.execute(
            "SELECT error FROM actions WHERE error IS NOT NULL"
        ).fetchone()[0]
        assert db.execute("SELECT count(*) FROM resources").fetchone() == (1,)
        with db:
            db.execute("DELETE FROM actions WHERE finished_at IS NOT NULL")
    duplicate = runner.invoke(app, args)
    assert duplicate.exit_code == 2
    assert "already exists" in duplicate.output
    assert not compute.calls


def test_work_before_ready_and_commands_on_all_hosts(compute, provider):
    handle = provider.model_copy(update={"ramfs_gib": 12}).provision(
        "workers", chip=provider.chip, count=8
    )
    compute.instances = [{"instanceStatus": "RUNNING", "currentAction": "NONE"}] * 2
    compute.reject = ("ssh", "workers-1")
    with pytest.raises(RuntimeError, match="ssh failed"):
        TPUProvisionedCompute.status([handle])
    assert sorted(argv[3] for argv, _ in compute.ssh) == ["workers-0", "workers-1"]
    for _, probe in compute.ssh:
        assert "findmnt" in probe and str(12 * 1024**3) in probe
        assert "mount " not in probe and "mkdir" not in probe and "sudo" not in probe
    compute.reject = None
    compute.booting.add("workers-1")
    assert TPUProvisionedCompute.status([handle]) == [State.PROVISIONING]
    compute.booting.clear()
    assert TPUProvisionedCompute.status([handle]) == [State.READY]
    compute.ssh.clear()
    ready = handle.model_copy(update={"state": State.READY})
    assert TPUProvisionedCompute.status([ready]) == [State.READY]
    assert not compute.ssh
    assert len(handle.execute("echo test")) == 2
    for rank, (argv, script) in enumerate(sorted(compute.ssh)):
        assert "echo test" not in argv
        assert script == f"export THESEUS_MACHINE_INDEX={rank}\necho test"
    compute.instances.pop()
    with pytest.raises(RuntimeError, match="missing workers"):
        handle.execute("must not run")


def test_preemption_evidence_and_mig_recovery(compute, provider):
    from datetime import datetime

    spot = TPUComputeProvider.model_validate(dict(provider.model_dump(), start_policy="spot"))
    handle = spot.provision("lost", chip=provider.chip, count=4)
    group = compute.resources["instance-groups", "lost"]
    group["creationTimestamp"] = "2026-01-01T01:00:00Z"
    compute.instances = [{"id": "123", "instanceStatus": "TERMINATED"}]
    event = {
        "operationType": "compute.instances.preempted", "status": "DONE",
        "targetLink": "zones/us-east5-a/instances/lost-0", "targetId": "456",
        "insertTime": "2026-01-01T01:01:00Z",
    }
    compute.operations = [event]
    assert not handle.preempted(None)
    event["targetId"] = "123"
    assert not handle.preempted(datetime.fromisoformat("2026-01-01T01:02:00Z").timestamp())
    assert handle.preempted(None)
    assert "--zones=us-east5-a" in compute.calls[-1]
    assert not handle.drain()
    assert group["targetSize"] == 0
    assert not handle.drain()
    compute.instances = []
    assert handle.drain()
    handle.restore()
    handle.restore()
    assert group["targetSize"] == 1
    assert len([args for args in compute.calls if "resize" in args]) == 2
    del compute.resources["instance-groups", "lost"]
    assert not handle.preempted(None)
    assert not handle.drain()
    with pytest.raises(RuntimeError, match="Cannot restore"):
        handle.restore()


@pytest.mark.parametrize("size", [12, 50])
def test_work_mount_runs_at_boot_once_per_host(compute, provider, size, monkeypatch):
    from contrib.autoscale.paths import WORK

    configured = provider.model_copy(update={"ramfs_gib": size})
    configured.provision("boot", chip=provider.chip, count=4)
    template = next(args for args in compute.calls if "create" in args)
    metadata = next(arg for arg in template if arg.startswith("--metadata="))
    script = metadata.removeprefix("--metadata=^@^startup-script=")
    assert script.startswith("#!/bin/bash\n")
    # Exercise the actual rendered script without touching the host mount table.
    monkeypatch.undo()
    stubs = """
mkdir() { :; }
mountpoint() { test "$mounted" = yes; }
mount() { echo "$*"; mounted=yes; }
mounted=no
"""
    result = subprocess.run(
        ["bash"], input=stubs + script + script, capture_output=True, text=True, check=True
    )
    assert result.stdout.splitlines() == [
        f"-t tmpfs -o size={size}G,mode=1777 tmpfs {WORK}"
    ]


def test_monitor_removes_orphans_after_external_deletion(compute, provider):
    from contrib.autoscale.action.monitor import MonitorAction
    from contrib.autoscale.action.status import StatusAction

    handle = provider.provision("orphan", chip=provider.chip, count=4)
    del compute.resources["instance-groups", "orphan"]
    with closing(sqlite3.connect(":memory:")) as db:
        worker = Daemon(db)
        with db:
            db.execute("INSERT INTO resources VALUES ('tpu','orphan',?, 'ready')",
                       (handle.model_dump_json(exclude={"state"}),))
            db.execute("INSERT INTO jobs (allocation_id, storage, dispatch) VALUES ('orphan', 'data', '{}')")
            StatusAction(kind="tpu").execute(worker)
        assert db.execute("SELECT state FROM resources").fetchone() == ("terminating",)
        compute.reject = ("instance-templates", "delete")
        MonitorAction().execute(worker)
        assert db.execute("SELECT state FROM jobs").fetchone() == ("failed",)
        assert db.execute("SELECT state FROM resources").fetchone() == ("terminating",)
        assert set(compute.resources) == {("instance-templates", "orphan")}
        compute.reject = None
        MonitorAction().execute(worker)
        assert not compute.resources
        assert db.execute("SELECT state FROM resources").fetchone() == ("ended",)


@pytest.mark.parametrize("claimed", [False, True])
def test_delete_allocation_during_provision(compute, inventory, tmp_path, claimed):
    from contrib.autoscale.action.monitor import MonitorAction

    path = tmp_path / "ledger.sqlite"
    options = ["--database", str(path)]
    runner = CliRunner()
    with closing(sqlite3.connect(path)) as db:
        worker = Daemon(db)
        worker.tick()
        result = runner.invoke(app, [
            "provision", "train", "east", "tpu-v6e", "4", "--config", str(inventory), *options
        ])
        assert result.exit_code == 0, result.output
        if claimed:
            assert worker.queue.claim() is not None
        result = runner.invoke(app, ["delete", "allocation", "train", *options])
        assert result.exit_code == 0, result.output
        assert not compute.calls
        if claimed:
            worker = Daemon(db)
            worker.tick()
            worker.tick()
            assert db.execute("SELECT state FROM resources").fetchone() == ("terminating",)
            MonitorAction().execute(worker)
            assert db.execute("SELECT state FROM resources").fetchone() == ("ended",)
        else:
            assert worker.queue.claim() is None
        assert not compute.resources

@pytest.mark.parametrize("model", ["spot", "flex-start"])
def test_pending_stockout_is_still_admitted(compute, provider, model):
    provider = TPUComputeProvider.model_validate(dict(provider.model_dump(), start_policy=model))
    item = provider.provision("queued", chip=provider.chip, count=8)
    group = compute.resources["instance-groups", item.allocation_id]
    group["status"] = {"appliedAcceleratorTopologies": [{"state": "ACTIVATING"}]}
    assert item.status([item]) == [State.ADMITTED]
    compute.instances = [{"currentAction": "CREATING"} for _ in range(2)]
    assert item.status([item]) == [State.ADMITTED]
    errors = [{"code": "ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS", "message": "Waiting for resources."}]
    for vm in compute.instances:
        vm.update(instanceStatus="PENDING", lastAttempt={"errors": {"errors": errors}})
    assert item.status([item]) == [State.ADMITTED]
    assert not compute.ssh
    for status in ("STAGING", "PROVISIONING"):
        compute.instances[0]["instanceStatus"] = status
        assert item.status([item]) == [State.PROVISIONING]
    staging = item.model_copy(update={"state": State.PROVISIONING})
    compute.instances[0]["instanceStatus"] = "STOPPING"
    assert item.status([staging]) == [State.PROVISIONING]
    compute.instances[0]["instanceStatus"] = "PENDING"
    assert item.status([staging]) == [State.PROVISIONING]
    errors.insert(0, {"code": "VM_MIN_COUNT_NOT_REACHED", "message": "Missing workers"})
    assert item.status([staging]) == [State.PROVISIONING]
    errors.append({"code": "QUOTA_EXCEEDED", "message": "Quota exceeded"})
    with pytest.raises(RuntimeError, match="^Quota exceeded$"):
        item.status([item])
    del errors[1:]
    with pytest.raises(RuntimeError, match="^Missing workers$"):
        item.status([item])
