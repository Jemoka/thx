"""One TPU slice backed by a zonal managed instance group."""

from datetime import datetime
import json
from loguru import logger
from pydantic import PositiveInt
import subprocess
from typing import Any, ClassVar, Self, TYPE_CHECKING

from contrib.autoscale.paths import LOG_DIR, ROOT, WORK

from contrib.autoscale.compute.capacity import ProvisionedCompute
from contrib.autoscale.compute.tpu.gcloud import ComputeResource, run_compute
from contrib.autoscale.status import ComputeLifecycleState as State, LifecycleState
from theseus.execute.provider.tpu.utils import members, place, run
from theseus.execute.provider.utils import RunResult, ShipResult

if TYPE_CHECKING:
    from theseus.execute.dispatch import DispatchSpec


class TPUProvisionedCompute(ProvisionedCompute):
    poll_interval: ClassVar[float] = 10

    project: str
    zone: str
    owner: str
    vm_count: PositiveInt
    ramfs_gib: PositiveInt = 50

    @property
    def region(self) -> str:
        return self.zone.rsplit("-", 1)[0]

    @property
    def template(self) -> ComputeResource:
        return ComputeResource(
            self.project,
            self.allocation_id,
            self.owner,
            "instance-templates",
            f"--region={self.region}",
        )

    @property
    def policy(self) -> ComputeResource:
        return ComputeResource(
            self.project,
            self.allocation_id,
            self.owner,
            "resource-policies",
            f"--region={self.region}",
        )

    @property
    def group(self) -> ComputeResource:
        return ComputeResource(
            self.project,
            self.allocation_id,
            self.owner,
            "instance-groups managed",
            f"--zone={self.zone}",
        )

    @classmethod
    def status(cls, items: list[Self]) -> list[LifecycleState | None]:
        observations: list[LifecycleState | None] = [None] * len(items)
        zones: dict[tuple[str, str], list[int]] = {}
        for index, item in enumerate(items):
            if item.state in (State.TERMINATING, State.ENDED):
                observations[index] = item.state
            else:
                zones.setdefault((item.project, item.zone), []).append(index)

        errors: list[Exception] = []
        for (project, zone), indices in zones.items():
            groups = {}
            if len(indices) > 1:
                names = " ".join(items[i].allocation_id for i in indices)
                try:
                    payload = run_compute(
                        project,
                        "instance-groups",
                        "managed",
                        "list",
                        f"--zones={zone}",
                        f"--filter=name=( {names} )",
                    )
                    groups = {group["name"]: group for group in json.loads(payload)}
                except (RuntimeError, subprocess.SubprocessError, ValueError) as error:
                    errors.append(error)
                    logger.warning("TPU | {}/{}: {}", project, zone, error)
                    continue
            for index in indices:
                item = items[index]
                try:
                    group = groups.get(item.allocation_id)
                    # Confirm absence directly before reporting a lost allocation.
                    if group is None:
                        group = item.group.describe()
                    else:
                        item.group.check_owner(group)
                    if group is None:
                        observations[index] = State.TERMINATING
                    elif (
                        item.state is State.FAILED
                        or group["targetSize"] != item.vm_count
                    ):
                        observations[index] = State.FAILED
                    else:
                        observations[index] = item._allocation_state(group)
                except (RuntimeError, subprocess.SubprocessError, ValueError) as error:
                    errors.append(error)
                    logger.warning("TPU | {}: {}", item.allocation_id, error)
        if errors and all(
            observations[i] is None for batch in zones.values() for i in batch
        ):
            raise errors[0]
        return observations

    def _allocation_state(
        self, group: dict[str, Any], instances: list[dict[str, Any]] | None = None
    ) -> State:
        # A multi-host slice can fail while its MIG and VM records still exist.
        topologies = group.get("status", {}).get("appliedAcceleratorTopologies", [])
        states = {topology.get("state") for topology in topologies}
        if "FAILED" in states:
            return State.FAILED
        if "REACTIVATING" in states:
            return State.PROVISIONING

        if instances is None:
            instances = json.loads(self.group.command("list-instances"))
        # Deleted VMs can retain a managed entry without an instanceStatus.
        if self.state is State.READY and (
            len(instances) < self.vm_count
            or any(not vm.get("instanceStatus") for vm in instances)
        ):
            return State.FAILED
        for vm in instances:
            # A failed placement can pass through STOPPING while the MIG
            # is still creating the slice. No running workload was lost.
            creating = vm.get("currentAction") == "CREATING" and self.state in (
                State.ADMITTED,
                State.PROVISIONING,
            )
            if not creating and vm.get("instanceStatus") in {
                "STOPPED",
                "TERMINATED",
                "STOPPING",
                "SUSPENDED",
            }:
                return State.FAILED
            errors = vm.get("lastAttempt", {}).get("errors", {}).get("errors", [])
            # Google retains the previous stockout while the next attempt stages.
            if creating or vm.get("instanceStatus") in {
                "PENDING",
                "STAGING",
                "PROVISIONING",
            }:
                stockouts = {
                    "ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS",
                    "ZONE_RESOURCE_POOL_EXHAUSTED",
                }
                if any(error.get("code") in stockouts for error in errors):
                    # Bulk placement also reports the unmet gang size. Without
                    # a stockout that diagnostic can signal another failure.
                    stockouts.add("VM_MIN_COUNT_NOT_REACHED")
                    errors = [
                        error for error in errors if error.get("code") not in stockouts
                    ]
            if errors and vm.get("instanceStatus") != "RUNNING":
                raise RuntimeError(
                    "\n".join(e.get("message") or json.dumps(e) for e in errors)
                )
        # ACTIVATING also covers the queue. A named entry may precede the VM.
        if self.state is State.ADMITTED and all(
            vm.get("instanceStatus") == "PENDING"
            or (not vm.get("instanceStatus") and vm.get("currentAction") == "CREATING")
            for vm in instances
        ):
            return State.ADMITTED
        workers = members(instances, self.vm_count)
        if workers and states <= {"ACTIVE"}:
            if self.state is not State.READY:
                # RUNNING can precede guest startup. Only observe the boot mount.
                probe = f"""
if test "$(findmnt -n -M {WORK} -o FSTYPE)" = tmpfs &&
   test "$(findmnt -bn -M {WORK} -o SIZE)" = {self.ramfs_gib * 1024**3} &&
   test -w {WORK}; then
    echo ready
fi
"""
                for result in run(self.project, self.zone, workers, probe):
                    if result.checked_stdout().strip() != "ready":
                        return State.PROVISIONING
            return State.READY
        return State.PROVISIONING

    def _workers(self, *, require_ready: bool) -> tuple[str, ...]:
        group = self.group.describe()
        if group is None or group["targetSize"] != self.vm_count:
            raise RuntimeError(f"Allocation {self.allocation_id} is unavailable")
        instances = json.loads(self.group.command("list-instances"))
        workers = members(instances, self.vm_count)
        if not workers:
            raise RuntimeError(f"Allocation {self.allocation_id} is missing workers")
        if require_ready and (
            self.state in (State.FAILED, State.TERMINATING, State.ENDED)
            or self._allocation_state(group, instances) is not State.READY
        ):
            raise RuntimeError(f"Capacity {self.allocation_id} expected ready")
        return workers

    def execute(self, command: str) -> list[RunResult]:
        return run(self.project, self.zone, self._workers(require_ready=False), command)

    def run(
        self, dispatch: "DispatchSpec", *, log_dir: str | None = None
    ) -> ShipResult:
        from theseus.execute.config import ClusterConfig, DispatchConfig
        from theseus.execute.provider import TPUConfig

        self.validate_dispatch(dispatch)
        workers = self._workers(require_ready=True)
        name = self.allocation_id
        host = TPUConfig(
            project=self.project,
            zone=self.zone,
            mig=name,
            cluster=name,
            chips={self.chip.name: self.count},
            env={"UV_CACHE_DIR": str(WORK / ".uv-cache")},
        )
        cluster = ClusterConfig(
            root=str(ROOT), work=str(WORK), log=log_dir or str(LOG_DIR)
        )
        config = DispatchConfig(clusters={name: cluster}, hosts={name: host})
        hardware = place(name, host, cluster, workers)
        return dispatch.model_copy(update={"hardware": hardware}).launch(config)

    def preempted(self, since: float | None) -> bool:
        group = self.group.describe()
        if group is None or group["targetSize"] != self.vm_count:
            return False
        created = datetime.fromisoformat(group["creationTimestamp"]).timestamp()
        members = {
            vm["instance"]: vm.get("id")
            for vm in json.loads(self.group.command("list-instances"))
        }
        operations = json.loads(
            run_compute(
                self.project,
                "operations",
                "list",
                f"--zones={self.zone}",
                "--filter=operationType=compute.instances.preempted",
            )
        )
        return any(
            op.get("operationType") == "compute.instances.preempted"
            and op.get("status") == "DONE"
            and not op.get("error")
            and op["targetLink"] in members
            and (
                not members[op["targetLink"]]
                or members[op["targetLink"]] == op.get("targetId")
            )
            and datetime.fromisoformat(op["insertTime"]).timestamp()
            >= max(created, since or 0)
            for op in operations
        )

    def drain(self) -> bool:
        group = self.group.describe()
        if group is None:
            return False
        if group["targetSize"] == self.vm_count:
            self.group.command("resize", "--size=0")
            return False
        return group["targetSize"] == 0 and not json.loads(
            self.group.command("list-instances")
        )

    def restore(self) -> None:
        group = self.group.describe()
        if group is None or group["targetSize"] not in (0, self.vm_count):
            raise RuntimeError(f"Cannot restore allocation {self.allocation_id}")
        if group["targetSize"] == 0:
            self.group.command("resize", f"--size={self.vm_count}")

    def terminate(self) -> None:
        self.group.delete()
        if self.vm_count > 1:
            self.policy.delete()
        self.template.delete()
