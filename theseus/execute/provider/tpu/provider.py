"""Dispatch one Theseus process per member of a zonal TPU MIG."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from shlex import quote
import subprocess
from tempfile import TemporaryDirectory
from typing import Literal, TYPE_CHECKING
from uuid import uuid4

from pydantic import PositiveInt

from theseus.base import SUPPORTED_CHIPS
from theseus.base.hardware import HardwareResult
from theseus.execute.bootstrap import generate
from theseus.execute.provider.base import Provider
from theseus.execute.provider.tpu.config import TPUConfig, chips_per_vm
from theseus.execute.provider.tpu.utils import copy, members, place, run
from theseus.execute.provider.utils import RunHandle, RunResult, ShipResult

if TYPE_CHECKING:
    from theseus.execute.combobulator import Combobulation
    from theseus.execute.config import DispatchConfig
    from theseus.execute.dispatch import DispatchSpec


def _pid(result: RunResult) -> int | None:
    value = result.stdout.strip()
    return int(value) if result.ok and value.isdecimal() and int(value) > 0 else None


class TPURunHandle(RunHandle):
    """Keep the original VM names and check launch identity before signalling."""

    kind: Literal["tpu"] = "tpu"
    project: str
    zone: str
    directory: str
    processes: dict[str, PositiveInt]

    def _probe(self, terminate: bool) -> bool:
        expected = quote(
            f"bash {self.directory}/bootstrap.sh {self.directory}/dispatch.json"
        )
        commands = [
            f"""args=$(ps -ww -p {pid} -o args=) || test $? -eq 1
if test "$args" = {expected}; then
    {"kill -TERM " + str(pid) if terminate else ":"}
    echo active
else
    echo absent
fi"""
            for pid in self.processes.values()
        ]
        results = run(
            self.project, self.zone, tuple(self.processes), commands, timeout=30
        )
        states = [result.checked_stdout().strip() for result in results]
        if set(states) - {"active", "absent"}:
            raise RuntimeError(f"Unexpected TPU process states: {states}")
        return "active" in states

    def exists(self) -> bool:
        return self._probe(False)

    def terminate(self) -> bool:
        return self._probe(True)


@dataclass(frozen=True)
class TPUProvider(Provider):
    name: str
    host: TPUConfig

    def solve(
        self, execution: Combobulation, config: DispatchConfig, timeout: float = 30
    ) -> HardwareResult | None:
        family, total = next(iter(self.host.chips.items()))
        if execution.chips and family not in execution.chips:
            return None
        minimum = execution.gpus
        if minimum is None:
            minimum = 0 if execution.cpus is not None and not execution.chips else 1
        if not 0 < minimum <= total:
            return None
        cluster = config.clusters.get(self.host.cluster)
        if cluster is None:
            raise ValueError(f"Unknown TPU cluster {self.host.cluster!r}")
        response = subprocess.run(
            [
                "gcloud",
                "compute",
                "instance-groups",
                "managed",
                "list-instances",
                self.host.mig,
                f"--project={self.host.project}",
                f"--zone={self.host.zone}",
                "--quiet",
                "--format=json",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if response.returncode:
            raise RuntimeError(response.stderr.strip())
        workers = members(
            json.loads(response.stdout), total // chips_per_vm(family, total)
        )
        return place(self.name, self.host, cluster, workers) if workers else None

    def ship(
        self, spec: DispatchSpec, config: DispatchConfig, timeout: float = 30
    ) -> ShipResult:
        if spec.hardware is None or not spec.hardware.hosts:
            raise ValueError("TPU dispatch requires resolved hardware")
        machines = spec.hardware.hosts
        workers = tuple(machine.instance or "" for machine in machines)
        host = self.host
        family, total = next(iter(host.chips.items()))
        width = chips_per_vm(family, total)
        chip = SUPPORTED_CHIPS[family]
        if (
            not all(workers)
            or len(set(workers)) != len(workers)
            or len(workers) * width != total
            or spec.hardware.total_chips != total
            or spec.hardware.chip != chip
            or host.cluster not in config.clusters
            or any(
                machine.name != self.name
                or machine.cluster.name != host.cluster
                or machine.resources != {chip: width}
                for machine in machines
            )
        ):
            raise ValueError("TPU dispatch must cover the configured slice")

        # Each VM has its own /tmp. A fresh directory isolates retries of the same nonce.
        directory = f"/tmp/theseus-{uuid4().hex}"
        bootstrap = f"{directory}/bootstrap.sh"
        dispatch = f"{directory}/dispatch.json"
        stem = "-".join(
            part.replace("/", "_")
            for part in (spec.project, spec.group, spec.name, spec.nonce)
        )
        log_dir = spec.hardware.hosts[0].cluster.log_dir
        logs = tuple(f"{log_dir}/{stem}.{i}.log" for i in range(len(workers)))
        with TemporaryDirectory(prefix="theseus-dispatch-") as temporary:
            staged = Path(temporary)
            (staged / "bootstrap.sh").write_text(generate())
            (staged / "dispatch.json").write_text(spec.model_dump_json())
            (staged / "dispatch.json").chmod(0o600)
            uploads = copy(host, workers, staged, directory, timeout)
        failure = next((result for result in uploads if not result.ok), None)
        handle = None
        ids: tuple[str, ...] = ()
        if failure is None:
            commands = [
                f"""umask 077
mkdir -p -- {quote(log_dir)}
export THESEUS_STDOUT_MANAGED=1
setsid nohup bash {bootstrap} {dispatch} >> {quote(log)} 2>&1 < /dev/null &
echo "$!" > {directory}/pid
cat {directory}/pid"""
                for log in logs
            ]
            launched = run(host.project, host.zone, workers, commands, timeout)
            # A lost SSH response can still leave a bootstrap running.
            if any(_pid(result) is None for result in launched):
                verified = run(
                    host.project, host.zone, workers, f"cat {directory}/pid", timeout
                )
                launched = [
                    probe if _pid(original) is None and _pid(probe) else original
                    for original, probe in zip(launched, verified, strict=True)
                ]
            processes = {}
            for worker, result in zip(workers, launched, strict=True):
                pid = _pid(result)
                if pid is not None:
                    processes[worker] = pid
                elif failure is None:
                    failure = (
                        result
                        if not result.ok
                        else RunResult(
                            1, "", f"Invalid PID from {worker}: {result.stdout!r}"
                        )
                    )
            if processes:
                handle = TPURunHandle(
                    project=host.project,
                    zone=host.zone,
                    directory=directory,
                    processes=processes,
                )
                if failure is not None:
                    handle.terminate()
                    handle = None
                else:
                    ids = tuple(map(str, processes.values()))
        return ShipResult(
            self.name,
            host.mig,
            directory,
            bootstrap,
            dispatch,
            logs,
            ids,
            failure or RunResult(0, "\n".join(ids), ""),
            handle,
        )
