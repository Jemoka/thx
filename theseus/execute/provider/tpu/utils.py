"""Placement and ordered Compute Engine operations on a TPU slice."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import subprocess
from typing import Any, TYPE_CHECKING

from theseus.base import SUPPORTED_CHIPS
from theseus.base.hardware import Cluster, ClusterMachine, HardwareResult
from theseus.execute.provider.tpu.config import TPUConfig
from theseus.execute.provider.utils import RunResult

if TYPE_CHECKING:
    from theseus.execute.config import ClusterConfig


def members(instances: list[dict[str, Any]], expected: int) -> tuple[str, ...]:
    """Return a complete, stable rank ordering or no placement."""
    names = {
        vm["instance"].rsplit("/", 1)[-1]
        for vm in instances
        if vm.get("instance")
        and vm.get("instanceStatus") == "RUNNING"
        and vm.get("currentAction") == "NONE"
    }
    return tuple(sorted(names)) if len(names) == len(instances) == expected else ()


def place(
    name: str, host: TPUConfig, cluster: "ClusterConfig", workers: tuple[str, ...]
) -> HardwareResult:
    """Assign the full slice to one process per VM."""
    family, total = next(iter(host.chips.items()))
    chip = SUPPORTED_CHIPS[family]
    if not workers or total % len(workers):
        raise ValueError("TPU slice requires an equal chip count on every VM")
    layout = Cluster(name=host.cluster, **asdict(cluster))
    return HardwareResult(
        chip=chip,
        total_chips=total,
        hosts=[
            ClusterMachine(
                name=name,
                instance=worker,
                cluster=layout,
                resources={chip: total // len(workers)},
                uv_groups=host.uv_groups,
                env=host.env,
            )
            for worker in workers
        ],
    )


def _compute(args: tuple[list[str], str | None, float]) -> RunResult:
    argv, script, timeout = args
    try:
        result = subprocess.run(
            ["gcloud", "compute", *argv],
            input=script,
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return RunResult(1, "", str(error))
    return RunResult(result.returncode, result.stdout, result.stderr)


def run(
    project: str,
    zone: str,
    workers: tuple[str, ...],
    command: str | list[str],
    timeout: float = 120,
) -> list[RunResult]:
    """Keep scripts and mount credentials off the gcloud command line."""
    scripts = [command] * len(workers) if isinstance(command, str) else command
    calls = [
        (
            [
                "ssh",
                worker,
                f"--project={project}",
                f"--zone={zone}",
                "--quiet",
                "--command=bash -se",
            ],
            f"export THESEUS_MACHINE_INDEX={rank}\n{script}",
            timeout,
        )
        for rank, (worker, script) in enumerate(zip(workers, scripts, strict=True))
    ]
    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(_compute, calls))


def copy(
    host: TPUConfig,
    workers: tuple[str, ...],
    source: Path,
    destination: str,
    timeout: float,
) -> list[RunResult]:
    """Stage an entire private launch directory on every worker."""
    calls = [
        (
            [
                "scp",
                "--recurse",
                str(source),
                f"{worker}:{destination}",
                f"--project={host.project}",
                f"--zone={host.zone}",
                "--quiet",
            ],
            None,
            timeout,
        )
        for worker in workers
    ]
    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(_compute, calls))
