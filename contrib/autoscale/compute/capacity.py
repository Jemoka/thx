"""Lifecycle of a submitted allocation, including requests still in the queue."""

from abc import abstractmethod
from typing import Annotated, TYPE_CHECKING

from pydantic import PositiveInt, StringConstraints

from contrib.autoscale.status import ComputeLifecycleState, StatusMixin
from theseus.base.chip import Chip

if TYPE_CHECKING:
    from theseus.execute.dispatch import DispatchSpec
    from theseus.execute.provider.utils import RunResult
    from theseus.execute.provider import ShipResult


# Leave room for the MIG's hyphen and four-character VM suffix.
AllocationId = Annotated[
    str, StringConstraints(max_length=58, pattern=r"^[a-z]([-a-z0-9]*[a-z0-9])?$")
]


def validate_dispatch_shape(
    chip_name: str, count: int, dispatch: "DispatchSpec"
) -> None:
    job = dispatch.job
    if job.chips and chip_name not in job.chips:
        raise ValueError(f"Job does not accept {chip_name}")
    if job.gpus is not None and not 0 < job.gpus <= count:
        raise ValueError(f"Job requests {job.gpus} chips, allocation has {count}")


class ProvisionedCompute(StatusMixin):
    """A serializable handle to one allocation and its requested chip count."""

    state: ComputeLifecycleState = ComputeLifecycleState.ADMITTED
    allocation_id: AllocationId
    chip: Chip
    count: PositiveInt
    single_use: bool = False

    @abstractmethod
    def execute(self, command: str) -> list["RunResult"]:
        """Run with THESEUS_MACHINE_INDEX set on each host, returning results in host order."""

    def validate_dispatch(self, dispatch: "DispatchSpec") -> None:
        validate_dispatch_shape(self.chip.name, self.count, dispatch)

    @abstractmethod
    def run(
        self, dispatch: "DispatchSpec", *, log_dir: str | None = None
    ) -> "ShipResult":
        """Validate readiness and dispatch one job after storage attachment."""

    def preempted(self, since: float | None) -> bool:
        """Only confirmed preemption authorizes replacing the workers."""
        return False

    def drain(self) -> bool:
        """Remove preempted workers. Return True once all workers are gone."""
        raise NotImplementedError

    def restore(self) -> None:
        """Request replacement workers under the same allocation ID."""
        raise NotImplementedError

    @abstractmethod
    def terminate(self) -> None:
        """Cancel pending work and release even partial allocations.

        Return once cleanup is confirmed. Repeating cleanup must be safe.
        """
