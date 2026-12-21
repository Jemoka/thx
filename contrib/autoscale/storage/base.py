"""Named persistent roots shared across compute allocations."""

from abc import abstractmethod
from typing import Annotated, TYPE_CHECKING

from pydantic import ConfigDict, StringConstraints

from contrib.autoscale.status import StatusMixin, StorageLifecycleState


if TYPE_CHECKING:
    from contrib.autoscale.compute.capacity import ProvisionedCompute


class StorageProvider(StatusMixin):
    model_config = ConfigDict(hide_input_in_errors=True)

    state: StorageLifecycleState = StorageLifecycleState.ADMITTED
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

    @property
    def ready(self) -> bool:
        return self.state is StorageLifecycleState.READY

    @abstractmethod
    def setup(self) -> None:
        """Ensure the named root exists. Repeated calls must be safe."""

    @abstractmethod
    def attach(self, compute: "ProvisionedCompute") -> None:
        """Ensure ROOT is mounted on every host of an idle allocation."""
