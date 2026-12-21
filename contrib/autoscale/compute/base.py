"""ComputeProvider contract for all-or-nothing chip requests."""

from abc import ABC, abstractmethod
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

from contrib.autoscale.compute.capacity import ProvisionedCompute

# === PUBLIC CONTRACTS WITH theseus ===
# Chip is the immutable hardware catalog key used for capacity and requests.
from theseus.base.chip import Chip


class ComputeProvider(BaseModel, ABC):
    """A configured backend that packs requested chips onto as few hosts as possible."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None
    ) = None

    @abstractmethod
    def capacity(self) -> dict[Chip, int]:
        """Return the maximum provisionable count per chip type for one request."""

    @abstractmethod
    def supports(self, chip: Chip, count: int) -> bool:
        """Check whether this exact request fits a configured allocation shape."""

    @abstractmethod
    def provision(
        self, allocation_id: str, *, chip: Chip, count: int, single_use: bool = False
    ) -> ProvisionedCompute:
        """Submit or recover an allocation, retaining its single_use policy on the handle."""
