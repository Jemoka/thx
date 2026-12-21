"""Observed infrastructure states, independent of workload execution."""

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import ClassVar, Self

from pydantic import BaseModel, ConfigDict


class ComputeLifecycleState(StrEnum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    PROVISIONING = "provisioning"
    READY = "ready"
    FAILED = "failed"
    TERMINATING = "terminating"
    ENDED = "ended"


class StorageLifecycleState(StrEnum):
    ADMITTED = "admitted"
    PROVISIONING = "provisioning"
    READY = "ready"
    FAILED = "failed"


LifecycleState = ComputeLifecycleState | StorageLifecycleState


class StatusMixin(BaseModel, ABC):
    """Poll one implementation at a time. The ledger applies observations."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    poll_interval: ClassVar[float | None] = None

    @classmethod
    @abstractmethod
    def status(cls, items: list[Self]) -> list[LifecycleState | None]:
        """Return one observation per input, in order, without mutating items.

        Return None for an inconclusive item. Raise if the entire lookup fails.
        """
