"""Serializable instructions. Each submission has its own SQLite row."""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, PositiveFloat

if TYPE_CHECKING:
    from contrib.autoscale.daemon import Daemon


class Action(BaseModel, ABC):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    type: str
    backoff: PositiveFloat | None = None

    @abstractmethod
    def execute(self, daemon: "Daemon") -> None:
        """Perform one unit of work. The daemon owns rescheduling."""
