"""Submit a single allocation from the provider snapshot chosen by the client."""

import sqlite3
from typing import TYPE_CHECKING, Literal, Self

from loguru import logger
from pydantic import PositiveInt, model_validator

from contrib.autoscale.action.base import Action
from contrib.autoscale.compute.capacity import AllocationId
from contrib.autoscale.compute.tpu.provider import TPUComputeProvider
from theseus.base.chip import Chip

if TYPE_CHECKING:
    from contrib.autoscale.daemon import Daemon


def pending_provision(connection: sqlite3.Connection, allocation_id: str) -> bool:
    return (
        connection.execute(
            """SELECT 1 FROM actions WHERE finished_at IS NULL
           AND json_extract(action, '$.type') = 'provision'
           AND json_extract(action, '$.allocation_id') = ?""",
            (allocation_id,),
        ).fetchone()
        is not None
    )


class ProvisionAction(Action):
    type: Literal["provision"] = "provision"
    backoff: None = None
    allocation_id: AllocationId
    provider: TPUComputeProvider
    chip: Chip
    count: PositiveInt
    single_use: bool = False

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        if not self.provider.name:
            raise ValueError("Provisioning requires a named provider")
        if not self.provider.supports(self.chip, self.count):
            raise ValueError(
                f"{self.provider.name} cannot provision {self.count} {self.chip.name} chips"
            )
        return self

    def check_available(self, connection: sqlite3.Connection) -> None:
        if connection.execute(
            "SELECT 1 FROM resources WHERE kind = ? AND identity = ?",
            (self.provider.type, self.allocation_id),
        ).fetchone():
            raise ValueError(f"Allocation {self.allocation_id!r} already exists")

    def execute(self, daemon: "Daemon") -> None:
        self.check_available(daemon.connection)
        logger.info(
            "PROVISION | requesting {} on {}", self.allocation_id, self.provider.name
        )
        handle = self.provider.provision(
            self.allocation_id,
            chip=self.chip,
            count=self.count,
            single_use=self.single_use,
        )
        # The daemon commits the handle and action completion together.
        daemon.connection.execute(
            "INSERT INTO resources (kind, identity, handle, state) VALUES (?, ?, ?, ?)",
            (
                self.provider.type,
                self.allocation_id,
                handle.model_dump_json(exclude={"state"}),
                handle.state,
            ),
        )
