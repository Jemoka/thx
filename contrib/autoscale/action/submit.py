"""Record an immutable Theseus dispatch for one named allocation."""

import sqlite3
from typing import TYPE_CHECKING, Literal

from loguru import logger
from pydantic import Field

from contrib.autoscale.action.base import Action
from contrib.autoscale.action.provision import pending_provision
from contrib.autoscale.action.status import load_compute
from contrib.autoscale.compute.capacity import AllocationId
from theseus.execute.dispatch import DispatchSpec

if TYPE_CHECKING:
    from contrib.autoscale.daemon import Daemon


class SubmitAction(Action):
    type: Literal["submit"] = "submit"
    backoff: None = None
    allocation_id: AllocationId
    storage: str = Field(min_length=1)
    dispatch: DispatchSpec

    def check_allocation(
        self, connection: sqlite3.Connection, *, allow_pending: bool = False
    ) -> None:
        row = connection.execute(
            "SELECT kind, handle, state FROM resources WHERE identity = ?",
            (self.allocation_id,),
        ).fetchone()
        if row is None and allow_pending:
            # The client may be one command ahead of the daemon. Provision runs
            # first and the daemon requires a real handle when it accepts the job.
            if pending_provision(connection, self.allocation_id):
                return
        if row is None or row[2] in ("terminating", "ended"):
            raise ValueError(f"No live allocation named {self.allocation_id!r}")
        compute = load_compute(*row)
        compute.validate_dispatch(self.dispatch)
        if (
            compute.single_use
            and connection.execute(
                "SELECT 1 FROM jobs WHERE allocation_id = ?", (self.allocation_id,)
            ).fetchone()
        ):
            raise ValueError(
                f"Single-use allocation {self.allocation_id!r} already has a job"
            )

    def execute(self, daemon: "Daemon") -> None:
        self.check_allocation(daemon.connection)
        daemon.connection.execute(
            "INSERT INTO jobs (allocation_id, storage, dispatch) VALUES (?, ?, ?)",
            (self.allocation_id, self.storage, self.dispatch.model_dump_json()),
        )
        logger.info("SUBMIT | queued {} on {}", self.dispatch.name, self.allocation_id)
