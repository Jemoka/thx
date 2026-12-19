"""Single-consumer autoscale event loop."""

from pathlib import Path
from loguru import logger
import sqlite3
import time
from typing import Annotated

from pydantic import Field, TypeAdapter

from contrib.autoscale.action.execute import ExecuteAction
from contrib.autoscale.action.monitor import MonitorAction
from contrib.autoscale.action.stop import StopAction
from contrib.autoscale.action.submit import SubmitAction
from contrib.autoscale.action.provision import ProvisionAction
from contrib.autoscale.action.status import SCHEDULES, StatusAction
from contrib.autoscale.migrations.runner import migrate
from contrib.autoscale.queue import ActionQueue

Instruction = (
    StatusAction
    | ProvisionAction
    | SubmitAction
    | ExecuteAction
    | MonitorAction
    | StopAction
)
ACTIONS: TypeAdapter[Instruction] = TypeAdapter(
    Annotated[Instruction, Field(discriminator="type")]
)


class Daemon:
    def __init__(
        self, connection: sqlite3.Connection, *, config_path: Path | None = None
    ):
        migrate(connection)
        self.config_path = config_path
        self.connection = connection
        self.queue = ActionQueue(connection)
        self.queue.recover()
        # Only a restart makes an in-flight launch without a handle uncertain.
        with connection:
            connection.execute(
                """UPDATE jobs SET error = 'Launch outcome unknown'
                   WHERE state = 'running' AND run_handle IS NULL AND error IS NULL"""
            )
        for name, action in SCHEDULES.items():
            self.queue.enqueue(action, schedule=name)
        for sweep in (ExecuteAction(), MonitorAction()):
            self.queue.enqueue(sweep, schedule=sweep.type, delay=sweep.backoff)

    def tick(self) -> None:
        """Execute at most one action, sleeping briefly only when idle."""
        claim = self.queue.claim()
        if claim is None:
            time.sleep(0.25)
            return

        row_id, payload = claim
        backoff = None
        error = None
        # SQLite starts the transaction on the first write, after provider I/O.
        with self.connection:
            try:
                action = ACTIONS.validate_json(payload)
                backoff = action.backoff
                logger.debug("DAEMON | executing {}", action.type)
                action.execute(self)
            except Exception as exc:
                self.connection.rollback()
                error = str(exc)
                logger.exception("DAEMON | action failed: {}", error)
            self.queue.finish(row_id, backoff, error)

    def run(self) -> None:
        while True:
            self.tick()
