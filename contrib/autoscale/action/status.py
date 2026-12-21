"""One status sweep per concrete implementation."""

import json
from loguru import logger
from typing import TYPE_CHECKING, Literal

from contrib.autoscale.action.base import Action
from contrib.autoscale.compute.capacity import ProvisionedCompute
from contrib.autoscale.compute.tpu.capacity import TPUProvisionedCompute
from contrib.autoscale.status import ComputeLifecycleState, StatusMixin
from contrib.autoscale.storage.base import StorageProvider
from contrib.autoscale.storage.juicefs import JuiceFSStorageProvider

if TYPE_CHECKING:
    from contrib.autoscale.daemon import Daemon

IMPLEMENTATIONS: dict[str, type[ProvisionedCompute | StorageProvider]] = {
    "tpu": TPUProvisionedCompute,
    "juicefs": JuiceFSStorageProvider,
}


def load_compute(kind: str, handle: str, state: str) -> ProvisionedCompute:
    compute = IMPLEMENTATIONS[kind].model_validate(
        dict(json.loads(handle), state=state)
    )
    if not isinstance(compute, ProvisionedCompute):
        raise ValueError(f"Expected compute, got {kind}")
    return compute


class StatusAction(Action):
    type: Literal["status"] = "status"
    kind: str

    def execute(self, daemon: "Daemon") -> None:
        model = IMPLEMENTATIONS[self.kind]
        # Failed compute still has a group to monitor until deletion.
        terminal = "ended" if issubclass(model, ProvisionedCompute) else "failed"
        rows = daemon.connection.execute(
            """SELECT identity, handle, state FROM resources
               WHERE kind = ? AND state NOT IN (?, 'terminating')
               ORDER BY identity""",
            (self.kind, terminal),
        ).fetchall()
        if not rows:
            return

        items = [
            model.model_validate(dict(json.loads(handle), state=state))
            for _, handle, state in rows
        ]
        implementation: type[StatusMixin] = model
        states = implementation.status(list(items))

        for (identity, _, previous), item, state in zip(
            rows, items, states, strict=True
        ):
            if state is None or state is item.state:
                continue
            if not isinstance(state, type(item.state)):
                raise ValueError(f"Invalid observation for {self.kind}: {state}")
            if state is ComputeLifecycleState.ENDED:
                state = ComputeLifecycleState.TERMINATING
            logger.info("STATUS | {} {} -> {}", identity, previous, state)
            # A concurrent release may have changed the state during the poll.
            daemon.connection.execute(
                """UPDATE resources SET state = ?
                   WHERE kind = ? AND identity = ? AND state = ?""",
                (state, self.kind, identity, previous),
            )


SCHEDULES = {
    f"status.{kind}": StatusAction(kind=kind, backoff=cls.poll_interval)
    for kind, cls in IMPLEMENTATIONS.items()
    if cls.poll_interval is not None
}
