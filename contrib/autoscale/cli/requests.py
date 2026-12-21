"""Validate and publish a CLI request as one SQLite transaction."""

from contextlib import closing
from pathlib import Path
import sqlite3

import typer

from contrib.autoscale.action.provision import ProvisionAction, pending_provision
from contrib.autoscale.action.submit import SubmitAction
from contrib.autoscale.cli.status import RUNS
from contrib.autoscale.migrations.runner import migrate
from contrib.autoscale.queue import ActionQueue


def enqueue_requests(database: Path, *actions: ProvisionAction | SubmitAction) -> None:
    database = database.expanduser()
    try:
        if isinstance(actions[0], ProvisionAction):
            database.parent.mkdir(parents=True, exist_ok=True)
        elif not database.is_file():
            raise ValueError(f"No autoscale ledger at {database}")
        with closing(sqlite3.connect(database)) as db, db:
            migrate(db)
            db.execute("BEGIN IMMEDIATE")
            queue = ActionQueue(db)
            for action in actions:
                if isinstance(action, ProvisionAction):
                    action.check_available(db)
                    # A paired submit must never land on a different request.
                    if len(actions) > 1 and pending_provision(db, action.allocation_id):
                        raise ValueError(
                            f"Allocation {action.allocation_id!r} is already queued"
                        )
                else:
                    action.check_allocation(db, allow_pending=True)
                    if db.execute(
                        f"SELECT 1 FROM ({RUNS}) WHERE allocation = ? AND name = ? AND nonce = ?",
                        (
                            True,
                            action.allocation_id,
                            action.dispatch.name,
                            action.dispatch.nonce,
                        ),
                    ).fetchone():
                        raise ValueError(
                            "Run already exists on this allocation. Use --fresh for a new nonce."
                        )
                queue.enqueue(action)
    except (ValueError, OSError, sqlite3.Error) as error:
        raise typer.BadParameter(str(error)) from error
