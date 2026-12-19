"""Stop workloads and remove finished ledger entries."""

from contextlib import closing
from pathlib import Path
import sqlite3

from rich.console import Console
from rich.text import Text
import typer

from contrib.autoscale.action.monitor import mark_terminating
from contrib.autoscale.action.stop import StopAction
from contrib.autoscale.cli.status import ALLOCATIONS, Kind, RUNS
from contrib.autoscale.queue import ActionQueue


def delete_requests(
    db: sqlite3.Connection,
    allocation: str,
    *,
    run: str | None = None,
    nonce: str | None = None,
) -> None:
    """Remove the completed instructions associated with the selected record."""
    db.execute(
        """DELETE FROM actions WHERE finished_at IS NOT NULL AND schedule IS NULL
           AND json_extract(action, '$.allocation_id') = :allocation
           AND json_extract(action, '$.type') = :action_type
           AND (:run IS NULL OR (json_extract(action, '$.dispatch.name') = :run
                            AND json_extract(action, '$.dispatch.nonce') = :nonce))""",
        {
            "allocation": allocation,
            "action_type": "provision" if run is None else "submit",
            "run": run,
            "nonce": nonce,
        },
    )


def delete(
    kind: Kind,
    name: str,
    allocation: str | None = typer.Option(
        None, "--allocation", "-a", help="Select a run by allocation."
    ),
    nonce: str | None = typer.Option(
        None, "--nonce", help="Select a run by dispatch nonce."
    ),
    database: Path = typer.Option(
        Path.home() / ".theseus" / "autoscale" / "ledger.sqlite", dir_okay=False
    ),
) -> None:
    """Stop a run, terminate an allocation and its jobs, or remove finished history."""
    if kind != Kind.RUN and (allocation or nonce):
        raise typer.BadParameter("Use --allocation and --nonce with delete run")
    uri = database.expanduser().resolve().as_uri() + "?mode=rw"
    message = "Deleted"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if kind == Kind.RUN:
                matches = db.execute(
                    f"""SELECT allocation, nonce, state FROM ({RUNS}) WHERE name = ?
                        AND (? IS NULL OR allocation = ?) AND (? IS NULL OR nonce = ?)""",
                    (True, name, allocation, allocation, nonce, nonce),
                ).fetchall()
                if not matches:
                    raise typer.BadParameter(f"No matching run named {name!r}")
                if len(matches) > 1:
                    raise typer.BadParameter(
                        "Multiple runs match. Narrow with --allocation and --nonce."
                    )
                allocation, nonce, state = matches[0]
                target = db.execute(
                    """SELECT id, run_handle FROM jobs WHERE allocation_id = ?
                       AND json_extract(dispatch, '$.name') = ?
                       AND json_extract(dispatch, '$.nonce') = ?""",
                    (allocation, name, nonce),
                ).fetchone()
                if state in ("done", "failed", "rejected"):
                    if target:
                        db.execute("DELETE FROM jobs WHERE id = ?", (target[0],))
                    delete_requests(db, allocation, run=name, nonce=nonce)
                else:
                    if state == "running" and not target[1]:
                        raise typer.BadParameter(
                            f"No run handle. Use delete alloc {allocation} to stop the entire allocation."
                        )
                    ActionQueue(db).enqueue(
                        StopAction(
                            allocation_id=allocation,
                            job=name,
                            nonce=nonce,
                            job_id=target[0] if target else None,
                        )
                    )
                    message = "Stop requested for"
            else:
                states = db.execute(
                    f"SELECT state FROM ({ALLOCATIONS}) WHERE name = ?", (True, name)
                ).fetchall()
                if not states:
                    raise typer.BadParameter(f"No allocation named {name!r}")
                if any(state not in ("ended", "rejected") for (state,) in states):
                    db.execute(
                        """DELETE FROM actions WHERE finished_at IS NULL AND attempts = 0
                           AND json_extract(action, '$.allocation_id') = ?
                           AND json_extract(action, '$.type') IN ('provision','submit')""",
                        (name,),
                    )
                    if not mark_terminating(db, name) and ("requesting",) in states:
                        ActionQueue(db).enqueue(StopAction(allocation_id=name))
                    message = "Termination requested for"
                else:
                    if db.execute(
                        f"SELECT 1 FROM ({RUNS}) WHERE allocation = ? LIMIT 1",
                        (True, name),
                    ).fetchone():
                        raise typer.BadParameter("Delete the allocation's runs first")
                    db.execute(
                        """DELETE FROM resources WHERE identity = ? AND state = 'ended'
                           AND json_extract(handle, '$.allocation_id') = identity""",
                        (name,),
                    )
                    delete_requests(db, name)
    except sqlite3.Error as error:
        raise typer.BadParameter(f"Cannot update {database}: {error}") from error
    label = "run" if kind == Kind.RUN else "allocation"
    Console().print(
        Text.assemble((f"{message} {label} ", "bold green"), (name, "bold cyan"))
    )
