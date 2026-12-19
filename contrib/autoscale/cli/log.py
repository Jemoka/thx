"""Read the current attempt's bootstrap output through its allocation."""

from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess

import typer

from contrib.autoscale.action.status import load_compute
from contrib.autoscale.paths import worker_log
from contrib.autoscale.status import ComputeLifecycleState


def log(
    name: str,
    allocation: str | None = typer.Option(None, "--allocation", "-a"),
    nonce: str | None = typer.Option(None, "--nonce"),
    rank: int | None = typer.Option(
        None, "--rank", "-r", min=0, help="Zero-based dispatch worker index."
    ),
    tail: int | None = typer.Option(
        None, "--tail", "-n", min=1, help="Last N lines per worker."
    ),
    database: Path = typer.Option(
        Path.home() / ".theseus" / "autoscale" / "ledger.sqlite", dir_okay=False
    ),
) -> None:
    """Print a running job's current logs in worker order."""
    uri = database.expanduser().resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as db:
            matches = db.execute(
                """SELECT r.kind, r.handle, r.state, j.attempt_log_dir, j.dispatch
                   FROM jobs j JOIN resources r ON r.identity = j.allocation_id
                   AND json_extract(r.handle, '$.allocation_id') = r.identity
                   WHERE j.state = 'running' AND json_extract(j.dispatch, '$.name') = ?
                   AND (? IS NULL OR j.allocation_id = ?)
                   AND (? IS NULL OR json_extract(j.dispatch, '$.nonce') = ?)""",
                (name, allocation, allocation, nonce, nonce),
            ).fetchall()
    except sqlite3.Error as error:
        raise typer.BadParameter(f"Cannot read {database}: {error}") from error
    if not matches:
        raise typer.BadParameter(
            f"No running job named {name!r} matches these filters."
        )
    if len(matches) > 1:
        raise typer.BadParameter(
            "Multiple runs match. Narrow with --allocation or --nonce."
        )
    kind, handle, state, directory, dispatch = matches[0]
    if state != ComputeLifecycleState.READY or not directory:
        raise typer.BadParameter(
            f"Logs unavailable for {name!r} while compute is {state}."
        )

    select = (
        f'test "$THESEUS_MACHINE_INDEX" = {rank} || exit 0' if rank is not None else ""
    )
    read = "cat" if tail is None else f"tail -n {tail}"
    try:
        compute = load_compute(kind, handle, state)
        results = compute.execute(
            f"{select}\n{read} -- {worker_log(directory, dispatch)}"
        )
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error

    if not results:
        raise typer.BadParameter("No workers available.")
    if rank is not None and rank >= len(results):
        raise typer.BadParameter(
            f"Worker rank must be between 0 and {len(results) - 1}."
        )
    failed = False
    for index, result in enumerate(results):
        if rank is not None and index != rank:
            continue
        if not result.ok:
            typer.echo(
                f"Rank {index}: {result.stderr.strip() or 'Cannot read log'}", err=True
            )
            failed = True
            continue
        if rank is None and len(results) > 1:
            typer.echo(f"==> worker {index} <==")
        typer.echo(result.stdout, nl=False)
        if (
            rank is None
            and index + 1 < len(results)
            and result.stdout
            and not result.stdout.endswith("\n")
        ):
            typer.echo()
    if failed:
        raise typer.Exit(1)
