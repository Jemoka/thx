"""Browse a local autoscale ledger."""

from contextlib import closing
from datetime import datetime
from enum import StrEnum
from pathlib import Path
import sqlite3
import time

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
import typer


class Kind(StrEnum):
    ALLOCATION = "allocation"
    ALLOC = "alloc"
    RUN = "run"


# Accepted requests have their own resource/job row. Only outstanding and
# rejected instructions need a separate entry in the overview.
ALLOCATIONS = """
WITH requests AS (
    SELECT json_extract(action, '$.allocation_id') AS name,
           json_extract(action, '$.provider') AS provider, action,
           created_at, attempts, finished_at, error
    FROM actions WHERE schedule IS NULL AND json_extract(action, '$.type') = 'provision'
),
accepted AS (
    SELECT name, provider, created_at FROM requests
    WHERE finished_at IS NOT NULL AND error IS NULL
), allocations AS (
    SELECT identity AS name, state, handle AS spec, NULL AS error,
           accepted.provider, accepted.created_at AS submitted
    FROM resources LEFT JOIN accepted ON accepted.name = resources.identity
    WHERE json_extract(handle, '$.allocation_id') = identity AND (? OR state != 'ended')
    UNION ALL
    SELECT name, CASE WHEN error IS NOT NULL THEN 'rejected'
                      WHEN attempts > 0 THEN 'requesting' ELSE 'queued' END,
           action, error, provider, created_at
    FROM requests WHERE finished_at IS NULL OR error IS NOT NULL
)
SELECT name, state, error, submitted,
       json_extract(provider, '$.name') AS provider,
       json_extract(provider, '$.start_policy') AS policy,
       coalesce(json_extract(spec, '$.zone'), json_extract(provider, '$.zone')) AS zone,
       coalesce(json_extract(spec, '$.project'), json_extract(provider, '$.project')) AS project,
       json_extract(spec, '$.vm_count') AS hosts,
       json_extract(spec, '$.single_use') AS single_use,
       json_extract(spec, '$.count') || ' × ' || json_extract(spec, '$.chip.name') AS chips
FROM allocations ORDER BY state IN ('ended', 'rejected'), name, submitted DESC
"""

RUNS = """
WITH runs AS (
    SELECT allocation_id, storage, dispatch, state, error, started_at,
           preemptions, retry_at, attempt_log_dir, missing_since, NULL AS submitted
    FROM jobs WHERE ? OR state != 'done'
    UNION ALL
    SELECT json_extract(action, '$.allocation_id'), json_extract(action, '$.storage'),
           json_extract(action, '$.dispatch'),
           CASE WHEN error IS NOT NULL THEN 'rejected'
                WHEN started_at IS NOT NULL THEN 'submitting' ELSE 'queued' END,
           error, NULL, NULL, NULL, NULL, NULL, created_at
    FROM actions WHERE schedule IS NULL AND (finished_at IS NULL OR error IS NOT NULL)
         AND json_extract(action, '$.type') = 'submit'
)
SELECT allocation_id AS allocation, runs.state, resources.state AS compute_state,
       storage, error, started_at,
       preemptions, retry_at, attempt_log_dir, missing_since, submitted,
       json_extract(dispatch, '$.name') AS name,
       json_extract(dispatch, '$.nonce') AS nonce,
       json_extract(dispatch, '$.project') AS project,
       json_extract(dispatch, '$.group') AS job_group
FROM runs LEFT JOIN resources ON resources.identity = runs.allocation_id
          AND json_extract(resources.handle, '$.allocation_id') = resources.identity
ORDER BY runs.state IN ('done', 'failed', 'rejected'), allocation, name
"""


COLORS = {
    "ready": "green",
    "running": "bold green",
    "done": "cyan",
    "failed": "bold red",
    "rejected": "bold red",
    "ended": "dim",
    "terminating": "magenta",
}


COLUMNS = {
    Kind.ALLOCATION: {
        "name": "Allocation",
        "state": "State",
        "chips": "Chips",
        "zone": "Zone",
        "single_use": "Use",
    },
    Kind.RUN: {
        "name": "Run",
        "nonce": "Nonce",
        "allocation": "Allocation",
        "state": "State",
        "storage": "Storage",
        "preemptions": "Preemptions",
    },
}


def value(key: str, data: str | float | None) -> Text:
    if data is None:
        return Text("—", style="dim")
    if key in {"state", "compute_state"}:
        return Text(str(data), style=COLORS.get(str(data), "yellow"))
    if key == "single_use":
        return Text("once" if data else "reuse")
    if key == "retry_at" and data == 0:
        return Text("draining", style="yellow")
    if key in {"started_at", "submitted", "retry_at", "missing_since"}:
        return Text(
            datetime.fromtimestamp(float(data))
            .astimezone()
            .strftime("%Y-%m-%d %H:%M:%S %Z")
        )
    return Text(str(data), style={"error": "red", "name": "bold cyan"}.get(key, ""))


def overview(title: str, rows: list[sqlite3.Row], columns: dict[str, str]) -> Table:
    table = Table(
        title=f"{title} · {len(rows)}",
        title_justify="left",
        title_style="bold",
        box=box.SIMPLE,
        expand=True,
        header_style="dim",
        pad_edge=False,
    )
    for label in columns.values():
        table.add_column(label)
    for row in rows:
        cells = {key: value(key, row[key]) for key in columns}
        if "retry_at" in row.keys() and row["state"] in ("running", "ready"):
            if row["retry_at"] is not None:
                cells["state"] = Text(
                    "backoff" if row["retry_at"] else "draining", style="yellow"
                )
            elif row["missing_since"] is not None:
                cells["state"] = Text("awaiting logs", style="yellow")
        table.add_row(*cells.values())
    return table


def describe(kind: Kind, row: sqlite3.Row) -> Panel:
    fields = Table.grid(padding=(0, 2))
    fields.add_column(style="dim", no_wrap=True)
    fields.add_column()
    labels = {
        "job_group": "Group",
        "compute_state": "Compute",
        "retry_at": "Retry",
        "single_use": "Use",
        "attempt_log_dir": "Log directory",
        "missing_since": "Awaiting logs since",
        "submitted": "Submitted at",
    }
    for key in row.keys():
        if key != "name" and row[key] is not None:
            fields.add_row(
                labels.get(key, key.replace("_", " ").capitalize()),
                value(key, row[key]),
            )
    title = Text.assemble(
        (kind.value.title() + "  ", "bold"), value("name", row["name"])
    )
    return Panel(fields, title=title, title_align="left", border_style="blue")


def render(
    database: Path,
    kind: Kind | None,
    name: str | None,
    allocation: str | None,
    nonce: str | None,
    show_all: bool,
) -> Group:
    history = (show_all or name is not None,)
    uri = database.expanduser().resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        cursor = db.execute(ALLOCATIONS, history)
        allocations = [sqlite3.Row(cursor, row) for row in cursor]
        cursor = db.execute(RUNS, history)
        runs = [sqlite3.Row(cursor, row) for row in cursor]
    if kind == Kind.ALLOCATION and name:
        allocation = name
    allocations = [a for a in allocations if not allocation or a["name"] == allocation]
    runs = [
        r
        for r in runs
        if (not allocation or r["allocation"] == allocation)
        and (not nonce or r["nonce"] == nonce)
        and (kind != Kind.RUN or not name or r["name"] == name)
    ]
    if name and not (allocations if kind == Kind.ALLOCATION else runs):
        raise typer.BadParameter(f"No matching {kind} named {name!r}")
    sections: list[Text | Table | Panel] = [
        Text("Autoscale  ·  Local ledger", style="bold blue")
    ]
    visible = {Kind.ALLOCATION: allocations, Kind.RUN: runs}
    if kind == Kind.RUN:
        del visible[Kind.ALLOCATION]
    elif kind == Kind.ALLOCATION and not name:
        del visible[Kind.RUN]
    for section, rows in visible.items():
        title = section.value.title() + "s"
        if not rows:
            sections.append(Text(f"No {title.lower()}.", style="dim"))
        elif name and section == kind:
            sections.extend(describe(section, row) for row in rows)
        else:
            sections.append(overview(title, rows, COLUMNS[section]))
    if not name:
        sections.append(
            Text(
                "Inspect with  status alloc NAME  ·  status run NAME  ·  --all for history",
                style="dim",
            )
        )
    return Group(*sections)


def status(
    kind: Kind | None = typer.Argument(None),
    name: str | None = typer.Argument(None),
    allocation: str | None = typer.Option(
        None, "--allocation", "-a", help="Filter runs by allocation."
    ),
    nonce: str | None = typer.Option(
        None, "--nonce", help="Filter runs by dispatch nonce."
    ),
    show_all: bool = typer.Option(
        False, "--all", help="Include done runs and ended allocations."
    ),
    watch: bool = typer.Option(
        False, "--watch", "-w", help="Refresh every two seconds."
    ),
    database: Path = typer.Option(
        Path.home() / ".theseus" / "autoscale" / "ledger.sqlite", dir_okay=False
    ),
) -> None:
    """List allocations and runs or inspect one by name. Reads the local ledger only."""
    if kind == Kind.ALLOC:
        kind = Kind.ALLOCATION
    if (allocation or nonce) and kind != Kind.RUN:
        raise typer.BadParameter("Use --allocation and --nonce with status run")
    if not database.expanduser().is_file():
        raise typer.BadParameter(
            f"No autoscale ledger at {database}. Start the daemon or queue a request first."
        )
    console = Console()
    try:
        view = render(database, kind, name, allocation, nonce, show_all)
        if not watch:
            console.print(view)
            return
        with Live(view, console=console, auto_refresh=False) as live:
            while True:
                time.sleep(2)
                live.update(
                    render(database, kind, name, allocation, nonce, show_all),
                    refresh=True,
                )
    except KeyboardInterrupt:
        return
    except sqlite3.Error as error:
        raise typer.BadParameter(f"Cannot read {database}: {error}") from error
