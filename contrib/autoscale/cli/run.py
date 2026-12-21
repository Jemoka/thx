"""Queue one job with its own single-use allocation."""

from pathlib import Path

import typer

from contrib.autoscale.cli.provision import build_provision, show_provision
from contrib.autoscale.cli.requests import enqueue_requests
from contrib.autoscale.cli.submit import build_submission
from contrib.autoscale.compute.capacity import validate_dispatch_shape


def run(
    job: str,
    allocation_id: str,
    provider: str,
    chip: str,
    count: int = typer.Argument(..., min=1),
    storage: str = typer.Argument(...),
    yaml_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    overrides: list[str] | None = typer.Argument(None),
    project: str = typer.Option("general", "--project", "-p"),
    group: str = typer.Option("default", "--group", "-g"),
    fresh: bool = typer.Option(False, "--fresh"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    config: Path | None = typer.Option(None, "--config", dir_okay=False),
    database: Path = typer.Option(
        Path.home() / ".theseus" / "autoscale" / "ledger.sqlite", dir_okay=False
    ),
) -> None:
    """Queue one job and release its compute on success or failure."""
    submission = build_submission(
        job, allocation_id, storage, yaml_path, overrides, project, group, fresh
    )
    try:
        validate_dispatch_shape(chip, count, submission.dispatch)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error
    request = build_provision(allocation_id, provider, chip, count, True, config)
    if dry_run:
        typer.echo(request.model_dump_json())
        typer.echo(submission.model_dump_json())
        return
    enqueue_requests(database, request, submission)
    show_provision(request)
