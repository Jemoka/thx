"""Submit a Theseus YAML execution to a named allocation."""

from contextlib import closing
from pathlib import Path
import sqlite3
from uuid import uuid4

from loguru import logger
from omegaconf.errors import OmegaConfBaseException
import typer
from yaml import YAMLError

from contrib.autoscale.action.submit import SubmitAction
from contrib.autoscale.cli.requests import enqueue_requests
from theseus.cli.configure import load_configuration
from theseus.execute.combobulator import Combobulation
from theseus.execute.dispatch import DispatchSpec


def build_submission(
    job: str,
    allocation: str,
    storage: str,
    yaml_path: Path,
    overrides: list[str] | None,
    project: str,
    group: str,
    fresh: bool,
) -> SubmitAction:
    try:
        execution = Combobulation.deserialize(load_configuration(yaml_path, overrides))
        if fresh:
            execution = execution.model_copy(update={"nonce": uuid4().hex[:6]})
        if not execution.healthcheck():
            raise ValueError(
                "Execution needs at least one job and complete configuration"
            )
        return SubmitAction(
            allocation_id=allocation,
            storage=storage,
            dispatch=DispatchSpec(
                name=job,
                project=project,
                group=group,
                job=execution,
            ),
        )
    except (
        ValueError,
        TypeError,
        KeyError,
        OSError,
        ImportError,
        OmegaConfBaseException,
        YAMLError,
    ) as error:
        raise typer.BadParameter(str(error)) from error


def submit_command(
    job: str,
    allocation: str,
    storage: str,
    yaml_path: Path = typer.Argument(..., exists=True, dir_okay=False),
    overrides: list[str] | None = typer.Argument(None),
    project: str = typer.Option("general", "--project", "-p"),
    group: str = typer.Option("default", "--group", "-g"),
    fresh: bool = typer.Option(False, "--fresh"),
    dry_run: bool = typer.Option(False, "--dry-run"),
    database: Path = typer.Option(
        Path.home() / ".theseus" / "autoscale" / "ledger.sqlite", dir_okay=False
    ),
) -> None:
    """Queue a Combobulation on an existing allocation with a named persistent root."""
    action = build_submission(
        job, allocation, storage, yaml_path, overrides, project, group, fresh
    )
    if dry_run:
        try:
            uri = database.expanduser().resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                action.check_allocation(db, allow_pending=True)
        except (ValueError, OSError, sqlite3.Error) as error:
            raise typer.BadParameter(str(error)) from error
        typer.echo(action.model_dump_json(indent=2))
        return
    enqueue_requests(database, action)
    logger.info("SUBMIT | submitted {} to {} using {}", job, allocation, storage)
