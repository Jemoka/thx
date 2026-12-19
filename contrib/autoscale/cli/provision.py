"""Queue an allocation on a named compute provider."""

from pathlib import Path

from rich.console import Console
from rich.text import Text
import typer

from contrib.autoscale.action.provision import ProvisionAction
from contrib.autoscale.config import AutoscaleConfig
from contrib.autoscale.cli.requests import enqueue_requests
from theseus.base.chip import SUPPORTED_CHIPS


def provision(
    allocation_id: str,
    provider: str,
    chip: str,
    count: int = typer.Argument(..., min=1),
    single_use: bool = typer.Option(
        False,
        "--single-use",
        help="Launch exactly one job on the provisioned compute before terminating it.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
    config: Path | None = typer.Option(None, "--config", dir_okay=False),
    database: Path = typer.Option(
        Path.home() / ".theseus" / "autoscale" / "ledger.sqlite", dir_okay=False
    ),
) -> None:
    """Queue a compute request. The daemon can incur cloud charges."""
    action = build_provision(allocation_id, provider, chip, count, single_use, config)
    if dry_run:
        typer.echo(action.model_dump_json())
        return
    enqueue_requests(database, action)
    show_provision(action)


def build_provision(
    allocation_id: str,
    provider: str,
    chip: str,
    count: int,
    single_use: bool,
    config: Path | None,
) -> ProvisionAction:
    try:
        inventory = AutoscaleConfig.load(config)
        if provider not in inventory.compute:
            raise ValueError(f"Unknown compute provider {provider!r}")
        if chip not in SUPPORTED_CHIPS:
            raise ValueError(f"Unknown chip {chip!r}")
        return ProvisionAction(
            allocation_id=allocation_id,
            provider=inventory.compute[provider],
            chip=SUPPORTED_CHIPS[chip],
            count=count,
            single_use=single_use,
        )
    except (ValueError, OSError) as error:
        raise typer.BadParameter(str(error)) from error


def show_provision(action: ProvisionAction) -> None:
    count = action.count
    unit = "chip" if count == 1 else "chips"
    message = Text.assemble(
        ("Queued ", "bold green"), (action.allocation_id, "bold cyan")
    )
    message.append(
        f"\n{count} {action.chip.name} {unit} in {action.provider.zone} ({action.provider.start_policy.value})",
        style="default",
    )
    Console().print(message, soft_wrap=True)
