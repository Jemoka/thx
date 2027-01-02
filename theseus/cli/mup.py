"""Plan a fresh training config from two saved executions or Quick snapshots."""

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from omegaconf import OmegaConf
from omegaconf.errors import OmegaConfBaseException
import typer

from theseus.cli.configure import save_configuration
from theseus.config import configuration, configure
from theseus.execute.combobulator import Combobulation

if TYPE_CHECKING:
    from theseus.training.base import BaseTrainer


def _trainer(
    execution: Combobulation, *, fresh: bool = False
) -> "type[BaseTrainer[Any, Any]]":
    """Read the trainer declaration without constructing a job."""
    from theseus.analysis.base import AnalysisBase
    from theseus.training.base import BaseTrainer

    steps = [
        step
        for step in execution.steps
        if issubclass(step.job, BaseTrainer) and not issubclass(step.job, AnalysisBase)
    ]
    if len(steps) != 1:
        raise ValueError("Expected an execution with one training step")
    step = steps[0]
    if fresh and (step.base is not None or step.resume):
        raise ValueError(
            "Choose a fresh training target so the new initializers take effect"
        )
    return cast(type[BaseTrainer[Any, Any]], step.job)


def transfer(proxy: Combobulation, target: Combobulation) -> Combobulation:
    """Apply μP to two execution snapshots, giving the target a fresh ID."""
    from theseus.model.models.base import GPT
    from theseus.training.base import BaseTrainer
    from theseus.training.parameterization.mup import MuP

    source = _trainer(proxy)
    job = _trainer(target, fresh=True)
    if (source.MODEL, source.OPTIMIZER, source.SCHEDULE) != (
        job.MODEL,
        job.OPTIMIZER,
        job.SCHEDULE,
    ):
        raise ValueError("Use the same model, optimizer and schedule for both runs")
    supported = {GPT}
    if job.MODEL not in supported:
        raise ValueError(f"No transfer rule for {job.MODEL.__name__}")
    for trainer, execution in ((source, proxy), (job, target)):
        if (
            trainer.forward is not BaseTrainer.forward
            or trainer.schedule is not BaseTrainer.schedule
        ):
            raise ValueError(
                f"No transfer rule for {trainer.__name__}'s objective or schedule"
            )
        with configuration(execution.config):
            required = configure(trainer.MODEL).affinity
        if required and not issubclass(trainer, required):
            raise ValueError(f"{trainer.MODEL.__name__} requires {required.__name__}")
    recipe = MuP(optimizer=job.OPTIMIZER, model=job.MODEL)
    config = recipe.transfer(proxy.config, target.config)
    # Check that optimizer and schedule references still resolve after transfer.
    with configuration(config):
        configure(job.OPTIMIZER.config)
        if job.SCHEDULE is not None:
            configure(job.SCHEDULE.config)
    result = target.serialize()
    result.config = config
    result.execution.pop("nonce", None)
    return Combobulation.deserialize(result)


def mup(
    proxy: Path = typer.Argument(..., exists=True, dir_okay=False),
    target: Path | None = typer.Argument(None, exists=True, dir_okay=False),
    output: Path | None = typer.Argument(None),
    groups: bool = typer.Option(
        False, "--groups", help="List groups declared by PROXY."
    ),
    dry_run: bool = typer.Option(False, "--dry-run"),
) -> None:
    """Transfer the tuned PROXY to TARGET's shape and write OUTPUT.

    Use only trusted executions. Inspection can load Python job definitions.
    Use --dry-run to inspect the settings without writing an execution.
    """
    from theseus.training.parameterization.mup import MuP
    from theseus.model.parameterization import Parameter

    try:
        source = Combobulation.deserialize(OmegaConf.load(proxy))
        if groups:
            if target or output or dry_run:
                raise typer.BadParameter("Use theseus mup PROXY --groups")
            parameters = MuP.inspect(_trainer(source).MODEL, source.config)
            typer.echo("group\tshape\tcontrols")
            for name, leaves in sorted(Parameter.groups(parameters).items()):
                shapes = sorted({str(p.shape) for p in leaves})
                typer.echo(
                    f"{name}\t{', '.join(shapes)}\tlr_multipliers, initialization_multipliers"
                )
            return
        if target is None or (not dry_run and output is None):
            raise typer.BadParameter(
                "Use theseus mup PROXY TARGET OUTPUT or replace OUTPUT with --dry-run"
            )
        if (
            output is not None
            and output.exists()
            and (output.samefile(proxy) or output.samefile(target))
        ):
            raise typer.BadParameter("Choose an output distinct from both inputs")
        requested = Combobulation.deserialize(OmegaConf.load(target))
        destination = transfer(source, requested)
        if dry_run:
            typer.echo(OmegaConf.to_yaml(destination.config))
        elif output is not None:
            save_configuration(destination.serialize(), output)
            typer.echo(f"Wrote {output}")
    except (ValueError, TypeError, OSError, OmegaConfBaseException) as exc:
        raise typer.BadParameter(str(exc)) from exc
