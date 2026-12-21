"""Autoscale command registration."""

import typer

from contrib.autoscale.cli.daemon import daemon
from contrib.autoscale.cli.delete import delete
from contrib.autoscale.cli.log import log
from contrib.autoscale.cli.provision import provision
from contrib.autoscale.cli.run import run
from contrib.autoscale.cli.status import status
from contrib.autoscale.cli.submit import submit_command

app = typer.Typer(name="autoscale", no_args_is_help=True)
app.command()(daemon)
app.command()(provision)
app.command("submit")(submit_command)
app.command()(run)
app.command()(status)
app.command()(log)
app.command()(delete)


@app.callback()
def main() -> None:
    """Automatic infrastructure provisioning and watchdog API."""
