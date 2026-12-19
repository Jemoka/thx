"""Autoscale daemon startup."""

from contextlib import closing
import fcntl
from pathlib import Path
import sqlite3
import sys

from loguru import logger
import typer

from contrib.autoscale.daemon import Daemon


def daemon(
    database: Path = typer.Option(
        Path.home() / ".theseus" / "autoscale" / "ledger.sqlite",
        dir_okay=False,
        help="Local SQLite ledger.",
    ),
    config: Path | None = typer.Option(
        None, "--config", dir_okay=False, help="Storage inventory."
    ),
    verbose: int = typer.Option(0, "--verbose", "-v", count=True),
    once: bool = typer.Option(False, "--once", help="Run one tick and exit."),
) -> None:
    """Upgrade the ledger and service queued actions."""
    logger.remove()
    logger.add(
        lambda message: sys.stderr.write(message),
        level="DEBUG" if verbose else "INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <level>{message}</level>",
        backtrace=False,
        diagnose=False,
    )
    database = database.expanduser()
    database.parent.mkdir(parents=True, exist_ok=True)
    # Only one consumer may recover interrupted claims. Clients can still enqueue.
    with database.with_name(database.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise typer.BadParameter(
                f"Daemon already running for {database}"
            ) from error
        with closing(sqlite3.connect(database)) as connection:
            worker = Daemon(connection, config_path=config)
            logger.info("DAEMON | serving {}", database)
            if once:
                worker.tick()
            else:
                worker.run()
