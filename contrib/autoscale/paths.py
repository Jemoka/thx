"""Paths shared by all autoscale workers."""

import json
from pathlib import Path
from shlex import quote

WORK = Path("/mnt/theseus/work")
ROOT = Path("/mnt/theseus/root")
LOG_DIR = ROOT / "logs"


def worker_log(directory: str, dispatch: str) -> str:
    """Shell word for this attempt's log, expanding only the worker rank."""
    spec = json.loads(dispatch)
    stem = "-".join(
        spec[key].replace("/", "_") for key in ("project", "group", "name", "nonce")
    )
    prefix = quote(f"{directory}/{stem}")
    return f'{prefix}."${{THESEUS_MACHINE_INDEX:?}}".log'
