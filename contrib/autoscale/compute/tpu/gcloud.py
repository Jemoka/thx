"""Owned Compute Engine resources accessed through the local gcloud CLI."""

from dataclasses import dataclass
import json
import subprocess
from typing import Any


def run_compute(project: str, *args: str) -> str:
    """Run one non-interactive Compute Engine query or operation."""
    result = subprocess.run(
        [
            "gcloud",
            "compute",
            *args,
            f"--project={project}",
            "--quiet",
            "--format=json",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(message or f"gcloud compute {args[0]} failed")
    return result.stdout


@dataclass(frozen=True)
class ComputeResource:
    project: str
    name: str
    owner: str
    collection: str
    scope: str

    def command(self, action: str, *flags: str) -> str:
        scope = self.scope
        if self.collection == "instance-templates" and action == "create":
            scope = scope.replace("--region=", "--instance-template-region=")
        return run_compute(
            self.project,
            *self.collection.split(),
            *action.split(),
            self.name,
            scope,
            *flags,
        )

    def describe(self) -> dict[str, Any] | None:
        try:
            data = json.loads(self.command("describe"))
        except RuntimeError as error:
            if f"/{self.name}' was not found" in str(error):
                return None
            raise
        self.check_owner(data)
        return dict(data)

    def check_owner(self, data: dict[str, Any]) -> None:
        if data.get("description") != self.owner:
            raise RuntimeError(
                f"Refusing to use unrelated {self.collection} {self.name}"
            )

    def ensure(self, action: str, *flags: str) -> None:
        if self.describe() is None:
            self.command(action, f"--description={self.owner}", *flags)

    def delete(self) -> None:
        if self.describe() is not None:
            self.command("delete")
