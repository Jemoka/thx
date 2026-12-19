"""One zonal Compute Engine TPU slice."""

from dataclasses import dataclass, field
from typing import Literal

from theseus.base import SUPPORTED_CHIPS


@dataclass
class TPUConfig:
    project: str
    zone: str
    mig: str
    cluster: str
    chips: dict[str, int]
    type: Literal["tpu"] = "tpu"
    uv_groups: list[str] = field(default_factory=lambda: ["tpu"])
    env: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.chips) != 1:
            raise ValueError("A TPU slice requires one chip family")
        chip, count = next(iter(self.chips.items()))
        if chip not in SUPPORTED_CHIPS or not chip.startswith("tpu-"):
            raise ValueError(f"Unknown TPU chip {chip!r}")
        if type(count) is not int or count <= 0:
            raise ValueError("TPU slice size must be a positive integer")
        if count % chips_per_vm(chip, count):
            raise ValueError("TPU slice must fill whole VMs")


def chips_per_vm(family: str, total: int) -> int:
    """Compute Engine TPU machine width for a single slice."""
    if total == 1:
        return 1
    if family == "tpu-v5e" and total == 8:
        return 8
    return 4
