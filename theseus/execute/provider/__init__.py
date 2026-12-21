"""Allocation providers supported by the execution API."""

from theseus.execute.provider.base import Provider
from theseus.execute.provider.slurm import (
    PartitionConfig,
    SlurmConfig,
    SlurmProvider,
    SlurmRunHandle,
)
from theseus.execute.provider.ssh import SSHConfig, SSHProvider, SSHRunHandle
from theseus.execute.provider.tpu.config import TPUConfig
from theseus.execute.provider.tpu.provider import TPUProvider, TPURunHandle
from theseus.execute.provider.utils import RunHandle, ShipResult

__all__ = [
    "PartitionConfig",
    "Provider",
    "RunHandle",
    "VolcanoConfig",
    "VolcanoProvider",
    "VolcanoRunHandle",
    "SlurmConfig",
    "SlurmProvider",
    "SlurmRunHandle",
    "SSHConfig",
    "SSHProvider",
    "SSHRunHandle",
    "TPUConfig",
    "TPUProvider",
    "TPURunHandle",
    "ShipResult",
]

from theseus.execute.provider.volcano import (
    VolcanoConfig,
    VolcanoProvider,
    VolcanoRunHandle,
)
