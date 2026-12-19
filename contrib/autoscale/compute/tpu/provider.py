"""A TPU acquisition strategy in one Google Cloud project and zone."""

from enum import StrEnum
from hashlib import sha256
import subprocess
from math import prod
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, PositiveInt, model_validator

from contrib.autoscale.compute.base import ComputeProvider
from contrib.autoscale.compute.tpu.capacity import TPUProvisionedCompute
from contrib.autoscale.paths import WORK
from theseus.base.chip import Chip, SUPPORTED_CHIPS
from theseus.execute.provider.tpu.config import chips_per_vm


class TPUTopology(StrEnum):
    """Standard 2D and sub-cube shapes, plus common v5p cube configurations."""

    T1X1 = "1x1"
    T2X2 = "2x2"
    T2X4 = "2x4"
    T4X4 = "4x4"
    T4X8 = "4x8"
    T8X8 = "8x8"
    T8X16 = "8x16"
    T16X16 = "16x16"

    T2X2X1 = "2x2x1"
    T2X2X2 = "2x2x2"
    T2X2X4 = "2x2x4"
    T2X4X4 = "2x4x4"
    T4X4X4 = "4x4x4"
    T4X4X8 = "4x4x8"
    T4X8X8 = "4x8x8"
    T8X8X8 = "8x8x8"
    T8X8X16 = "8x8x16"
    T8X16X16 = "8x16x16"
    T16X16X16 = "16x16x16"
    T16X16X24 = "16x16x24"


class TPUStartPolicy(StrEnum):
    ON_DEMAND = "on-demand"
    FLEX_START = "flex-start"
    SPOT = "spot"
    RESERVED = "reserved"


class TPUComputeProvider(ComputeProvider):
    type: Literal["tpu"] = "tpu"
    project: str = Field(min_length=1)
    zone: str = Field(min_length=1)
    chip: Chip
    topologies: tuple[str, ...] = Field(min_length=1)
    start_policy: TPUStartPolicy

    ramfs_gib: PositiveInt = 50
    max_run_hours: int = Field(default=4, ge=1, le=168)
    service_account: str | None = None
    network: str | None = None
    subnetwork: str | None = None
    reservation: str | None = None
    image_project: str = "ubuntu-os-accelerator-images"
    image_family: str = "ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e"

    @model_validator(mode="after")
    def validate_topologies(self) -> Self:
        if self.chip not in (
            SUPPORTED_CHIPS["tpu-v5e"],
            SUPPORTED_CHIPS["tpu-v6e"],
            SUPPORTED_CHIPS["tpu-v5p"],
        ):
            raise ValueError("Expected a v5e, v6e or v5p chip")
        axes = 3 if self.chip.name == "tpu-v5p" else 2
        presets = set(TPUTopology)
        for shape in self.topologies:
            if shape.count("x") + 1 != axes:
                raise ValueError(f"{self.chip.name} requires a {axes}D topology")
            if shape in presets:
                continue

            # Google lists only a subset of full-cube v5p configurations.
            # https://docs.cloud.google.com/tpu/docs/v5p
            if axes != 3:
                raise ValueError(f"Unknown 2D topology {shape}")
            dimensions = tuple(map(int, shape.split("x")))
            if shape != "x".join(map(str, dimensions)):
                raise ValueError(f"Invalid v5p cube topology {shape}")
            if any(d <= 0 or d % 4 for d in dimensions) or prod(dimensions) > 6144:
                raise ValueError(f"Invalid v5p cube topology {shape}")
        return self

    @property
    def _slices(self) -> dict[int, str]:
        # Preserve the first configured topology for a given chip count.
        return {
            prod(map(int, shape.split("x"))): shape
            for shape in reversed(self.topologies)
        }

    def capacity(self) -> dict[Chip, int]:
        return {self.chip: max(self._slices)}

    def supports(self, chip: Chip, count: int) -> bool:
        return chip == self.chip and count in self._slices

    def _template_options(self, vm_count: int) -> list[str]:
        model = {
            TPUStartPolicy.FLEX_START: "FLEX_START",
            TPUStartPolicy.SPOT: "SPOT",
        }.get(self.start_policy, "STANDARD")
        options = [
            f"--{key}={value}"
            for key, value in (
                ("service-account", self.service_account),
                ("network", self.network),
                ("subnet", self.subnetwork),
            )
            if value
        ]
        if self.subnetwork:
            options.append(f"--region={self.zone.rsplit('-', 1)[0]}")
        if model in ("FLEX_START", "SPOT"):
            options.append("--reservation-affinity=none")
        # Spot MIGs reject both DELETE and an explicit termination time.
        if model == "FLEX_START":
            options.extend(
                [
                    "--instance-termination-action=DELETE",
                    f"--max-run-duration={self.max_run_hours}h",
                ]
            )
        if self.start_policy == TPUStartPolicy.RESERVED and not self.reservation:
            raise ValueError("A reserved TPU requires a reservation name")
        if self.reservation:
            if model != "STANDARD":
                raise ValueError("Spot and Flex-start cannot use a reservation")
            options.extend(
                ["--reservation-affinity=specific", f"--reservation={self.reservation}"]
            )

        startup = Path(__file__).with_name("startup.sh").read_text(encoding="utf-8")
        startup = startup.format(work=WORK, ramfs_gib=self.ramfs_gib)
        return [
            # Use a custom gcloud delimiter because mount options contain a comma.
            f"--metadata=^@^startup-script={startup}",
            f"--image-family={self.image_family}",
            f"--image-project={self.image_project}",
            f"--provisioning-model={model}",
            "--maintenance-policy=TERMINATE",
            *(["--no-restart-on-failure"] if model == "SPOT" or vm_count == 1 else []),
            *options,
        ]

    def provision(
        self, allocation_id: str, *, chip: Chip, count: int, single_use: bool = False
    ) -> TPUProvisionedCompute:
        if chip != self.chip:
            raise ValueError(f"Expected {self.chip.name}, got {chip.name}")
        if count > self.capacity()[chip]:
            raise ValueError(
                "Request exceeds the largest configured slice. Multislice is unsupported. "
                "The maintainers are pretty compute-poor, so T16X16X24 is the best we can do."
            )
        if not self.supports(chip, count):
            raise ValueError(f"No configured topology for {count} {chip.name} chips")

        shape = self._slices[count]
        per_vm = chips_per_vm(chip.name, count)
        family = {
            "tpu-v6e": "ct6e-standard",
            "tpu-v5e": "ct5lp-hightpu",
            "tpu-v5p": "ct5p-hightpu",
        }[chip.name]
        vm_count = count // per_vm
        options = self._template_options(vm_count)
        identity = f"{allocation_id}:{self.project}:{self.zone}:{family}:{shape}:{options}:{single_use}"
        capacity = TPUProvisionedCompute(
            allocation_id=allocation_id,
            chip=chip,
            count=count,
            single_use=single_use,
            project=self.project,
            zone=self.zone,
            vm_count=vm_count,
            ramfs_gib=self.ramfs_gib,
            owner="theseus-" + sha256(identity.encode()).hexdigest(),
        )
        if capacity.group.describe() is not None:
            return capacity

        try:
            capacity.template.ensure(
                "create", f"--machine-type={family}-{per_vm}t", *options
            )
            region = f"projects/{self.project}/regions/{capacity.region}"
            group_flags = []
            if vm_count > 1:
                capacity.policy.ensure(
                    "create workload-policy",
                    "--type=high-throughput",
                    f"--accelerator-topology={shape}",
                )
                group_flags = [
                    f"--workload-policy={region}/resourcePolicies/{allocation_id}",
                    "--target-size-policy-mode=bulk",
                ]
            capacity.group.ensure(
                "create",
                f"--template={region}/instanceTemplates/{allocation_id}",
                f"--size={capacity.vm_count}",
                f"--base-instance-name={allocation_id}",
                "--default-action-on-vm-failure=do-nothing",
                *group_flags,
            )
        except (RuntimeError, subprocess.SubprocessError) as error:
            # A lost CLI response may hide an accepted group. Never tear it down.
            try:
                if capacity.group.describe() is not None:
                    return capacity
                capacity.terminate()
            except (
                RuntimeError,
                subprocess.SubprocessError,
                OSError,
                ValueError,
            ) as recovery:
                error.add_note(f"Recovery also failed for {allocation_id} — {recovery}")
            raise
        return capacity
