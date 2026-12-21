"""Offline TPU sizing and provisioning contracts."""

import pytest
from pydantic import ValidationError

from contrib.autoscale.compute.capacity import ProvisionedCompute
from contrib.autoscale.compute.tpu.provider import TPUComputeProvider
from contrib.autoscale.status import ComputeLifecycleState
from theseus.base.chip import SUPPORTED_CHIPS


@pytest.mark.parametrize(
    "family,shapes,maximum",
    [
        ("tpu-v5e", ["1x1", "16x16"], 256),
        ("tpu-v6e", ["8x8", "2x2"], 64),
        ("tpu-v5p", ["2x2x1", "4x4x128"], 2048),
    ],
)
def test_configured_capacity(family: str, shapes: list[str], maximum: int) -> None:
    chip = SUPPORTED_CHIPS[family]
    provider = TPUComputeProvider.model_validate(
        dict(project="demo", zone="example-a", start_policy="flex-start", chip=chip, topologies=shapes)
    )
    assert TPUComputeProvider.model_validate_json(provider.model_dump_json()) == provider
    assert provider.capacity() == {chip: maximum}
    assert provider.supports(chip, maximum)
    assert not provider.supports(chip, 16)
    assert not provider.supports(SUPPORTED_CHIPS["h100"], maximum)
    with pytest.raises(ValueError, match="T16X16X24"):
        provider.provision("attempt-1", chip=chip, count=maximum + 1)
    assert not hasattr(provider, "terminate")
    assert {"status", "terminate"} <= ProvisionedCompute.__abstractmethods__


@pytest.mark.parametrize(
    "family,shapes",
    [
        ("tpu-v6e", []),
        ("tpu-v6e", ["2x2x2"]),
        ("tpu-v5e", ["3x3"]),
        ("tpu-v5p", ["4x4"]),
        ("tpu-v5p", ["3x4x4"]),
        ("tpu-v5p", ["4x4x+8"]),
        ("tpu-v5p", ["16x16x28"]),
        ("h100", ["4x4"]),
    ],
)
def test_invalid_tpu_configuration(family: str, shapes: list[str]) -> None:
    with pytest.raises(ValidationError):
        TPUComputeProvider.model_validate(
            dict(project="demo", zone="example-a", start_policy="spot",
                 chip=SUPPORTED_CHIPS[family], topologies=shapes)
        )


@pytest.mark.parametrize("single_use", [False, True])
def test_compute_state_round_trip(single_use: bool) -> None:
    class Capacity(ProvisionedCompute):
        @classmethod
        def status(cls, items):
            return [item.state for item in items]

        def execute(self, command):
            raise AssertionError(command)

        def run(self, dispatch, *, log_dir=None):
            raise AssertionError("No dispatch on a mock capacity")

        def terminate(self) -> None:
            raise AssertionError("Readiness checks must not release compute")

    capacity = Capacity(
        allocation_id="attempt-1", chip=SUPPORTED_CHIPS["tpu-v6e"], count=4,
        single_use=single_use,
    )
    restored = Capacity.model_validate_json(capacity.model_dump_json())
    assert restored.state is ComputeLifecycleState.ADMITTED
    assert restored.single_use is single_use
    with pytest.raises(ValueError, match="state"):
        Capacity.model_validate(dict(capacity.model_dump(), state="running"))
