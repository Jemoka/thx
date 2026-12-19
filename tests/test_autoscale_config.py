"""Offline autoscale provider inventory."""

from pathlib import Path

import pytest

from contrib.autoscale.config import AutoscaleConfig
from contrib.autoscale.compute.tpu.provider import TPUComputeProvider
from theseus.base.chip import SUPPORTED_CHIPS


def test_default_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / ".theseus/autoscale/config.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(
        """compute:
  training:
    type: tpu
    project: demo
    zone: example-a
    chip: tpu-v6e
    topologies: [2x2, 8x8]
    start_policy: flex-start
  batch:
    type: tpu
    project: demo
    zone: example-b
    chip: tpu-v5p
    topologies: [2x2x1]
    start_policy: spot
storage:
  shared:
    type: juicefs
    metadata_url: redis://localhost/1
"""
    )
    config = AutoscaleConfig.load()
    first, second = config.compute["training"], config.compute["batch"]
    assert first.name == "training" and second.name == "batch"
    assert config.storage["shared"].name == "shared"
    assert isinstance(first, TPUComputeProvider)
    assert first.capacity() == {SUPPORTED_CHIPS["tpu-v6e"]: 64}
    assert second.capacity() == {SUPPORTED_CHIPS["tpu-v5p"]: 4}
    assert AutoscaleConfig.load(str(path)) == config
    path.write_text(path.read_text().replace("  training:", "  other:"))
    assert AutoscaleConfig.load(path).compute["other"].name == "other"


@pytest.mark.parametrize(
    "invalid",
    [
        "providers: []",
        "- type: tpu",
        "compute: []",
        "compute: {'': []}",
        "compute: {train: {}}",
        "compute: {train: [{type: tpu}]}",
        "compute: {train: {type: unknown}}",
        "compute: {train: {type: tpu, name: other}}",
        "compute: {train: {type: tpu, chip: bogus}}",
        "compute: {train: {type: tpu, chip: tpu-v6e}}",
        "compute: {train: {type: tpu, pool: other, project: demo, zone: example-a, chip: tpu-v6e, topologies: [2x2], start_policy: spot}}",
        "storage: []",
        "storage: {'': {type: juicefs}}",
        "storage: {data: {type: unknown}}",
        "storage: {data: {type: juicefs, name: other, metadata_url: redis://localhost}}",
    ],
)
def test_invalid_inventory(tmp_path: Path, invalid: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(invalid)
    with pytest.raises(ValueError, match="config.yaml"):
        AutoscaleConfig.load(path)


def test_empty_inventory(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    with pytest.raises(FileNotFoundError):
        AutoscaleConfig.load(path)
    path.write_text("{}")
    assert AutoscaleConfig.load(path) == AutoscaleConfig()
