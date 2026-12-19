"""Local compute inventory and named storage roots."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from omegaconf import OmegaConf
from yaml import YAMLError

from contrib.autoscale.compute.tpu.provider import TPUComputeProvider
from contrib.autoscale.storage.base import StorageProvider
from contrib.autoscale.storage.juicefs import JuiceFSStorageProvider
from theseus.base.chip import SUPPORTED_CHIPS


@dataclass
class AutoscaleConfig:
    compute: dict[str, TPUComputeProvider] = field(default_factory=dict)
    storage: dict[str, StorageProvider] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Self:
        """Load compute providers and storage roots by name."""
        source = Path(path or "~/.theseus/autoscale/config.yaml").expanduser()
        try:
            raw = OmegaConf.to_container(OmegaConf.load(source))
        except YAMLError as error:
            raise ValueError(f"{source} has invalid YAML or duplicate keys") from error
        if not isinstance(raw, dict) or raw.keys() - {"compute", "storage"}:
            raise ValueError(f"{source} expects compute and storage sections")

        compute = raw.get("compute", {})
        storage = raw.get("storage", {})
        for section, entries in (("compute", compute), ("storage", storage)):
            if not isinstance(entries, dict):
                raise ValueError(f"{source} {section} must be a mapping")
            for name in entries:
                if not isinstance(name, str) or not name or name.strip() != name:
                    raise ValueError(f"{source} invalid {section} name {name!r}")

        config = cls()
        for name, entry in compute.items():
            location = f"{source} compute[{name}]"
            if not isinstance(entry, dict) or entry.get("type") != "tpu":
                raise ValueError(f"{location} expects a named provider of type 'tpu'")
            if "name" in entry:
                raise ValueError(f"{location} use the compute key as the provider name")
            chip = entry.get("chip")
            if not isinstance(chip, str) or chip not in SUPPORTED_CHIPS:
                raise ValueError(f"{location} unknown chip {chip!r}")
            try:
                config.compute[name] = TPUComputeProvider.model_validate(
                    dict(entry, name=name, chip=SUPPORTED_CHIPS[chip])
                )
            except ValueError as error:
                raise ValueError(f"{location} {error}") from error

        for name, entry in storage.items():
            if not isinstance(entry, dict) or entry.pop("type", None) != "juicefs":
                raise ValueError(f"{source} storage[{name}] expects type 'juicefs'")
            if "name" in entry:
                raise ValueError(f"{source} use the storage key as the name")
            try:
                config.storage[name] = JuiceFSStorageProvider.model_validate(
                    dict(entry, name=name)
                )
            except ValueError as error:
                raise ValueError(f"{source} storage[{name}] {error}") from error
        return config
