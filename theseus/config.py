import dataclasses
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import field as f
from dataclasses import fields, is_dataclass
from typing import Any, Union, Dict, Tuple, List, TypeVar, Generator, cast
from collections import defaultdict, deque

from flax.linen import Module as nn

from omegaconf import OmegaConf, DictConfig, ListConfig, read_write
from omegaconf.errors import MissingMandatoryValue

T = TypeVar("T")
_current_config: ContextVar[DictConfig | ListConfig | None] = ContextVar(
    "_current_config", default=None
)

MISSING_VALUE = "???"


def field(
    key: str, default: Any = None, default_factory: Any = None, **kwargs: Any
) -> Any:
    if default is not None and default_factory is not None:
        raise ValueError("Cannot specify both default and default_factory")
    if default is not None:
        return f(metadata={"th_config_field": key}, default=default, **kwargs)
    elif default_factory is not None:
        return f(
            metadata={"th_config_field": key}, default_factory=default_factory, **kwargs
        )
    else:
        return f(metadata={"th_config_field": key}, **kwargs)


def dedupe(seq: Any) -> Any:
    out: List[Any] = []
    for x in seq:
        if not any(x == y for y in out):
            out.append(x)
    return out


def component_schemas(*classes: Any) -> list[type[Any]]:
    """Include nested dataclasses once in declaration order."""
    pending = deque(classes)
    schemas: list[type[Any]] = []
    while pending:
        item = pending.popleft()
        schema = item if isinstance(item, type) else type(item)
        if schema in schemas:
            continue
        schemas.append(schema)
        pending.extend(fld.type for fld in fields(schema) if is_dataclass(fld.type))
    return schemas


def generate_canonical_config(
    *classes: Any,
) -> Tuple[Dict[Any, Any], Dict[Any, Any]]:
    """generate a full configuration from components

    Args:
        *classes (List[Type]): list of dataclass types to extract fields from

    Returns:
        Tuple[Dict[str, Any], Dict[str, Any]]: canonical field types and default values
    """

    schemas = component_schemas(*classes)

    all_fields = [
        (j.metadata.get("th_config_field"), j.type)
        for i in schemas
        for j in fields(i)
        if j.metadata.get("th_config_field") is not None
        if is_dataclass(j.type) is False
    ]

    all_fields_lub = defaultdict(list)
    for i, j in all_fields:
        all_fields_lub[i].append(j)
    canonical_fields = {
        key: value[0] if len(value) == 1 else Union[tuple(value)]
        for key, value in all_fields_lub.items()
    }

    all_field_defaults = [
        (
            j.metadata.get("th_config_field"),
            j.default
            if not isinstance(j.default, dataclasses._MISSING_TYPE)
            else j.default_factory(),  # type: ignore
        )
        for i in schemas
        for j in fields(i)
        if j.metadata.get("th_config_field") is not None
        and j.default is not j.default_factory
        and is_dataclass(j.type) is False
    ]
    all_field_defaults_lub = defaultdict(list)
    for i, j in all_field_defaults:
        if j is not None:
            all_field_defaults_lub[i].append(j)
    canonical_field_defaults = {
        key: value[0] if len(dedupe(value)) == 1 else None
        for key, value in all_field_defaults_lub.items()
    }

    for i in all_fields_lub.keys():
        if i not in canonical_field_defaults:
            canonical_field_defaults[i] = None

    return canonical_fields, canonical_field_defaults


def nest_slash_keys(flat: Dict[str, Any]) -> Dict[str, Any]:
    """Nests a flat dictionary with slash-separated keys into a nested dictionary.

    Args:
        flat (Dict[str, Any]): Flat dictionary with keys containing slashes.
    Returns:
        Dict[str, Any]: Nested dictionary.
    """

    root: Dict[str, Any] = {}
    for k, v in flat.items():
        parts = k.split("/")
        cur = root
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
            if not isinstance(cur, dict):
                raise ValueError(
                    f"Key collision: {k} tries to nest under a non-dict at {p}"
                )
        leaf = parts[-1]
        if leaf in cur and isinstance(cur[leaf], dict):
            raise ValueError(f"Key collision: {k} wants a value but existing is a dict")
        cur[leaf] = v
    return root


def build_default_config(types: Dict[str, Any], defaults: Dict[str, Any]) -> DictConfig:
    """Builds a default OmegaConf configuration from types and defaults.
    Args:
        types (Dict[str, Any]): Dictionary of configuration types.
        defaults (Dict[str, Any]): Dictionary of default values.

    Returns:
        OmegaConf: OmegaConf configuration with defaults filled in.
    """

    flat_out: Dict[str, Any] = {}
    for k in types.keys():
        if k in defaults and defaults[k] is not None:
            flat_out[k] = defaults[k]
        else:
            flat_out[k] = MISSING_VALUE
    cfg = OmegaConf.create(nest_slash_keys(flat_out))
    OmegaConf.set_struct(cfg, True)
    for key, default in flat_out.items():
        if isinstance(default, dict):
            OmegaConf.set_struct(OmegaConf.select(cfg, key.replace("/", ".")), False)
    return cfg


def job_components(*jobs: Any) -> list[type[Any]]:
    """Collect the component schemas each job needs to build its configuration."""
    components: list[type[Any]] = []
    for job in jobs:
        declared = job.config()
        components.extend(
            declared if isinstance(declared, (list, tuple)) else [declared]
        )
    return components


def field_values(config: DictConfig, *jobs: Any) -> dict[str, Any]:
    """Return declared fields as dotted paths and their unresolved values.

    A field declared as `data/weights` gives one entry such as
    `{"data.weights": {"fineweb": 0.5}}`. The dictionary stays intact.
    """
    data = OmegaConf.to_container(config, resolve=False)
    result = {}
    for schema in component_schemas(*job_components(*jobs)):
        for fld in fields(schema):
            key = fld.metadata.get("th_config_field")
            if key is None or is_dataclass(fld.type):
                continue
            value = data
            for part in key.split("/"):
                if not isinstance(value, dict) or part not in value:
                    break
                value = value[part]
            else:
                result[key.replace("/", ".")] = value
    return result


def set_field_value(config: DictConfig, key: str, value: Any) -> None:
    """Replace a field in place, keeping its dictionary keys editable.

    For example, set_field_value(cfg, "data.weights", {}) clears the weights
    while still allowing cfg.data.weights.train = 1.0.
    """
    OmegaConf.update(config, key, value, merge=False)
    if isinstance(value, (dict, DictConfig)):
        OmegaConf.set_struct(OmegaConf.select(config, key), False)


def merge_config(base: DictConfig, updates: DictConfig, *jobs: Any) -> DictConfig:
    """Merge config sections and replace dictionary fields in full.

    Args:
        base: Starting configuration.
        updates: Values to apply. For example, `data.weights: {}` clears
            all saved weights while keeping the other data settings.
        *jobs: Job classes that declare which paths hold complete fields.

    Returns:
        A new configuration with the requested values.
    """
    cfg = base.copy()
    for key, value in field_values(updates, *jobs).items():
        if isinstance(value, dict):
            set_field_value(cfg, key, value)
    cfg.merge_with(updates)
    return cfg


def build(*classes: Any) -> DictConfig:
    """Builds a default OmegaConf configuration from dataclass types.

    Args:
            *classes (DataclassInstance | type[DataclassInstance]): List of dataclass types.

    Returns:
            OmegaConf: OmegaConf configuration with defaults filled in.
    """

    types, defaults = generate_canonical_config(*classes)
    return build_default_config(types, defaults)


def hydrate(cls: Any, config: DictConfig | ListConfig, **overrides: Any) -> Any:
    """Hydrates a dataclass instance from an OmegaConf configuration.

    Args:
        cls: Dataclass type to instantiate.
        config: OmegaConf configuration.
        **overrides: Per-instance overrides applied after config-derived kwargs.
            Used to differentiate sibling instances (e.g. ``centered=True`` on a
            specific RMSNorm) without polluting the shared config tree.

    Returns:
        DataclassInstance: Instantiated dataclass with values from config.
    """

    is_module = issubclass(cls, nn)
    init_kwargs: Dict[str, Any] = {}
    for fld in fields(cls):
        if fld.name in overrides:
            continue
        if is_dataclass(fld.type):
            init_kwargs[fld.name] = hydrate(fld.type, config)
        key = fld.metadata.get("th_config_field")
        if key is None:
            continue
        try:
            value = OmegaConf.select(
                config,
                key.replace("/", "."),
                default=dataclasses.MISSING,
                throw_on_missing=is_module,
            )
        except MissingMandatoryValue:
            # Partial Flax configs must keep unresolved fields distinct from defaults.
            value = MISSING_VALUE
        if value is not dataclasses.MISSING:
            init_kwargs[fld.name] = (
                OmegaConf.to_container(value, resolve=True)
                if isinstance(value, (DictConfig, ListConfig))
                else value
            )
    init_kwargs.update(overrides)

    if not is_module:
        init_kwargs_typed = OmegaConf.structured(cls)
        with read_write(init_kwargs_typed):
            for name, value in init_kwargs.items():
                init_kwargs_typed[name] = value

        return OmegaConf.to_object(init_kwargs_typed)
    else:
        return cls(**init_kwargs)


@contextmanager
def configuration(config: DictConfig | ListConfig) -> Generator[None, None, None]:
    """Context manager that sets the current config for configure() calls.

    Usage:
        with configuration(config):
            model = configure(ModelConfig)
    """
    token = _current_config.set(config)
    try:
        yield
    finally:
        _current_config.reset(token)


def configure(cls: Any, **overrides: Any) -> Any:
    """Build a component from the active configuration.

    Args:
        cls: Dataclass to instantiate.
        **overrides: Constructor arguments for this instance.

    Returns:
        The configured instance. The shared configuration stays unchanged.
    """
    config = _current_config.get()
    if config is None:
        raise RuntimeError("configure() must be called within a Configurate context")
    return hydrate(cls, config, **overrides)


def current_config() -> DictConfig | ListConfig | None:
    """Return the active configuration, if any.

    Returns:
        OmegaConf | None: Current configuration or None if not in context.
    """
    return _current_config.get()


@contextmanager
def patch() -> Generator[DictConfig, None, None]:
    """Context manager that opens the current config for free-form mutation.

    If a config context is already active, temporarily disables struct mode so
    arbitrary keys can be added. Mutations persist into the outer context after
    the block — this is intentional so that callers like from_pretrained() can
    enrich a sparse backbone config with architecture fields that remain
    available for the rest of the job lifecycle.

    If no context is active, creates a fresh empty config that lives only for
    the duration of the block.

    Usage::

        with patch() as cfg:
            cfg.architecture.n_layers = 32
            cfg.architecture.attention_bias = False
            model.init(
                jax.random.PRNGKey(
                    0
                ),
                dummy,
            )
    """
    current = _current_config.get()
    if current is not None:
        OmegaConf.set_struct(current, False)
        try:
            yield cast(DictConfig, current)
        finally:
            OmegaConf.set_struct(current, True)
    else:
        cfg = OmegaConf.create({})
        token = _current_config.set(cfg)
        try:
            yield cfg
        finally:
            OmegaConf.set_struct(cfg, True)
            _current_config.reset(token)
