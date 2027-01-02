"""Scale initial values and optimizer updates for a family of weights.

Suppose you're adding a down projection to an MLP. You want to tune its
initialization and learning rate once, then use μP to transfer those settings
to a wider model. How will the optimizer know which weights to scale?

Tell Theseus what the kernel does when you choose its initializer. Use the
same `ParameterGroup` for every weight that should share those settings. In
this example, the kernel belongs to `mlp_down` and the bias belongs to `bias`.

    from theseus.model.parameterization import (
        ActivationGroup, Parameter, ParameterGroup, ParametrizationConfig,
        parameterization, scale_activation,
    )

    class DownProjection(Module):
        @nn.compact
        def __call__(self, x, hidden):
            kernel_init = parameterization(
                nn.initializers.normal(0.02), group=ParameterGroup.MLP_DOWN
            )
            bias_init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
            branch = nn.Dense(4, kernel_init=kernel_init, bias_init=bias_init)(hidden)
            return x + scale_activation(branch, ActivationGroup.RESIDUAL)

The layer picks its own initializer. Suppose we want half the initial scale,
a quarter of the usual learning rate, and a residual branch half as large.

    cfg = build(DownProjection, ParametrizationConfig)
    settings = cfg.optimization.parameterization
    settings.initialization_multipliers.mlp_down = 0.5
    settings.lr_multipliers.mlp_down = 0.25
    settings.activation_scale.residual = 0.5

The kernel now starts with a standard deviation of 0.01. A second kernel in
the same group starting at 0.03 would get 0.015. The bias starts at zero.
`Parameter.trace` records which weights belong to each group so the optimizer
can scale their updates. Only the activation scale affects the forward pass
after the weights have been loaded. All three multipliers default to one.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial
from math import isfinite
from typing import Any

from flax import linen as nn
from flax.core import meta
import jax

from theseus.config import configure, current_config, field


#### configuration ####


class ParameterGroup(StrEnum):
    """Built-in groups. Use the enum value as the group name in YAML."""

    TOKEN_EMBEDDING = "token_embedding"
    POSITION_EMBEDDING = "position_embedding"
    ATTN_QKV = "attn_qkv"
    ATTN_OUT = "attn_out"
    MLP_UP = "mlp_up"
    MLP_DOWN = "mlp_down"
    NORM = "norm"
    BIAS = "bias"
    ROUTER = "router"
    READOUT = "readout"
    LINEAR_ATTN_IN = "linear_attn_in"
    LINEAR_ATTN_OUT = "linear_attn_out"
    CONV = "conv"
    DELTA_DT_BIAS = "delta_dt_bias"
    DELTA_A_LOG = "delta_a_log"
    SHARED_EXPERT_GATE = "shared_expert_gate"
    FORK_SCORE = "fork_score"
    FORK_EMBEDDING = "fork_embedding"


class ActivationGroup(StrEnum):
    """Activations scaled during the forward pass, keyed by their YAML names."""

    READOUT = "readout"
    RESIDUAL = "residual"
    QUERY = "query"


@dataclass
class ParametrizationConfig:
    """Configure initialization, learning rates and activation scales.

    Initialization multipliers scale the values produced by each layer's
    initializer. Learning rate multipliers scale the complete optimizer update.
    """

    initialization_multipliers: dict[str, float] = field(
        "optimization/parameterization/initialization_multipliers",
        default_factory=lambda: {group.value: 1.0 for group in ParameterGroup},
    )
    lr_multipliers: dict[str, float] = field(
        "optimization/parameterization/lr_multipliers",
        default_factory=lambda: {group.value: 1.0 for group in ParameterGroup},
    )
    readout_scale: float = field(
        "optimization/parameterization/activation_scale/readout", default=1.0
    )
    residual_scale: float = field(
        "optimization/parameterization/activation_scale/residual", default=1.0
    )
    query_scale: float = field(
        "optimization/parameterization/activation_scale/query", default=1.0
    )


#### parameter inspection ####


# A lifted nn.jit layer can reuse its ordinary initialization trace. Include
# inspection in the cache key so the two parameter trees stay separate.
TRACING_PARAMETERS = jax.make_user_context(default_value=False)  # type: ignore[no-untyped-call]


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Parameter(meta.AxisMetadata[Any]):
    """Parameter group and initialization settings recorded during tracing."""

    value: Any
    group: StrEnum = jax.tree.static()
    initialization_multiplier: float = jax.tree.static()

    def unbox(self) -> Any:
        return self.value

    def replace_boxed(self, val: Any) -> "Parameter":
        return replace(self, value=meta.replace_boxed(self.value, val))

    def add_axis(self, index: int, params: dict[Any, Any]) -> "Parameter":
        return replace(self, value=meta.add_axis(self.value, index, params))

    def remove_axis(self, index: int, params: dict[Any, Any]) -> "Parameter":
        return replace(self, value=meta.remove_axis(self.value, index, params))

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(jax.tree.leaves(self.value)[0].shape)

    @staticmethod
    def trace(model: nn.Module, *args: Any, **kwargs: Any) -> Any:
        """Trace model initialization without actually running initalization

        Useful for the purposes of scaling, etc.

        Args:
            model: Configured module to inspect.
            *args: Example inputs or shape and dtype specifications.
            **kwargs: Options passed to the model, such as deterministic=True.

        Returns:
            A parameter tree with shapes, logical axes and group annotations.

        Example:
            tokens = jax.ShapeDtypeStruct((1, 128), jax.numpy.int32)
            parameters = Parameter.trace(model, tokens)
            up = Parameter.groups(parameters)["mlp_up"]
        """
        with TRACING_PARAMETERS(True):
            initialize = partial(model.init, **kwargs)
            variables = jax.eval_shape(initialize, jax.random.key(0), *args)
        return variables["params"]

    @staticmethod
    def groups(params: Any) -> dict[str, list["Parameter"]]:
        """Collect parameters from a trace by their YAML group name."""
        groups: dict[str, list[Parameter]] = {}
        for leaf in jax.tree.leaves(params, is_leaf=meta.is_axis_metadata):
            if isinstance(leaf, Parameter):
                groups.setdefault(leaf.group.value, []).append(leaf)
        return groups


#### initialization ####


def parameterization(
    initializer: nn.initializers.Initializer,
    *,
    group: StrEnum,
    axes: tuple[str | None, ...] | None = None,
) -> Callable[..., Any]:
    """Scale a layer's initializer and annotate its weights during inspection.

    The architecture chooses the initializer. Every weight in the group uses
    the same multiplier, even when the initializers differ. A multiplier of
    0.5 halves a normal draw and leaves a zero initializer at zero.

    Args:
        initializer: A Flax initializer, including any architecture-specific
            scaling such as the depth adjustment for a residual projection.
        group: A built-in or custom StrEnum member. Its value is the YAML key.
        axes: Logical sharding axes in parameter order. Omit these if the
            initializer already supplies its own partitioning.

    Returns:
        A Linen initializer for nn.Dense or self.param. Outside a configuration
        context the multiplier is one.

    Raises:
        TypeError: The initializer isn't callable or the group isn't a StrEnum.
        ValueError: The initialization multiplier is negative or nonfinite.

    Example:
        kernel_init = parameterization(
            nn.initializers.normal(0.02), group=ParameterGroup.MLP_UP, axes=axes
        )
        self.up = nn.Dense(features, kernel_init=kernel_init)
    """
    if not callable(initializer):
        raise TypeError("Expected a Flax initializer.")
    if not isinstance(group, StrEnum):
        raise TypeError("Expected a parameter group.")
    if axes is not None:
        initializer = nn.with_logical_partitioning(initializer, axes)

    def grouped(*args: Any, **kwargs: Any) -> Any:
        # A layer can receive its initializer before configuration or inspection.
        factor = 1.0
        if current_config() is not None:
            settings = configure(ParametrizationConfig)
            factor = settings.initialization_multipliers.get(group.value, 1.0)
            if not isfinite(factor) or factor < 0:
                raise ValueError(
                    f"Invalid initialization multiplier for {group}: {factor}"
                )
        value = initializer(*args, **kwargs)
        if factor != 1.0:
            # Preserve Linen's partition metadata around the initialized array.
            value = jax.tree.map(lambda x: x * factor, value)
        if TRACING_PARAMETERS.value:
            return Parameter(value, group, factor)
        return value

    return grouped


#### activation scaling ####


def scale_activation(x: jax.Array, name: ActivationGroup) -> jax.Array:
    """Scale an activation with the active execution's settings.

    Args:
        x: Activation tensor of any shape.
        name: Activation group whose multiplier to read from `activation_scale`.

    Returns:
        The input multiplied by the configured scale for this group.
    """
    if current_config() is None:
        return x
    settings = configure(ParametrizationConfig)
    factor: float = getattr(settings, f"{name}_scale")
    return x * factor
