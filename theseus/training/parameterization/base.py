"""Bind parameter groups to a model and scale its optimizer updates."""

from math import isfinite
from typing import Any

from flax.core import meta
import jax
import optax

from theseus.model.module import Module
from theseus.model.parameterization import (
    Parameter,
    ParameterGroup,
    ParametrizationConfig,
)


class Parameterizer(ParametrizationConfig):
    """Configure initialization and learning rates by parameter group.

    Attributes:
        initialization_multipliers: Scale each group's initial values.
        lr_multipliers: Final update multiplier for each named group. Defaults to one.

    Example:
        parameterizer = configure(Parameterizer)
        parameters = parameterizer.bind(model, tokens)
        tx = parameterizer.scale(optax.adamw(0.001), parameters)
    """

    def bind(self, model: Module, *args: Any, **kwargs: Any) -> Any:
        """Trace model initialization and check the configured groups.

        Args:
            model: Model built from the same configuration.
            *args: Example inputs or shape and dtype specifications.
            **kwargs: Keyword arguments passed to the model.

        Returns:
            A tree matching the parameters, with shapes, groups and initializer
            settings. The trace allocates no model weights.

        Raises:
            ValueError: A setting is invalid or overrides a group with no
                annotated parameters in this model.

        Example:
            tokens = jax.ShapeDtypeStruct((1, 128), jax.numpy.int32)
            parameters = parameterizer.bind(model, tokens)
            up = Parameter.groups(parameters)["mlp_up"]
        """
        params = Parameter.trace(model, *args, **kwargs)
        groups = Parameter.groups(params)
        known = groups.keys() | {group.value for group in ParameterGroup}
        for field, values in (
            ("lr_multipliers", self.lr_multipliers),
            ("initialization_multipliers", self.initialization_multipliers),
        ):
            for name, factor in values.items():
                if name not in known:
                    raise ValueError(
                        f"Unknown group {name!r}. Available: {sorted(groups)}"
                    )
                if not isfinite(factor) or factor < 0:
                    raise ValueError(f"Invalid {field}.{name}={factor}")
                # The common schema also lists groups absent from this model.
                if name not in groups and factor != 1.0:
                    raise ValueError(
                        f"{type(model).__name__} has no parameters annotated for "
                        f"group {name!r}, so automatic scaling cannot apply "
                        f"{field}.{name}={factor}.\n"
                        "HINT: Third-party models often omit annotations. Remove "
                        "the override or annotate the weights with "
                        "theseus.model.parameterization.parameterization()."
                    )
        for name, parameters in groups.items():
            expected = self.initialization_multipliers.get(name, 1.0)
            if any(p.initialization_multiplier != expected for p in parameters):
                raise ValueError(
                    f"Initialization multiplier for {name!r} did not reach every layer"
                )
        return params

    def scale(
        self, optimizer: optax.GradientTransformation, parameters: Any
    ) -> optax.GradientTransformation:
        """Scale final updates, including weight decay, without changing optimizer state.

        Args:
            optimizer: Complete optimizer with its learning rate schedule.
            parameters: Annotated tree returned by bind().

        Returns:
            An Optax optimizer that applies the configured group multipliers.
        """
        optimizer = optax.with_extra_args_support(optimizer)
        plan = jax.tree.map(
            lambda p: self.lr_multipliers.get(p.group.value, 1.0)
            if isinstance(p, Parameter)
            else 1.0,
            parameters,
            is_leaf=meta.is_axis_metadata,
        )

        def scale_leaf(factor: float, update: Any) -> Any:
            # One factor per parameter, whether boxed by Flax or stored directly.
            if factor == 0.0:
                return optax.tree_utils.tree_zeros_like(update)
            return optax.tree_utils.tree_scale(factor, update)

        def update(
            updates: Any, state: optax.OptState, params: Any = None, **extra_args: Any
        ) -> tuple[Any, optax.OptState]:
            updates, state = optimizer.update(updates, state, params, **extra_args)
            return jax.tree.map(scale_leaf, plan, updates), state

        return optax.GradientTransformationExtraArgs(optimizer.init, update)
