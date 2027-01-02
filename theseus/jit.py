"""Include the active Theseus configuration in JAX's compilation cache key.

A multi-stage Combobulation can run the same function with different settings
in each step. A backbone loader can also patch the active configuration once
it knows the model's architecture. If a function reads those settings in
Python, JAX sees their values while tracing. On a cache hit Python never runs
again, so changing the configuration alone would leave the old values in use.

For example, suppose you want to compare two readout scales in a Quick
session. GPT uses `scale_activation` just before the vocabulary projection.
Here's the same operation on a single value:

    from theseus.config import build, configuration
    from theseus.jit import jit
    from theseus.model.parameterization import (
        ActivationGroup, ParametrizationConfig, scale_activation,
    )

    @jit
    def readout(x):
        return scale_activation(x, ActivationGroup.READOUT)

    cfg = build(ParametrizationConfig)
    with configuration(cfg):
        scales = cfg.optimization.parameterization.activation_scale
        readout(8.0)            # 8.0
        scales.readout = 0.25
        readout(8.0)            # 2.0, traced with the new scale
        scales.readout = 1.0
        readout(8.0)            # 8.0, reuses the first trace

Use `jit` at the outer call boundary. We snapshot the entire configuration
before JAX looks in its cache, so even an edit to an unrelated field triggers
a new trace the first time that configuration is used. With no active
configuration, JAX uses its ordinary cache. Retracing only picks up settings
read during tracing. It won't rebuild an optimizer or a model you created
earlier.

This constant cache recomputation adds a *tiny bit* of overhead, namely:

The config snapshot took a median of 60.37 µs per call. For a random
1Bish thing on a B6000 the median steady-state training step took 280.37 ms.
This means we are incurring ~0.02% overhead for the config snapshot,
which is negligible.
"""

from collections.abc import Callable
from functools import partial, update_wrapper
from types import MethodType
from typing import Any, overload

import jax

from theseus.config import current_config


CONFIG_CONTEXT = jax.make_user_context()  # type: ignore[no-untyped-call]


class ConfiguredCall:
    """Check the active configuration before JAX decides whether to reuse a trace.

    A trainer can call `step.lower(...)` to choose device layouts before it
    ever calls `step(...)`. Both calls can trace the model, as can `trace` and
    `eval_shape`. We wrap all four so they see the same configuration for
    a given step, even if the trainer built `step` before loading its backbone.
    """

    def __init__(self, call: Callable[..., Any]) -> None:
        self.call = call
        update_wrapper(self, call, updated=())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        cfg = current_config()
        if cfg is None:
            return self.call(*args, **kwargs)

        # Snapshot in-place edits. OmegaConf leaves interpolations unresolved,
        # so changing an environment variable alone won't trigger a new trace.
        with CONFIG_CONTEXT(str(cfg)):
            return self.call(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self.call, name)
        if name in ("trace", "lower", "eval_shape"):
            return ConfiguredCall(attr)
        return attr

    def __get__(self, instance: Any, owner: type[Any]) -> Any:
        return self if instance is None else MethodType(self, instance)


@overload
def jit(fun: Callable[..., Any], /, **kwargs: Any) -> ConfiguredCall: ...


@overload
def jit(**kwargs: Any) -> Callable[[Callable[..., Any]], ConfiguredCall]: ...


def jit(fun: Callable[..., Any] | None = None, /, **kwargs: Any) -> Any:
    """Compile a function using the Theseus configuration active at call time.

    Args:
        fun: Function to compile. Omit when using `@jit(...)` with options.
        **kwargs: Options forwarded to `jax.jit`, including sharding,
            static arguments and buffer donation.

    Returns:
        A callable with JAX's staging methods, or a decorator if `fun` is omitted.
    """
    if fun is None:
        return partial(jit, **kwargs)
    return ConfiguredCall(jax.jit(fun, **kwargs))
