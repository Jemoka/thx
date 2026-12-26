"""Mark values whose producers FlexTape should leave alone."""

from typing import Any, TypeVar, cast

import jax
from jax.extend import core
from jax.interpreters import ad, batching, mlir

T = TypeVar("T")

_hole: Any = core.Primitive("flextape_hole")
_hole.def_impl(lambda x: x)
_hole.def_abstract_eval(lambda x: x)
ad.primitive_jvps[_hole] = lambda primals, tangents: (_hole.bind(*primals), tangents[0])
batching.primitive_batchers[_hole] = lambda values, axes: (_hole.bind(*values), axes[0])
mlir.register_lowering(_hole, lambda ctx, x: [x])


def hole(value: T) -> T:
    """Prevent every FlexTape rule from rewriting the expression you pass to ``hole``.

    For example, ``hole(f(x)) + g(x)`` protects the calculation of ``f(x)``.
    FlexTape can still rewrite ``g(x)``. JAX differentiates both as usual.

    Args:
        value: The array or tree of arrays you want to protect.

    Returns:
        The same value. JAX removes the marker during compilation.
    """
    return cast(T, jax.tree.map(_hole.bind, value))
