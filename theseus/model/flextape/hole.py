"""Mark values whose producers FlexTape should leave alone."""

from typing import Any, TypeVar, cast

import jax
from jax.extend import core
from jax.interpreters import ad, batching, mlir

T = TypeVar("T")

# The visitor recognizes this primitive by identity. Use hole(value) in
# model code so JAX marks every array in the tree.
hole_p: Any = core.Primitive("flextape_hole")
hole_p.def_impl(lambda x: x)
hole_p.def_abstract_eval(lambda x: x)
ad.primitive_jvps[hole_p] = lambda primals, tangents: (
    hole_p.bind(*primals),
    tangents[0],
)
batching.primitive_batchers[hole_p] = lambda values, axes: (
    hole_p.bind(*values),
    axes[0],
)
mlir.register_lowering(hole_p, lambda ctx, x: [x])


def hole(value: T) -> T:
    """Prevent every FlexTape rule from rewriting the expression you pass to ``hole``.

    For example, ``hole(f(x)) + g(x)`` protects the calculation of ``f(x)``.
    FlexTape can still rewrite ``g(x)``. JAX differentiates both as usual.

    Args:
        value: The array or tree of arrays you want to protect.

    Returns:
        The same value. JAX removes the marker during compilation.
    """
    return cast(T, jax.tree.map(hole_p.bind, value))
