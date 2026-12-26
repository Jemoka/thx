"""Apply FlexTape rules while JAX stages a computation."""

from collections.abc import Callable
from functools import partial, wraps
from typing import Any, ParamSpec, TypeVar, overload

import jax
from jax.extend import core

from theseus.registry import FLEXTAPES

from .base import FlexTape
from .visitor import Visitor

P = ParamSpec("P")
R = TypeVar("R")
Tapes = list[type[FlexTape]] | None


def trace(
    fn: Callable[..., Any], *inputs: Any, tapes: Tapes = None
) -> tuple[core.ClosedJaxpr, jax.tree_util.PyTreeDef]:
    """Apply FlexTape rules to a function for the given inputs.

    JAX records the operations in ``fn`` as a program called a Jaxpr.
    FlexTape tries each selected rule once, starting with the lowest
    ``NICE`` value. Later rules see the replacements made by earlier rules.

    Args:
        fn: The function to rewrite.
        *inputs: One example array for each positional argument of ``fn``.
        tapes: Rule classes to apply. None selects the registry. An empty list skips all rules.

    Returns:
        The rewritten Jaxpr and the information JAX uses to put its
        outputs back into the lists, tuples or dictionaries returned by ``fn``.
    """
    program, shape = jax.make_jaxpr(fn, return_shape=True)(*inputs)
    rules = FLEXTAPES.values() if tapes is None else tapes
    for rule in sorted(rules, key=lambda rule: rule.NICE):
        program = Visitor(rule).visit(program)
    return program, jax.tree.structure(shape)


@overload
def slap(fn: Callable[P, R], *, tapes: Tapes = None) -> Callable[P, R]: ...


@overload
def slap(
    fn: None = None, *, tapes: Tapes = None
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def slap(
    fn: Callable[..., Any] | None = None, *, tapes: Tapes = None
) -> Callable[..., Any]:
    """Let FlexTape rewrite expressions when JAX traces unknown input values.

    Ordinary calls and eager gradients use the original function. JAX
    can also trace unknown values outside ``jit``. For example, ``vmap``
    traces the function once for all examples in a batch.

    Warning:
        Place ``slap`` as close to the original expression as possible.
        Apply it before ``jax.grad``, ``jax.jit`` or other transformations.
        For example, use ``jax.jit(jax.grad(slap(loss)))``.

    The same example using decorators

        @jax.jit
        @jax.grad
        @slap
        def loss(x):
            return jnp.square(jax.nn.relu(x)).sum()

    FlexTape rewrites the squared ReLU in ``loss``. JAX then differentiates
    the replacement and compiles the gradient.

    Args:
        fn: The function whose expressions FlexTape may replace.
        tapes: Use ``@slap(tapes=[SquaredReLU])`` to apply only that rule.
            The default, ``None``, uses the registry. An empty list disables rewrites.

    Returns:
        A function you call just like ``fn``.
    """

    if fn is None:
        return partial(slap, tapes=tapes)
    if tapes == []:
        return fn

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        """Run fn directly unless JAX is recording its operations."""
        leaves, tree = jax.tree.flatten((args, kwargs))
        dynamic: dict[int, Any] = {
            i: x for i, x in enumerate(leaves) if isinstance(x, jax.core.Tracer)
        }
        # Eager grad wraps concrete inputs too. Only rewrite when JAX
        # needs to record operations on values it does not yet know.
        if all(x.to_concrete_value() is not None for x in dynamic.values()):
            return fn(*args, **kwargs)

        def call(*inputs: Any) -> Any:
            """Restore the original argument structure and keep static values fixed."""
            values = leaves.copy()
            for i, value in zip(dynamic, inputs, strict=True):
                values[i] = value
            positional, named = jax.tree.unflatten(tree, values)
            return fn(*positional, **named)

        program, outputs = trace(call, *dynamic.values(), tapes=tapes)
        return jax.tree.unflatten(
            outputs, core.jaxpr_as_fun(program)(*dynamic.values())
        )

    return wrapped
