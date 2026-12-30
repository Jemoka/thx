"""Handle operations that need to know which group a token belongs to.

positions = ragged_vmap(lambda x: axis_index("rows"), jnp.array([2, 1]),
                        axis_name="rows")
positions(jnp.ones(3))  # [0, 1, 0]
"""

from collections.abc import Callable, Hashable
from dataclasses import replace
from math import prod
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from .engine import Interpreter, Projection, Value, Visitor
from .protos import Group, Split
from .walk import Conditional, Scan, While


#### token positions ####


_token_index: Any = core.Primitive("ragged_axis_index")
_token_index.def_abstract_eval(lambda x, **_: x)


def axis_index(axis_name: Hashable) -> jax.Array:
    """Return the token's position within its group.

    Args:
        axis_name: Name passed to ragged_vmap.

    Returns:
        A scalar integer starting at zero in each group.

    Raises:
        NameError: The enclosing ragged_vmap uses another axis name.
    """
    return cast(jax.Array, _token_index.bind(jnp.int32(0), axis_name=axis_name))


class TokenIndex(Visitor):
    """Count from zero at the start of each group."""

    PRIMITIVES = (_token_index.name,)

    @staticmethod
    def visit(
        eq: core.JaxprEqn, inputs: tuple[Value, ...], engine: Interpreter
    ) -> tuple[Value, ...]:
        """Count rows from zero within each group.

        Args:
            eq: Operation traced on a single token.
            inputs: The scalar placeholder recorded by axis_index.
            engine: Interpreter for the current packed buffer.

        Returns:
            One integer per row in the packed buffer.

        Raises:
            NameError: The requested name differs from the mapped axis name.
        """
        name = eq.params["axis_name"]
        if name != engine.axis_name:
            raise NameError(
                f"Unbound ragged axis {name!r}. Expected {engine.axis_name!r}."
            )
        if engine.positions is not None:
            return (Value(engine.positions.astype(jnp.int32), Split(0)),)
        starts = jnp.cumsum(engine.sizes) - engine.sizes
        rows = jnp.arange(engine.capacity) - starts[engine.group_ids]
        return (Value(rows.astype(jnp.int32), Split(0)),)


#### projections ####


# A batch of losses may need a separate weight gradient for every example.
# JAX cannot transpose a custom_vmap callback when grad runs inside vmap.
# Give this projection its own batching and transpose rules until the
# last example axis is gone. The kernels still see an ordinary ragged dot.
_mapped: Any = core.Primitive("mapped_projection")
_mapped.def_impl(lambda *args, project, depth: project(*args))
_mapped.def_abstract_eval(
    lambda *avals, project, depth: jax.typeof(jax.eval_shape(project, *avals))
)
mlir.register_lowering(_mapped, mlir.lower_fun(_mapped.impl, multiple_results=False))


class DotGeneral(Visitor):
    """Multiply packed tokens by group weights without gathering a matrix per token."""

    PRIMITIVES = ("dot_general",)

    @staticmethod
    def visit(
        eq: core.JaxprEqn, inputs: tuple[Value, ...], engine: Interpreter
    ) -> tuple[Value, ...]:
        """Project packed rows with the matrix assigned to each group.

        Args:
            eq: Operation traced on a single token.
            inputs: The left and right operands in the original dot order.
            engine: Interpreter for the current packed buffer.

        Returns:
            The contraction with the mapped axis first. Dots without a
            token and a group operand use the ordinary JAX batching rule.
        """
        x, w = inputs
        swap = isinstance(x.axis, Group)
        if swap:
            x, w = w, x
        precision = eq.params["precision"]
        if (
            not isinstance(x.axis, Split)
            or not isinstance(w.axis, Group)
            or (swap and isinstance(precision, jax.lax.DotAlgorithm))
        ):
            # A shared matrix's gradient is one contraction over all rows.
            # Zero both sides of that contraction, so neither a nonfinite
            # padding input nor an invalid derivative reaches the sum.
            axis = Value.common_axis(inputs)
            active = engine.active(axis, inputs)
            if active is None:
                return engine.batch(eq, inputs)
            args = tuple(
                v.select(active, jnp.zeros_like(v.array)) if v.axis == axis else v
                for v in inputs
            )
            (result,) = engine.batch(eq, args)
            return (result.select(active, jnp.zeros_like(result.array)),)

        # Counts already exclude padding. A conditional may additionally
        # skip individual rows in the middle of a group.
        if engine.conditions:
            x = x.select(engine.active_rows, jnp.zeros_like(x.array))

        #### contraction dimensions ####

        (left, right), (batch, rhs_batch) = eq.params["dimension_numbers"]
        if swap:
            left, right = right, left
            batch, rhs_batch = rhs_batch, batch
            if isinstance(precision, tuple):
                precision = precision[::-1]

        # Put the features being summed in the same order on both sides.
        # For example, contracting [heads, width] with [heads, width, out]
        # is a vector times a matrix with heads * width input features.
        # Axis zero already belongs to the tokens or the experts.
        batch_axes = tuple(range(1, 1 + len(batch)))
        first_input = x.array.ndim - len(left)
        first_output = 1 + len(rhs_batch) + len(right)
        rows = jnp.moveaxis(
            x.array,
            tuple(i + 1 for i in (*batch, *left)),
            (*batch_axes, *range(first_input, x.array.ndim)),
        )
        weights = jnp.moveaxis(
            w.array,
            tuple(i + 1 for i in (*rhs_batch, *right)),
            tuple(range(1, first_output)),
        )
        inputs_per_row = prod(rows.shape[first_input:])
        outputs = weights.shape[first_output:]
        rows = rows.reshape(*rows.shape[:first_input], inputs_per_row)
        weights = weights.reshape(
            *weights.shape[: 1 + len(batch)], inputs_per_row, prod(outputs)
        )
        dimensions = jax.lax.RaggedDotDimensionNumbers(  # type: ignore[no-untyped-call]
            dot_dimension_numbers=(
                ((rows.ndim - 1,), (weights.ndim - 2,)),
                (batch_axes, batch_axes),
            ),
            lhs_ragged_dimensions=(0,),
            rhs_group_dimensions=(0,),
        )

        #### per-example projection ####

        def project(rows: jax.Array, weights: jax.Array, sizes: jax.Array) -> jax.Array:
            return jax.lax.ragged_dot_general(
                rows,
                weights,
                sizes,
                dimensions,
                precision=precision,
                preferred_element_type=None
                if eq.params["preferred_element_type"] == rows.dtype == weights.dtype
                else eq.params["preferred_element_type"],
            )

        y = DotGeneral._dot(project, engine.batch_ndim, rows, weights, engine.sizes)

        #### original feature order ####

        # Dot puts batch dimensions before the tokens. Restore the token
        # axis and, for weights on the left, the original feature order.
        y = y.reshape(*y.shape[:-1], *outputs)
        y = jnp.moveaxis(y, len(batch), 0)
        if swap:
            y = y.transpose(
                (
                    *range(1 + len(batch)),
                    *range(first_input, y.ndim),
                    *range(1 + len(batch), first_input),
                )
            )
        output = Projection(y, Split(0))
        if engine.conditions:
            return (output.select(engine.active_rows, jnp.zeros_like(y)),)
        return (output,)

    @staticmethod
    def _dot(
        project: Callable[..., jax.Array], depth: int, *arrays: jax.Array
    ) -> jax.Array:
        """Peel off the outer example axes before projecting packed rows."""
        if not depth:
            try:
                return project(*arrays)
            except NotImplementedError:
                # An outer map can vary just the tangents.
                depth = 1
        return cast(jax.Array, _mapped.bind(*arrays, project=project, depth=depth))

    @staticmethod
    def _batch(
        args: tuple[jax.Array, ...],
        dims: tuple[int | None, ...],
        *,
        project: Callable[..., jax.Array],
        depth: int,
    ) -> tuple[jax.Array, int]:
        """Map one projection or its transpose over the varying operands."""
        # Keep shared weights outside the loop instead of making one
        # copy for every example.
        varying = tuple(
            jnp.moveaxis(x, dim, 0) if dim is not None else None
            for x, dim in zip(args, dims, strict=True)
        )

        def apply(items: tuple[jax.Array | None, ...]) -> jax.Array:
            arrays = (
                x if item is None else item for x, item in zip(args, items, strict=True)
            )
            return DotGeneral._dot(project, depth - 1, *arrays)

        # A singleton batch needs no loop. Keep the gather and projection
        # next to each other so FlexTape can see both operations.
        if len(jax.tree.leaves(varying)[0]) == 1:
            return apply(jax.tree.map(lambda x: x[0], varying))[None], 0
        return jax.lax.map(apply, varying), 0

    @staticmethod
    def _transpose(
        cotangent: jax.Array,
        x: Any,
        w: Any,
        sizes: jax.Array,
        *,
        project: Callable[..., jax.Array],
        depth: int,
    ) -> tuple[jax.Array | None, ...]:
        """Differentiate a single projection before mapping it over examples."""
        # With either operand fixed a dot is linear in the other one.
        # Let JAX transpose one example with its actual contraction axes.
        left = isinstance(x, ad.UndefinedPrimal)
        unknown, known = (x, w) if left else (w, x)

        def transpose(dy: jax.Array, fixed: jax.Array, counts: jax.Array) -> jax.Array:
            def apply(a: jax.Array) -> jax.Array:
                return project(a, fixed, counts) if left else project(fixed, a, counts)

            (gradient,) = jax.linear_transpose(apply, unknown.aval)(dy)
            return cast(jax.Array, gradient)

        result = DotGeneral._dot(transpose, depth, cotangent, known, sizes)
        return (result, None, None) if left else (None, result, None)


batching.primitive_batchers[_mapped] = DotGeneral._batch
ad.defjvp(  # type: ignore[no-untyped-call]
    _mapped,
    lambda dx, x, w, sizes, **opts: _mapped.bind(dx, w, sizes, **opts),
    lambda dw, x, w, sizes, **opts: _mapped.bind(x, dw, sizes, **opts),
    None,
)
ad.primitive_transposes[_mapped] = DotGeneral._transpose


#### nested functions ####


class Call(Visitor):
    """Keep grouped projections and token positions visible inside jitted calls."""

    PRIMITIVES = ("jit", "closed_call")

    @staticmethod
    def visit(
        eq: core.JaxprEqn, inputs: tuple[Value, ...], engine: Interpreter
    ) -> tuple[Value, ...]:
        """Interpret a nested JAX function using the current group sizes.

        Args:
            eq: Operation traced on a single token.
            inputs: Arguments of the recorded call.
            engine: Interpreter for the current packed buffer.

        Returns:
            Packed values in the order returned by the nested function.
        """
        return engine.run(eq.params.get("jaxpr") or eq.params["call_jaxpr"], inputs)


class Checkpoint(Visitor):
    """Keep the original checkpoint policy around the packed computation."""

    PRIMITIVES = ("remat2",)

    @staticmethod
    def visit(
        eq: core.JaxprEqn, inputs: tuple[Value, ...], engine: Interpreter
    ) -> tuple[Value, ...]:
        """Apply the original checkpoint policy to the packed computation.

        Args:
            eq: Operation traced on a single token.
            inputs: Arguments of the checkpointed function.
            engine: Interpreter for the current packed buffer.

        Returns:
            Packed results whose intermediates JAX can recompute.
        """
        program = core.ClosedJaxpr(eq.params["jaxpr"], ())

        def apply(sizes: jax.Array, *args: Value) -> tuple[Value, ...]:
            nested = replace(engine, sizes=sizes)
            return nested.run(program, args)

        run = jax.checkpoint(
            apply, prevent_cse=eq.params["prevent_cse"], policy=eq.params["policy"]
        )
        return cast(tuple[Value, ...], run(engine.sizes, *inputs))


VISITORS = {
    name: visitor
    for visitor in (DotGeneral, Call, Checkpoint, TokenIndex, Scan, Conditional, While)
    for name in visitor.PRIMITIVES
}
