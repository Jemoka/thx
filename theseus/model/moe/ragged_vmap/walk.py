"""Lower control flow on single tokens to control flow on packed rows.

For a scan over features, [tokens, steps, width] becomes [steps, tokens,
width] at the scan boundary. Each step keeps the grouped weights intact.
Only the loop carry and branch results need a common representation.

    def total(x):
        return jax.lax.scan(lambda s, a: (s + a, None), 0, x)[0]

    run = ragged_vmap(total, jnp.array([1, 1]))
    run(jnp.array([[1, 2], [3, 4]]))  # [3, 7]
"""

from dataclasses import replace
from functools import partial
from typing import cast

import jax
import jax.numpy as jnp
from jax.extend import core

from .engine import Interpreter, Value, Visitor
from .trace import Trace, Values


class Scan(Visitor):
    """Keep the scan dimension outside the packed dimension."""

    PRIMITIVES = ("scan",)

    @staticmethod
    def visit(eq: core.JaxprEqn, inputs: Values, engine: Interpreter) -> Values:
        """Scan feature slices while keeping expert parameters grouped.

        Args:
            eq: Operation traced on a single token.
            inputs: Constants, initial carry and arrays to scan.
            engine: Interpreter for the current packed buffer.

        Returns:
            Final carry and stacked outputs with the scan axis restored.
        """
        params = eq.params
        start = params["num_consts"]
        end = start + params["num_carry"]
        constants, initial = inputs[:start], inputs[start:end]
        xs = tuple(
            Value(jnp.moveaxis(v.array, 1, 0), v.axis) if v.axis else v
            for v in inputs[end:]
        )
        # Abstract slices also work when the scan has length zero.
        slices = tuple(
            Value(
                cast(jax.Array, jax.ShapeDtypeStruct(v.array.shape[1:], v.array.dtype)),  # type: ignore[no-untyped-call]
                v.axis,
            )
            for v in xs
        )

        def run(carry: Values, items: Values) -> Values:
            return engine.run(params["jaxpr"], constants + carry + items)

        n = len(initial)
        layout, initial = Trace.carry(
            engine, initial, lambda carry, items: run(carry, items)[:n], slices
        )

        def step(carry: Values, items: Values) -> tuple[Values, Values]:
            results = run(carry, items)
            return layout.align(engine, results[:n]), results[n:]

        carry, ys = jax.lax.scan(
            step,
            initial,
            xs,
            length=params["length"],
            reverse=params["reverse"],
            unroll=params["unroll"],
        )
        return (
            *carry,
            *(Value(jnp.moveaxis(v.array, 0, 1), v.axis) if v.axis else v for v in ys),
        )


class Conditional(Visitor):
    """Select packed branch outputs without expanding the captured matrices."""

    PRIMITIVES = ("cond",)

    @staticmethod
    def visit(eq: core.JaxprEqn, inputs: Values, engine: Interpreter) -> Values:
        """Select a branch for each token, group or shared predicate.

        Args:
            eq: Operation traced on a single token.
            inputs: Branch index followed by the branch operands.
            engine: Interpreter for the current packed buffer.

        Returns:
            Selected results in a layout shared by every branch.
        """
        index, operands = inputs[0], inputs[1:]
        branches = eq.params["branches"]

        def branch(program: core.ClosedJaxpr, args: Values) -> Values:
            return layout.align(engine, engine.run(program, args))

        if index.axis is None:
            layout = Trace.join(
                *(jax.eval_shape(partial(engine.run, b), operands) for b in branches)
            )
            return cast(
                Values,
                jax.lax.switch(
                    index.array, [partial(branch, b) for b in branches], operands
                ),
            )

        results = []
        for i, program in enumerate(branches):
            # Each branch can use differently grouped or shared parameters.
            # Exclude inactive tokens before summing their gradients.
            selected = Value(index.array == i, index.axis)
            nested = replace(engine, conditions=(*engine.conditions, selected))
            results.append(nested.run(program, operands))

        outputs = []
        for choices in zip(*results, strict=True):
            layout = Trace.join((index,), *((v,) for v in choices))
            (which,) = layout.align(engine, (index,))
            arrays = [layout.align(engine, (v,))[0].array for v in choices]
            selector = jax.lax.broadcast_in_dim(which.array, arrays[0].shape, (0,))
            outputs.append(Value(jax.lax.select_n(selector, *arrays), which.axis))
        return tuple(outputs)


class While(Visitor):
    """Freeze each finished row while other rows keep iterating."""

    PRIMITIVES = ("while",)

    @staticmethod
    def visit(eq: core.JaxprEqn, inputs: Values, engine: Interpreter) -> Values:
        """Iterate until all valid rows have finished.

        Args:
            eq: Operation traced on a single token.
            inputs: Condition constants, body constants and initial carry.
            engine: Interpreter for the current packed buffer.

        Returns:
            Final carry with each finished row held at its last value.
        """
        params = eq.params
        start = params["cond_nconsts"]
        end = start + params["body_nconsts"]

        # Every observed loop result depends on the one condition.
        predicate = replace(engine, observed=(0,)) if engine.observed else engine

        def condition(carry: Values) -> Value:
            return predicate.run(params["cond_jaxpr"], inputs[:start] + carry)[0]

        def advance(carry: Values) -> Values:
            active = condition(carry)
            updates = engine.run(params["body_jaxpr"], inputs[start:end] + carry)
            if active.axis is None:
                return updates
            outputs = []
            for old, new in zip(carry, updates, strict=True):
                layout = Trace.join((active,), (old,), (new,))
                mask = layout.align(engine, (active,))[0].array
                a = layout.align(engine, (old,))[0].array
                b = layout.align(engine, (new,))[0].array
                keep = jax.lax.broadcast_in_dim(mask, a.shape, (0,))
                outputs.append(Value(jax.lax.select(keep, b, a), layout.axes[0]))
            return tuple(outputs)

        def running(carry: Values) -> jax.Array:
            active = condition(carry)
            mask = active.array
            selected = predicate.active(active.axis, (active,))
            if selected is not None:
                mask = mask & selected
            return jnp.any(mask)

        layout, initial = Trace.carry(engine, inputs[end:], advance)
        return jax.lax.while_loop(
            running, lambda c: layout.align(engine, advance(c)), initial
        )
