"""Infer how to store each branch result or loop carry before staging control flow.

A shared accumulator can become grouped, then depend on a token in a later
iteration. Its storage must agree at entry and exit even for an empty scan.
For example, summing each token's features maps a shared scalar to Split(0).

    ragged_vmap(lambda x: jax.lax.fori_loop(0, 2, lambda i, s: s+x[i], 0),
                jnp.array([2]))(jnp.array([[1, 2], [3, 4]]))  # [3, 7]
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax

from .engine import Interpreter, Value
from .protos import Group, Split

Values = tuple[Value, ...]
Axis = Group | Split | None


@dataclass(frozen=True)
class Trace:
    """A packed layout for each result of a nested computation."""

    axes: tuple[Axis, ...]

    @classmethod
    def join(cls, *paths: Values) -> "Trace":
        """Choose the least expansion that can represent every path.

        Args:
            *paths: Matching tuples of concrete or abstract packed values.

        Returns:
            One layout per result. A token already identifies its group.
        """
        return cls(tuple(Value.common_axis(vs) for vs in zip(*paths, strict=True)))

    def align(self, engine: Interpreter, values: Values) -> Values:
        """Broadcast only the values whose representation needs to change.

        Args:
            engine: Current assignment of rows to groups.
            values: Results from one path, in program order.

        Returns:
            Values with this trace's leading axes.

        Raises:
            ValueError: The requested layout would discard a mapped axis.
        """
        return tuple(
            value.align(axis, engine)
            for axis, value in zip(self.axes, values, strict=True)
        )

    @classmethod
    def carry(
        cls,
        engine: Interpreter,
        initial: Values,
        step: Callable[..., Values],
        *samples: Values,
    ) -> tuple["Trace", Values]:
        """Find a stable carry layout without executing the loop.

        Args:
            engine: Current assignment of rows to groups.
            initial: One initial value per carry.
            step: Compute the next packed carry from a candidate layout.
            *samples: Abstract inputs for one step, such as a scan slice.

        Returns:
            The final layout and the initial values expanded to that layout.
        """
        layout = cls.join(initial)
        initial = layout.align(engine, initial)
        while True:
            next_layout = cls.join(initial, jax.eval_shape(step, initial, *samples))
            if next_layout == layout:
                return layout, initial
            layout = next_layout
            initial = layout.align(engine, initial)
