"""Remember which arguments belong to a token before expanding group parameters.

For counts [2, 1], a grouped bias [a, b] expands to [a, a, b]. The owner
of the second expert needs b for its first row. It can repeat the original
calculation with counts [1] and bias [b]. Taking row zero of [a, a, b]
would have given it a.
"""

from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core
from jax.interpreters import ad, batching, mlir

from .engine import Interpreter, Value
from .protos import Group, Split
from .visitors import VISITORS


@jax.tree_util.register_static
@dataclass(frozen=True)
class TokenProgram:
    """Run a token function between a particular input and output projection.

    Attributes:
        body: JAX operations for one token, with captured arrays made explicit.
        axis_name: Name used to count positions within each group.
        inputs: How to select each argument for a token.
        outputs: Requested layout of each result, including group statistics.
        batches: Sender axis of each argument after vmap. Weights are
            usually shared across senders. Dropout keys can vary.
        placement: Linen's logical names for the group and batch dimensions.
            A plain ragged map leaves these names to the enclosing model.
        row_input: Argument supplied by the input permutation.
        row_output: Result consumed by the output permutation.
        literals: Constant arguments and their positions among the remaining
            parameters. JAX can fold operations on them during tracing.
    """

    body: core.ClosedJaxpr
    axis_name: Hashable | None
    inputs: tuple[Split | Group | None, ...]
    outputs: tuple[Split | Group | None, ...]
    batches: tuple[int | None, ...]
    placement: tuple[str | None, str | None] | None
    row_input: int
    row_output: int
    literals: tuple[tuple[int, core.Literal], ...] = field(hash=False)

    def restore_parameters(
        self, arrays: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, ...]:
        """Put constant arguments back in the order the token function expects.

        Args:
            arrays: Arguments supplied at runtime, excluding the packed rows.
                JAX records constant arguments separately when tracing.

        Returns:
            The parameters for this program, with each constant inserted at
            its original position. The caller supplies the rows separately.
        """
        values = list(arrays)
        for index, literal in self.literals:
            values.insert(index, jnp.asarray(literal.val))
        return tuple(values)

    def __call__(
        self,
        sizes: jax.Array,
        rows: jax.Array,
        *parameters: jax.Array,
        positions: jax.Array | None = None,
    ) -> jax.Array:
        """Compute one packed result using this owner's rows and parameters.

        Args:
            sizes: Number of assignments per local expert.
            rows: Packed tokens for one sender.
            *parameters: Remaining arguments in the original call order.
            positions: Original row within each sender's group. Supply these
                positions if several senders now share one projection.

        Returns:
            The requested token result, with unused rows zeroed.
        """
        arrays = list(parameters)
        arrays.insert(self.row_input, rows)
        values = tuple(
            Value(x, axis) for x, axis in zip(arrays, self.inputs, strict=True)
        )
        engine = Interpreter(
            sizes, len(rows), self.axis_name, VISITORS, positions=positions
        )
        results = engine.run(self.body, values, self.outputs)
        return engine.output(results[self.row_output])


# This identity connects the counts to the exact operands of the map.
# Only the counts survive lowering. The compiler can try each pair of
# projections without retaining live arrays in the static token program.
group_sizes: Any = core.Primitive("ragged_group_sizes")
group_sizes.def_impl(lambda sizes, *args, **kwargs: sizes)
group_sizes.def_abstract_eval(lambda sizes, *args, **kwargs: sizes)
ad.primitive_jvps[group_sizes] = lambda args, tangents, **params: (
    group_sizes.bind(*args, **params),
    tangents[0],
)
batching.primitive_batchers[group_sizes] = lambda args, dims, **params: (
    group_sizes.bind(*args, **dict(params, batches=dims[1:])),
    dims[0],
)
mlir.register_lowering(group_sizes, lambda ctx, sizes, *args, **params: [sizes])
