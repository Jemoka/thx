"""Sum outer products over each group's rows with Triton."""

from dataclasses import dataclass
from math import gcd
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

# A shorter reduction tile wastes fewer multiplies on a partial group.
_ROWS_PER_TILE = 32


@dataclass(frozen=True)
class WeightGradient:
    """Compute one tile of one group's weight gradient per program.

    Attributes:
        interpret: Run the tile loops in JAX for CPU tests.
        columns_per_tile: Output features computed by one program.
        num_stages: Number of stages in the Triton load pipeline.
        transpose_output: Store each tile with its feature axes exchanged.
            This lets the output projection gather its gradient on the left.
    """

    interpret: bool = False
    columns_per_tile: int = 64
    num_stages: int = 3
    transpose_output: bool = False

    def __call__(
        self,
        x: jax.Array,
        grad: jax.Array,
        counts: jax.Array,
        *,
        token_ids: jax.Array | None = None,
    ) -> jax.Array:
        """Compute x.T @ grad separately for each group.

        Args:
            x: Packed input rows shaped [rows, inputs].
            grad: Output gradients shaped [rows, outputs].
            counts: Number of rows in each group, in order.
            token_ids: Optional index into x for each packed row of grad.

        Returns:
            Weight gradients shaped [groups, inputs, outputs]. Empty groups
            get zeros. Rows and both feature dimensions must be multiples of 64.

        Raises:
            ValueError: The row or feature dimensions leave a partial tile.
        """
        inputs, outputs = x.shape[1], grad.shape[1]
        if len(grad) % 64 or inputs % 64 or outputs % self.columns_per_tile:
            raise ValueError("The weight gradient needs complete row and feature tiles")
        shape = (outputs, inputs) if self.transpose_output else (inputs, outputs)
        # Share a gradient tile across as many input features as fit
        # evenly. Both matrix dimensions are already multiples of 64.
        width = gcd(inputs, self.columns_per_tile)
        kernel = pl.pallas_call(
            self._accumulate,
            name="ragged_weight_gradient",
            grid=(inputs // width, outputs // self.columns_per_tile, len(counts)),
            out_shape=jax.ShapeDtypeStruct((len(counts), *shape), x.dtype),  # type: ignore[no-untyped-call]
            compiler_params=triton.CompilerParams(
                num_warps=4, num_stages=self.num_stages
            ),
            interpret=self.interpret,
        )
        return cast(
            jax.Array,
            kernel(
                x, grad, jnp.cumulative_sum(counts, include_initial=True), token_ids
            ),
        )

    def _accumulate(
        self, x: Any, grad: Any, offsets: Any, token_ids: Any, out: Any
    ) -> None:
        width = gcd(x.shape[1], self.columns_per_tile)
        start_input = pl.program_id(0) * width
        start_output = pl.program_id(1) * self.columns_per_tile
        group = pl.program_id(2)
        start, end = offsets[group], offsets[group + 1]

        def accumulate(i: jax.Array, acc: jax.Array) -> jax.Array:
            # Rows past the last assignment may belong to another
            # expert or lie beyond the end of the input buffer.
            rows = start + i * _ROWS_PER_TILE + jnp.arange(_ROWS_PER_TILE)
            valid = rows < end
            source = rows
            if token_ids is not None:
                source = triton.load(token_ids.at[rows], mask=valid, other=0)
            inputs = start_input + jnp.arange(width)
            outputs = start_output + jnp.arange(self.columns_per_tile)
            # Gather a whole row at a time. Use row zero as a safe
            # address for padding, then discard the value even if it is NaN.
            available = valid & (source < x.shape[0])
            source = jnp.where(available, source, 0)
            lhs = jnp.where(available[:, None], x[source[:, None], inputs[None, :]], 0)
            rhs = triton.load(
                grad.at[rows[:, None], outputs[None, :]],
                mask=jnp.broadcast_to(
                    valid[:, None], (_ROWS_PER_TILE, self.columns_per_tile)
                ),
                other=0,
            )
            return cast(jax.Array, acc + triton.dot(lhs.T, rhs))

        total = jax.lax.fori_loop(
            0,
            (end - start + _ROWS_PER_TILE - 1) // _ROWS_PER_TILE,
            accumulate,
            jnp.zeros((width, self.columns_per_tile), jnp.float32),
        )
        inputs = pl.ds(start_input, width)
        outputs = pl.ds(start_output, self.columns_per_tile)
        if self.transpose_output:
            out[group, outputs, inputs] = total.T.astype(out.dtype)
        else:
            out[group, inputs, outputs] = total.astype(out.dtype)
