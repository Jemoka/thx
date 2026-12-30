"""Multiply packed rows by their group's matrix with Triton.

Start each group's tiles at its first row. For counts [50, 40],
the two programs start at rows 0 and 50. Both groups fit in one
64-row tile each, even though the second group crosses row 64.
"""

from dataclasses import dataclass
from functools import partial
from typing import Any, cast

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from theseus.model.moe.utils import zeros_after


@dataclass(frozen=True)
class Forward:
    """Project one tile of rows and output features per Triton program.

    Attributes:
        interpret: Run the tile loops in JAX for CPU tests.
        columns_per_tile: Output features computed by one program.
        num_stages: Number of stages in the Triton load pipeline.
    """

    interpret: bool = False
    columns_per_tile: int = 64
    num_stages: int = 3

    def __call__(
        self,
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        *,
        transpose: bool = False,
        token_ids: jax.Array | None = None,
        output_order: jax.Array | None = None,
    ) -> jax.Array:
        """Multiply consecutive groups of rows by their weight matrices.

        Args:
            x: Packed rows shaped [rows, inputs].
            weights: Matrices shaped [groups, inputs, outputs], or
                [groups, outputs, inputs] when transpose is True.
            counts: Number of rows in each group, in order.
            transpose: Read each matrix transposed for the input gradient.
            token_ids: Optional input row per assignment. Read these rows
                directly from x instead of building a second copy of x.
            output_order: Optional permutation giving the destination row
                of every assignment, including padding.

        Returns:
            An array shaped [rows, outputs]. Unassigned rows are zero.
            Rows and both feature dimensions must be multiples of 64.

        Raises:
            ValueError: The row or feature dimensions leave a partial tile.
        """
        outputs = weights.shape[1] if transpose else weights.shape[2]
        num_rows = len(token_ids) if token_ids is not None else len(x)
        if num_rows % 64 or x.shape[1] % 64 or outputs % self.columns_per_tile:
            raise ValueError("The projection needs complete row and feature tiles")
        offsets = jnp.cumulative_sum(counts, include_initial=True)
        # Rounding each group's row count up to whole tiles needs at
        # most one extra tile per boundary. Skip unused slots below.
        tiles = num_rows // 64 + len(counts) - 1
        starts = offsets[:-1] // 64 + jnp.arange(len(counts), dtype=jnp.int32)
        # Unroll the binary search so XLA can fuse its steps
        # into one GPU kernel.
        groups = (
            jnp.searchsorted(
                starts, jnp.arange(tiles), side="right", method="scan_unrolled"
            )
            - 1
        )
        # Initialize only the inverse permutation. Contiguous output can
        # mask the unused tail after the multiply without a scatter.
        initial = None
        aliases = {}
        if output_order is not None:
            x, initial = zeros_after(x, (num_rows, outputs))
            aliases[5 + int(token_ids is not None)] = 0
        kernel = pl.pallas_call(
            partial(self._project, transpose=transpose),
            name="project_combine"
            if output_order is not None
            else "permute_project"
            if token_ids is not None
            else "ragged_dot",
            grid=(tiles, outputs // self.columns_per_tile),
            out_shape=jax.ShapeDtypeStruct((num_rows, outputs), x.dtype),  # type: ignore[no-untyped-call]
            compiler_params=triton.CompilerParams(
                num_warps=4, num_stages=self.num_stages
            ),
            input_output_aliases=aliases,
            interpret=self.interpret,
        )
        result = kernel(x, weights, offsets, groups, token_ids, output_order, initial)
        if output_order is not None:
            return cast(jax.Array, result)
        return jnp.where(jnp.arange(num_rows)[:, None] < offsets[-1], result, 0)

    def _project(
        self,
        x: Any,
        weights: Any,
        offsets: Any,
        groups: Any,
        token_ids: Any,
        output_order: Any,
        initial: Any,
        out: Any,
        *,
        transpose: bool,
    ) -> None:
        del initial  # Aliased to the output.
        tile = pl.program_id(0)
        group = groups[tile]
        start, end = offsets[group], offsets[group + 1]
        # Undo the extra slot per preceding group, then restore the
        # offset within the tile that was rounded down in starts.
        first = (tile - group) * 64 + start % 64
        start_column = pl.program_id(1) * self.columns_per_tile
        cols = pl.ds(start_column, self.columns_per_tile)

        @pl.when(first < end)
        def multiply() -> None:
            # Keep the final load inside the buffer. Its first rows may
            # belong to an earlier tile, so only store from first onward.
            row = jnp.minimum(first, out.shape[0] - 64)
            rows = pl.ds(row, 64)
            source = token_ids[rows] if token_ids is not None else None

            def accumulate(i: jax.Array, acc: jax.Array) -> jax.Array:
                features = pl.ds(i * 64, 64)
                matrix = (
                    weights[group, cols, features].T
                    if transpose
                    else weights[group, features, cols]
                )
                if source is None:
                    tokens = x[rows, features]
                else:
                    columns = i * 64 + jnp.arange(64)
                    tokens = triton.load(
                        x.at[source[:, None], columns[None, :]],
                        mask=jnp.broadcast_to(source[:, None] < x.shape[0], (64, 64)),
                        other=0,
                    )
                return cast(jax.Array, acc + triton.dot(tokens, matrix))

            total = jax.lax.fori_loop(
                0,
                x.shape[1] // 64,
                accumulate,
                jnp.zeros((64, self.columns_per_tile), jnp.float32),
            )
            index = row + jnp.arange(64)
            valid = (index >= first) & (index < end)
            if output_order is None:
                destination = out.at[rows, cols]
            else:
                columns = start_column + jnp.arange(self.columns_per_tile)
                targets = output_order[rows]
                valid &= targets < out.shape[0]
                destination = out.at[targets[:, None], columns[None, :]]
            triton.store(
                destination,
                total.astype(out.dtype),
                mask=jnp.broadcast_to(valid[:, None], total.shape),
            )
