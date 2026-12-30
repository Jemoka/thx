"""Undo the output permutation while loading gradients.

The forward pass writes row i at order[i]. For example, order [2, 0, 1]
makes the first group read its first gradient from row 2.
"""

from dataclasses import dataclass

import jax

from ...ragged_dot.sm80.fwd import Forward
from ...ragged_dot.sm80.bwd import WeightGradient


@dataclass(frozen=True)
class Backward:
    """Gather directly into the two Triton matrix multiplies."""

    interpret: bool = False
    columns_per_tile: int = 64
    num_stages: int = 3

    def __call__(
        self, inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array], grad: jax.Array
    ) -> tuple[jax.Array, jax.Array, None, None]:
        """Gather the gradient of each assignment into its expert.

        Args:
            inputs: Packed rows, expert matrices, counts and assignment order.
            grad: Gradients shaped [assignments, outputs] in token order.

        Returns:
            Gradients for the packed rows and matrices, then None for both indices.
        """
        x, weights, counts, order = inputs
        project = Forward(self.interpret, self.columns_per_tile, self.num_stages)
        reduce_rows = WeightGradient(
            self.interpret,
            self.columns_per_tile,
            self.num_stages,
            transpose_output=True,
        )
        dx = project(grad, weights, counts, transpose=True, token_ids=order)
        # Put the indexed operand on the left of the outer product.
        dw = reduce_rows(grad, x, counts, token_ids=order)
        return dx, dw, None, None
