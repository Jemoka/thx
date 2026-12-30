"""Give both TPU gradient projections the same expert-ordered rows."""

from dataclasses import dataclass

import jax

from ...ragged_dot.tpu.fwd import Forward
from ...ragged_dot.tpu.bwd import WeightGradient


@dataclass(frozen=True)
class Backward:
    """Gather gradients once for both gradient projections."""

    interpret: bool = False

    def __call__(
        self, inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array], grad: jax.Array
    ) -> tuple[jax.Array, jax.Array, None, None]:
        """Restore expert order and differentiate the projection.

        Args:
            inputs: Packed rows, expert matrices, counts and assignment order.
            grad: Gradients shaped [assignments, outputs] in token order.

        Returns:
            Gradients for the packed rows and matrices, then None for both indices.
        """
        x, weights, counts, order = inputs
        rows = grad.at[order].get(mode="fill", fill_value=0)
        dx = Forward(self.interpret)(rows, weights, counts, transpose=True)
        dw = WeightGradient(self.interpret)(x, rows, counts)
        return dx, dw, None, None
