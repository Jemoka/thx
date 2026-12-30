"""Restore the output of the TPU projection to token order."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from ...ragged_dot.tpu.fwd import Forward as Project


@dataclass(frozen=True)
class Forward:
    """Project grouped rows and place each at its original assignment."""

    interpret: bool = False

    def __call__(
        self,
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        *,
        output_order: jax.Array,
    ) -> jax.Array:
        """Restore token order after the TPU projection.

        Args:
            x: Packed rows shaped [assignments, inputs].
            weights: Expert matrices shaped [experts, inputs, outputs].
            counts: Assignment counts per expert.
            output_order: Destination of each packed row, including padding.

        Returns:
            Rows shaped [assignments, outputs] in token order.
        """
        y = Project(self.interpret)(x, weights, counts)
        return jnp.zeros_like(y).at[output_order].set(y, unique_indices=True)
