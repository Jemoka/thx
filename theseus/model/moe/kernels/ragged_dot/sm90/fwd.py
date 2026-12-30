"""Use Hopper warpgroup matrix multiplies for contiguous expert rows."""

import jax
import jax.numpy as jnp


class Forward:
    """Project a tile with Hopper's asynchronous matrix instructions."""

    def __call__(
        self,
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        *,
        transpose: bool = False,
    ) -> jax.Array:
        """Multiply consecutive groups of rows by their weight matrices.

        Args:
            x: Packed rows shaped [rows, inputs].
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Number of rows in each group, in order.
            transpose: Read weights as [groups, outputs, inputs] for backpropagation.

        Returns:
            An array shaped [rows, outputs] with zero padding.
        """
        from jax.experimental.pallas.ops.gpu.ragged_dot_mgpu import ragged_dot

        result = ragged_dot(
            x,
            weights,
            group_sizes=counts,
            block_m=128,
            block_n=128,
            block_k=64,
            max_concurrent_steps=min(3, x.shape[1] // 64),
            grid_block_n=4,
            transpose_rhs=transpose,
        )
        return jnp.where(jnp.arange(len(x))[:, None] < counts.sum(), result, 0)
