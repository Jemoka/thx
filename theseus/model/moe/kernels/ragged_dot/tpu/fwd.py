"""Project contiguous rows on TPU with JAX’s MegaBlox kernel."""

from dataclasses import dataclass
from math import gcd

import jax
import jax.numpy as jnp


@dataclass(frozen=True)
class Forward:
    """Run the TPU projection."""

    interpret: bool = False

    def __call__(
        self,
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        *,
        transpose: bool = False,
    ) -> jax.Array:
        """Multiply packed rows by their group's matrix.

        Args:
            x: Rows shaped [rows, inputs].
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Number of rows in each group, in order.
            transpose: Read weights as [groups, outputs, inputs] for backpropagation.

        Returns:
            An array shaped [rows, outputs] with zero padding.
        """
        from jax.experimental.pallas.ops.tpu.megablox.gmm import gmm

        # Try to process the whole contraction at once. Adjacent row tiles
        # can then keep using the same weight tile until the expert changes.
        rows = gcd(len(x), 128)
        inputs = min(x.shape[1], 4096)
        outputs = weights.shape[1] if transpose else weights.shape[2]
        # Limit each weight tile to two million elements. Round down to a
        # multiple of 128 TPU lanes before capping at the output width.
        columns = min(outputs, 2048, (2**21 // inputs // 128) * 128)
        result = gmm(
            x,
            weights,
            counts,
            preferred_element_type=x.dtype,
            transpose_rhs=transpose,
            tiling=(rows, inputs, columns),
            interpret=self.interpret,
        )
        # The TPU can leave unused rows unwritten, including in the input gradient.
        return jnp.where(jnp.arange(len(x))[:, None] < counts.sum(), result, 0)
