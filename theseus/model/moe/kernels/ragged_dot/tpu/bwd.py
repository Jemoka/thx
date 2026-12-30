"""Reduce outer products over the rows of each expert on TPU."""

from dataclasses import dataclass
from math import gcd

import jax


@dataclass(frozen=True)
class WeightGradient:
    """Run the TPU weight gradient."""

    interpret: bool = False

    def __call__(self, x: jax.Array, grad: jax.Array, counts: jax.Array) -> jax.Array:
        """Compute x.T @ grad separately for each group.

        Args:
            x: Inputs shaped [rows, inputs].
            grad: Output gradients shaped [rows, outputs].
            counts: Number of rows in each group, in order.

        Returns:
            Weight gradients shaped [groups, inputs, outputs].
        """
        from jax.experimental.pallas.ops.tpu.megablox.gmm import tgmm

        # A larger feature tile lets the kernel read each row of the
        # opposite operand fewer times. Bound the FP32 accumulator at 4 MiB.
        result: jax.Array = tgmm(
            x.T,
            grad,
            counts,
            preferred_element_type=x.dtype,
            tiling=(gcd(len(x), 128), min(x.shape[1], 1024), min(grad.shape[1], 1024)),
            interpret=self.interpret,
        )
        return result
