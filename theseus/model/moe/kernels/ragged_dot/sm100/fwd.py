"""Use Blackwell tensor memory for complete two-SM tiles on B-series GPUs."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from theseus.model.utils import using_chip
from ..sm80.fwd import Forward as TritonForward


@dataclass(frozen=True)
class Forward:
    """Use TCGen05 on local B-series GPUs and Triton for other Blackwell targets."""

    interpret: bool = False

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
            Projected rows with zeros after the last group.
        """
        outputs = weights.shape[1] if transpose else weights.shape[2]
        # JAX sizes the two-SM kernel from the first local device. A CPU
        # compiling for a remote Blackwell GPU has no GPU core count.
        if (
            self.interpret
            or not using_chip("b100", "b200", "b300")
            or len(x) % 256
            or outputs % 256
            or not getattr(jax.local_devices()[0], "core_count", None)
        ):
            return TritonForward(self.interpret, 128)(
                x, weights, counts, transpose=transpose
            )

        from jax.experimental.pallas.ops.gpu.blackwell_matmul_mgpu import (
            MatmulDimension,
        )
        from jax.experimental.pallas.ops.gpu.blackwell_ragged_dot_mgpu import (
            TuningConfig,
            ragged_dot_kernel,
        )

        # Two SMs cooperate on a 256 by 256 tile. Each owns 128 rows.
        config = TuningConfig(
            tile_m=128,
            tile_n=128,
            tile_k=64,
            max_concurrent_steps=min(4, x.shape[1] // 64),
            collective=True,
            grid_tile_width=1,
            grid_minor_dim=MatmulDimension.M,
        )
        result = ragged_dot_kernel(
            x, weights.swapaxes(1, 2) if transpose else weights, counts, config
        )
        return jnp.where(jnp.arange(len(x))[:, None] < counts.sum(), result, 0)
