"""Multiply packed rows by group, with a backward pass on the same device.

Suppose expert 0 receives A and B, expert 1 receives nothing, and
expert 2 receives C. Put A, B and C at the front of a tile of rows.

    counts = jnp.array([2, 0, 1])
    y = RaggedDot()(x, weights, counts)

The first three rows are `A @ weights[0]`, `B @ weights[0]` and
`C @ weights[2]`. The empty expert takes no rows. The remaining rows
of `y` are zero.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from theseus.model.utils import using_chip

from ..utils import AMPERE_AND_ADA, BLACKWELL, HOPPER, TPU
from .sm80 import bwd as triton_bwd, fwd as triton_fwd
from .sm90 import bwd as hopper_bwd, fwd as hopper_fwd
from .sm100 import bwd as blackwell_bwd, fwd as blackwell_fwd
from .tpu import bwd as tpu_bwd, fwd as tpu_fwd

Inputs = tuple[jax.Array, jax.Array, jax.Array]


@dataclass(frozen=True)
class RaggedDot:
    """Select a projection and its weight gradient together.

    Attributes:
        interpret: Simulate the Pallas kernels on a CPU.
    """

    interpret: bool = False

    @staticmethod
    def tile_size() -> int | None:
        """Return the required row and feature alignment for this device.

        Returns:
            The number of elements per tile, or None on unsupported devices.
        """
        if using_chip(*TPU, *HOPPER, *BLACKWELL):
            return 128
        if using_chip(*AMPERE_AND_ADA):
            return 64
        return None

    @staticmethod
    def triton_columns(weights: jax.Array) -> int:
        """Choose the widest complete Triton tile for both directions.

        Args:
            weights: Local matrices shaped [experts, inputs, outputs].

        Returns:
            128 columns if both feature dimensions align, otherwise 64.
        """
        return 128 if all(size % 128 == 0 for size in weights.shape[1:]) else 64

    @staticmethod
    def pad_features(
        x: jax.Array, weights: jax.Array, columns: int
    ) -> tuple[jax.Array, jax.Array]:
        """Pad a local projection so both it and its transpose fit whole tiles.

        Args:
            x: Input rows shaped [rows, inputs].
            weights: Expert matrices shaped [experts, inputs, outputs].
            columns: Width of a GPU tile. On TPU both dimensions use 128.

        Returns:
            Rows and matrices with zeros added at the end of each partial
            feature tile. The row and expert counts stay unchanged. Slice
            the result back to the original output width after projecting.
        """
        # The transpose reads the same matrix in the opposite direction.
        # Padding both dimensions keeps its tile loads in bounds as well.
        tile = 128 if using_chip(*TPU) else columns
        pad_in, pad_out = (-size % tile for size in weights.shape[1:])
        if pad_in:
            x = jnp.pad(x, ((0, 0), (0, pad_in)))
        if pad_in or pad_out:
            weights = jnp.pad(weights, ((0, 0), (0, pad_in), (0, pad_out)))
        return x, weights

    def kernels(
        self,
        weights: jax.Array,
    ) -> tuple[
        tpu_fwd.Forward
        | hopper_fwd.Forward
        | triton_fwd.Forward
        | blackwell_fwd.Forward,
        tpu_bwd.WeightGradient | triton_bwd.WeightGradient,
    ]:
        """Select local kernels for a grouped matrix multiply.

        Args:
            weights: Local matrices shaped [experts, inputs, outputs].

        Returns:
            A projection that also reads transposed weights, and the
            corresponding weight gradient.
        """
        project: (
            tpu_fwd.Forward
            | hopper_fwd.Forward
            | triton_fwd.Forward
            | blackwell_fwd.Forward
        )
        weight_gradient: tpu_bwd.WeightGradient | triton_bwd.WeightGradient
        if using_chip(*TPU):
            project = tpu_fwd.Forward(self.interpret)
            weight_gradient = tpu_bwd.WeightGradient(self.interpret)
        elif using_chip(*HOPPER):
            project = (
                triton_fwd.Forward(True, 128)
                if self.interpret
                else hopper_fwd.Forward()
            )
            weight_gradient = hopper_bwd.WeightGradient(self.interpret)
        elif using_chip(*BLACKWELL):
            project = blackwell_fwd.Forward(self.interpret)
            weight_gradient = blackwell_bwd.WeightGradient(self.interpret)
        else:
            columns = RaggedDot.triton_columns(weights)
            project = triton_fwd.Forward(self.interpret, columns)
            weight_gradient = triton_bwd.WeightGradient(self.interpret, columns)

        return project, weight_gradient

    def __call__(
        self, x: jax.Array, weights: jax.Array, counts: jax.Array
    ) -> jax.Array:
        """Multiply each group of consecutive rows by its own matrix.

        Args:
            x: Packed rows shaped [rows, inputs].
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Row counts shaped [groups], in order.

        Returns:
            Projected rows shaped [rows, outputs], with zero padding.
        """
        output_width = weights.shape[-1]
        columns = self.tile_size() or self.triton_columns(weights)
        x, weights = self.pad_features(x, weights, columns)
        project, weight_gradient = self.kernels(weights)

        def forward(
            x: jax.Array, weights: jax.Array, counts: jax.Array
        ) -> tuple[jax.Array, Inputs]:
            return project(x, weights, counts), (x, weights, counts)

        def backward(
            inputs: Inputs, grad: jax.Array
        ) -> tuple[jax.Array, jax.Array, None]:
            x, weights, counts = inputs
            dx = project(grad, weights, counts, transpose=True)
            dw = weight_gradient(x, grad, counts)
            return dx, dw, None

        dot = jax.custom_vjp(project)
        dot.defvjp(forward, backward)
        return dot(x, weights, counts)[:, :output_width]
