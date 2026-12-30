"""Read tokens in expert order as the projection needs them.

Suppose token A chooses expert 1 and token B chooses experts 0 and 1.
Store A and B once each in `x`. Expert 0 needs B. Expert 1 needs A and B.
On an accelerator, reserve a whole tile of row numbers. Only the first
three count toward an expert.

    x = jnp.stack([A, B])
    choices = jnp.array([1, 0, 1])  # B, A, B
    unused = RaggedDot.tile_size() - len(choices)
    token_ids = jnp.pad(choices, (0, unused))
    counts = jnp.array([1, 2])
    y = PermuteProject()(x, weights, counts, token_ids)

The first three rows of `y` are `B @ weights[0]`, `A @ weights[1]` and
`B @ weights[1]`. The rest are zero. Both projections of B contribute
to its input gradient.
"""

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from theseus.model.moe.utils import sum_rows, zeros_after
from theseus.model.utils import using_chip

from ..ragged_dot import RaggedDot
from ..ragged_dot.tpu.fwd import Forward as TPUProjection
from ..utils import BLACKWELL, HOPPER, TPU
from .sm80 import bwd as triton_bwd, fwd as triton_fwd
from .sm90 import bwd as hopper_bwd, fwd as hopper_fwd
from .sm100 import bwd as blackwell_bwd, fwd as blackwell_fwd
from .tpu import bwd as tpu_bwd, fwd as tpu_fwd

Inputs = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


@dataclass(frozen=True)
class PermuteProject:
    """Project the same token with several experts without copying its matrix."""

    interpret: bool = False

    def __call__(
        self, x: jax.Array, weights: jax.Array, counts: jax.Array, token_ids: jax.Array
    ) -> jax.Array:
        """Compute ragged_dot(x[token_ids], weights, counts).

        Args:
            x: Input rows shaped [tokens, inputs].
            weights: Matrices shaped [groups, inputs, outputs].
            counts: Number of assignments in each group.
            token_ids: One input index per assignment. Repeats are allowed.

        Returns:
            Rows shaped [assignments, outputs] with zero padding.
        """
        project: (
            tpu_fwd.Forward
            | triton_fwd.Forward
            | hopper_fwd.Forward
            | blackwell_fwd.Forward
        )
        weight_gradient: (
            tpu_bwd.WeightGradient
            | triton_bwd.WeightGradient
            | hopper_bwd.WeightGradient
            | blackwell_bwd.WeightGradient
        )
        # Each sender reserves enough rows for all assignments. Reuse the
        # indexed GPU kernel for the transpose so it skips unused tiles too.
        project_gradient: Callable[..., jax.Array]
        output_width = weights.shape[-1]
        columns = RaggedDot.triton_columns(weights)
        x, weights = RaggedDot.pad_features(x, weights, columns)
        if using_chip(*TPU):
            project = tpu_fwd.Forward(self.interpret)
            project_gradient = TPUProjection(self.interpret)
            weight_gradient = tpu_bwd.WeightGradient(self.interpret)
        elif using_chip(*HOPPER):
            project_gradient = project = hopper_fwd.Forward(self.interpret, columns)
            weight_gradient = hopper_bwd.WeightGradient(self.interpret, columns)
        elif using_chip(*BLACKWELL):
            project_gradient = project = blackwell_fwd.Forward(self.interpret, columns)
            weight_gradient = blackwell_bwd.WeightGradient(self.interpret, columns)
        else:
            project_gradient = project = triton_fwd.Forward(self.interpret, columns)
            weight_gradient = triton_bwd.WeightGradient(self.interpret, columns)

        # JAX clips reads outside the token buffer, but drops their
        # gradient updates. Keep the original indices for the scatter.
        def read_indices(ids: jax.Array) -> jax.Array:
            indices = jnp.where(ids < 0, ids + len(x), ids)
            return jnp.clip(indices, 0, len(x) - 1)

        @jax.custom_vjp
        def apply(
            x: jax.Array, weights: jax.Array, counts: jax.Array, token_ids: jax.Array
        ) -> jax.Array:
            return project(x, weights, counts, token_ids=read_indices(token_ids))

        def forward(
            x: jax.Array, weights: jax.Array, counts: jax.Array, token_ids: jax.Array
        ) -> tuple[jax.Array, Inputs]:
            return apply(x, weights, counts, token_ids), (x, weights, counts, token_ids)

        def backward(
            inputs: Inputs, grad: jax.Array
        ) -> tuple[jax.Array, jax.Array, None, None]:
            x, weights, counts, token_ids = inputs
            # A token receives one contribution from each selected expert.
            if using_chip(*TPU):
                # A barrier here would keep the entire accumulator live
                # while the TPU adds one tile of features at a time.
                dx = jnp.zeros(x.shape, grad.dtype)
            else:
                grad, dx = zeros_after(grad, x.shape)
            rows = project_gradient(grad, weights, counts, transpose=True)
            if using_chip(*TPU):
                # Keep the BF16 mask separate from widening each update.
                rows = jax.lax.optimization_barrier(rows)  # type: ignore[no-untyped-call]
            dx = sum_rows(dx, token_ids, rows)
            # Finish the sum before combining parallel projections. A
            # gated expert can then reuse one FP32 buffer for both sums.
            dx = jax.lax.optimization_barrier(dx)  # type: ignore[no-untyped-call]
            dw = weight_gradient(x, grad, counts, token_ids=read_indices(token_ids))
            return dx, dw, None, None

        apply.defvjp(forward, backward)
        return apply(x, weights, counts, token_ids)[:, :output_width]
