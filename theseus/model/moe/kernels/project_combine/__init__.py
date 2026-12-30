"""Project expert rows, restore assignment order and weight each choice.

Suppose the first three rows in `x` came from B, A and B, as in the
`PermuteProject` example. Expert 0 projects B. Expert 1 projects A and B.
We want A's answer first, then both of B's answers. Leave any padding
at the end of the tile.

    counts = jnp.array([1, 2])
    destinations = jnp.array([1, 0, 2])
    padding = jnp.arange(len(destinations), len(x))
    order = jnp.concatenate([destinations, padding])
    answers = ProjectCombine()(x, weights, counts, order)

The first row is A's answer from expert 1. The next two are B's answers
from experts 0 and 1. When each token has the same number of slots, pass
`scores` to weight the answers and add them up for each token.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from theseus.model.utils import using_chip

from ..ragged_dot import RaggedDot
from ..utils import BLACKWELL, HOPPER, TPU
from .sm80 import bwd as triton_bwd, fwd as triton_fwd
from .sm90 import bwd as hopper_bwd, fwd as hopper_fwd
from .sm100 import bwd as blackwell_bwd, fwd as blackwell_fwd
from .tpu import bwd as tpu_bwd, fwd as tpu_fwd

Inputs = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


@dataclass(frozen=True)
class ProjectCombine:
    """Return a weighted sum of expert projections for each token."""

    interpret: bool = False

    def __call__(
        self,
        x: jax.Array,
        weights: jax.Array,
        counts: jax.Array,
        order: jax.Array,
        scores: jax.Array | None = None,
    ) -> jax.Array:
        """Project each expert's rows and combine the choices of each token.

        Args:
            x: Packed rows shaped [assignments, inputs].
            weights: Expert matrices shaped [experts, inputs, outputs].
            counts: Number of assignments per expert.
            order: Permutation from packed rows to flattened token choices.
            scores: Router weights shaped [tokens, choices]. Omit to return
                individual choices before the return exchange.

        Returns:
            Weighted projections or one row per unweighted choice.

        Note:
            Counts determine which rows run through a projection. Sending
            a result outside the output buffer drops the write. The row
            still participates in the weight gradient, where a NaN input
            times a zero gradient gives NaN. Keep padding after the last
            counted row.
        """
        project: (
            tpu_fwd.Forward
            | triton_fwd.Forward
            | hopper_fwd.Forward
            | blackwell_fwd.Forward
        )
        backward: tpu_bwd.Backward | triton_bwd.Backward
        output_width = weights.shape[-1]
        columns = RaggedDot.triton_columns(weights)
        x, weights = RaggedDot.pad_features(x, weights, columns)
        if using_chip(*TPU):
            project = tpu_fwd.Forward(self.interpret)
            backward = tpu_bwd.Backward(self.interpret)
        elif using_chip(*HOPPER):
            project = hopper_fwd.Forward(self.interpret, columns)
            backward = hopper_bwd.Backward(self.interpret, columns)
        elif using_chip(*BLACKWELL):
            project = blackwell_fwd.Forward(self.interpret, columns)
            backward = blackwell_bwd.Backward(self.interpret, columns)
        else:
            project = triton_fwd.Forward(self.interpret, columns)
            backward = triton_bwd.Backward(self.interpret, columns)

        @jax.custom_vjp
        def restore(
            x: jax.Array, weights: jax.Array, counts: jax.Array, order: jax.Array
        ) -> jax.Array:
            return project(x, weights, counts, output_order=order)

        def forward(
            x: jax.Array, weights: jax.Array, counts: jax.Array, order: jax.Array
        ) -> tuple[jax.Array, Inputs]:
            return restore(x, weights, counts, order), (x, weights, counts, order)

        restore.defvjp(forward, backward)
        # Wrap negative indices once, as JAX does. A destination outside
        # the buffer drops the write and contributes no gradient.
        order = jnp.where(order < 0, order + len(x), order)
        order = jnp.where(order < 0, len(x), order)
        rows = restore(x, weights, counts, order)[:, :output_width]
        if scores is None:
            return rows
        choices = rows.reshape(*scores.shape, rows.shape[-1])
        return self.weight_answers(choices, scores).sum(axis=1)

    @staticmethod
    def weight_answers(rows: jax.Array, scores: jax.Array) -> jax.Array:
        """Multiply each expert answer by its router score.

        Args:
            rows: Expert answers with features on the last axis.
            scores: One weight for each answer, broadcastable to
                `rows.shape[:-1]`. For tiled answers, add a length-one
                axis so every line of the same answer gets the same weight.

        Returns:
            Weighted answers in the shape and dtype of `rows`. For example,
            a score of 0.25 turns [4, 8] into [1, 2]. The caller decides
            where to sum the choices. The score gradient sums over the
            features in at least FP32.
        """
        # The model rounds the score before multiplying. Keep XLA from
        # cancelling that cast when we widen the operands below. Scores
        # that traveled with the tokens already have the right dtype.
        if scores.dtype != rows.dtype:
            scores = jax.lax.optimization_barrier(  # type: ignore[no-untyped-call]
                scores.astype(rows.dtype)
            )

        # One score's gradient is a dot product over the output features.
        # Widen both operands so that only the final sum rounds to BF16.
        dtype = jnp.promote_types(rows.dtype, jnp.float32)
        return (rows.astype(dtype) * scores.astype(dtype)[..., None]).astype(rows.dtype)
