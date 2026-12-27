"""Move a shared per-row scale past two bias-free projections."""

from collections.abc import Iterable, Mapping
from itertools import combinations
from typing import Any

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.flextape.flextapes.normres_rms import LearnedRMS

Array = jax.Array


class ScaleAfterProjections(FlexTape):
    r"""Apply the inverse RMS after two projections of the same normalized rows.

    Two projections use the same input row $x$ of $d$ features. Normally both wait
    for the row's inverse root mean square $r$. The learned weights $w$ multiply
    individual features, but $r$ scales every feature by the same amount. For
    either bias-free projection matrix $M$, the following identity holds in real
    arithmetic. The symbol $\odot$ means elementwise multiplication.

    $$
    r = \left(\frac{1}{d}\sum_{i=1}^d x_i^2 + 10^{-6}\right)^{-1/2},
    \qquad ((rx)\odot w)M = r\big((x\odot w)M\big).
    $$

    This FlexTape applies $w$ first. Both matrix products can then start while JAX
    computes $r$. Each output row gets the same scale $r$. Scaling two wide
    outputs can cost more than scaling one input. Converting the input to lower
    precision before scaling it can change outputs and gradients. Unnormalized
    values can also overflow during projection.

    References:
        [FlashNorm](https://arxiv.org/abs/2407.09577) defers the row scale
        and also folds the feature weights into the projection matrix.
        [Lazy Pre-Norm](https://pytorch.org/blog/towards-free-normalization-fusing-normalization-into-gemm-and-attention-kernels/)
        describes overlapping normalization and matrix multiplication.
    """

    @staticmethod
    def _project(x: Array, gate: Array, up: Array) -> tuple[Array, Array]:
        """Apply both matrices to the last axis of the same input."""
        dims = (((x.ndim - 1,), (0,)), ((), ()))
        return jax.lax.dot_general(x, gate, dims), jax.lax.dot_general(x, up, dims)

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Look for projections with a common input before trying weight vectors.

        Args:
            producers: Operations that produced the values in the traced function.

        Yields:
            Input and learned weight types followed by two compatible matrices.
        """
        matrices: dict[core.Var, list[jax.core.ShapedArray]] = {}
        for eq in producers.values():
            if eq.primitive is not jax.lax.dot_general_p:
                continue
            x, w = eq.invars[:2]
            if (
                isinstance(x, core.Var)
                and isinstance(w.aval, jax.core.ShapedArray)
                and w.aval.ndim == 2
                and jnp.issubdtype(w.aval.dtype, jnp.floating)
            ):
                matrices.setdefault(x, []).append(w.aval)
        for x_type, weight in LearnedRMS.match_inputs(producers):
            for source, kernels in matrices.items():
                if source.aval == x_type:
                    for gate, up in combinations(kernels, 2):
                        if gate.shape[0] == up.shape[0] == x_type.shape[-1]:
                            yield x_type, weight, gate, up

    @staticmethod
    def match(x: Array, weight: Array, gate: Array, up: Array) -> tuple[Array, Array]:
        """Find two projections following learned RMS normalization.

        Args:
            x: Input with features on the last axis.
            weight: One multiplier per input feature.
            gate: First matrix with one row per input feature.
            up: Second matrix with one row per input feature.

        Returns:
            The two projections of the normalized input.
        """
        return ScaleAfterProjections._project(LearnedRMS.match(x, weight), gate, up)

    @staticmethod
    def run(x: Array, weight: Array, gate: Array, up: Array) -> tuple[Array, Array]:
        """Project the weighted features, then normalize each output row.

        Args:
            x: Input with features on the last axis.
            weight: One multiplier per input feature.
            gate: First projection matrix.
            up: Second projection matrix.

        Returns:
            Both projected arrays scaled by the input's inverse RMS.
        """
        weighted = (x.astype(jnp.float32) * weight.astype(jnp.float32)).astype(x.dtype)
        inverse = jax.lax.rsqrt(LearnedRMS._mean_square(x) + 1e-6)
        a, b = ScaleAfterProjections._project(weighted, gate, up)
        return (a.astype(jnp.float32) * inverse).astype(a.dtype), (
            b.astype(jnp.float32) * inverse
        ).astype(b.dtype)
