"""Evaluate the shared expert on just the requested tokens."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .generation import Graph, Inputs
from .generation_rows import LastRow


class FinalMixture(LastRow):
    r"""Select the last residual, routed update and shared update separately.

    Each token gets an update $R$ from the experts it chose and an update $S$ from
    an expert shared by all tokens. The model adds both to the original features
    $X$ and normalizes each token separately. For the last token $t$, only the
    matching rows enter this sum.

    $$
    \operatorname{RMSNorm}\bigl(X+(R+S)\bigr)_t
    =\operatorname{RMSNorm}\bigl(X_t+(R_t+S_t)\bigr).
    $$

    This FlexTape selects those three rows first and keeps the order of addition.
    Earlier tokens skip the sum and normalization. Other rules can now limit the
    expert outputs to the last token, though earlier requests still count toward
    each expert's capacity.

    References:
        theseus.model.moe.shared.SharedGatedMoE adds the expert outputs.
        theseus.model.block.qwen_3_5.Qwen3_5DecoderBlock adds the residual.
    """

    token_inputs = 3

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Require a common shape for all three branches."""
        for scale in LastRow._vectors(producers, x):
            yield x, x, x, scale

    @staticmethod
    def _layer(x: Array, routed: Array, common: Array, scale: Array) -> Array:
        """Keep the original order of additions before RMSNorm."""
        return LastRow.normalize(x + (routed + common), scale)


class LastShared(LastRow):
    r"""Apply the shared expert and its sigmoid gate to the final row only.

    The shared expert $F$ normally processes every token. A learned vector $q$
    gives each token $x$ a single gate value between zero and one. That value
    scales every feature of the expert's answer.

    $$
    s=\sigma(xq)\,F(x),\qquad \sigma(a)=\frac{1}{1+\exp(-a)}.
    $$

    The gate and expert depend only on $x$. This FlexTape takes the last token of
    each prompt before combining the prompts into a single list of tokens. Earlier
    tokens skip the gate and all three matrix products inside the shared expert.

    References:
        theseus.model.moe.shared.SharedGatedMoE defines the sigmoid gate
        and the shared feed-forward path.
    """

    NICE = -18

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Look for a shared expert operating on flattened token features."""
        flat = x.update(shape=(x.size // x.shape[-1], x.shape[-1]))
        for _, up in LastRow._matrices(producers, flat):
            yield (
                x,
                up,
                up,
                up.update(shape=up.shape[::-1]),
                up.update(shape=(x.shape[-1], 1)),
            )

    @staticmethod
    def shared(x: Array, g: Array, u: Array, d: Array, q: Array) -> Array:
        """Scale the shared expert's output by a per-token sigmoid gate.

        Args:
            x: Token features on the last axis.
            g: Matrix for the expert's inner gate.
            u: Expert input matrix.
            d: Expert output matrix.
            q: Projection to one gate value per token.

        Returns:
            The shared contribution to each token's residual update.
        """
        flat = x.reshape(-1, x.shape[-1])
        gate = jax.nn.sigmoid(LastShared.project(flat, q).astype(jnp.float32)).astype(
            x.dtype
        )
        return (gate * LastShared.gated(flat, g, u, d)).reshape(x.shape)

    _layer = shared
