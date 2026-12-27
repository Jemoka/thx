"""Compute capped vocabulary scores for a final prompt position."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax

from theseus.model.flextape import FlexTape
from theseus.model.layers.rmsnorm import rms
from .generation import Graph, Inputs
from .generation_layers import TokenLayer
from .generation_rows import LastRow


class LastRMS(LastRow):
    r"""Normalize the final token without a learned scale.

    NanoChat divides each token's features by their root mean square. The final
    token $x$ needs only its own $d$ features. Every feature $j$ uses the same
    denominator, with a small constant to avoid division by zero.

    $$
    z_j = \frac{x_j}{\sqrt{d^{-1}\sum_{i=1}^{d}x_i^2 + 2^{-23}}}.
    $$

    This FlexTape selects $x$ first, so it skips the sum of squares and division
    for every earlier token. It computes in float32 and converts the result back
    to the input type. A different order of addition can slightly change the
    scores.

    References:
        [NanoChat](https://github.com/karpathy/nanochat/blob/92d63d4e/nanochat/gpt.py#L464)
        applies the final normalization before the vocabulary projection.
        theseus.model.layers.rmsnorm.rms implements the scale-free formula.
    """

    @staticmethod
    def _layer(x: Array) -> Array:
        """Compute the RMS in float32 using its machine epsilon."""
        return rms(x.astype(jnp.float32), 2.0**-23).astype(x.dtype)


class LastMidpoint(LastRow):
    r"""Subtract the scaled intermediate activation at the requested position.

    NanoChat saves a copy $M$ of the token features halfway through the model. At
    the end it subtracts a learned multiple $c$ of that copy from the final
    features $X$. Only the matching row of $M$ can affect the last position $t$.

    $$
    (X-cM)_t=X_t-cM_t.
    $$

    This FlexTape reads row $t$ from both arrays before the subtraction. It skips
    the earlier rows and lets the next rule see that only one row of the final
    feed-forward layer is needed.

    References:
        [NanoChat](https://github.com/karpathy/nanochat/blob/92d63d4e/nanochat/gpt.py#L459-L463)
        saves the intermediate residual and subtracts its scaled value.
    """

    NICE = -18
    token_inputs = 2

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Only allow a correction coefficient shared by every position."""
        for eq in producers.values():
            for v in eq.invars:
                if v.aval.shape in ((), (1,)):
                    yield x, x, v.aval

    @staticmethod
    def _layer(x: Array, midpoint: Array, c: Array) -> Array:
        """Subtract a fixed fraction of the earlier residual."""
        return x - c * midpoint


class LastSquaredMLP(LastRow):
    r"""Run the final squared-ReLU MLP on one token per sequence.

    NanoChat's feed-forward layer expands the normalized features $y$ with $U$,
    keeps the positive values and squares each one. The matrix $D$ maps those
    features back to the width of the original token $x$ so the layer can add the
    update to $x$.

    $$
    h_j=\max(0,(yU)_j)^2,\qquad z=x+hD.
    $$

    The sampler uses only the final position. This FlexTape selects the last row
    of both inputs before either matrix product. Earlier tokens skip both products
    and the squaring in between.

    References:
        [NanoChat](https://github.com/karpathy/nanochat/blob/92d63d4e/nanochat/gpt.py#L120-L138)
        defines the squared-ReLU MLP and its residual addition.
    """

    NICE = -17
    token_inputs = 2

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Find the expansion and the reverse-shaped projection."""
        for row, w in LastRow._matrices(producers, x):
            yield row, row, w, w.update(shape=w.shape[::-1])

    @staticmethod
    def _layer(x: Array, y: Array, up: Array, down: Array) -> Array:
        """Add the output of the squared-ReLU branch to the input."""
        return x + TokenLayer.project(
            jnp.square(jax.nn.relu(TokenLayer.project(y, up))), down
        )


class LastInputRMS(LastRMS):
    r"""Repeat the RMS rewrite after LastSquaredMLP exposes its input slice.

    LastSquaredMLP needs only the last normalized token. Its input can still come
    from normalizing every row of $X$. The normalization $N$ at position $t$
    depends only on the $d$ features at that position.

    $$
    N(X)_t=N(X_t)
    =\frac{X_t}{\sqrt{d^{-1}\sum_{j=1}^{d}X_{t,j}^2+2^{-23}}}.
    $$

    LastRMS runs before the feed-forward layer requests just one row. This
    FlexTape repeats the same rewrite once that request is visible. Earlier tokens
    now skip the input normalization too. Adding the squares in a different order
    can affect rounding.

    References:
        [NanoChat](https://github.com/karpathy/nanochat/blob/92d63d4e/nanochat/gpt.py#L136-L139)
        normalizes the residual at the input to each MLP.
    """

    NICE = -16


class SplitCap(FlexTape):
    r"""Apply a score cap before concatenation so XLA can omit earlier scores.

    NanoChat limits each vocabulary score $z$ to the range from $-15$ to $15$.
    Applying this function $f$ after joining the earlier scores $A$ and the final
    scores $B$ can leave XLA computing both groups even when the sampler reads
    only $B$.

    $$
    f(z)=15\tanh(z/15),\qquad
    f\!\left(\begin{bmatrix}A\\B\end{bmatrix}\right)
    =\begin{bmatrix}f(A)\\f(B)\end{bmatrix}.
    $$

    This FlexTape applies $f$ in float32 to each group before joining them. Since
    the groups are now independent, XLA can skip both the score calculation and
    the cap for $A$ when only the last row is used.

    References:
        [NanoChat](https://github.com/karpathy/nanochat/blob/92d63d4e/nanochat/gpt.py#L466-L470)
        casts scores to float32 and caps them at 15.
    """

    NICE = -14

    @staticmethod
    def _cap(x: Array) -> Array:
        """Apply the original float32 score transformation."""
        return 15 * jnp.tanh(x.astype(jnp.float32) / 15)

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Find two groups of scores concatenated along the token axis.

        Args:
            producers: Operations in the forward pass.

        Yields:
            The earlier scores and the final scores.
        """
        for eq in producers.values():
            if eq.primitive is lax.concatenate_p and len(eq.invars) == 2:
                x, y = (v.aval for v in eq.invars)
                if x.ndim >= 2 and eq.params["dimension"] == x.ndim - 2:
                    yield x, y

    @staticmethod
    def match(prefix: Array, row: Array) -> Array:
        """Cap the scores after joining both projections.

        Args:
            prefix: Earlier scores.
            row: Scores for the final tokens.

        Returns:
            All capped scores in token order.
        """
        return SplitCap._cap(jnp.concatenate((prefix, row), axis=-2))

    @staticmethod
    def run(prefix: Array, row: Array) -> Array:
        """Cap each group of scores separately.

        Args:
            prefix: Earlier scores.
            row: Scores for the final tokens.

        Returns:
            The same capped scores in token order.
        """
        return jnp.concatenate((SplitCap._cap(prefix), SplitCap._cap(row)), axis=-2)
