"""Select the last token in GPT's sequential or parallel residual paths."""

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .generation import Graph, Inputs
from .generation_layers import TokenLayer
from .generation_rows import LastRow


class LastAddNorm(LastRow):
    r"""Select the last row in both branches before their final LayerNorm.

    GPT-NeoX adds two parallel branches $A$ and $B$, then normalizes the sum for
    every position. LayerNorm uses only the features at the same position, so the
    final token $t$ needs one row from each branch.

    $$
    \operatorname{LayerNorm}(A+B)_t
    =\operatorname{LayerNorm}(A_t+B_t).
    $$

    By selecting those rows before the addition, this rule skips the sum and
    normalization for earlier tokens. Other FlexTapes can then see that each
    branch needs to return only its last row.

    References:
        theseus.model.block.gpt_neox.GPTNeoXDecoderBlock adds the branches.
        theseus.model.models.contrib.gpt_neox.GPTNeoX applies the output norm.
    """

    token_inputs = 2

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Check both branches against the same feature width."""
        for scale in LastRow._vectors(producers, x):
            yield x, x, scale, scale

    @staticmethod
    def _layer(x: Array, y: Array, scale: Array, shift: Array) -> Array:
        """Combine both branches before normalizing the sum."""
        return TokenLayer.norm(x + y, scale, shift)


class LastResidual(LastRow):
    r"""Project and mask only the last row in the first residual branch.

    At each position, the model projects the attention output $y$ with weights $W$
    and bias $b$. It adds this update to the original features $x$ only if the
    mask $m$ marks a real token.

    $$
    z=x+\begin{cases}
    yW+b & \text{if }m,\\
    0 & \text{otherwise}.
    \end{cases}
    $$

    This FlexTape selects the last position from $x$, $y$ and $m$ together.
    Attention still sees the full prompt, but its output projection runs on one
    row per prompt. If that position is padding, the mask removes the entire
    update, including the bias.

    References:
        theseus.model.attention.base.Attention.compute_outputs masks projected
        rows. theseus.model.block.gpt_neox.GPTNeoXDecoderBlock adds the residual.
    """

    NICE = -18
    token_inputs = 3

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Match a Boolean token mask and a projection into the residual."""
        for eq in producers.values():
            if eq.params.get("name") != "_where":
                continue
            mask = eq.invars[0].aval
            if mask.shape != (*x.shape[:-1], 1):
                continue
            for row, w in LastRow._matrices(producers, x):
                if w.shape[-1] == x.shape[-1]:
                    yield x, row, mask, w, row.update(shape=(x.shape[-1],))

    @staticmethod
    def _layer(x: Array, y: Array, mask: Array, w: Array, bias: Array) -> Array:
        """Apply the mask after adding the output bias."""
        b = bias.reshape((1,) * (x.ndim - 1) + (-1,))
        return x + jnp.where(mask, TokenLayer.project(y, w) + b, 0)


class LastDense(LastRow):
    r"""Trim the projection that supplies both inputs to the final MLP.

    The last feed-forward block uses both the updated token features $z$ and their
    normalized value $N(z)$. The block projects the attention output $y$ with
    weights $W$ and bias $b$, then adds the result to the original features $x$.
    The mask $m$ excludes padding. For a projection without a bias, $b$ is zero.

    $$
    z=x+\operatorname{where}(m,yW+b,0),\qquad
    \text{outputs}=(z,N(z)).
    $$

    Matching both uses together lets this FlexTape project the final row once and
    share $z$ between the two outputs. The rule matches LayerNorm when the
    projection has a bias and RMSNorm when it does not.

    References:
        theseus.model.attention.base.Attention.compute_outputs defines the
        masked projection. theseus.model.block.qwen.QwenDecoderBlock uses
        both the residual and its normalized value.
    """

    NICE = -18
    token_inputs = 3

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Check the LayerNorm and RMSNorm forms of the residual path."""
        for row, y, mask, w, b in LastResidual._arguments(producers, x):
            yield row, y, mask, w, b, b, b
            for scale in LastRow._vectors(producers, x):
                yield row, y, mask, w, scale

    @staticmethod
    def _layer(
        x: Array, y: Array, mask: Array, w: Array, *params: Array
    ) -> tuple[Array, Array]:
        """Return the masked residual with and without normalization."""
        if len(params) == 1:
            z = x + jnp.where(mask, TokenLayer.project(y, w), 0)
            return z, TokenLayer.normalize(z, params[0])
        bias, gain, shift = params
        z = LastResidual._layer(x, y, mask, w, bias)
        return z, TokenLayer.norm(z, gain, shift)


class LastErfMLP(LastRow):
    r"""Evaluate the parallel MLP with the original erf-based GELU formula.

    GPT-NeoX uses the error function in its GELU activation. For each token $x$,
    the matrix $U$ and bias $a$ produce a wider row $z$. GELU acts on every
    feature before the matrix $D$ and bias $b$ map the row back to its original
    width.

    $$
    z=xU+a,\qquad
    h=\frac{z\odot(1+\operatorname{erf}(z/\sqrt{2}))}{2},
    \qquad y=hD+b.
    $$

    Only the last output $y$ reaches the sampler. Selecting $x$ first skips both
    products and the error function for all earlier tokens. The rule keeps the
    original order of multiplication and division in GELU.

    References:
        theseus.model.layers.mlp.NeoXMLP uses this error-function form of GELU.
    """

    NICE = -18

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Find two reverse-shaped matrices and their biases."""
        for row, w in LastRow._matrices(producers, x):
            yield (
                row,
                w,
                row.update(shape=(w.shape[1],)),
                w.update(shape=w.shape[::-1]),
                row.update(shape=(w.shape[0],)),
            )

    @staticmethod
    def _layer(x: Array, up: Array, a: Array, down: Array, b: Array) -> Array:
        """Keep the original ordering of the erf and the two projections."""
        shape = (1,) * (x.ndim - 1) + (-1,)
        hidden = TokenLayer.project(x, up) + a.reshape(shape)
        active = hidden * (jax.lax.erf(hidden / jnp.sqrt(2.0)) + 1) / 2
        return TokenLayer.project(active, down) + b.reshape(shape)


class LastLayerNorm(LastRow):
    r"""Normalize only the row feeding the parallel MLP.

    Once the parallel feed-forward layer uses only the last token $x$, its input
    LayerNorm can still compute a mean and variance for every token. Each pair of
    statistics depends only on the features of that token.

    $$
    z=w\odot\frac{x-\operatorname{mean}(x)}
    {\sqrt{\operatorname{var}(x)+10^{-5}}}+b.
    $$

    This rule takes $x$ first and computes just one mean and variance per prompt
    in float32. As in the original layer, it converts the normalized features back
    to the input type before applying the learned scale $w$ and bias $b$.

    References:
        theseus.model.layers.layernorm.LayerNorm defines the calculation.
        theseus.model.block.gpt_neox.GPTNeoXDecoderBlock applies it before
        the parallel feed-forward layer.
    """

    NICE = -17

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Use a scale and bias with one entry per feature."""
        for scale in LastRow._vectors(producers, x):
            yield x, scale, scale

    _layer = staticmethod(TokenLayer.norm)
