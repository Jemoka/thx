"""Evaluate the final feed-forward block on the selected token only."""

from typing import Any
import jax
import jax.numpy as jnp
from jax import Array, lax

from theseus.model.flextape import FlexTape
from .generation import Graph, Inputs
from .generation_layers import TokenLayer
from .generation_rows import LastRow


class LastPrepared(LastRow):
    r"""Select the residual and normalized inputs before GPT's final MLP.

    GPT's final feed-forward layer computes an update from a normalized token $y$
    and adds it to the original token features $x$. The matrix $U$ expands the
    features and $D$ brings them back to their original width. Each step adds its
    own bias, $a$ or $b$.

    $$
    h=\operatorname{GELU}(yU+a),\qquad
    z=\operatorname{LayerNorm}(x+(hD+b)).
    $$

    When the sampler keeps only the final row of $z$, this rule takes the last row
    of both $x$ and $y$ first. Earlier tokens skip both matrix products, the GELU
    activation and the final LayerNorm. The input normalization still runs.
    Smaller matrix products can round differently and change a sample.

    References:
        theseus.model.layers.mlp.MLP defines the two biased projections.
        theseus.model.models.base.GPT applies the final LayerNorm.
    """

    token_inputs = 2

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Infer both dense kernels and biases from the expansion matrix."""
        for row, up in LastRow._matrices(producers, x):
            hidden = row.update(shape=(up.shape[-1],))
            bias = row.update(shape=(row.shape[-1],))
            yield (
                row,
                row,
                up,
                hidden,
                up.update(shape=up.shape[::-1]),
                bias,
                bias,
                bias,
            )

    @staticmethod
    def _layer(
        x: Array,
        y: Array,
        up: Array,
        a: Array,
        down: Array,
        b: Array,
        gain: Array,
        bias: Array,
    ) -> Array:
        """Add GPT's feed-forward update before the output LayerNorm."""
        return TokenLayer.norm(x + TokenLayer.mlp(y, up, a, down, b), gain, bias)


class LastPreparedGated(LastRow):
    r"""Move the final slice before a SwiGLU update and weighted RMSNorm.

    In a SwiGLU layer, the normalized features $y$ go through two matrices. The
    gate $G$ controls how much of each feature from $U$ passes through. The matrix
    $D$ maps the result back to the width of the original token $x$.

    $$
    h=\operatorname{SiLU}(yG)\odot(yU),\qquad
    z=\operatorname{RMSNorm}(x+hD).
    $$

    The sampler uses only the final normalized output $z$. This FlexTape selects
    the last row of $x$ and $y$ in each prompt first, so earlier tokens skip all
    three products and the final RMSNorm. The input normalization stays in place.
    The smaller products can round differently.

    References:
        theseus.model.layers.mlp.QwenMLP and theseus.model.layers.mlp.LlamaMLP
        use this gated update. theseus.model.layers.rmsnorm.RMSNorm supplies
        the final normalization.
    """

    token_inputs = 2

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Match equal gate and expansion shapes and the final scale."""
        for row, up in LastRow._matrices(producers, x):
            for gain in LastRow._vectors(producers, x):
                yield row, row, up, up, up.update(shape=up.shape[::-1]), gain

    @staticmethod
    def _layer(
        x: Array, y: Array, gate: Array, up: Array, down: Array, scale: Array
    ) -> Array:
        """Add the gated update and normalize the result."""
        return TokenLayer.normalize(x + TokenLayer.gated(y, gate, up, down), scale)


class TrimRms(LastRow):
    r"""Apply weighted RMSNorm to the last token alone.

    RMSNorm normally reads every token, even when only the last row reaches the
    sampler. The output for feature $j$ of the last token $x$ depends only on its
    $d$ features and the learned scale $w$.

    $$
    z_j = \frac{w_j x_j}{\sqrt{d^{-1}\sum_{i=1}^{d}x_i^2 + 10^{-6}}}.
    $$

    This FlexTape selects $x$ before computing the mean square. It skips
    normalization for earlier tokens while leaving the feed-forward layer
    unchanged. The calculation uses float32 and returns the original data type.

    References:
        theseus.model.layers.rmsnorm.RMSNorm defines the weighted operation.
    """

    @staticmethod
    def _arguments(producers: Graph, x: Any) -> Inputs:
        """Match one scale vector with the selected features."""
        for weight in LastRow._vectors(producers, x):
            yield x, weight

    _layer = staticmethod(TokenLayer.normalize)


class RetainedGate(FlexTape):
    r"""Rearrange the paired projections only after selecting one position.

    A SwiGLU layer reads the same token $x$ in two matrix products. The gate
    matrix $G$ and the expansion matrix $U$ have the same shape. The layer applies
    SiLU to the first result, then multiplies matching features from the two
    results.

    $$
    h=\operatorname{SiLU}(xG)\odot(xU).
    $$

    The subclasses combine these products in different ways. Both require one
    token per sequence. Rearranging the weights can cost more than running two
    separate products, so this rule leaves longer inputs alone.

    References:
        theseus.model.layers.mlp.QwenMLP defines the separate projections.
        [PyTorch on fusion](https://pytorch.org/blog/why-is-pytorch-compile-so-fast-kernel-fusion/)
        describes grouping independent work that shares inputs.
    """

    NICE = -17

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Limit the alternative projection layout to single-token inputs.

        Args:
            producers: Operations in the forward pass.

        Yields:
            Token features followed by two matching matrices.
        """
        for eq in producers.values():
            if eq.primitive is lax.dot_general_p:
                x, w = (v.aval for v in eq.invars[:2])
                if (
                    x.ndim >= 2
                    and x.shape[-2] == 1
                    and w.ndim == 2
                    and w.shape[0] == x.shape[-1]
                ):
                    yield x, w, w

    @staticmethod
    def match(x: Array, gate: Array, up: Array) -> Array:
        """Find two projections of the same token in a SwiGLU layer.

        Args:
            x: Token features.
            gate: Gate matrix.
            up: Expansion matrix.

        Returns:
            The product of SiLU gate values and expanded features.
        """
        return jax.nn.silu(TokenLayer.project(x, gate)) * TokenLayer.project(x, up)


class JoinRetained(RetainedGate):
    r"""Join the gate and expansion columns before the final SwiGLU.

    A SwiGLU layer normally multiplies $x$ by the gate matrix $G$ and the
    expansion matrix $U$ separately. This FlexTape places their columns side by
    side and multiplies $x$ by the wider matrix once.

    $$
    [\,a\;\;b\,] = x[\,G\;\;U\,] = [\,xG\;\;xU\,],
    \qquad h=\operatorname{SiLU}(a)\odot b.
    $$

    The first half $a$ contains the gate values and the second half $b$ contains
    the expanded features. Both halves must have the same width. One product can
    save the overhead of starting a second one, though joining the weights can
    require a copy.

    References:
        theseus.model.layers.mlp.QwenMLP supplies the two products combined here.
    """

    @staticmethod
    def run(x: Array, gate: Array, up: Array) -> Array:
        """Project once and split the result into two equal parts.

        Args:
            x: Token features.
            gate: Gate matrix.
            up: Expansion matrix.

        Returns:
            The gated features.
        """
        left, right = jnp.split(
            TokenLayer.project(x, jnp.concatenate((gate, up), axis=-1)), 2, axis=-1
        )
        return jax.nn.silu(left) * right


class AxisRetained(RetainedGate):
    r"""Keep a separate axis for the two final SwiGLU projections.

    Both projections in a SwiGLU layer use the same token $x$. This FlexTape
    stacks the gate weights $G$ and the expansion weights $U$ into one array $W$.
    The new index $i$ selects the projection and $j$ indexes input features.

    $$
    W_0=G,\quad W_1=U,\qquad
    p_i=\sum_j x_j W_{i,j,:},\qquad
    h=\operatorname{SiLU}(p_0)\odot p_1.
    $$

    One matrix operation produces both $p_0$ and $p_1$. The layer can read them
    directly using $i$ before multiplying their features. Stacking the weights can
    require a copy, and the new operation can round differently.

    References:
        theseus.model.layers.mlp.QwenMLP defines the unstacked gate and expansion.
    """

    @staticmethod
    def run(x: Array, gate: Array, up: Array) -> Array:
        """Stack both matrices and contract their feature axis together.

        Args:
            x: Token features.
            gate: Gate matrix.
            up: Expansion matrix.

        Returns:
            The gated features.
        """
        pair = lax.dot_general(
            x, jnp.stack((gate, up)), (((x.ndim - 1,), (1,)), ((), ()))
        )
        return jax.nn.silu(pair[..., 0, :]) * pair[..., 1, :]
