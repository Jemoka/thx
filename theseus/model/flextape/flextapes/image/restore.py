"""Place visible image patches back into the decoder input."""

import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape

from ..attention_order import Graph, Inputs, ScoreRows


class DecoderInput(FlexTape):
    r"""Write encoded patches directly over copies of the shared mask token.

    The encoder keeps $k$ of the image's $n$ patches in shuffled order.
    If $p$ lists patch positions sorted by random score, encoded vector
    $v_i$ belongs at position $p_i$. The decoder normally appends copies
    of a shared mask vector $m$, sorts a second time to undo the shuffle
    and reads all the rows back in image order.

    $$
    y_{p_i}=\begin{cases}
    v_i & 0\le i<k,\\
    m & k\le i<n.
    \end{cases}
    $$

    This FlexTape fills the output $y$ with copies of $m$ and writes
    each visible vector directly to its original position. That avoids
    the second sort and the subsequent read of every row.

    In the backward pass, $g_j$ is the gradient at image position $j$.
    Each visible vector gets the gradient at its own position. The masked
    positions all share $m$, so their gradients add together.

    $$
    \bar v_i=g_{p_i}\quad(i<k),\qquad
    \bar m=\sum_{i=k}^{n-1}g_{p_i}
    $$

    The custom backward pass sums the masked gradients in the original
    shuffled order to preserve the order of addition. This rule does
    not support forward-mode differentiation.

    References:
        [MAE decoder](https://github.com/facebookresearch/mae/blob/main/models_mae.py#L155-L162)
        appends mask tokens and gathers the rows back into image order.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Find encoded patches concatenated with padding.

        Args:
            producers: The JAX operations in the function.

        Yields:
            Encoded patches, a shared mask token and one score per position.
        """
        for eq in producers.values():
            if (
                eq.primitive is not jax.lax.concatenate_p
                or len(eq.invars) != 2
                or eq.params["dimension"] != 1
            ):
                continue
            visible, pad = (v.aval for v in eq.invars)
            if (
                not isinstance(visible, jax.core.ShapedArray)
                or visible.ndim != 3
                or not isinstance(pad, jax.core.ShapedArray)
            ):
                continue
            b, k, c = visible.shape
            for scores in ScoreRows.arrays(producers, 2):
                if scores.shape == (b, k + pad.shape[1]):
                    yield visible, jax.core.ShapedArray((c,), visible.dtype), scores

    @staticmethod
    def match(visible: Array, token: Array, scores: Array) -> Array:
        """Pad the sequence before undoing its shuffle.

        Args:
            visible: Encoded patches in shuffled order.
            token: Vector used for every hidden patch.
            scores: Random scores that determined the shuffle.

        Returns:
            All patches in image order.
        """
        b, n = scores.shape
        _, k, c = visible.shape
        inverse = jnp.argsort(jnp.argsort(scores, axis=1), axis=1)
        padded = jnp.concatenate(
            (visible, jnp.broadcast_to(token, (b, n - k, c))), axis=1
        )
        return jnp.take_along_axis(padded, inverse[..., None], axis=1)

    @staticmethod
    def run(visible: Array, token: Array, scores: Array) -> Array:
        """Write only the visible positions.

        Args:
            visible: Encoded patches in shuffled order.
            token: Vector used for every hidden patch.
            scores: Random scores that determined the shuffle.

        Returns:
            All patches in image order.
        """
        order = jnp.argsort(scores, axis=1)
        k = visible.shape[1]
        return DecoderInput._place(visible, token, order[:, :k], order[:, k:])

    @staticmethod
    @jax.custom_vjp
    def _place(visible: Array, token: Array, keep: Array, rest: Array) -> Array:
        """Overwrite the mask token once at each distinct visible position."""
        b, k, c = visible.shape
        rows = jnp.arange(b)[:, None]
        return (
            jnp.broadcast_to(token, (b, k + rest.shape[1], c))
            .at[rows, keep]
            .set(visible, unique_indices=True)
        )

    @staticmethod
    def _forward(
        visible: Array, token: Array, keep: Array, rest: Array
    ) -> tuple[Array, tuple[Array, Array]]:
        """Save the permutation for both gradient gathers."""
        return DecoderInput._place(visible, token, keep, rest), (keep, rest)

    @staticmethod
    def _backward(
        saved: tuple[Array, Array], dy: Array
    ) -> tuple[Array, Array, None, None]:
        """Recover the original shuffled order before summing mask gradients."""
        keep, rest = saved
        dx = jnp.take_along_axis(dy, keep[..., None], axis=1)
        dpad = jnp.take_along_axis(dy, rest[..., None], axis=1)
        return dx, jax.lax.reduce_sum(dpad, (0, 1)), None, None


DecoderInput._place.defvjp(DecoderInput._forward, DecoderInput._backward)
