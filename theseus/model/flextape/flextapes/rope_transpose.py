"""Rebuild rotary angles from integer positions in the backward pass."""

import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape
from theseus.model.layers.rope import RotaryPosEncoding
from .rope import Graph, Heads, Inputs, Rotation


class TransposeRotation(FlexTape):
    r"""Combine the two inverse rotations only when computing gradients.

    The backward pass needs the same sines and cosines that rotated
    the query and key features. JAX can keep those arrays in memory
    until the gradients arrive. This FlexTape saves the integer token
    positions and the input precision, then calculates the angles again.

    For position $p$ and head width $d$, feature pairs are numbered
    from $j=0$. With the default frequency base of 10,000, the two
    incoming gradients $a$ and $b$ rotate through the opposite angle.

    $$
    \theta=p\,10000^{-2j/d},\qquad
    R_\theta^\top\begin{pmatrix}a\\b\end{pmatrix}
    =\begin{pmatrix}a\cos\theta+b\sin\theta\\b\cos\theta-a\sin\theta\end{pmatrix}
    $$

    Recomputing the sines and cosines costs arithmetic but frees
    the memory their arrays would occupy. The backward pass joins the query and key
    gradients so it can swap each feature with its partner in one
    operation. It rounds each product to the input precision before
    adding and separates the two groups again.

    Warning:
        The fixed frequencies and integer positions need no gradients.
        This custom backward pass does not support forward-mode differentiation.

    References:
        theseus.model.layers.rope.RotaryPosEncoding defines the frequency schedule.
        [Liger Kernel, RoPE](https://arxiv.org/pdf/2410.10989#page=5) describes
        joint query and key rotation. This rule joins only their gradients.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Skip trainable positions and incomplete feature pairs.

        Args:
            producers: Operations in the function being rewritten.

        Yields:
            Compatible heads and an integer position for every token.
        """
        positions = [
            p
            for p in Rotation._arrays(producers)
            if p.ndim == 2 and jnp.issubdtype(p.dtype, jnp.integer)
        ]
        for q, k in Rotation._heads(producers):
            if q.shape[-1] and q.shape[-1] % 2 == 0:
                for p in positions:
                    if p.shape == q.shape[:2]:
                        yield q, k, p

    @staticmethod
    def match(q: Array, k: Array, positions: Array) -> Heads:
        """Find full-width rotary embeddings at the default frequencies.

        Args:
            q: Query heads shaped [batch, tokens, heads, features].
            k: Key heads sharing those frequencies.
            positions: Integer positions shaped [batch, tokens].

        Returns:
            Rotated queries and keys.
        """
        return RotaryPosEncoding(q.shape[-1])(q, k, t=positions)

    @staticmethod
    @jax.custom_vjp
    def run(q: Array, k: Array, positions: Array) -> Heads:
        """Save positions and use the transpose of the rotation in reverse mode.

        Args:
            q: Query heads.
            k: Key heads.
            positions: Integer positions per token.

        Returns:
            Rotated queries and keys.
        """
        return TransposeRotation.match(q, k, positions)

    @staticmethod
    def _forward(
        q: Array, k: Array, positions: Array
    ) -> tuple[Heads, tuple[Array, Array]]:
        """Keep the positions and original precision for the two gradient products."""
        return TransposeRotation.match(q, k, positions), (
            positions,
            jnp.zeros((), q.dtype),
        )

    @staticmethod
    def _backward(
        saved: tuple[Array, Array], grads: Heads
    ) -> tuple[Array, Array, None]:
        """Reverse the sine signs and round each product before adding."""
        pos, dtype_marker = saved
        q, k = grads
        freq = RotaryPosEncoding(q.shape[-1]).inv_freq
        angle = pos[..., None, None].astype(freq.dtype) * freq
        c, s = jnp.cos(angle), jnp.sin(angle)
        joined = jnp.concatenate((q, k), axis=2)
        pairs = joined.reshape(*joined.shape[:-1], 2, freq.size)
        cross = jax.lax.rev(pairs, (3,)) * jnp.stack((s, -s), axis=-2)
        direct = pairs * c[..., None, :]
        gradient = cross.astype(dtype_marker.dtype) + direct.astype(dtype_marker.dtype)
        dq, dk = jnp.split(gradient.reshape(joined.shape), [q.shape[2]], axis=2)
        return dq, dk, None


TransposeRotation.run.defvjp(TransposeRotation._forward, TransposeRotation._backward)
