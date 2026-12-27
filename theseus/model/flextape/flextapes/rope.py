"""Express the same rotary embedding using different layouts of the feature pairs."""

from collections.abc import Iterable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.model.layers.rope import RotaryPosEncoding

Graph = Mapping[core.Var, core.JaxprEqn]
Inputs = Iterable[tuple[Any, ...]]
Heads = tuple[Array, Array]


class Rotation(FlexTape):
    r"""Find a pair of rotations that use the same angles.

    A rotary embedding uses a token's position to choose how far to
    rotate pairs of features. For example, if the first eight features
    rotate, the first pairs with the fifth and the second with the sixth.
    Each pair $(u,v)$ has its own angle $\theta$.

    $$
    R_\theta\begin{pmatrix}u\\v\end{pmatrix}
    = \begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}
    \begin{pmatrix}u\\v\end{pmatrix}
    $$

    At a given token, query and key heads use the same angles. This
    rule finds both calculations by following them back to the array
    of angles they share. That lets each replacement use the model's
    own angles and leave the remaining features alone.

    References:
        [RoFormer, §3.2](https://arxiv.org/pdf/2104.09864) derives the rotation.
        theseus.model.layers.rope.RotaryPosEncoding.apply_rotary defines the pairing.
    """

    @staticmethod
    def _arrays(producers: Graph) -> dict[jax.core.ShapedArray, None]:
        """Include function inputs as well as values computed inside the function."""
        return dict.fromkeys(
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var) and isinstance(v.aval, jax.core.ShapedArray)
        )

    @staticmethod
    def _heads(producers: Graph) -> Inputs:
        """Queries and keys can have different head counts but share feature pairs."""
        types = [
            x
            for x in Rotation._arrays(producers)
            if x.ndim == 4 and jnp.issubdtype(x.dtype, jnp.floating)
        ]
        for q in types:
            for k in types:
                if (
                    q.shape[:2] == k.shape[:2]
                    and q.shape[-1] == k.shape[-1]
                    and q.dtype == k.dtype
                ):
                    yield q, k

    @staticmethod
    def _swap(x: Array, c: Array, s: Array) -> Array:
        """Reverse the two halves and multiply the reversed values by signed sines."""
        rows = x.reshape(*x.shape[:-1], 2, c.shape[-1])
        rotated = rows * c[..., None, :] + jax.lax.rev(rows, (3,)) * jnp.stack(
            (-s, s), axis=-2
        )
        return rotated.reshape(x.shape)

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Try only angles that fit inside both heads.

        Args:
            producers: Operations in the original function.

        Yields:
            Query, key and angle types with matching batch and token axes.
        """
        angles = [
            a
            for a in Rotation._arrays(producers)
            if a.ndim == 3 and jnp.issubdtype(a.dtype, jnp.floating)
        ]
        for q, k in Rotation._heads(producers):
            for a in angles:
                if a.shape[:2] == q.shape[:2] and 0 < 2 * a.shape[-1] <= q.shape[-1]:
                    yield q, k, a

    @staticmethod
    def match(q: Array, k: Array, angles: Array) -> Heads:
        """Find rotations of corresponding features in two halves of each head.

        Args:
            q: Query heads shaped [batch, tokens, heads, features].
            k: Key heads, possibly with fewer heads than q.
            angles: Radians per pair, shaped [batch, tokens, pairs].

        Returns:
            Both rotated arrays, including any unchanged trailing features.
        """
        return RotaryPosEncoding(2 * angles.shape[-1]).apply_rotary(q, k, angles)

    @staticmethod
    def _join(
        q: Array, k: Array, angles: Array
    ) -> tuple[Array, Array, Array, Array, Array]:
        """Join rotating features so all heads share the same sines and cosines."""
        width = angles.shape[-1] * 2
        x, qt = jnp.split(q, [width], -1)
        y, kt = jnp.split(k, [width], -1)
        heads = jnp.concatenate((x, y), axis=2)
        return (
            heads,
            jnp.cos(angles)[:, :, None, :],
            jnp.sin(angles)[:, :, None, :],
            qt,
            kt,
        )

    @staticmethod
    def _restore(qt: Array, kt: Array, rotated: Array) -> Heads:
        """Return each group of heads with its untouched suffix."""
        a, b = jnp.split(rotated, [qt.shape[2]], axis=2)
        if qt.shape[-1] == 0:
            return a, b
        return jnp.concatenate((a, qt), -1), jnp.concatenate((b, kt), -1)


class SeparateSwap(Rotation):
    r"""Rotate queries and keys independently by reversing their feature halves.

    The usual rotation computes the two outputs of each pair separately.
    Both need the same cosine, but each needs the other feature for its
    sine term. If $x=(u,v)$ is a pair, $S$ swaps its features. The symbol
    $\odot$ means multiplication of entries at matching positions.

    $$
    x=(u,v),\quad Sx=(v,u),\qquad
    R_\theta x=x\cos\theta+Sx\odot(-\sin\theta,\sin\theta)
    $$

    This FlexTape arranges the two halves of each head as two rows.
    Swapping the rows brings every feature's partner into place at once.
    JAX can then compute both outputs in the same expression. Queries
    and keys stay separate, so JAX can skip copying them into one array.

    References:
        theseus.model.layers.rope.RotaryPosEncoding.apply_rotary computes the
        two coordinates separately.
        [PyTorch's training report](https://pytorch.org/blog/maximizing-training-throughput/)
        discusses changing the representation of RoPE for a compiler.
    """

    @staticmethod
    def run(q: Array, k: Array, angles: Array) -> Heads:
        """Exchange feature pairs independently in the query and key arrays.

        Args:
            q: Query heads.
            k: Key heads.
            angles: Radians per feature pair.

        Returns:
            Rotated queries and keys.
        """
        c, s = jnp.cos(angles)[:, :, None, :], jnp.sin(angles)[:, :, None, :]
        width = 2 * angles.shape[-1]
        x, qt = jnp.split(q, [width], -1)
        y, kt = jnp.split(k, [width], -1)
        a = Rotation._swap(x, c, s)
        b = Rotation._swap(y, c, s)
        if width == q.shape[-1]:
            return a, b
        return jnp.concatenate((a, qt), -1), jnp.concatenate((b, kt), -1)


class JoinedSwap(Rotation):
    r"""Rotate the query and key heads together with a single reversal.

    A query head and a key head use the same rotation at a given
    token. The usual code applies it twice. This FlexTape puts the
    features that rotate from all query heads $Q$ and key heads $K$
    into one array $X$. For each angle $\theta$, $S$ exchanges the
    two features in the pair and $\odot$ multiplies matching entries.

    $$
    X=\operatorname{concat}_{\text{heads}}(Q,K),\qquad
    Y=X\cos\theta+S(X)\odot(-\sin\theta,\sin\theta)
    $$

    One swap now supplies the sine terms for both groups. The rule
    separates the rotated heads $Y$ back into queries and keys. If
    JAX has to copy the heads into a new array, the copy can outweigh
    the saving. Joining normalized bfloat16 heads can also change
    where the GPU rounds their values before rotation.

    References:
        [Liger Kernel, RoPE](https://arxiv.org/pdf/2410.10989#page=5) motivates
        processing queries and keys together. Here JAX decides whether to fuse them.
    """

    @staticmethod
    def run(q: Array, k: Array, angles: Array) -> Heads:
        """Swap halves before multiplying by the signed sine.

        Args:
            q: Query heads.
            k: Key heads.
            angles: Radians per feature pair.

        Returns:
            Rotated queries and keys.
        """
        heads, c, s, qt, kt = Rotation._join(q, k, angles)
        return Rotation._restore(qt, kt, Rotation._swap(heads, c, s))


class JoinedRoll(Rotation):
    r"""Use a circular shift to exchange rotary feature pairs.

    Each feature needs its partner's value to compute the sine term.
    Suppose the first $2n$ features of a head rotate. In this part
    of the head, called $x$, each partner is exactly $n$ places away.
    The shift $P$ wraps around at the end. For example, shifting four
    features by two changes their order from 0, 1, 2, 3 to 2, 3, 0, 1.

    $$
    (Px)_i=x_{(i+n)\bmod 2n},\qquad
    y=x\odot[c,c]+Px\odot[-s,s]
    $$

    Here $c$ and $s$ contain the cosines and sines of the $n$ angles.
    Brackets join vectors end to end, and $\odot$ multiplies matching
    entries. This FlexTape joins the query and key heads so one shift
    supplies all their partners. JAX may need extra memory for the
    shifted values. Features beyond the first $2n$ stay in place.

    References:
        [Liger Kernel, RoPE](https://arxiv.org/pdf/2410.10989#page=5) motivates
        processing both groups together. The circular shift implements the
        pairing in theseus.model.layers.rope.RotaryPosEncoding.apply_rotary.
    """

    @staticmethod
    def run(q: Array, k: Array, angles: Array) -> Heads:
        """Shift the features being rotated by half their length.

        Args:
            q: Query heads.
            k: Key heads.
            angles: Radians per feature pair.

        Returns:
            Rotated queries and keys.
        """
        heads, c, s, qt, kt = Rotation._join(q, k, angles)
        cross = jnp.roll(heads, angles.shape[-1], axis=-1)
        rotated = heads * jnp.concatenate((c, c), -1) + cross * jnp.concatenate(
            (-s, s), -1
        )
        return Rotation._restore(qt, kt, rotated)


class JoinedHalves(Rotation):
    r"""Split the two halves once for both queries and keys.

    A rotary embedding normally splits each query head into two halves,
    rotates matching features, then repeats those steps for the keys.
    This FlexTape first joins the query and key heads $Q$ and $K$. It
    includes only the features that rotate. A single split now gives
    the two halves $U$ and $V$ for every head.

    $$
    [U,V]=\operatorname{concat}_{\text{heads}}(Q,K),\qquad
    Y=[U\odot C-V\odot S,\ V\odot C+U\odot S]
    $$

    The arrays $C$ and $S$ contain the cosines and sines of the shared
    angles. The symbol $\odot$ multiplies matching entries, and brackets
    put the halves back together. JAX can use the same two expressions
    for every head. The rule then separates $Y$ into queries and keys.
    If normalization converts float32 to bfloat16 just before rotation,
    joining the heads can change where the GPU rounds the result.

    References:
        [Liger Kernel, RoPE](https://arxiv.org/pdf/2410.10989#page=5) describes
        processing both head groups together with this half-width pairing.
    """

    @staticmethod
    def run(q: Array, k: Array, angles: Array) -> Heads:
        """Compute both coordinates from the original feature halves.

        Args:
            q: Query heads.
            k: Key heads.
            angles: Radians per feature pair.

        Returns:
            Rotated queries and keys.
        """
        heads, c, s, qt, kt = Rotation._join(q, k, angles)
        left, right = jnp.split(heads, 2, axis=-1)
        rotated = jnp.concatenate((left * c - right * s, right * c + left * s), -1)
        return Rotation._restore(qt, kt, rotated)


class JoinedComplex(Rotation):
    r"""Treat each pair as a complex number and multiply by cos(a) + i sin(a).

    The usual formula needs two expressions for each feature pair.
    This FlexTape joins query and key heads and treats the features
    $u$ and $v$ as the real and imaginary parts of one number. Multiplying
    by a complex number of length one rotates that pair by angle $a$.
    Here $i$ is the imaginary unit.

    $$
    z=(u+iv)(\cos a+i\sin a),\qquad
    (u',v')=(\operatorname{Re}z,\operatorname{Im}z)
    $$

    The real and imaginary parts of $z$ give both output features.
    Packing the pairs and unpacking the results can cost more than
    the single expression saves. Complex multiplication can also use
    higher precision and round later. For gradients, JAX differentiates
    the original real-valued formula to keep its rounding behavior.

    References:
        [RoFormer, §3.2](https://arxiv.org/pdf/2104.09864) derives the complex product.
        [Liger Kernel, RoPE](https://arxiv.org/pdf/2410.10989#page=5) motivates
        processing queries and keys together.
    """

    @staticmethod
    @jax.custom_jvp
    def run(q: Array, k: Array, angles: Array) -> Heads:
        """Rotate all heads together and preserve the original derivative.

        Args:
            q: Query heads.
            k: Key heads.
            angles: Radians per feature pair.

        Returns:
            Rotated queries and keys.
        """
        heads, c, s, qt, kt = Rotation._join(q, k, angles)
        left, right = jnp.split(heads, 2, axis=-1)
        dtype = jnp.result_type(heads, c, jnp.float32)
        value = jax.lax.complex(left.astype(dtype), right.astype(dtype))
        phase = jax.lax.complex(c.astype(dtype), s.astype(dtype))
        result = value * phase
        rotated = jnp.concatenate((result.real, result.imag), -1).astype(
            jnp.result_type(q, c)
        )
        return Rotation._restore(qt, kt, rotated)

    @staticmethod
    def _jvp(
        args: tuple[Array, ...], tangents: tuple[Array, ...]
    ) -> tuple[Heads, Heads]:
        """Use the real expression's product rounding for all three derivatives."""
        return JoinedComplex.run(*args), jax.jvp(JoinedComplex.match, args, tangents)[1]


JoinedComplex.run.defjvp(JoinedComplex._jvp)
