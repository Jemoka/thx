"""Rotate adjacent residual features by a learned angle per pair."""

import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape
from .rope import Graph, Inputs, Rotation


class Hint(FlexTape):
    r"""Find the learned rotation of consecutive features in a residual stream.

    When the model uses a block more than once, it can learn a different
    rotation for each pass through that block. Every token on that pass
    uses the same angle $\theta$ for a given pair of neighboring features
    $u$ and $v$. The rotation produces the pair $u'$ and $v'$.

    $$
    (u',v')=(u\cos\theta-v\sin\theta,\ u\sin\theta+v\cos\theta).
    $$

    When the code reads the two features separately, JAX may produce
    two gradient arrays in the backward pass. One has zeros at every
    even position and the other at every odd position. JAX adds them
    to recover the gradient of the input. Keeping pairs together
    can avoid those zero entries and the addition.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Find an angle vector with one entry per pair of features.

        Args:
            producers: Operations in the function being rewritten.

        Yields:
            An array and a vector with one angle per feature pair.
        """
        types = Rotation._arrays(producers)
        for x in types:
            if not x.ndim or not jnp.issubdtype(x.dtype, jnp.floating):
                continue
            for a in types:
                if (
                    a.ndim == 1
                    and a.shape[0] * 2 == x.shape[-1]
                    and jnp.issubdtype(a.dtype, jnp.floating)
                ):
                    yield x, a

    @staticmethod
    def match(x: Array, angles: Array) -> Array:
        """Find a rotation of each pair of adjacent features.

        Args:
            x: Features on the last axis.
            angles: One angle in radians per pair.

        Returns:
            The rotated features in their original order.
        """
        pairs = x.reshape(*x.shape[:-1], angles.size, 2)
        left, right = pairs[..., 0], pairs[..., 1]
        c, s = jnp.cos(angles), jnp.sin(angles)
        return jnp.stack((c * left - s * right, s * left + c * right), axis=-1).reshape(
            x.shape
        )

    @staticmethod
    def _products(x: Array, angles: Array, repeat: bool = True) -> tuple[Array, Array]:
        """Multiply each pair by cosine and its reversed pair by signed sine."""
        pairs = x.reshape(*x.shape[:-1], angles.size, 2)
        c, s = jnp.cos(angles), jnp.sin(angles)
        direct = jnp.stack((c, c), -1) if repeat else c[..., None]
        return direct * pairs, jnp.stack((-s, s), -1) * jax.lax.rev(
            pairs, (pairs.ndim - 1,)
        )


class OrderedHint(Hint):
    r"""Multiply both columns of each two-dimensional rotation separately.

    Each feature of a pair contributes to both outputs. For a learned
    angle $\theta$, the first column below shows how much $u$ contributes
    to each output. The second shows how much $v$ contributes.

    $$
    \begin{pmatrix}u'\\v'\end{pmatrix}=u\begin{pmatrix}\cos\theta\\\sin\theta\end{pmatrix}
    +v\begin{pmatrix}-\sin\theta\\\cos\theta\end{pmatrix}
    $$

    The usual code reads $u$ and $v$ with two separate slices. This
    FlexTape separates the pair in one operation. JAX can then put the
    gradients back side by side without filling two arrays with zeros
    and adding them. The two columns may still need temporary storage.

    References:
        ``Hint.match`` computes the same rotation one coordinate at a time.
    """

    @staticmethod
    def run(x: Array, angles: Array) -> Array:
        """Add the two column contributions for each pair.

        Args:
            x: Features on the last axis.
            angles: Radians per pair.

        Returns:
            Rotated features.
        """
        left, right = jnp.unstack(x.reshape(*x.shape[:-1], angles.size, 2), axis=-1)
        c, s = jnp.cos(angles), jnp.sin(angles)
        return (
            left[..., None] * jnp.stack((c, s), -1)
            + right[..., None] * jnp.stack((-s, c), -1)
        ).reshape(x.shape)


class StackedHint(Hint):
    r"""Repeat cosine to keep the coordinate gradients separate when summing over tokens.

    Both features $u$ and $v$ in a pair use the cosine $c$ of their
    learned angle. Their sine terms use the same sine $s$ with opposite
    signs. This FlexTape swaps the pair for the sine terms and places
    two copies of $c$ side by side. The symbol $\odot$ multiplies
    matching entries.

    $$
    (u',v')=(u,v)\odot(c,c)+(v,u)\odot(-s,s)
    $$

    Why make two copies? The angle is shared across tokens. With
    separate copies, JAX can sum each coordinate's contribution to the
    cosine gradient across tokens before adding the two totals. A single
    shared cosine can make JAX add the two contributions at each token
    first. Those orders can give different answers in low precision.

    References:
        ``Hint.match`` defines the rotation. ``Hint._products`` stacks the two
        cosine factors before multiplying.
    """

    @staticmethod
    def run(x: Array, angles: Array) -> Array:
        """Rotate the two coordinates together using repeated cosines.

        Args:
            x: Features on the last axis.
            angles: Radians per pair.

        Returns:
            Rotated features.
        """
        direct, cross = Hint._products(x, angles)
        return (direct + cross).reshape(x.shape)


class RoundedHint(Hint):
    r"""Round both products to their own precision before adding them.

    To rotate neighboring features $u$ and $v$ by their learned angle
    $\theta$, this FlexTape exchanges the pair for the sine term.
    Each coordinate is a sum of two products. The function $\rho$
    rounds each product to the precision of its data type.

    $$
    (u',v')=\rho\big((u,v)\cos\theta\big)
    +\rho\big((-v,u)\sin\theta\big)
    $$

    A GPU can combine a multiplication and an addition, then round
    just once. This rule asks JAX to round before adding, as if it
    had stored each product separately. If the original calculation
    rounded only once, the last digits of the result can change.

    References:
        ``Hint.match`` defines the rotation. ``jax.lax.reduce_precision``
        controls rounding of the two products.
    """

    @staticmethod
    def run(x: Array, angles: Array) -> Array:
        """Keep the rounding explicit when the compiler combines operations.

        Args:
            x: Features on the last axis.
            angles: Radians per pair.

        Returns:
            Rotated features.
        """
        direct, cross = Hint._products(x, angles)
        fmt = jnp.finfo(direct.dtype)  # type: ignore[no-untyped-call]
        return (
            jax.lax.reduce_precision(direct, fmt.nexp, fmt.nmant)
            + jax.lax.reduce_precision(cross, fmt.nexp, fmt.nmant)
        ).reshape(x.shape)


class FlipHint(Hint):
    r"""Broadcast cosine across each pair and use the original derivative.

    This FlexTape uses one cosine for both neighboring features $u$
    and $v$. Exchanging the features gives both sine terms without
    reading the two coordinates separately. The learned angle
    $\theta$ is shared across tokens.

    $$
    (u',v')=\cos\theta\,(u,v)+\sin\theta\,(-v,u)
    $$

    Sharing the cosine avoids making a copy for each coordinate.
    It can also change the order in which JAX adds contributions to
    the angle gradient. This rule asks JAX to differentiate the original
    two-coordinate formula, so the gradient keeps its original summation
    order. The forward pass can still round differently.

    References:
        The derivative comes directly from ``jax.jvp`` applied to ``Hint.match``.
    """

    @staticmethod
    @jax.custom_jvp
    def run(x: Array, angles: Array) -> Array:
        """Flip each pair to form its sine term.

        Args:
            x: Features on the last axis.
            angles: Radians per pair.

        Returns:
            Rotated features.
        """
        direct, cross = Hint._products(x, angles, repeat=False)
        return (direct + cross).reshape(x.shape)

    @staticmethod
    def _jvp(
        args: tuple[Array, Array], tangents: tuple[Array, Array]
    ) -> tuple[Array, Array]:
        """Sum the two coordinates separately in the derivative of each angle."""
        return FlipHint.run(*args), jax.jvp(FlipHint.match, args, tangents)[1]


FlipHint.run.defjvp(FlipHint._jvp)
