"""Combine consecutive independent 10% dropout masks without resampling."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from theseus.model.flextape import FlexTape

from .attention_order import Graph, Inputs, ScoreRows


class JointDropout(FlexTape):
    r"""Retain one decision for two consecutive dropout operations.

    Each dropout step sets some features to zero and divides the rest
    by the probability of keeping them. Each step independently keeps
    a feature $x$ with probability $p=0.9$. The masks $a$ and $b$ record
    those decisions. For a mask $m$, one step computes $D_m(x)$.

    $$
    D_m(x)=\operatorname{where}(m,x/p,0),\qquad
    D_b(D_a(x))=D_{a\land b}(x)/p
    $$

    A feature reaches the output only if both masks keep it. This
    FlexTape combines the two decisions before choosing between the
    feature and zero. The backward pass then needs only one mask.
    Both divisions remain, but the compiler may combine them and
    change how the result rounds at low precision.

    References:
        ``theseus.model.layers.mlp.NeoXMLP`` applies the first dropout.
        ``theseus.model.block.gpt_neox.GPTNeoXDecoderBlock`` applies the second.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Consider pairs of masks with the same shape as their features.

        Args:
            producers: The JAX operations in the function.

        Yields:
            The feature array and two boolean masks.
        """
        for eq in producers.values():
            if eq.primitive is jax.lax.select_n_p and len(eq.invars) == 3:
                mask, _, x = (v.aval for v in eq.invars)
                if isinstance(x, jax.core.ShapedArray) and jnp.issubdtype(
                    x.dtype, jnp.floating
                ):
                    yield x, mask, mask

    @staticmethod
    def match(x: Array, a: Array, b: Array) -> Array:
        """Apply independent ten percent dropout twice.

        Args:
            x: Input features.
            a: First keep mask.
            b: Second keep mask.

        Returns:
            The features after applying both dropout masks.
        """
        first = jax.lax.select(a, x / 0.9, jnp.zeros_like(x))
        return jax.lax.select(b, first / 0.9, jnp.zeros_like(first))

    @staticmethod
    def run(x: Array, a: Array, b: Array) -> Array:
        """Combine the decisions and retain both divisions.

        Args:
            x: Input features.
            a: First keep mask.
            b: Second keep mask.

        Returns:
            The features after applying both dropout masks.
        """
        return jax.lax.select(a & b, x / 0.9, jnp.zeros_like(x)) / 0.9


class RepeatJointDropout(JointDropout):
    r"""Share the dropout decision while preserving both selections.

    Two consecutive dropout steps each keep a feature $x$ with
    probability $p=0.9$. The backward pass normally needs the two
    masks $a$ and $b$ to tell which features survived. A single mask
    $m$ records whether both steps kept the feature.

    $$
    m=a\land b,\qquad u=\operatorname{where}(m,x/p,0),\qquad
    y=\operatorname{where}(m,u/p,0)
    $$

    This rule uses $m$ twice. The choice between zero and the scaled
    feature separates the two divisions. That helps preserve the
    rounding of $u$ before the second division produces $y$. The backward pass can reuse one mask
    without changing either random draw.

    References:
        ``theseus.model.layers.mlp.NeoXMLP`` and
        ``theseus.model.block.gpt_neox.GPTNeoXDecoderBlock`` supply
        the two consecutive dropout operations.
    """

    @staticmethod
    def run(x: Array, a: Array, b: Array) -> Array:
        """Use the same mask after each division.

        Args:
            x: Input features.
            a: First keep mask.
            b: Second keep mask.

        Returns:
            The features after applying both dropout masks.
        """
        mask = a & b
        first = jax.lax.select(mask, x / 0.9, jnp.zeros_like(x))
        return jax.lax.select(mask, first / 0.9, jnp.zeros_like(x))


class MantissaGate(FlexTape):
    r"""Choose the same dropout mask using integer comparisons.

    To decide whether to keep a feature, JAX draws an unsigned 32-bit
    integer $b$. It uses the top 23 bits to build a uniform float32
    value $u$, then checks whether $u$ falls below the keep probability
    $p$, which is 0.9 rounded to float32.

    $$
    u=\frac{\lfloor b/2^9\rfloor}{2^{23}},\qquad
    u<p\iff b<2^9\left\lceil p\,2^{23}\right\rceil
    $$

    Dropout only needs the answer to that comparison. This FlexTape
    computes the integer threshold once and compares each original
    draw directly against it. That skips the conversion to float32
    and keeps the same features for the same key. The threshold
    depends on how JAX's default float32 sampler uses those 23 bits.

    References:
        ``jax._src.random.core._uniform`` builds the float32 samples.
        ``jax._src.random.core._bernoulli`` applies the threshold.
    """

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Require the float32 random draw used by the default Bernoulli sampler.

        Args:
            producers: The JAX operations in the function.

        Yields:
            The feature array and a scalar random key.
        """
        if jax.config.values["jax_enable_x64"]:
            return
        for key in ScoreRows.arrays(producers, 0):
            if not jnp.issubdtype(key.dtype, jax.dtypes.prng_key):
                continue
            for eq in producers.values():
                if eq.primitive is jax.lax.select_n_p and len(eq.invars) == 3:
                    x = eq.invars[-1].aval
                    if isinstance(x, jax.core.ShapedArray) and jnp.issubdtype(
                        x.dtype, jnp.floating
                    ):
                        yield x, key

    @staticmethod
    def match(x: Array, key: Array) -> Array:
        """Apply ten percent dropout with the default Bernoulli draw.

        Args:
            x: Input features.
            key: Random key for this dropout operation.

        Returns:
            The same scaled features for the same key.
        """
        return jax.lax.select(
            jax.random.bernoulli(key, 0.9, x.shape), x / 0.9, jnp.zeros_like(x)
        )

    @staticmethod
    def run(x: Array, key: Array) -> Array:
        """Compare the random bits directly with the float32 threshold.

        Args:
            x: Input features.
            key: Random key for this dropout operation.

        Returns:
            The same scaled features for the same key.
        """
        # JAX forms each float32 uniform from the high 23 random bits.
        limit = math.ceil(float(np.float32(0.9)) * 2**23) << 9
        keep = jax.random.bits(key, x.shape, dtype=jnp.uint32) < jnp.uint32(limit)
        return jax.lax.select(keep, x / 0.9, jnp.zeros_like(x))
