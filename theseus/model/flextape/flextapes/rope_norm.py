"""Choose what to save when normalizing the heads before a rotary embedding.

Joining heads can change when a GPU rounds normalized values to bfloat16.
Check the model's outputs and gradients before enabling these rules.
"""

import jax
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape
from theseus.model.layers.rmsnorm import rms
from .rope import Graph, Heads, Inputs, Rotation


class HeadNorm(FlexTape):
    r"""Limit the rule to the two normalized inputs of one rotary embedding.

    Before rotating pairs, the model puts features in a head on a
    common scale. For a query or key head $x$ with $d$ features,
    $r(x)$ is the reciprocal of its root mean square. The model
    multiplies each normalized feature by its own learned gain in
    $w$. The symbol $\odot$ pairs each feature with its gain.

    $$
    r(x)=\left(\frac{1}{d}\sum_{i=1}^{d}x_i^2+10^{-6}\right)^{-1/2},
    \qquad y=R_\theta\big(\operatorname{cast}_x(r(x)\,x\odot w)\big)
    $$

    The model computes the normalization in float32, converts the
    result back to the precision of $x$, then applies the rotation
    $R_\theta$. This rule looks for query and key heads that share
    the angles $\theta$. Only the normalizations that feed those
    rotations are eligible for replacement.

    References:
        theseus.model.layers.rmsnorm.RMSNorm defines the learned scaling.
        [NVIDIA and Sarvam AI](https://developer.nvidia.com/blog/?p=112699)
        describe the memory traffic between normalization and rotation.
    """

    @staticmethod
    def _scale(x: Array, w: Array) -> Array:
        """Apply one learned gain per feature after normalizing in float32."""
        return (rms(x.astype(jnp.float32), 1e-6) * w.astype(jnp.float32)).astype(
            x.dtype
        )

    @staticmethod
    def _together(q: Array, k: Array, wq: Array, wk: Array) -> Heads:
        """Normalize all heads together but apply query and key gains separately."""
        unit = rms(jnp.concatenate((q, k), axis=2).astype(jnp.float32), 1e-6)
        a, b = jnp.split(unit, [q.shape[2]], axis=2)
        return (a * wq.astype(jnp.float32)).astype(q.dtype), (
            b * wk.astype(jnp.float32)
        ).astype(k.dtype)

    @classmethod
    def match_inputs(cls, producers: Graph) -> Inputs:
        """Avoid tracing every possible combination of five input arrays.

        Args:
            producers: Operations in the function being rewritten.

        Yields:
            Compatible query and key heads, their gain vectors and shared angles.
        """
        vectors = [
            w
            for w in Rotation._arrays(producers)
            if w.ndim == 1 and jnp.issubdtype(w.dtype, jnp.floating)
        ]
        for q, k, angles in Rotation.match_inputs(producers):
            gains = [w for w in vectors if w.shape[0] == q.shape[-1]]
            for wq in gains:
                for wk in gains:
                    yield q, k, wq, wk, angles

    @staticmethod
    def match(q: Array, k: Array, wq: Array, wk: Array, angles: Array) -> Heads:
        """Find two learned RMS normalizations followed by the same rotation.

        Args:
            q: Query heads shaped [batch, tokens, heads, features].
            k: Key heads, possibly with fewer heads than q.
            wq: One gain per query feature.
            wk: One gain per key feature.
            angles: Radians per token and feature pair.

        Returns:
            Normalized and rotated queries and keys.
        """
        return Rotation.match(HeadNorm._scale(q, wq), HeadNorm._scale(k, wk), angles)


class ReplayHeadNorm(HeadNorm):
    r"""Recompute each head's normalization separately in the backward pass.

    JAX can keep a float32 copy of every normalized feature until
    the backward pass. For query head $q$ and key head $k$, the
    normalization $N$ averages squares across the features of each
    head. The symbol $\odot$ multiplies each feature by its learned
    gain from $u$ or $v$.

    $$
    N(x,w)=\frac{x\odot w}{\sqrt{\operatorname{mean}(x^2)+10^{-6}}},
    \qquad (q',k')=(N(q,u),N(k,v))
    $$

    This FlexTape tells JAX to save the inputs and gains for each
    normalization separately. The forward pass still converts the
    results back to the input precision before rotation. When the
    backward pass needs the float32 values, JAX computes them again.
    That costs a second pass over the features but saves memory
    between the two passes.

    References:
        theseus.model.layers.rmsnorm.RMSNorm defines the normalization.
        [JAX checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        explains how recomputation changes which arrays JAX saves.
    """

    @staticmethod
    def run(q: Array, k: Array, wq: Array, wk: Array, angles: Array) -> Heads:
        """Let JAX recompute the two normalizations when gradients arrive.

        Args:
            q: Query heads.
            k: Key heads.
            wq: Query gains.
            wk: Key gains.
            angles: Radians per feature pair.

        Returns:
            Normalized and rotated queries and keys.
        """
        replay = jax.checkpoint(HeadNorm._scale, prevent_cse=False)
        return Rotation.match(replay(q, wq), replay(k, wk), angles)


class RetainHeadNorm(HeadNorm):
    r"""Save the inverse RMS instead of a full normalized tensor for reverse mode.

    To calculate the gradient of a learned gain $w$, JAX needs the
    normalized features $y$. Keeping all of $y$ in float32 can be
    expensive. This FlexTape keeps the original head $x$, its gains
    and one extra number per token and head, the inverse root mean
    square $r$.

    The mean below runs over features. The symbol $\odot$ multiplies
    corresponding entries. Here $g$ is the gradient of the loss $L$
    with respect to the product of $y$ and $w$. Multiplying $g$ by
    the gains and $r$ gives $z$.

    $$
    \begin{aligned}
    r&=(\operatorname{mean}(x^2)+10^{-6})^{-1/2}, & y&=r x,\\
    z&=r(g\odot w), & \nabla_x L&=z-y\,\operatorname{mean}(y\odot z).
    \end{aligned}
    $$

    The backward pass recovers $y$ with one multiplication per feature.
    It uses $y$ both in the input gradient above and in the gain gradient,
    which sums products of $y$ and $g$ over batches, tokens and heads.
    Saving $r$ avoids averaging the squares again. The custom backward
    pass does not support forward-mode differentiation.

    References:
        theseus.model.layers.rmsnorm.rms defines the normalized derivative.
        [Liger Kernel, RMSNorm](https://arxiv.org/pdf/2410.10989) describes
        saving the inverse RMS for the backward pass.
    """

    @staticmethod
    def run(q: Array, k: Array, wq: Array, wk: Array, angles: Array) -> Heads:
        """Save one normalization factor per head before rotating.

        Args:
            q: Query heads.
            k: Key heads.
            wq: Query gains.
            wk: Key gains.
            angles: Radians per feature pair.

        Returns:
            Normalized and rotated queries and keys.
        """
        retain = RetainHeadNorm._retain
        return Rotation.match(retain(q, wq), retain(k, wk), angles)

    @staticmethod
    @jax.custom_vjp
    def _retain(x: Array, w: Array) -> Array:
        """Apply the learned normalization before saving its scale for reverse mode."""
        return HeadNorm._scale(x, w)

    @staticmethod
    def _forward(x: Array, w: Array) -> tuple[Array, tuple[Array, Array, Array]]:
        """Store the original input, gain and a single inverse RMS per head."""
        wide = x.astype(jnp.float32)
        r = jax.lax.rsqrt(jnp.mean(wide**2, axis=-1, keepdims=True) + 1e-6)
        return (wide * r * w.astype(jnp.float32)).astype(x.dtype), (x, w, r)

    @staticmethod
    def _backward(saved: tuple[Array, Array, Array], g: Array) -> Heads:
        """Recover the normalized features for the input and gain derivatives."""
        x, w, r = saved
        y = x.astype(jnp.float32) * r
        dy = g.astype(jnp.float32)
        z = dy * w.astype(jnp.float32) * r
        dx = z - y * jnp.mean(y * z, axis=-1, keepdims=True)
        dw = jnp.sum(y * dy, axis=(0, 1, 2))
        return dx.astype(x.dtype), dw.astype(w.dtype)


RetainHeadNorm._retain.defvjp(RetainHeadNorm._forward, RetainHeadNorm._backward)


class JointHeadNorm(HeadNorm):
    r"""Normalize queries and keys in one operation.

    The usual code normalizes queries and keys in two calls. This
    FlexTape puts the query heads $Q$ and key heads $K$ into one
    array $X$. For each token, row $h$ holds the $d$ features of
    one head. Feature $i$ uses the root mean square of its own row.

    $$
    X=\operatorname{concat}_{\text{heads}}(Q,K),\qquad
    Y_{hi}=\frac{X_{hi}}{\sqrt{d^{-1}\sum_{j=1}^{d}X_{hj}^2+10^{-6}}}
    $$

    JAX can normalize all the rows in one operation without mixing
    values from different heads. The rule separates the normalized
    rows $Y$ so that queries and keys can use different learned gains.
    It then restores the input precision and rotates the pairs.
    Joining low-precision heads can change where the GPU rounds the result.

    References:
        [NVIDIA and Sarvam AI](https://developer.nvidia.com/blog/?p=112699)
        discuss fusing query and key normalization with rotation for inference.
        Here JAX receives a shared normalization expression.
    """

    @staticmethod
    def run(q: Array, k: Array, wq: Array, wk: Array, angles: Array) -> Heads:
        """Normalize both groups together, then apply their gains separately.

        Args:
            q: Query heads.
            k: Key heads.
            wq: Query gains.
            wk: Key gains.
            angles: Radians per feature pair.

        Returns:
            Normalized and rotated queries and keys.
        """
        return Rotation.match(*HeadNorm._together(q, k, wq, wk), angles)


class ReplayJointHeadNorm(HeadNorm):
    r"""Recompute the joint normalization in the backward pass.

    JAX can retain two large float32 arrays while it waits for the
    gradients of the query and key normalizations. This FlexTape
    joins query heads $Q$ and key heads $K$ in one array $X$.
    Each row contains one head's features. The mean runs across
    that row. The normalized rows split back into queries $U$
    and keys $V$.

    $$
    X=\operatorname{concat}_{\text{heads}}(Q,K),\qquad
    (U,V)=\operatorname{split}_{\text{heads}}\left(
    \frac{X}{\sqrt{\operatorname{mean}_{\text{features}}(X^2)+10^{-6}}}\right)
    $$

    The rule applies the two sets of learned gains separately and
    restores the input precision before rotation. JAX saves the
    original heads and gains. It can release the float32 arrays
    because it repeats the whole calculation when gradients arrive.
    This can mean joining the heads a second time. The combined
    calculation can also change how the GPU rounds low-precision
    values before rotation.

    References:
        [NVIDIA and Sarvam AI](https://developer.nvidia.com/blog/?p=112699)
        motivate reducing intermediate writes before rotation.
        [JAX checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        describes recomputing intermediates in the backward pass.
    """

    @staticmethod
    def run(q: Array, k: Array, wq: Array, wk: Array, angles: Array) -> Heads:
        """Let JAX repeat the shared normalization in the backward pass.

        Args:
            q: Query heads.
            k: Key heads.
            wq: Query gains.
            wk: Key gains.
            angles: Radians per feature pair.

        Returns:
            Normalized and rotated queries and keys.
        """
        replay = jax.checkpoint(HeadNorm._together, prevent_cse=False)
        x, y = replay(q, k, wq, wk)
        return Rotation.match(x, y, angles)
