"""Save fewer intermediate arrays in the projected delta channels.

These rules use custom reverse passes. They do not support forward-mode AD.
"""

import jax
from theseus.registry import flextape
import jax.numpy as jnp
from jax import Array

from theseus.model.flextape import FlexTape


@flextape("qwen_projection_slices")
class ProjectionSlices(FlexTape):
    r"""Join three disjoint feature gradients without padding each to full width.

    The projection $x$ stores queries $q$, keys $k$ and values $v$ side by side. When JAX
    differentiates the three slices separately, it can pad each gradient to the full width
    of $x$ with zeros and add the three arrays. A bar denotes a loss gradient.

    $$
    x=[q\ k\ v],\qquad \bar x=[\bar q\ \bar k\ \bar v].
    $$

    Each feature belongs to exactly one slice. This FlexTape joins the three gradients in
    their original order, avoiding the padding and addition. Its custom backward pass does
    not support forward-mode differentiation.

    References:
        ``GatedDeltaProjector.input`` slices the projected channels before reshaping the heads.
    """

    @staticmethod
    def match(x: Array) -> tuple[Array, Array, Array]:
        """Find three slices that cover the final axis.

        Args:
            x: A projection with three contiguous channel groups.

        Returns:
            The first two thirds and the remaining channels separately.
        """
        if not x.ndim:
            raise ValueError("A projection needs a feature axis")
        width = x.shape[-1] // 3
        return x[..., :width], x[..., width : 2 * width], x[..., 2 * width :]

    @staticmethod
    @jax.custom_vjp
    def run(x: Array) -> tuple[Array, Array, Array]:
        """Slice in the original order and concatenate in reverse mode.

        Args:
            x: Packed projection.

        Returns:
            The three feature groups.
        """
        return ProjectionSlices.match(x)

    @staticmethod
    def _backward(_: None, dy: tuple[Array, Array, Array]) -> tuple[Array]:
        """Every channel receives exactly one gradient."""
        return (jnp.concatenate(dy, axis=-1),)


ProjectionSlices.run.defvjp(
    lambda x: (ProjectionSlices.match(x), None), ProjectionSlices._backward
)


class ReplaySiLU(FlexTape):
    r"""Save the SiLU input and recompute the sigmoid and its derivative.

    SiLU multiplies each input $x$ by its sigmoid $p$. To compute the derivative later,
    JAX can keep both $p$ and its slope $p(1-p)$ in memory alongside $x$. Each array is as
    large as the input.

    $$
    p=\frac{1}{1+e^{-x}},\qquad y=xp,\qquad
    \frac{dy}{dx}=p+xp(1-p).
    $$

    This FlexTape saves only $x$. The backward pass computes the sigmoid and its slope
    again, trading arithmetic for memory. For BF16 inputs, it rounds both quantities to
    BF16 as it would when saving them.

    References:
        ``jax.nn.silu`` defines the activation. ``GatedDeltaProjector.input`` applies it before
        splitting the projected channels.
    """

    @staticmethod
    def match(x: Array) -> Array:
        """Recognize the standard SiLU activation.

        Args:
            x: Activation input.

        Returns:
            Each element multiplied by its sigmoid.
        """
        return jax.nn.silu(x)

    @staticmethod
    @jax.custom_vjp
    def run(x: Array) -> Array:
        """Keep only x for the derivative of x times sigmoid(x).

        Args:
            x: Activation input.

        Returns:
            SiLU applied elementwise.
        """
        return jax.nn.silu(x)

    @staticmethod
    def _backward(x: Array, dy: Array) -> tuple[Array]:
        """Round both sigmoid terms as if stored in their original precision."""
        p = jax.nn.sigmoid(x)
        slope = p * (1 - p)
        if x.dtype == jnp.bfloat16:
            p = jax.lax.reduce_precision(p, 8, 7)
            slope = jax.lax.reduce_precision(slope, 8, 7)
        return (dy * p + (x * dy) * slope,)


ReplaySiLU.run.defvjp(lambda x: (jax.nn.silu(x), x), ReplaySiLU._backward)
