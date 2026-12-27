"""Reconstruct causal depthwise convolution windows during backpropagation.

Both rules save the original input and weights instead of the expanded
windows. They require reverse-mode differentiation.
"""

from typing import Any
import jax
import jax.numpy as jnp
from jax import Array
from theseus.model.flextape import FlexTape


class ReplayWindows(FlexTape):
    r"""Rebuild the windows and ask JAX for the original convolution gradient.

    Each channel $c$ has a filter with $m$ weights $w_{c,i}$. To produce the output at
    time $t$, the filter reads $m$ consecutive samples from the input history $x$.
    Neighboring windows overlap, so saving every window can store each sample many times.

    $$
    y_{t,c}=\sum_{i=0}^{m-1}x_{t+i,c}\,w_{c,i}.
    $$

    This FlexTape saves the history and filter weights. During the backward pass, JAX
    slices the history again to rebuild the windows and compute the usual convolution
    gradients. Repeating the slices reduces how much data the forward pass must keep.

    References:
        ``GatedDeltaProjector.input`` stacks overlapping windows and applies the channel
        filters.
    """

    @staticmethod
    def _windows(history: Array, size: int) -> Array:
        """Stack all shifted views of the history in chronological order."""
        length = history.shape[1] - size + 1
        return jnp.stack([history[:, i : i + length] for i in range(size)], axis=-1)

    @staticmethod
    def _convolve(history: Array, weight: Array) -> Array:
        """Mix a separate history for each channel."""
        return jnp.einsum(
            "btck,ck->btc", ReplayWindows._windows(history, weight.shape[-1]), weight
        )

    @staticmethod
    def _save(history: Array, weight: Array) -> tuple[Array, tuple[Array, Array]]:
        """Retain the original arrays for the reverse pass."""
        return ReplayWindows._convolve(history, weight), (history, weight)

    @classmethod
    def match_inputs(cls, producers: Any) -> Any:
        """Derive the history length and kernel width from the window product.

        Args:
            producers: Operations defining each value in the program.

        Yields:
            History and weight types for each channelwise window product.
        """
        for eq in producers.values():
            if eq.primitive is not jax.lax.dot_general_p:
                continue
            weight, x = (v.aval for v in eq.invars)
            if x.ndim != 4 or weight.shape != x.shape[-2:] or weight.dtype != x.dtype:
                continue
            b, t, c, size = x.shape
            if size and eq.params["dimension_numbers"] == (((1,), (3,)), ((0,), (2,))):
                yield x.update(shape=(b, t + size - 1, c)), weight

    @staticmethod
    def match(history: Array, weight: Array) -> Array:
        """Find the overlapping slices and their weighted sum.

        Args:
            history: Input with preceding tokens, shaped [batch, time, channels].
            weight: One filter per channel, shaped [channels, width].

        Returns:
            The filtered channels at every complete window.
        """
        return ReplayWindows._convolve(history, weight)

    @staticmethod
    @jax.custom_vjp
    def run(history: Array, weight: Array) -> Array:
        """Save the original history and filters during the forward pass.

        Args:
            history: Input tokens including the preceding context.
            weight: One filter per channel.

        Returns:
            The original weighted sum for each window.
        """
        return ReplayWindows._convolve(history, weight)

    @staticmethod
    def _backward(saved: tuple[Array, Array], dy: Array) -> Any:
        """Rebuild the overlapping windows before applying their transpose."""
        return jax.vjp(ReplayWindows._convolve, *saved)[1](dy)


ReplayWindows.run.defvjp(ReplayWindows._save, ReplayWindows._backward)


class ShiftedWindows(ReplayWindows):
    r"""Shift the gradient for each filter coefficient directly into the history.

    An input sample at time $s$ appears at offset $i$ in the window starting at $s-i$.
    Each such window contributes to the gradient of that sample. A bar denotes a loss
    gradient, and $w_{c,i}$ is the filter weight for channel $c$ at that offset.

    $$
    y_{t,c}=\sum_i x_{t+i,c} w_{c,i},\qquad
    \bar x_{s,c}=\sum_i w_{c,i}\,\bar y_{s-i,c}.
    $$

    This FlexTape multiplies each output gradient by the corresponding weight, shifts it
    by $i$ positions and fills the gaps with zeros. Adding the shifted arrays avoids
    storing a gradient for every window. The weight gradient still requires the windows,
    and the new sum can round differently.

    References:
        ``GatedDeltaProjector.input`` stacks overlapping windows and applies the channel
        filters.
    """

    @staticmethod
    @jax.custom_vjp
    def run(history: Array, weight: Array) -> Array:
        """Save the original history and filters during the forward pass.

        Args:
            history: Input tokens including the preceding context.
            weight: One filter per channel.

        Returns:
            The original weighted sum for each window.
        """
        return ReplayWindows._convolve(history, weight)

    @staticmethod
    def _backward(saved: tuple[Array, Array], dy: Array) -> tuple[Array, Array]:
        """Place each contribution at the offset that produced its input."""
        history, weight = saved
        size = weight.shape[-1]
        pieces = [
            jnp.pad(dy * weight[:, i], ((0, 0), (i, size - 1 - i), (0, 0)))
            for i in reversed(range(size))
        ]
        dx = sum(pieces[1:], pieces[0])
        dw = jnp.einsum(
            "cbt,btck->ck", dy.transpose(2, 0, 1), ReplayWindows._windows(history, size)
        )
        return dx, dw


ShiftedWindows.run.defvjp(ReplayWindows._save, ShiftedWindows._backward)
