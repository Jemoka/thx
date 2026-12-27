"""Replay the gate of a SwiGLU layer when differentiating it."""

from collections.abc import Callable, Iterable, Mapping
from typing import Any
from functools import partial

import jax
import jax.numpy as jnp
from jax.extend import core

from theseus.model.flextape import FlexTape
from theseus.registry import flextape

Pair = tuple[jax.Array, jax.Array]


@flextape("replay_swiglu")
class ReplaySwiGLU(FlexTape):
    r"""Recompute the SiLU gate when backpropagating through SwiGLU.

    SwiGLU uses two projections of the same token. One supplies a value $u$
    for each feature. The other supplies $g$, which controls how much of $u$
    reaches the output $y$. The gate multiplies $g$ by its sigmoid $s$.

    $$
    s = \sigma(g), \qquad y = (g s) u
    $$

    JAX can keep the sigmoid, its slope and the gate output until the
    backward pass. Each takes as much space as $g$. This FlexTape saves only
    $g$ and $u$. It computes the sigmoid once more during the backward pass
    to recover all three arrays.

    A bar denotes the loss gradient with respect to that variable. The
    gradient with respect to the gate output is $t$.

    $$
    t = \bar y u, \qquad
    \bar g = t s + (t g)\,s(1-s), \qquad
    \bar u = \bar y (g s)
    $$

    For BF16 inputs, the rule rounds all three values to BF16 just as JAX
    would when writing them to memory.

    Warning:
        This rule supports reverse mode only. Use ``SwiGLUWithJVP``
        if you also need forward-mode differentiation.

    References:
        [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
        defines the SwiGLU activation.
        ``theseus.model.layers.mlp.QwenMLP`` applies it to two projections.
        [Activation checkpointing](https://pytorch.org/blog/activation-checkpointing-techniques/)
        explains why one might replay pointwise operations while keeping
        the results of matrix products.
    """

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Find products whose inputs each supply one value per feature.

        Args:
            producers: The operation that produced each result in the function.

        Returns:
            Equal shapes and floating-point types seen together in a multiply.
        """
        return dict.fromkeys(
            (x.aval, y.aval)
            for eq in producers.values()
            if eq.primitive.name == "mul"
            for x, y in [eq.invars]
            if x.aval == y.aval
            and isinstance(x.aval, jax.core.ShapedArray)
            and jnp.issubdtype(x.aval.dtype, jnp.floating)
        )

    @staticmethod
    def match(g: jax.Array, up: jax.Array) -> jax.Array:
        """Find a SiLU gate multiplied by the second projection.

        Args:
            g: Input to SiLU.
            up: The other projection, with the same shape and type.

        Returns:
            Each value in ``up`` multiplied by the corresponding gate.
        """
        return jax.nn.silu(g) * up

    @staticmethod
    @jax.custom_vjp
    def run(g: jax.Array, up: jax.Array) -> jax.Array:
        """Save only the two projections for the backward pass.

        Args:
            g: Input to SiLU.
            up: The second projection.

        Returns:
            ``silu(g) * up``. Direct forward-mode differentiation is unavailable.
        """
        return ReplaySwiGLU.match(g, up)

    @staticmethod
    def _gate(g: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Recreate the three arrays a checkpoint can save when differentiating SiLU."""
        s = jax.nn.sigmoid(g)
        values = g * s, s, s * (1 - s)
        if g.dtype != jnp.bfloat16:
            return values
        # Keep the rounding that occurs when the checkpoint writes a BF16 array.
        a, s, slope = values
        return (
            jax.lax.reduce_precision(a, 8, 7),
            jax.lax.reduce_precision(s, 8, 7),
            jax.lax.reduce_precision(slope, 8, 7),
        )

    @staticmethod
    def _backward(inputs: Pair, grad: jax.Array) -> Pair:
        """Differentiate both branches with one evaluation of the sigmoid."""
        g, up = inputs
        activated, sigmoid, slope = ReplaySwiGLU._gate(g)
        t = grad * up
        return t * sigmoid + (t * g) * slope, grad * activated

    @staticmethod
    def _forward(g: jax.Array, up: jax.Array) -> tuple[jax.Array, Pair]:
        """Save the input projections, including the gate before SiLU."""
        return ReplaySwiGLU._gate(g)[0] * up, (g, up)


ReplaySwiGLU.run.defvjp(ReplaySwiGLU._forward, ReplaySwiGLU._backward)


class SwiGLUWithJVP(ReplaySwiGLU):
    r"""Replay SwiGLU while preserving forward-mode differentiation.

    Forward-mode differentiation asks how a small change $a$ in the gate
    input $g$ and a change $b$ in the value $u$ affect the output $y$. The
    derivative $J$ gives that change. Here $s$ is the sigmoid of $g$.

    $$
    s = \sigma(g), \qquad y = (g s) u, \qquad
    J(a,b) = \bigl(a s + g a s (1-s)\bigr)u + (g s)b
    $$

    JAX normally derives the backward pass from $J$. Here we want the
    backward pass to recompute the gate so it can read fewer saved arrays.
    JAX lets us supply both directions for a linear system. That system
    needs as many outputs as inputs, so the rule adds a third input $c$ and
    passes $a$ and $b$ through unchanged.

    $$
    M(a,b,c) = (a,b,J(a,b)-c), \qquad M^{-1} = M
    $$

    Applying $M$ twice recovers the inputs, so solving the system takes just
    one application of $M$. With $c=0$, its last output is the forward
    derivative. In reverse, JAX uses the transpose of $M$ to compute both
    input gradients while recomputing the gate.

    JAX can discard unused outputs when it compiles both passes together.
    Asking JAX to return the backward function separately can require more
    memory.

    References:
        [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
        defines SwiGLU.
        [JAX custom linear solve](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html)
        describes the interface used to supply the two derivative rules.
    """

    @staticmethod
    @jax.custom_jvp
    def run(g: jax.Array, up: jax.Array) -> jax.Array:  # type: ignore[override]
        """Apply SwiGLU with a derivative that recomputes the gate.

        Args:
            g: Input to SiLU.
            up: The second projection.

        Returns:
            ``silu(g) * up``.
        """
        return ReplaySwiGLU.match(g, up)

    @staticmethod
    def _matvec(inputs: Pair, rhs: jax.Array) -> jax.Array:
        """Apply the gate derivative to the two incoming tangents."""
        dg, du, c = rhs
        g, up = inputs
        activated, s, slope = ReplaySwiGLU._gate(g)
        dy = (dg * s + g * (dg * slope)) * up + activated * du
        return jnp.stack((dg, du, dy - c))

    @staticmethod
    def _solve(action: Callable[[jax.Array], jax.Array], rhs: jax.Array) -> jax.Array:
        """Invert the map by applying it once."""
        return action(rhs)

    @staticmethod
    def _transpose(inputs: Pair, _: Any, rhs: jax.Array) -> jax.Array:
        """Recover both input gradients from the output gradient."""
        a, b, c = rhs
        dg, du = ReplaySwiGLU._backward(inputs, c)
        return jnp.stack((a + dg, b + du, -c))

    @classmethod
    def _derivative(cls, inputs: Pair, tangents: Pair) -> Pair:
        """Express the derivative as a linear map with an explicit transpose."""
        y, _ = cls._forward(*inputs)
        rhs = jnp.stack((*tangents, jnp.zeros_like(y)))
        result = jax.lax.custom_linear_solve(
            partial(cls._matvec, inputs),
            rhs,
            cls._solve,
            partial(cls._transpose, inputs),
        )
        return y, result[2]


SwiGLUWithJVP.run.defjvp(SwiGLUWithJVP._derivative)
