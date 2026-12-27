"""Move the start of GELU recomputation across the surrounding dense layers."""

from collections.abc import Callable, Iterable, Mapping
from functools import partial
from typing import Any

import jax
from jax.extend import core

from theseus.model.flextape import FlexTape

_Graph = Mapping[core.Var, core.JaxprEqn]
_Inputs = tuple[jax.Array, ...]
_Expression = Callable[..., jax.Array]


class ReplayGELUProjection(FlexTape):
    r"""Recompute GELU when differentiating the following dense layer.

    Each row of $X$ holds one token's features. GELU produces $H$, and
    the dense layer uses weights $W$ and a shared bias $b$ to produce $Y$.
    When the gradient $G$ of the loss $L$ with respect to $Y$ arrives,
    JAX needs $H$ to compute the weight gradient.

    $$
    H = \operatorname{GELU}(X),\qquad Y = HW+b,\qquad
    \frac{\partial L}{\partial W} = H^\top G.
    $$

    JAX can keep both $X$ and $H$ until that point. This FlexTape saves
    $X$ and the parameters $W$ and $b$. The backward pass evaluates GELU
    again to recover $H$, so the forward pass can release one full array
    without repeating the calculation that produced $X$. The rule supports
    only reverse-mode differentiation.

    References:
        [Korthikanti et al.](https://arxiv.org/abs/2205.05198) explain how
        to choose which activations to recompute in a transformer.
    """

    @classmethod
    def match_inputs(cls, producers: _Graph) -> Iterable[tuple[Any, ...]]:
        """Find possible dense layers without trying every triple of arrays.

        Args:
            producers: Operations that produced the values in the function.

        Yields:
            Input, weight and bias types to try together.
        """
        biases = {
            v.aval
            for eq in producers.values()
            for v in eq.invars
            if isinstance(v, core.Var)
            and isinstance(v.aval, jax.core.ShapedArray)
            and v.aval.ndim == 1
        }
        for eq in producers.values():
            if eq.primitive is not jax.lax.dot_general_p:
                continue
            x, w = (v.aval for v in eq.invars[:2])
            if not isinstance(x, jax.core.ShapedArray) or not isinstance(
                w, jax.core.ShapedArray
            ):
                continue
            if w.ndim == 2 and x.ndim and x.shape[-1] == w.shape[0]:
                for bias in biases:
                    if bias.shape == w.shape[1:]:
                        yield x, w, bias

    @staticmethod
    def match(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        """Find a GELU followed by a biased dense layer.

        Args:
            x: Input to GELU with features on the last axis.
            w: Matrix mapping input features to output features.
            b: One bias per output feature.

        Returns:
            The projected features, GELU(x) @ w + b.
        """
        return ReplayGELUProjection._dense(jax.nn.gelu(x), w, b)

    @staticmethod
    def run(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        """Retain the inputs to GELU and the dense layer parameters.

        Args:
            x: Input to GELU.
            w: Projection matrix.
            b: Output bias.

        Returns:
            The result of the dense layer.
        """
        return ReplayGELUProjection._replay(ReplayGELUProjection.match, x, w, b)

    @staticmethod
    def _dense(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        """Multiply the last axis by w and broadcast b as Flax Dense does."""
        y = jax.lax.dot_general(x, w, (((x.ndim - 1,), (0,)), ((), ())))
        return y + b.reshape((1,) * (x.ndim - 1) + (-1,))

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(0,))
    def _replay(expression: _Expression, *inputs: jax.Array) -> jax.Array:
        """Evaluate the expression that matched the original dense layers."""
        return expression(*inputs)

    @staticmethod
    def _forward(
        expression: _Expression, *inputs: jax.Array
    ) -> tuple[jax.Array, _Inputs]:
        """Keep the operands so backward can reconstruct any intermediate values."""
        return expression(*inputs), inputs

    @staticmethod
    def _backward(expression: _Expression, inputs: _Inputs, grad: jax.Array) -> _Inputs:
        """Recreate the original derivative using the saved operands."""
        return tuple(jax.vjp(expression, *inputs)[1](grad))


ReplayGELUProjection._replay.defvjp(
    ReplayGELUProjection._forward, ReplayGELUProjection._backward
)


class ReplayGELUMLP(FlexTape):
    r"""Recompute the first dense layer when differentiating a two-layer MLP.

    Each row of $X$ holds one token's features. A dense layer with weights
    $W$ and bias $b$ produces $Z$. GELU transforms $Z$ into $H$. The second
    dense layer uses weights $V$ and bias $c$ to produce the output $Y$.

    $$
    Z = XW+b,\qquad H = \operatorname{GELU}(Z),\qquad Y = HV+c.
    $$

    JAX can keep both $Z$ and $H$ until the backward pass. This FlexTape
    saves only $X$ and the four parameters. The backward pass repeats the
    first matrix multiplication and GELU to recover $Z$ and $H$. This can
    save substantial memory when both arrays are much wider than $X$.
    The rule supports only reverse-mode differentiation.

    References:
        [JAX gradient checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
        explains how the choice of which layers to recompute affects memory use.
    """

    @classmethod
    def match_inputs(cls, producers: _Graph) -> Iterable[tuple[Any, ...]]:
        """Pair dense layers that agree on the number of hidden features.

        Args:
            producers: Operations that produced the values in the function.

        Yields:
            Input and parameter types for each possible pair of layers.
        """
        projections = dict.fromkeys(ReplayGELUProjection.match_inputs(producers))
        for x, w, b in projections:
            for hidden, v, c in projections:
                if hidden.shape == (*x.shape[:-1], w.shape[1]):
                    yield x, w, b, v, c

    @staticmethod
    def match(
        x: jax.Array, w: jax.Array, b: jax.Array, v: jax.Array, c: jax.Array
    ) -> jax.Array:
        """Find a GELU between two biased dense layers.

        Args:
            x: Input features on the last axis.
            w: Matrix mapping input to hidden features.
            b: Hidden bias.
            v: Matrix mapping hidden to output features.
            c: Output bias.

        Returns:
            The result of both layers, GELU(x @ w + b) @ v + c.
        """
        hidden = ReplayGELUProjection._dense(x, w, b)
        return ReplayGELUProjection.match(hidden, v, c)

    @staticmethod
    def run(
        x: jax.Array, w: jax.Array, b: jax.Array, v: jax.Array, c: jax.Array
    ) -> jax.Array:
        """Keep only x and the parameters of both dense layers.

        Args:
            x: Input features.
            w: First matrix.
            b: First bias.
            v: Second matrix.
            c: Second bias.

        Returns:
            The output of the second dense layer.
        """
        return ReplayGELUProjection._replay(ReplayGELUMLP.match, x, w, b, v, c)
