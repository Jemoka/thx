"""Avoid redundant work when selecting experts from router scores."""

from collections.abc import Iterable, Mapping
from functools import partial
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend import core

from theseus.model.flextape import FlexTape


class ReuseTopScores(FlexTape):
    r"""Use top-k's values instead of gathering those values by index.

    The router chooses the $k$ largest expert scores for each token. JAX returns
    both the scores $v$ and their positions $I$ in the original row $x$, in
    decreasing order of score.

    $$
    (v,I)=\operatorname{TopK}(x,k),\qquad v_j=x_{I_j}.
    $$

    The model discards the scores and uses the positions to read them again from
    $x$. This FlexTape uses the scores that JAX already returned. JAX records
    $k$ as a constant. This rule matches eight choices by default. A subclass
    can set ``k`` to match a different number.

    References:
        ``theseus.model.moe.base.MoE._select_experts`` gathers
        the selected logits before applying softmax.
        [jax.lax.top_k](https://docs.jax.dev/en/latest/_autosummary/jax.lax.top_k.html)
        documents the paired values and indices.
    """

    k: ClassVar[int] = 8

    @classmethod
    def match_inputs(
        cls, producers: Mapping[core.Var, core.JaxprEqn]
    ) -> Iterable[tuple[Any, ...]]:
        """Try only scores with an existing top-k operation.

        Args:
            producers: The operations that produced each array.

        Returns:
            Inputs to selections of the requested size.
        """
        return (
            (eq.invars[0].aval,)
            for eq in producers.values()
            if eq.primitive is jax.lax.top_k_p and eq.params["k"] == cls.k
        )

    @classmethod
    def match(cls, x: Array) -> Array:
        """Find the second read of the selected scores.

        Args:
            x: Scores with experts on the last axis.

        Returns:
            Selected scores in descending order.
        """
        ids = jax.lax.top_k(x, cls.k)[1]
        return jnp.take_along_axis(x, ids, axis=-1)

    @classmethod
    def run(cls, x: Array) -> Array:
        """Read the values returned alongside the indices.

        Args:
            x: Scores with experts on the last axis.

        Returns:
            Selected scores in descending order.
        """
        return jax.lax.top_k(x, cls.k)[0]


class ReuseTopFourScores(ReuseTopScores):
    r"""Reuse the four scores already found by a top-four router.

    For a token with expert scores $x$, the router asks JAX for the four highest
    scores $v$ and their positions $I$.

    $$
    (v,I)=\operatorname{TopK}(x,4),\qquad
    v=(x_{I_1},x_{I_2},x_{I_3},x_{I_4}).
    $$

    The model uses the four positions to read the scores a second time. This
    FlexTape takes the four values that JAX already returned. It skips that
    second read without changing which experts receive the token.

    References:
        ``theseus.model.moe.base.MoE._select_experts`` gathers
        the selected logits before applying softmax.
    """

    k = 4


class ReplaySelectedScores(ReuseTopScores):
    r"""Recompute softmax from the winning scores in backward.

    The router turns the highest scores $z$ for a token into weights that sum to
    one. Softmax assigns choice $j$ the weight

    $$
    w_j=\frac{\exp(z_j)}{\sum_i\exp(z_i)}.
    $$

    JAX can keep intermediate arrays from softmax until it computes the
    gradients. This FlexTape takes the winning scores directly from the
    selection and applies ``jax.checkpoint`` to softmax. JAX can then save the
    scores and recompute the normalization in the backward pass. This trades
    extra arithmetic for less memory.

    References:
        ``theseus.model.moe.base.MoE._select_experts`` gathers
        the selected logits before applying softmax.
        [jax.checkpoint](https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html)
        describes recomputation during backpropagation.
    """

    _probabilities: ClassVar[bool] = False
    _sparse: ClassVar[bool] = False

    @classmethod
    def match(cls, x: Array) -> Array:
        """Find the normalization used by the router.

        Args:
            x: Scores with experts on the last axis.

        Returns:
            Normalized weights for the selected experts.
        """
        if cls._probabilities:
            scores = jax.lax.top_k(jax.nn.softmax(x, axis=-1), cls.k)[0]
            return scores / scores.sum(-1, keepdims=True)
        return jax.nn.softmax(super().match(x), axis=-1)

    @classmethod
    def run(cls, x: Array) -> Array:
        """Normalize the selected scores without retaining the full softmax.

        Args:
            x: Scores with experts on the last axis.

        Returns:
            Normalized weights for the selected experts.
        """
        if cls._sparse:
            result: Array = cls._selected(cls.k, cls._probabilities, x)
            return result
        if cls._probabilities:
            ids = jax.lax.top_k(jax.nn.softmax(x, axis=-1), cls.k)[1]
            return jax.nn.softmax(jnp.take_along_axis(x, ids, axis=-1), axis=-1)
        replay: Array = jax.checkpoint(jax.nn.softmax, prevent_cse=False)(
            super().run(x)
        )
        return replay

    @staticmethod
    @partial(jax.custom_vjp, nondiff_argnums=(0, 1))
    def _selected(k: int, probabilities: bool, x: Array) -> Array:
        """Compute normalized weights while retaining the router's original ranking."""
        if probabilities:
            scores = jax.lax.top_k(jax.nn.softmax(x, axis=-1), k)[0]
            return scores / scores.sum(-1, keepdims=True)
        return jax.nn.softmax(jax.lax.top_k(x, k)[0], axis=-1)

    @staticmethod
    def _selected_forward(
        k: int, probabilities: bool, x: Array
    ) -> tuple[Array, tuple[Array, Array, int]]:
        """Remember only the winning probabilities, their positions and the expert count."""
        scores, ids = jax.lax.top_k(
            jax.nn.softmax(x, axis=-1) if probabilities else x, k
        )
        p = (
            scores / scores.sum(-1, keepdims=True)
            if probabilities
            else jax.nn.softmax(scores, axis=-1)
        )
        return p, (p, ids, x.shape[-1])

    @staticmethod
    def _selected_backward(
        k: int, probabilities: bool, saved: tuple[Array, Array, int], dw: Array
    ) -> tuple[Array]:
        """Apply the softmax derivative only to selected scores."""
        p, ids, e = saved
        d = p * (dw - (dw * p).sum(-1, keepdims=True))
        dense = jnp.zeros((ids.size // k, e), d.dtype)
        return (
            dense.at[jnp.arange(dense.shape[0])[:, None], ids.reshape(-1, k)]
            .set(d.reshape(-1, k), unique_indices=True)
            .reshape(*ids.shape[:-1], e),
        )


ReplaySelectedScores._selected.defvjp(
    ReplaySelectedScores._selected_forward, ReplaySelectedScores._selected_backward
)


class SparseScoreGradients(ReplaySelectedScores):
    r"""Write score gradients for the chosen experts only.

    The router reads each token's scores $x$ at the winning positions $I$ and
    applies softmax to get weights $p$. JAX normally differentiates both the
    indexed read and the softmax.

    If $g$ contains the gradients of the loss $L$ with respect to the weights,
    the gradient for each selected score is

    $$
    p=\operatorname{softmax}(x_I),\qquad
    \frac{\partial L}{\partial x_{I_j}}=p_j\left(g_j-\sum_i p_i g_i\right).
    $$

    This FlexTape saves the selected weights and positions. It computes the
    weighted sum of the incoming gradients once per token. Each winning position
    gets one gradient write because the selection never repeats a position. The
    other entries stay zero. The custom backward pass requires reverse-mode
    differentiation and can change rounding.

    References:
        ``theseus.model.moe.base.MoE._select_experts`` gathers
        the selected logits before applying softmax.
    """

    _sparse = True


class NormalizeSelectedScores(ReplaySelectedScores):
    r"""Preserve probability ranking but normalize only the winning logits.

    The router converts each token's scores $x$ to probabilities $p$ over all
    experts. It selects the largest probabilities at positions $I$, then divides
    those probabilities by their sum. All probabilities share a denominator,
    which cancels in this division.

    $$
    p=\operatorname{softmax}(x),\qquad
    \frac{p_{I_j}}{\sum_i p_{I_i}}
    =\frac{\exp(x_{I_j})}{\sum_i\exp(x_{I_i})}.
    $$

    This FlexTape still ranks the probabilities, so rounding during selection
    has the same effect as before. It then applies softmax to the winning scores
    alone. JAX only needs to differentiate that smaller softmax. The two
    formulas agree for finite scores in exact arithmetic, but the resulting
    weights can round differently.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE._select_experts``
        ranks probabilities and renormalizes the winners.
    """

    _probabilities = True


class SparseProbabilityGradients(NormalizeSelectedScores):
    r"""Keep probability ranking and differentiate only selected weights.

    The router turns each token's scores $x$ into probabilities $q$ over all
    experts. It keeps the winners at positions $I$ and divides their
    probabilities by their sum to get the weights $p$. JAX can then
    differentiate the softmax over every expert.

    With the winners fixed, the common denominator cancels. For incoming
    gradients $g$ of the loss $L$ with respect to the weights, the selected
    scores have gradients

    $$
    q=\operatorname{softmax}(x),\qquad
    p_j=\frac{q_{I_j}}{\sum_i q_{I_i}},\qquad
    \frac{\partial L}{\partial x_{I_j}}=p_j(g_j-p^\top g).
    $$

    This FlexTape keeps the original weights and saves only the winners' weights
    and positions for the backward pass. It computes gradients at those
    positions and leaves all other entries zero. This assumes finite scores and
    requires reverse-mode differentiation. Rounding can differ from
    differentiating the full softmax.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE._select_experts``
        ranks probabilities and renormalizes the winners.
    """

    _sparse = True


class SparseFourProbabilityGradients(SparseProbabilityGradients):
    r"""Apply the sparse probability gradient to a top-four router.

    The router computes probabilities for all experts from a token's scores $x$.
    It keeps the four largest probabilities and divides them by their sum. The
    denominator of the original softmax cancels, so the four weights depend only
    on the four winning scores once the winners are fixed.

    Expert $I_j$ has rank $j$, weight $p_j$ and weight gradient $g_j$ for the
    loss $L$.

    $$
    \frac{\partial L}{\partial x_{I_j}}
    =p_j\left(g_j-\sum_{i=1}^4 p_i g_i\right),\qquad 1\le j\le4.
    $$

    This FlexTape computes the four score gradients directly in the backward
    pass. It still returns a gradient array covering all experts, with zeros
    elsewhere. The rule assumes finite scores and requires reverse-mode
    differentiation. Rounding can differ from differentiating the full softmax.

    References:
        ``theseus.model.moe.shared.SharedGatedMoE._select_experts``
        ranks probabilities and renormalizes the winners.
    """

    k = 4
