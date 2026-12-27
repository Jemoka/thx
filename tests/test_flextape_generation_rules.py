"""Check prefill rewrites against dense, capped and routed outputs."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import core

from theseus.model.flextape import FlexTape, trace
from theseus.model.flextape.flextapes.generation import SplitProjection
from theseus.model.flextape.flextapes.generation_cap import SplitCap
from theseus.model.flextape.flextapes.generation_layers import TokenLayer
from theseus.model.flextape.flextapes.generation_mlp import LastPrepared
from theseus.model.flextape.flextapes.generation_routing import (
    LastRouted,
    LastBank,
    LastHistogram,
    LastBankHistogram,
    LastExpertMatrices,
    LastExpertSlots,
)
from theseus.model.flextape.flextapes.unembed import ChunkedUnembed
from theseus.model.loss import cross_entropy


@pytest.mark.parametrize("cap", [False, True])
def test_projection(cap: bool) -> None:
    """Ensure the last-token product is separate and scores are unchanged."""
    x = jnp.arange(42, dtype=jnp.float32).reshape(2, 7, 3)
    w = jnp.arange(15, dtype=x.dtype).reshape(5, 3) / 100

    def forward(x: jax.Array, w: jax.Array) -> jax.Array:
        """Return the scores sampled by the generator."""
        scores = x @ w.T
        if cap:
            scores = 15 * jnp.tanh(scores.astype(jnp.float32) / 15)
        return scores[:, -1]

    program, _ = trace(forward, x, w, default=False, tapes=[SplitProjection, SplitCap])
    dots = [
        e.outvars[0].aval.shape
        for e in program.jaxpr.eqns
        if e.primitive is jax.lax.dot_general_p
    ]
    assert dots == [(2, 6, 5), (2, 1, 5)]
    (result,) = core.jaxpr_as_fun(program)(x, w)
    np.testing.assert_allclose(result, forward(x, w), atol=1e-6)


@pytest.mark.parametrize("include_sample", [False, True])
def test_supervised_projection(include_sample: bool) -> None:
    """Leave the full labeled training program to ChunkedUnembed."""
    x = jnp.ones((2, 7, 3))
    w = jnp.ones((5, 3))
    labels = jnp.ones((2, 7), jnp.int32)

    def forward(x: jax.Array, w: jax.Array, labels: jax.Array) -> Any:
        """Return all logits and their cross-entropy loss."""
        scores = x @ w.T
        return scores[:, -1] if include_sample else scores, cross_entropy(scores, labels)

    base, _ = trace(forward, x, w, labels, default=False, tapes=[ChunkedUnembed])
    actual, _ = trace(forward, x, w, labels, default=False, tapes=[SplitProjection, ChunkedUnembed])
    assert str(base) == str(actual)


def test_last_mlp() -> None:
    """Avoid assuming a particular ratio between hidden and input widths."""
    x = jnp.arange(42, dtype=jnp.float32).reshape(2, 7, 3) / 16
    w = jnp.ones((3, 5)) / 10
    a = jnp.ones(5)
    b = jnp.ones(3)

    def forward(x: jax.Array, w: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
        """Apply a complete MLP before selecting the last row."""
        update = TokenLayer.mlp(x, w, a, w.T, b)
        return TokenLayer.norm(x + update, b, b)[:, -1:, :]

    program, _ = trace(forward, x, w, a, b, default=False, tapes=[LastPrepared])
    (actual,) = core.jaxpr_as_fun(program)(x, w, a, b)
    np.testing.assert_allclose(actual, forward(x, w, a, b), atol=1e-5)


@pytest.mark.parametrize(
    "rule",
    [LastRouted, LastBank, LastHistogram, LastBankHistogram, LastExpertMatrices, LastExpertSlots],
)
def test_expert_overflow(rule: type[FlexTape]) -> None:
    """Keep earlier capacity claims even when every request ties."""
    x = jnp.arange(24, dtype=jnp.float32).reshape(2, 4, 3) / 10
    ids = jnp.zeros((8, 2), jnp.int32)
    rates = jnp.full((8, 2), 0.5)
    w = jnp.ones((3, 3, 5)) / 10
    args = x, ids, rates, w, w, w.transpose(0, 2, 1)
    actual = rule.run(*args)
    np.testing.assert_allclose(actual, rule.match(*args), atol=1e-6)
    assert jnp.all(actual[-1] == 0)
    assert jnp.any(actual[0] != 0)
    tangent = jnp.ones_like(x)
    _, expected = jax.jvp(lambda rows: rule.match(rows, *args[1:]), (x,), (tangent,))
    _, derivative = jax.jvp(lambda rows: rule.run(rows, *args[1:]), (x,), (tangent,))
    np.testing.assert_array_equal(derivative, expected)
