"""Check the opt-in Dense gradients and single-token projections."""

import math

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import slap, trace
from theseus.model.flextape.flextapes.bias import FlatBiasGradient, JointBiasGradient
from theseus.model.flextape.flextapes.bias_projection import (
    ReduceTokenProjection,
    ReverseTokenProjection,
    SplitTokenProjection,
)


def _dense(x, w, bias):
    """Use Flax to generate the actual projection and bias operations."""
    return nn.Dense(w.shape[1]).apply({"params": {"kernel": w, "bias": bias}}, x)


def _scores(x, table):
    """Project one or several rows onto the same vocabulary."""
    return x @ table.astype(x.dtype).T


@pytest.mark.parametrize("rule", [FlatBiasGradient, JointBiasGradient])
@pytest.mark.parametrize("shape", [(5,), (4, 5), (2, 3, 5), (2, 1, 3, 5)])
def test_dense_gradients(rule, shape):
    """Match Flax and check every derivative against a nonuniform cotangent."""
    x = jnp.arange(math.prod(shape), dtype=jnp.float32).reshape(shape) / 8
    w = jnp.arange(35, dtype=x.dtype).reshape(5, 7) / 8
    bias = jnp.arange(7, dtype=x.dtype)
    args = (x, w, bias)
    graph, _ = trace(_dense, *args, default=False, tapes=[rule])
    assert sum(eq.primitive.name == "custom_vjp_call" for eq in graph.jaxpr.eqns) == 1
    expected, ref = jax.vjp(jax.jit(_dense), *args)
    actual, backward = jax.vjp(jax.jit(slap(_dense, default=False, tapes=[rule])), *args)
    np.testing.assert_array_equal(actual, expected)
    dy = jnp.arange(actual.size, dtype=x.dtype).reshape(actual.shape) / 4
    for result, target in zip(backward(dy), ref(dy), strict=True):
        np.testing.assert_array_equal(result, target)


@pytest.mark.parametrize("rule", [FlatBiasGradient, JointBiasGradient])
def test_dense_bias_and_unrelated_offset(rule):
    """Do not rewrite an unrelated addition with exactly the same shape."""
    x = jnp.ones((2, 3, 5), dtype=jnp.bfloat16)
    w = jnp.ones((5, 5), dtype=x.dtype)
    bias = jnp.ones(5, dtype=x.dtype)

    def both(x, w, b):
        """Pair a Dense layer with an unrelated feature shift."""
        return _dense(x, w, b), x + b.reshape(1, 1, -1)

    graph, _ = trace(both, x, w, bias, default=False, tapes=[rule])
    assert sum(eq.primitive.name == "custom_vjp_call" for eq in graph.jaxpr.eqns) == 1


@pytest.mark.parametrize("rule", [ReverseTokenProjection, SplitTokenProjection, ReduceTokenProjection])
@pytest.mark.parametrize("shape", [(12,), (1, 12), (1, 1, 12)])
def test_token_projection(rule, shape):
    """Preserve the row order, input precision and singleton axes."""
    x = jnp.arange(12, dtype=jnp.bfloat16).reshape(shape) / 4
    table = jnp.arange(84, dtype=jnp.float32).reshape(7, 12) / 16 - 2
    graph, _ = trace(_scores, x, table, default=False, tapes=[rule])
    assert not any(eq.primitive.name == "transpose" for eq in graph.jaxpr.eqns)
    result = jax.jit(slap(_scores, default=False, tapes=[rule]))(x, table)
    assert result.dtype == x.dtype
    np.testing.assert_array_equal(result, _scores(x, table))


@pytest.mark.parametrize("rule", [ReverseTokenProjection, SplitTokenProjection, ReduceTokenProjection])
def test_projection_derivatives(rule):
    """Preserve both derivatives on exactly representable feature products."""
    x = jnp.arange(8, dtype=jnp.float32)
    table = jnp.arange(32, dtype=jnp.float32).reshape(4, 8) / 8
    grad = jnp.array([0., 1., -1., 2.])
    _, ref = jax.vjp(jax.jit(_scores), x, table)
    _, backward = jax.vjp(jax.jit(slap(_scores, default=False, tapes=[rule])), x, table)
    for result, expected in zip(backward(grad), ref(grad), strict=True):
        np.testing.assert_array_equal(result, expected)


def test_weight_rounding():
    """Use the rounded weight even when cancellation exposes its low bits."""
    x = jnp.array([1, -1], dtype=jnp.bfloat16)
    table = jnp.array([[1.001, 1.0], [1.01, 1.0]], dtype=jnp.float32)
    rounded = slap(_scores, default=False, tapes=[ReduceTokenProjection])
    np.testing.assert_array_equal(jax.jit(rounded)(x, table), _scores(x, table))


def test_projection_scope():
    """Reject multi-token products and avoid dropping odd trailing features."""
    table = jnp.ones((7, 5))
    x = jnp.ones((3, 2, 5))
    rules = [ReverseTokenProjection, SplitTokenProjection, ReduceTokenProjection]
    expected, _ = trace(_scores, x, table, default=False)
    graph, _ = trace(_scores, x, table, default=False, tapes=rules)
    assert str(graph) == str(expected)
    one = x[:1, :1, :]
    result = jax.jit(slap(_scores, default=False, tapes=[SplitTokenProjection]))(one, table)
    np.testing.assert_array_equal(result, _scores(one, table))
