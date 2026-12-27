"""Check LayerNorm rules against their original expressions and derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import slap, trace
from theseus.model.flextape.flextapes.layernorm import (
    CenterLayerNorm,
    InverseLayerNorm,
    RowDotLayerNorm,
    SharedInverseLayerNorm,
)
from theseus.model.flextape.flextapes.layernorm_affine import SaveCast, SaveCenter
from theseus.model.flextape.flextapes.layernorm_parallel import (
    PackParallelNorm,
    ShareParallelNorm,
    WideParallelNorm,
)
from theseus.model.flextape.flextapes.layernorm_projection import (
    ProjectNormalized,
    ProjectSavedCast,
    ProjectSavedStatistics,
    ReplayProjection,
)
from theseus.model.flextape.flextapes.layernorm_replay import (
    DeferredSquare,
    RecenteredLayerNorm,
    ReplayLayerNorm,
)
from theseus.model.flextape.flextapes.layernorm_shared import SharedCenter
from theseus.model.flextape.visitor import Visitor


def _rows(shape, dtype=jnp.float32):
    """Give each feature and row its own nonzero test value."""
    return jnp.sin(jnp.arange(np.prod(shape)).reshape(shape) + 0.4).astype(dtype)


def _normalize(x):
    """Reproduce the model's last-axis normalization independently of the rules."""
    return (x - x.mean(-1, keepdims=True)) / jnp.sqrt(x.var(-1, keepdims=True) + 1e-5)


def _affine(x, weight, bias):
    """Use the same casts around normalization as the LayerNorm module."""
    return weight * _normalize(x.astype(jnp.float32)).astype(x.dtype) + bias


def _check(rule, source, *args):
    """Require a rewrite and compare each output and each input gradient."""
    graph, _ = trace(source, *args, default=False)
    assert Visitor(rule).visit(graph) is not graph
    expected, original = jax.vjp(jax.jit(source), *args)
    actual, rewritten = jax.vjp(jax.jit(slap(source, default=False, tapes=[rule])), *args)
    grad = jax.tree.map(lambda y: _rows(y.shape, y.dtype), expected)
    if isinstance(grad, tuple):
        grad = grad[0], -0.37 * grad[1]
    before = jax.tree.leaves((expected, original(grad)))
    after = jax.tree.leaves((actual, rewritten(grad)))
    for a, b in zip(before, after, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype
        np.testing.assert_allclose(a.astype(jnp.float32), b.astype(jnp.float32),
                                   rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("rule", [
    SharedCenter, CenterLayerNorm, InverseLayerNorm, SharedInverseLayerNorm,
    RowDotLayerNorm, DeferredSquare, RecenteredLayerNorm, ReplayLayerNorm,
])
def test_row_normalization(rule):
    """Try irregular feature counts and a row with zero variance."""
    _check(rule, _normalize, _rows((2, 3, 7)).at[0, 0].set(0))


@pytest.mark.parametrize("rule", [SaveCast, SaveCenter])
def test_affine(rule):
    """Compare scale and bias gradients across multiple batch axes."""
    _check(rule, _affine, _rows((2, 1, 3, 7)), _rows((7,)), _rows((7,)) + 1)


@pytest.mark.parametrize("rule", [
    ReplayProjection, ProjectSavedCast, ProjectSavedStatistics, ProjectNormalized,
])
def test_projection(rule):
    """Include the matrix gradient and a non-square projection."""
    _check(rule, lambda x, w, b, k: _affine(x, w, b) @ k,
           _rows((3, 7)), _rows((7,)), _rows((7,)) + 1, _rows((7, 5)))


@pytest.mark.parametrize("rule", [PackParallelNorm, ShareParallelNorm, WideParallelNorm])
def test_parallel(rule):
    """Keep the two output gradients distinct when checking shared work."""
    w = _rows((7,))
    _check(rule, lambda x, a, b, c, d: (_affine(x, a, b), _affine(x, c, d)),
           _rows((2, 3, 7)), w, -w, w + 1, 3 * w)


def test_shared_center_keeps_source_casts():
    """Compare BF16 values and gradients with FP32 normalization in between."""
    _check(SharedCenter, _affine, _rows((2, 3, 8), jnp.bfloat16),
           _rows((8,), jnp.bfloat16), _rows((8,), jnp.bfloat16))


def test_epsilon_must_match():
    """A different epsilon must leave the original normalization alone."""
    x = _rows((3, 7))
    graph, _ = trace(lambda z: (z - z.mean(-1, keepdims=True)) /
                     jnp.sqrt(z.var(-1, keepdims=True) + 1e-4), x, default=False)
    assert Visitor(SharedCenter).visit(graph) is graph



def test_source_variance_promotion():
    """Avoid overflowing a float16 square when the variance itself is finite."""
    x = jnp.array([550., 0., 0., 0.], dtype=jnp.float16)
    graph, _ = trace(_normalize, x, default=False)
    assert Visitor(SharedCenter).visit(graph) is graph
    assert jnp.isfinite(_normalize(x)).all()
