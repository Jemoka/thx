"""Verify the optional normalization rules against ordinary JAX expressions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import slap, trace
from theseus.model.flextape.flextapes.normres_blend import PairedBlend, PairedBlendRMS
from theseus.model.flextape.flextapes.normres_projection import ScaleAfterProjections
from theseus.model.flextape.flextapes.normres_rms import (
    DotSquareRMS,
    DotWeightRMS,
    RawRowRMS,
    ScaleLastRMS,
    SharedProductRMS,
    TiledSquareRMS,
)
from theseus.model.layers.rmsnorm import rms

RMS_RULES = (
    DotSquareRMS, DotWeightRMS, RawRowRMS, ScaleLastRMS, SharedProductRMS, TiledSquareRMS
)


def _learned(x, weight):
    """Match the cast and scale order used in RMSNorm."""
    return (rms(x.astype(jnp.float32), 1e-6) * weight.astype(jnp.float32)).astype(x.dtype)


def _ops(fn, rule, *inputs):
    """Expose missed matches even when the stock expression gives identical values."""
    graph, _ = trace(fn, *inputs, default=False, tapes=[rule])
    return [eq.primitive.name for eq in graph.jaxpr.eqns]


def _check(fn, rule, *args, tol=2e-5):
    """Compare the output and every input gradient under a nonconstant upstream."""

    def evaluate(f):
        """Compile the same pullback with and without the selected rule."""
        y, pull = jax.vjp(jax.jit(f), *args)
        dy = jax.tree.map(
            lambda v: jnp.linspace(-0.7, 0.9, v.size, dtype=v.dtype).reshape(v.shape), y
        )
        return jax.tree.leaves((y, pull(dy)))

    original = evaluate(fn)
    result = evaluate(slap(fn, default=False, tapes=[rule]))
    for x, y in zip(original, result, strict=True):
        assert x.shape == y.shape and x.dtype == y.dtype
        np.testing.assert_allclose(
            np.asarray(x, np.float32), np.asarray(y, np.float32), atol=tol, rtol=tol
        )


@pytest.mark.parametrize("rule", RMS_RULES)
def test_learned_rms(rule):
    """Cover zero rows, odd widths and a distinct weight for each feature."""
    x = jnp.linspace(-1, 1, 21).reshape(3, 7).at[0].set(0)
    w = jnp.linspace(0.8, 1.2, 7)
    assert _ops(_learned, rule, x, w) == ["custom_vjp_call"]
    _check(_learned, rule, x, w)
    other = _ops(lambda x, w: rms(x, 1e-4) * w, rule, x, w)
    assert "custom_vjp_call" not in other


@pytest.mark.parametrize("rule", RMS_RULES)
def test_mixed_rms(rule):
    """Exercise multiple leading axes and a float32 gain on bfloat16 rows."""
    x = jnp.linspace(-1, 1, 2 * 3 * 256, dtype=jnp.bfloat16).reshape(2, 3, 256)
    w = jnp.linspace(0.7, 1.1, 256)
    assert _ops(_learned, rule, x, w) == ["custom_vjp_call"]
    _check(_learned, rule, x, w, tol=1e-2)


@pytest.mark.parametrize("rule", [PairedBlend, PairedBlendRMS])
def test_scalar_pair(rule):
    """Differentiate both arrays and both scalars without matching vector gains."""

    def combine(x, z, a, b):
        """Optionally include normalization in the weighted sum."""
        y = a * x + b * z
        if rule is PairedBlend:
            return y
        return rms(y.astype(jnp.float32), 2.0**-23).astype(y.dtype)

    x = jnp.linspace(-1, 1, 24).reshape(2, 3, 4)
    z = jnp.cos(x)
    a, b = jnp.array(0.6), jnp.array(0.3)
    assert _ops(combine, rule, x, z, a, b).count("custom_vjp_call") == 1
    _check(combine, rule, x, z, a, b)
    vector_ops = _ops(combine, rule, x, z, jnp.ones(4), jnp.ones(4))
    assert "custom_vjp_call" not in vector_ops


def test_project_after_rms():
    """Move one row scale past projections of unequal output widths."""

    def project(x, w, g, u):
        """Apply two bias-free matrices to each normalized row."""
        y = _learned(x, w)
        dims = (((1,), (0,)), ((), ()))
        return jax.lax.dot_general(y, g, dims), jax.lax.dot_general(y, u, dims)

    x = jnp.linspace(-0.9, 0.3, 15).reshape(3, 5)
    w = jnp.linspace(0.7, 1.3, 5)
    g = jnp.linspace(-0.2, 0.8, 35).reshape(5, 7)
    u = jnp.linspace(-0.8, 0.1, 15).reshape(5, 3)
    rule = ScaleAfterProjections
    ops = _ops(project, rule, x, w, g, u)
    assert "custom_jvp_call" not in ops and ops.count("dot_general") == 2
    _check(project, rule, x, w, g, u)
    assert "custom_jvp_call" in _ops(lambda x, w, g: project(x, w, g, g)[0], rule, x, w, g)
