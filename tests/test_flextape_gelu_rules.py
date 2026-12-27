"""Check GELU alternatives against the expressions they replace."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen as nn

from theseus.model.flextape import slap, trace
from theseus.model.flextape.flextapes.gelu_erf import SaveErfGELUSlope
from theseus.model.flextape.flextapes.gelu_mlp import ReplayGELUMLP, ReplayGELUProjection
from theseus.model.flextape.flextapes.gelu_rewrites import (
    ExplicitGELUCubic,
    SeparateGELUBackward,
)
from theseus.model.flextape.flextapes.gelu_terms import (
    RoundedGELU,
    SaveGELUCDF,
    SaveGELUCubicDerivative,
    SaveGELUTanh,
    SaveGELUTanhCDF,
)


def _operations(fn, tape, *args):
    """List the primitives left after one rule has visited the function."""
    program, _ = trace(fn, *args, default=False, tapes=[tape])
    return [eq.primitive.name for eq in program.jaxpr.eqns]


@pytest.mark.parametrize(
    "tape, retained",
    [
        (RoundedGELU, 1),
        (SaveGELUTanh, 2),
        (SaveGELUCubicDerivative, 2),
        (SaveGELUCDF, 2),
        (SaveGELUTanhCDF, 3),
        (SeparateGELUBackward, 1),
    ],
)
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float32])
def test_saved_gelu_terms(tape, retained, dtype):
    """Check the retained arrays and the derivative with unequal incoming weights."""
    x = jnp.linspace(-4, 4, 35).reshape(5, 7).astype(dtype)
    grad = jnp.flip(x)
    assert _operations(jax.nn.gelu, tape, x) == ["custom_vjp_call"]
    rewrite = slap(jax.nn.gelu, default=False, tapes=[tape])
    y, pull = jax.vjp(jax.jit(rewrite), x)
    expected, original = jax.vjp(jax.jit(jax.nn.gelu), x)
    assert len(jax.tree.leaves(pull)) == retained
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(pull(grad)[0], original(grad)[0])


def test_explicit_cubic():
    """Ensure the multiplications actually replace the power operation."""
    x = jnp.linspace(-3, 3, 27).reshape(3, 3, 3)
    ops = _operations(jax.nn.gelu, ExplicitGELUCubic, x)
    assert "integer_pow" not in ops and ops.count("mul") >= 5
    y, pull = jax.vjp(jax.jit(slap(jax.nn.gelu, default=False, tapes=[ExplicitGELUCubic])), x)
    expected, original = jax.vjp(jax.jit(jax.nn.gelu), x)
    np.testing.assert_allclose(y, expected, atol=1e-6)
    np.testing.assert_allclose(pull(x)[0], original(x)[0], atol=1e-6)


def test_erf_slope():
    """Check the rounded slope separately from the later gradient multiplication."""
    def erf(x):
        """Use the expression written in the NeoX feed-forward layer."""
        return x * (jax.lax.erf(x / jnp.sqrt(2.0)) + 1) / 2

    x = jnp.linspace(-4, 4, 31, dtype=jnp.bfloat16)
    assert _operations(erf, SaveErfGELUSlope, x) == ["custom_vjp_call"]
    assert "custom_vjp_call" not in _operations(jax.nn.gelu, SaveErfGELUSlope, x)
    y, pull = jax.vjp(jax.jit(slap(erf, default=False, tapes=[SaveErfGELUSlope])), x)
    expected, slope = jax.jvp(jax.jit(erf), (x,), (jnp.ones_like(x),))
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(pull(x)[0], x * slope)


@pytest.mark.parametrize("shape", [(2, 5), (1, 2, 3, 5)])
@pytest.mark.parametrize(
    "tape, remaining_dots",
    [
        (ReplayGELUMLP, 0),
        (ReplayGELUProjection, 1),
    ],
)
def test_dense_replay(shape, tape, remaining_dots):
    """Match real Flax projections and compare the input and four parameter gradients."""
    model = nn.Sequential([nn.Dense(7), jax.nn.gelu, nn.Dense(3)])
    x = jnp.linspace(-1, 1, np.prod(shape)).reshape(shape)
    p = model.init(jax.random.key(2), x)
    ops = _operations(model.apply, tape, p, x)
    assert ops.count("custom_vjp_call") == 1
    assert ops.count("dot_general") == remaining_dots
    y, pull = jax.vjp(jax.jit(slap(model.apply, default=False, tapes=[tape])), p, x)
    expected, original = jax.vjp(jax.jit(model.apply), p, x)
    np.testing.assert_allclose(y, expected, atol=1e-6)
    grad = jnp.flip(expected)
    for actual, wanted in zip(
        jax.tree.leaves(pull(grad)), jax.tree.leaves(original(grad)), strict=True
    ):
        np.testing.assert_allclose(actual, wanted, atol=1e-6)
