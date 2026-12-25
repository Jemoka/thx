"""Check RMS precision, derivatives and learned weights."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.layers.rmsnorm import RMSNorm, RMSNormGated, rms


def reference(x, eps):
    values = x.astype(jnp.float32)
    return values * jax.lax.rsqrt(jnp.mean(values**2, axis=-1, keepdims=True) + eps)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_rms_gradient(dtype):
    x = jax.random.normal(jax.random.key(1), (2, 3, 128), dtype)
    x = x.at[0, 0].set(0)
    dy = jax.random.normal(jax.random.key(2), x.shape, dtype)
    eps = jnp.float32(1e-6)
    y, backward = jax.vjp(
        lambda a, e: rms(a.astype(jnp.float32), e).astype(dtype), x, eps
    )
    expected, auto = jax.vjp(lambda a, e: reference(a, e).astype(dtype), x, eps)
    assert y.dtype == dtype
    np.testing.assert_array_equal(y, expected)
    inputs = (x.astype(jnp.float32), eps)
    tangents = (dy.astype(jnp.float32), jnp.float32(1e-7))
    _, tangent = jax.jvp(rms, inputs, tangents)
    _, target_tangent = jax.jvp(reference, inputs, tangents)
    np.testing.assert_allclose(tangent, target_tangent, rtol=2e-5, atol=2e-6)
    for actual, target in zip(backward(dy), auto(dy)):
        np.testing.assert_allclose(
            actual.astype(jnp.float32), target.astype(jnp.float32), rtol=2e-5, atol=2e-6
        )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_rms_uses_input_precision(dtype):
    x = jnp.array([[0, 0, 0, 0], [1, -2, 3, 4], [0.001] * 4], dtype=dtype)
    eps = 1e-6
    y, backward = jax.vjp(lambda z: rms(z, eps), x)
    expected = x * jax.lax.rsqrt(jnp.mean(x**2, axis=-1, keepdims=True) + eps)
    assert y.dtype == dtype
    np.testing.assert_array_equal(y, expected)
    (dx,) = backward(jnp.ones_like(x))
    assert dx.dtype == dtype
    assert jnp.isfinite(dx).all()


@pytest.mark.parametrize("mode", ["weighted", "centered", "gated"])
def test_rms_weight_and_gate(mode):
    x = jax.random.normal(jax.random.key(1), (2, 3, 128), jnp.bfloat16)
    weight = jax.random.normal(jax.random.key(2), (128,))
    gate = jax.random.normal(jax.random.key(3), x.shape, x.dtype)
    dy = jax.random.normal(jax.random.key(4), x.shape, x.dtype)
    centered = mode == "centered"
    if mode == "gated":
        layer = RMSNormGated(ndim=128, eps=1e-6, param_dtype="float32")
    else:
        layer = RMSNorm(ndim=128, eps=1e-6, centered=centered, param_dtype="float32")

    def apply(x, weight, gate):
        args = (gate,) if mode == "gated" else ()
        return layer.apply({"params": {"weight": weight}}, x, *args)

    def original(x, weight, gate):
        y = reference(x, 1e-6) * (1 + weight if centered else weight)
        if mode == "gated":
            y *= jax.nn.silu(gate.astype(jnp.float32))
        return y.astype(x.dtype)

    y, backward = jax.vjp(apply, x, weight, gate)
    expected, auto = jax.vjp(original, x, weight, gate)
    np.testing.assert_array_equal(y, expected)
    for actual, target in zip(backward(dy), auto(dy)):
        np.testing.assert_allclose(
            actual.astype(jnp.float32), target.astype(jnp.float32), rtol=2e-5, atol=2e-6
        )
