"""Exercise projection replacements through the FlexTape visitor and autodiff."""

from collections.abc import Callable

import jax
from jax import Array, lax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import FlexTape, slap, trace
from theseus.model.flextape.flextapes.qkv_dense import DecodeTileSums, DenseRowsFirst
from theseus.model.flextape.flextapes.qkv_read import (
    FastReadWide,
    FastReadWideTiles,
    FastReadWideVector,
)


def _check(fn: Callable[..., Array], rule: type[FlexTape], *args: Array) -> None:
    """Check that the visitor rewrites the program and retains every derivative."""
    program, _ = trace(fn, *args, default=False, tapes=[rule])
    assert str(program) != str(jax.make_jaxpr(fn)(*args))
    actual = jax.jit(slap(fn, default=False, tapes=[rule]))
    reference, backward = jax.vjp(fn, *args)
    result, rewritten = jax.vjp(actual, *args)
    assert reference.shape == result.shape and reference.dtype == result.dtype
    cotangent = jnp.linspace(-1, 1, result.size, dtype=result.dtype).reshape(result.shape)
    original = (reference, *backward(cotangent))
    replaced = (result, *rewritten(cotangent))
    for a, b in zip(original, replaced, strict=True):
        assert a.dtype == b.dtype and a.shape == b.shape
        np.testing.assert_allclose(a.astype(float), b.astype(float), atol=2e-5, rtol=2e-5)


def _read(x: Array, gate: Array, up: Array) -> Array:
    """Use the original batched products in their original operand order."""
    g = jnp.einsum("bhd,btd->bth", gate, x)
    return jax.nn.silu(g) * jnp.einsum("bhd,btd->bth", up, x)


@pytest.mark.parametrize("rule", [FastReadWide, FastReadWideVector, FastReadWideTiles])
@pytest.mark.parametrize("width", [128, 15])
def test_one_token(rule: type[FlexTape], width: int) -> None:
    """Cover multiple tiles, odd widths and separate weights per sequence."""
    rng = np.random.default_rng(47)
    x = jnp.asarray(rng.normal(size=(2, 1, width)), jnp.float32)
    gate, up = jnp.asarray(rng.normal(size=(2, 2, 7, width)) * 0.1, jnp.float32)
    _check(_read, rule, x, gate, up)


def test_many_tokens() -> None:
    """Only the full matrix product can replace a multi-token read."""
    x = jnp.ones((2, 3, 5))
    w = jnp.ones((2, 7, 5))
    _check(_read, FastReadWide, x, w, w)
    program, _ = trace(_read, x, w, w, default=False, tapes=[FastReadWideVector, FastReadWideTiles])
    assert str(program) == str(jax.make_jaxpr(_read)(x, w, w))


def test_dense() -> None:
    """Preserve token order and the gradient of a broadcast bias."""
    x = jnp.arange(30, dtype=jnp.float32).reshape(2, 3, 5) / 50
    w = jnp.arange(35, dtype=jnp.float32).reshape(5, 7) / 25
    _check(
        lambda a, b, bias: lax.dot_general(a, b, (((2,), (0,)), ((), ())))
        + bias.reshape(1, 1, -1),
        DenseRowsFirst,
        x,
        w,
        jnp.arange(7, dtype=jnp.float32),
    )


@pytest.mark.parametrize("width", [96, 13])
def test_decode(width: int) -> None:
    """Preserve the original weight cast and skip multi-token projections."""
    x = jnp.ones((1, 1, width), jnp.bfloat16)
    w = jnp.arange(width * 7, dtype=jnp.float32).reshape(width, 7) / 32

    def project(a: Array, b: Array) -> Array:
        """Project a token after casting the original master weight."""
        return lax.dot_general(a, b.astype(a.dtype), (((2,), (0,)), ((), ())))

    _check(project, DecodeTileSums, x, w)
    batch = jnp.concatenate((x, x))
    program, _ = trace(project, batch, w, default=False, tapes=[DecodeTileSums])
    assert str(program) == str(jax.make_jaxpr(project)(batch, w))
