"""Check rotations, independent cotangents and actual FlexTape replacements."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import core

from theseus.model.flextape.visitor import Visitor
from theseus.model.flextape.flextapes import (
    rope,
    rope_hint,
    rope_norm,
    rope_transpose,
)
from theseus.model.flextape.flextapes.image import rope_multiaxis
from theseus.model.layers.mrope import MRotaryPosEncoding
from theseus.model.layers.rope import RotaryPosEncoding
from theseus.model.layers.rmsnorm import rms

Q = jnp.linspace(-2, 2, 288).reshape(2, 3, 3, 16)
K = Q[:, :, :1] * 0.8
POS = jnp.arange(6, dtype=jnp.int32).reshape(2, 3) + 37


def _check(fn, rules, *args):
    """Require every tape to fire, then compare the outputs and all floating gradients."""
    program = jax.make_jaxpr(fn)(*args)
    original = core.jaxpr_as_fun(program)
    for rule in rules:
        new = Visitor(rule).visit(program)
        assert new is not program, rule
        program = new
    expected, reference = jax.vjp(original, *args)
    actual, backward = jax.vjp(core.jaxpr_as_fun(program), *args)
    seeds = [
        jnp.sin(jnp.arange(x.size) + i).reshape(x.shape).astype(x.dtype)
        for i, x in enumerate(expected)
    ]
    for got, want in zip(
        (*actual, *backward(seeds)), (*expected, *reference(seeds)), strict=True
    ):
        if want.dtype != jax.dtypes.float0:
            assert got.dtype == want.dtype
            np.testing.assert_allclose(
                got.astype(jnp.float32), want.astype(jnp.float32), rtol=2e-5, atol=3e-6
            )


def _learned(x, angles):
    """Reproduce the two independent slices used by HintedBlock."""
    pairs = x.reshape(*x.shape[:-1], x.shape[-1] // 2, 2)
    left, right = pairs[..., 0], pairs[..., 1]
    cosine, sine = jnp.cos(angles), jnp.sin(angles)
    return jnp.stack(
        (cosine * left - sine * right, sine * left + cosine * right), axis=-1
    ).reshape(x.shape)


@pytest.mark.parametrize(
    "rule",
    [
        rope_hint.OrderedHint,
        rope_hint.StackedHint,
        rope_hint.RoundedHint,
        rope_hint.FlipHint,
    ],
)
def test_learned_angles(rule):
    """Check trainable angles and adjacent residual features."""
    _check(_learned, [rule], Q[:, :, 0], jnp.linspace(-1, 1, 8))


@pytest.mark.parametrize("rule", [rope.SeparateSwap, rope.JoinedComplex])
def test_rotation(rule):
    """Exercise different head counts and an independent frequency schedule."""
    _check(
        lambda q, k, p: RotaryPosEncoding(16, base=1234)(q, k, t=p),
        [rule],
        Q.astype(jnp.bfloat16),
        K.astype(jnp.bfloat16),
        POS,
    )


@pytest.mark.parametrize(
    "rules",
    [
        [rope_multiaxis.SelectAngles],
        [rope_multiaxis.RepeatCoordinates],
        [rope_multiaxis.StridedAngles],
        [rope_multiaxis.SelectCoordinates],
        [rope_multiaxis.GatherCoordinates],
        [rope_multiaxis.SelectCoordinates, rope.JoinedSwap],
        [rope_multiaxis.RepeatCoordinates, rope.JoinedSwap],
        [rope_multiaxis.GatherCoordinates, rope.JoinedRoll],
    ],
)
def test_multiaxis(rules):
    """Compare all spatial coordinates and preserve the unrotated suffix."""
    pos = jnp.stack((POS, POS // 3, POS % 3))
    _check(
        lambda q, k, p: MRotaryPosEncoding(
            16, partial_rotary_factor=0.5, mrope_section=(2, 1, 1)
        )(q, k, t=p),
        rules,
        Q,
        K,
        pos,
    )


def _normalized(q, k, wq, wk, p):
    """Apply the two independent learned RMS scales before rotation."""
    a = (rms(q.astype(jnp.float32), 1e-6) * wq.astype(jnp.float32)).astype(q.dtype)
    b = (rms(k.astype(jnp.float32), 1e-6) * wk.astype(jnp.float32)).astype(k.dtype)
    return RotaryPosEncoding(q.shape[-1])(a, b, t=p)


@pytest.mark.parametrize(
    "rules",
    [
        [rope_norm.ReplayHeadNorm, rope_transpose.TransposeRotation],
        [rope_norm.RetainHeadNorm, rope_transpose.TransposeRotation],
        [rope_norm.JointHeadNorm, rope.JoinedSwap],
        [rope_norm.JointHeadNorm, rope.JoinedHalves],
        [rope_norm.ReplayJointHeadNorm, rope.JoinedSwap],
        [rope_norm.ReplayHeadNorm, rope.JoinedSwap],
        [rope_norm.RetainHeadNorm, rope.JoinedSwap],
        [rope_norm.RetainHeadNorm, rope.JoinedHalves],
    ],
)
def test_normalized_rotation(rules):
    """Compare input and gain derivatives for independently normalized heads."""
    gain = jnp.linspace(0.5, 1.5, 16).astype(jnp.bfloat16)
    _check(
        _normalized,
        rules,
        Q.astype(gain.dtype),
        K.astype(gain.dtype),
        gain,
        gain[::-1],
        POS,
    )


def test_frequency_mismatch():
    """Do not apply the default inverse rotation to a different frequency schedule."""
    program = jax.make_jaxpr(
        lambda q, k, p: RotaryPosEncoding(16, base=1e6)(q, k, t=p)
    )(Q, K, POS)
    assert Visitor(rope_transpose.TransposeRotation).visit(program) is program


def test_partial_frequency_schedule():
    """Keep uneven spatial sections when the last triple has no width angle."""
    pos = jnp.stack((POS, POS // 3, POS % 3))
    program = jax.make_jaxpr(
        lambda q, k, p: MRotaryPosEncoding(16, mrope_section=(5, 2, 1))(q, k, t=p)
    )(Q, K, pos)
    assert Visitor(rope_multiaxis.RepeatCoordinates).visit(program) is program
