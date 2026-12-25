"""Check paired RoPE against the full-width rotation and its gradients."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.layers.mrope import MRotaryPosEncoding
from theseus.model.layers.rope import RotaryPosEncoding


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("width", [8, 16])
@pytest.mark.parametrize("multimodal", [False, True])
def test_rotary_pairs(dtype, width, multimodal):
    """Rotate eight features with unequal query and key head counts."""
    positions = jnp.array([[0, 1, 2], [-3, -2, -1]])
    if multimodal:
        rope = MRotaryPosEncoding(
            width, partial_rotary_factor=8 / width, mrope_section=(2, 1, 1)
        )
        positions = jnp.stack((positions, positions + 3, positions + 7))
        channels = positions[jnp.array([0, 1, 2, 0])].transpose(1, 2, 0)
    else:
        rope = RotaryPosEncoding(width, partial_rotary_factor=8 / width)
        channels = positions[..., None]

    angles = (channels + 1) * rope.inv_freq
    full = jnp.tile(angles, 2)[:, :, None, :]

    def reference(x):
        prefix = x[..., :8]
        quarter_turn = jnp.concatenate((-prefix[..., 4:], prefix[..., :4]), axis=-1)
        rotated = prefix * jnp.cos(full) + quarter_turn * jnp.sin(full)
        return jnp.concatenate((rotated, x[..., 8:]), axis=-1)

    rng = np.random.default_rng(42)
    q, k = (
        jnp.asarray(rng.normal(size=(2, 3, heads, width)), dtype)
        for heads in (4, 2)
    )
    outputs, backward = jax.vjp(lambda q, k: rope(q, k, pos_offset=1, t=positions), q, k)
    cotangents = tuple(jnp.asarray(rng.normal(size=x.shape), jnp.float32) for x in outputs)
    grads = backward(cotangents)
    for x, y, dy, dx in zip((q, k), outputs, cotangents, grads):
        expected, pullback = jax.vjp(reference, x)
        assert y.dtype == expected.dtype == jnp.float32
        assert dx.dtype == dtype
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_array_equal(dx, pullback(dy)[0])


def test_apply_rotary_uses_one_angle_per_pair():
    """Turn the first pair by 90 degrees and leave the second pair alone."""
    rope = RotaryPosEncoding(4)
    q = jnp.array([[[[1.0, 2.0, 3.0, 4.0]]]])
    angles = jnp.array([[[jnp.pi / 2, 0.0]]])
    queries, keys = rope.apply_rotary(q, -q, angles)
    expected = jnp.array([[[[-3.0, 2.0, 1.0, 4.0]]]])
    np.testing.assert_allclose(queries, expected, atol=1e-6)
    np.testing.assert_allclose(keys, -expected, atol=1e-6)
