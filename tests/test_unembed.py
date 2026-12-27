"""Compare the tiled projection and its custom VJP with dense JAX."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model import unembed


def _softcap(z):
    """Limit the scores in float32, even for bfloat16 projections."""
    return 15 * jnp.tanh(z.astype(jnp.float32) / 15)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("tokens,vocab", [(1, 5), (3, 5), (8, 16), (11, 19)])
@pytest.mark.parametrize("softcap", [False, True])
def test_unembed(monkeypatch, dtype, tokens, vocab, softcap):
    """Exercise partial loss chunks and padded projection chunks."""
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_PROJECTION_CHUNK", 8)
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_LOSS_CHUNK", 4)
    a, b = jax.random.split(jax.random.key(0))
    x = jax.random.normal(a, (2, tokens, 4)).astype(dtype)
    w = (jax.random.normal(b, (vocab, 4)) / 2).astype(dtype)
    t = jnp.arange(2 * tokens).reshape(2, tokens) % vocab
    t = t.at[0, ::2].set(-1).at[-1, -1].set(vocab - 1)

    def dense(x, w):
        logits = x @ w.T
        if softcap:
            logits = 15 * jnp.tanh(logits.astype(jnp.float32) / 15)
        logp = jax.nn.log_softmax(logits.astype(jnp.float32))
        selected = jnp.take_along_axis(logp, t[..., None], axis=-1)[..., 0]
        return logits, -jnp.where(t == -1, 0, selected).sum() / (t != -1).sum()

    def project(x, w):
        return unembed.unembed(x, w, t, score_transform=_softcap if softcap else None)

    logits, loss = unembed.unembed(x, w, score_transform=_softcap if softcap else None)
    assert loss is None
    expected = dense(x, w)
    np.testing.assert_array_equal(logits, expected[0])
    np.testing.assert_allclose(project(x, w)[1], expected[1], atol=2e-6)

    # Both outputs contribute gradients, including a non-unit loss multiplier.
    (actual, pullback) = jax.vjp(jax.jit(project), x, w)
    (_, reference) = jax.vjp(dense, x, w)
    assert actual[0].dtype == (jnp.float32 if softcap else dtype)
    np.testing.assert_allclose(actual[0], logits, rtol=2e-6 if softcap else 0)
    np.testing.assert_allclose(actual[1], expected[1], atol=2e-6)
    for g in (jnp.zeros_like(logits), logits / logits.size):
        cotangent = (g, jnp.float32(-2))
        for got, want in zip(pullback(cotangent), reference(cotangent)):
            assert got.dtype == want.dtype
            error = jnp.linalg.norm(got.astype(jnp.float32) - want.astype(jnp.float32))
            tolerance = 0.01 if dtype == jnp.bfloat16 else 2e-6
            assert error <= tolerance * jnp.linalg.norm(want.astype(jnp.float32))


@pytest.mark.parametrize("softcap", [False, True])
def test_ignored_targets(softcap):
    """A fully ignored batch contributes zero loss and gradients."""
    x = jnp.ones((3, 4), jnp.bfloat16)
    w = jnp.ones((5, 4), jnp.float32)
    t = jnp.full((3,), -1)
    loss, (dx, dw) = jax.jit(jax.value_and_grad(
        lambda x, w: unembed.unembed(x, w, t, score_transform=_softcap if softcap else None)[1], (0, 1)
    ))(x, w)
    assert loss == 0
    assert dx.dtype == x.dtype and dw.dtype == w.dtype
    assert jnp.all(dx == 0) and jnp.all(dw == 0)


@pytest.mark.parametrize("vocab", [256, 8192])
def test_bf16_target_rounding(vocab):
    """Keep the loss positive and the target gradient negative near certainty."""
    # The target dot product is 15.984375. BF16 rounds it to 16.
    # Using 16 for the target alone can make cross-entropy negative.
    x = jnp.ones((1, 32), jnp.bfloat16).at[0, 0].set(0.96875)
    w = jnp.zeros((vocab, 32), jnp.bfloat16).at[0].set(0.5)
    t = jnp.zeros((1,), jnp.int32)
    step = jax.jit(jax.value_and_grad(
        lambda x, w, t: unembed.cross_entropy_from_residuals(x, w, t)[1], argnums=1
    ))
    loss, dw = step(x, w, t)
    expected = np.log1p((vocab - 1) * np.exp(-16.0))
    np.testing.assert_allclose(loss, expected, atol=2e-6)
    assert dw[0, 1] < 0


@pytest.mark.parametrize("softcap", [False, True])
def test_logits_gradient(monkeypatch, softcap):
    """A caller can use just the logits, even when it supplied targets."""
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_PROJECTION_CHUNK", 8)
    x = jnp.arange(40, dtype=jnp.float32).reshape(2, 5, 4)
    w = jnp.eye(4)
    t = jnp.full((2, 5), -1)
    logits = lambda x, w: unembed.unembed(x, w, t, score_transform=_softcap if softcap else None)[0].sum()
    dx, dw = jax.jit(jax.grad(logits, (0, 1)))(x, w)
    expected = 1 - jnp.tanh(x / 15) ** 2 if softcap else jnp.ones_like(x)
    np.testing.assert_allclose(dx, expected, atol=3e-7 if softcap else 0, rtol=0)
    np.testing.assert_allclose(
        dw, expected.reshape(-1, 4).T @ x.reshape(-1, 4), rtol=1e-6 if softcap else 0
    )


@pytest.mark.parametrize("softcap", [False, True])
def test_loss_only_projection(softcap):
    """The loss and its two gradients only need three matrix products."""
    x = jax.ShapeDtypeStruct((2, 8192, 2048), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((128256, 2048), jnp.bfloat16)
    t = jax.ShapeDtypeStruct((2, 8192), jnp.int32)
    loss = lambda x, w, t: unembed.unembed(x, w, t, score_transform=_softcap if softcap else None)[1]
    step = jax.jit(jax.value_and_grad(loss, (0, 1)))
    program = step.lower(x, w, t).as_text()
    assert program.count("stablehlo.dot_general") == 3
    assert "16384x128256" not in program
    assert "2x8192x128256" not in program
    both = jax.jit(lambda x, w, t: unembed.unembed(x, w, t, score_transform=_softcap if softcap else None))
    both = both.lower(x, w, t).as_text()
    assert both.count("stablehlo.dot_general") == 1


@pytest.mark.parametrize("axes,projection,loss", [
    (None, 4, 2),
    ("host", 8, 4),
    (("host", "data"), 16, 8),
])
def test_local_chunk_sizes(monkeypatch, axes, projection, loss):
    """Keep the local batch size when the trainer exits the Flax rules."""
    import flax.linen as nn
    from jax.sharding import AbstractMesh, AxisType

    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_PROJECTION_CHUNK", 32)
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_LOSS_CHUNK", 16)
    x = jax.ShapeDtypeStruct((8, 64, 4), jnp.float32)
    w = jax.ShapeDtypeStruct((17, 4), jnp.float32)
    t = jax.ShapeDtypeStruct((8, 64), jnp.int32)

    @jax.checkpoint
    def step(x, w, t):
        with nn.logical_axis_rules((("batch", axes),)):
            return unembed.unembed(x, w, t)[1]

    mesh = AbstractMesh((2, 2), ("host", "data"), axis_types=(AxisType.Auto,) * 2)
    with jax.sharding.use_abstract_mesh(mesh):
        program = jax.jit(jax.value_and_grad(step, (0, 1))).lower(x, w, t).as_text()
    assert f"tensor<8x{projection}x17xf32>" in program
    assert f"tensor<8x{loss}x17xf32>" in program


@pytest.mark.parametrize("length,projection", [(12, 4), (15, 5)])
def test_projection_alignment(monkeypatch, length, projection):
    """Fit two complete loss chunks unless that would add a projection."""
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_PROJECTION_CHUNK", 16)
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_LOSS_CHUNK", 8)
    # Three examples give five positions per projection and two per loss chunk.
    x = jax.ShapeDtypeStruct((3, length, 4), jnp.float32)
    w = jax.ShapeDtypeStruct((17, 4), jnp.float32)
    t = jax.ShapeDtypeStruct((3, length), jnp.int32)
    program = jax.jit(unembed.unembed).lower(x, w, t).as_text()
    assert f"tensor<3x{projection}x17xf32>" in program


@pytest.mark.parametrize("batch_axes", ["examples", ("examples", "replicas")])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("softcap", [False, True])
def test_unembed_sharded_batch(monkeypatch, batch_axes, dtype, softcap):
    """Scan local tokens and normalize across replicas, including empty ones."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    if jax.device_count() < 4:
        pytest.skip("Use JAX_NUM_CPU_DEVICES=4 to test data parallelism")
    mesh = jax.make_mesh(
        (2, 2), ("examples", "replicas"), devices=jax.devices()[:4],
        axis_types=(jax.sharding.AxisType.Auto,) * 2,
    )
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_PROJECTION_CHUNK", 8)
    monkeypatch.setattr(unembed, "NUM_TOKENS_PER_LOSS_CHUNK", 4)
    x = jax.random.normal(jax.random.key(0), (4, 11, 8)).astype(dtype)
    w = jax.random.normal(jax.random.key(1), (17, 8)).astype(dtype)
    t = jnp.arange(44).reshape(4, 11) % 17
    t = t.at[:2].set(-1).at[2, :8].set(-1)
    loss = lambda x, w, t: unembed.unembed(x, w, t, score_transform=_softcap if softcap else None)[1]
    step = jax.value_and_grad(loss, (0, 1))
    expected = jax.jit(step)(x, w, t)

    batch = NamedSharding(mesh, P(batch_axes))
    replicated = NamedSharding(mesh, P())
    inputs = jax.device_put((x, w, t), (batch, replicated, batch))
    sharded = jax.jit(step, out_shardings=(replicated, (batch, replicated)))
    compiled = sharded.lower(*inputs).compile()
    # Each device already has its examples and a copy of the weights.
    assert "all-gather" not in compiled.as_text()
    actual = compiled(*inputs)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if a.dtype == jnp.bfloat16:
            error = jnp.linalg.norm(a.astype(float) - b.astype(float))
            assert error <= 0.01 * jnp.linalg.norm(b.astype(float))
        else:
            np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
