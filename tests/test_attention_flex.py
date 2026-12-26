"""Test the generated GPU program and the tiled math independently of hardware."""

import jax
from jax import export
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.attention import dwim
from theseus.model.attention.backend import BaseAttentionBackend, FlexAttention
from theseus.model.attention.backend.base import Inputs
from theseus.model.attention.backend.flex import gradients, pipeline
from theseus.model.attention.backend.flex.mma import Blackwell, Hopper
from theseus.model.attention.backend.flex.tiles import TileList
from theseus.model.attention.mask import Causal, CausalWindow, Mask


class Alternating(Mask):
    """Give adjacent heads different key sets."""

    def __call__(self, i, j, head=None):
        return (j % 2) == (head % 2)


class SparseHistory(Causal):
    """Skip alternating key tiles and give the first query tile no keys."""

    def __call__(self, i, j, head=None):
        return (i >= 64) & (j <= i) & ((j // 64) % 2 == head % 2)


class Empty(Mask):
    """Exclude every key, including the query's own key."""

    def __call__(self, i, j, head=None):
        return j < 0


class Neighborhood(Mask):
    """Read a different number of keys on either side of each query."""

    @property
    def key_offsets(self):
        """Include 70 earlier keys and 33 later keys."""
        return -70, 33


@pytest.mark.parametrize("mask", [SparseHistory(), Empty(), Neighborhood(), CausalWindow(window=1)])
@pytest.mark.parametrize("rows,columns", [(64, 64), (128, 64), (64, 128), (128, 128)])
@pytest.mark.parametrize("transpose", [False, True])
def test_fetch_order(mask, rows, columns, transpose):
    """Fetch exactly the nonempty tiles in both directions, including partial tiles."""
    args = (mask, 512, 2, rows, columns)
    tiles = TileList.new(*args, transpose=transpose)
    assert tiles is TileList.new(*args, transpose=transpose)
    i = np.arange(512)
    for head in range(2):
        table = np.broadcast_to(mask(i[:, None], i[None, :], head=head), (512, 512))
        if transpose:
            table = table.T
        blocks = table.reshape(512 // rows, rows, 512 // columns, columns)
        for tile, active in enumerate(blocks.any(axis=(1, 3))):
            start, stop = tiles.bounds(head, jnp.int32(tile * rows))
            if rows == columns:
                assert tiles.square_bounds(head, jnp.int32(tile)) == (start, stop)
            actual = [tiles.tile_number(k) for k in range(start, stop)]
            np.testing.assert_array_equal(actual, np.flatnonzero(active))


@pytest.mark.parametrize("mask", [CausalWindow(window=2), Alternating(), SparseHistory(), Empty(), Neighborhood()])
@pytest.mark.parametrize("kind", ["NVIDIA H100", "NVIDIA B200"])
def test_auto_flex(monkeypatch, mask, kind):
    """Supported GPUs use Flex for windowed and custom masks unless explicitly disabled."""
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    device = jax.sharding.AbstractDevice(kind, None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    # A two-token window is cuDNN-eligible, even when exporting on CPU.
    monkeypatch.setattr(jax.nn, "dot_product_attention", lambda q, k, v, **kw: q)
    q = jax.ShapeDtypeStruct((1, 256, 4, 64), jnp.bfloat16)

    def lower(backend):
        f = jax.jit(lambda x: dwim(Inputs.new(x, x, x, mask=mask), backend=backend))
        with jax.sharding.use_abstract_mesh(mesh):
            return export.export(f, platforms=["cuda"])(q).mlir_module()

    assert "mosaic_gpu" in lower("auto")
    assert "mosaic_gpu" not in lower("builtin")
    monkeypatch.setenv("THESEUS_PURE_JAX", "1")
    assert "mosaic_gpu" not in lower("auto")


@pytest.mark.parametrize("kind", ["NVIDIA H100", "NVIDIA B200"])
@pytest.mark.parametrize("mask", [Causal(), CausalWindow(window=95), Mask()])
def test_auto_padding(monkeypatch, kind, mask):
    """Both padded and plain calls fall back to Mosaic when CuTe is unavailable."""
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    device = jax.sharding.AbstractDevice(kind, None, "gpu")
    # Mosaic checks local shared memory even when exporting for another GPU.
    monkeypatch.setattr(jax, "local_devices", lambda: [device])
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    q = jax.ShapeDtypeStruct((2, 256, 4, 128), jnp.bfloat16)
    pad = jax.ShapeDtypeStruct((2, 256), jnp.bool_)

    # JAX probes the installed cuDNN version even when exporting on CPU.
    monkeypatch.setattr(jax.nn, "dot_product_attention", lambda q, k, v, **kw: q)

    def lower(padding, backend="auto"):
        f = jax.jit(lambda x, p: dwim(Inputs.new(x, x, x, mask=mask, padding_mask=p), backend=backend))
        with jax.sharding.use_abstract_mesh(mesh):
            return export.export(f, platforms=["cuda"])(q, padding).mlir_module()

    assert "mosaic_gpu" in lower(pad)
    assert "mosaic_gpu" in lower(None)
    assert "mosaic_gpu" not in lower(pad, "cudnn")
    assert "mosaic_gpu" not in lower(None, "builtin")
    monkeypatch.setenv("THESEUS_PURE_JAX", "1")
    assert "mosaic_gpu" not in lower(None)
    monkeypatch.delenv("THESEUS_PURE_JAX")
    monkeypatch.setenv("THESEUS_ATTN_BACKEND", "cudnn")
    assert "mosaic_gpu" not in lower(None)
    assert "mosaic_gpu" in lower(None, "flex")
    monkeypatch.setenv("THESEUS_ATTN_BACKEND", "flex")
    assert "mosaic_gpu" in lower(None)


@pytest.mark.parametrize("kind,instruction", [("NVIDIA H100", "wgmma"), ("NVIDIA B200", "tcgen05")])
@pytest.mark.parametrize("width,dtype", [(64, jnp.bfloat16), (128, jnp.bfloat16), (64, jnp.float16), (128, jnp.float16)])
@pytest.mark.parametrize("mask", [Causal(), Mask(), CausalWindow(window=95), SparseHistory()])
def test_cuda_lowering(monkeypatch, kind, instruction, width, dtype, mask):
    """Verify that an explicit Flex request reaches the requested GPU kernel."""
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    device = jax.sharding.AbstractDevice(kind, None, "gpu")
    # Mosaic checks local shared memory even when exporting for another GPU.
    monkeypatch.setattr(jax, "local_devices", lambda: [device])
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    q = jax.ShapeDtypeStruct((2, 256, 4, width), dtype)
    k = jax.ShapeDtypeStruct((2, 256, 2, width), dtype)
    padding = jax.ShapeDtypeStruct((2, 256), jnp.bool_)
    f = jax.jit(lambda q, k, v, pad: dwim(
        Inputs.new(q, k, v, mask=mask, padding_mask=pad),
        backend="flex",
    ))
    with jax.sharding.use_abstract_mesh(mesh):
        ir = export.export(f, platforms=["cuda"])(q, k, k, padding).mlir_module()
    assert "mosaic_gpu" in ir and "cp.async" in ir and instruction in ir


@pytest.mark.parametrize("mask,padded", [
    (Causal(), False), (Mask(), False), (Causal(), True), (Mask(), True),
    (CausalWindow(window=45), True), (Alternating(), True),
    (SparseHistory(), True), (Empty(), True), (Neighborhood(), True),
])
@pytest.mark.parametrize("width", [64, 128])
@pytest.mark.parametrize("mma", [Hopper, Blackwell])
def test_tiled_pipeline(monkeypatch, width, mask, padded, mma):
    """Check masking, softmax and tile boundaries for both GPU layouts on CPU."""
    from jax.experimental.pallas import mosaic_gpu as gpu
    from jax._src.pallas.mosaic_gpu import core
    from functools import partial
    from jax._src.pallas.mosaic_gpu.interpret.params import InterpretGPUParams

    # JAX 0.10's CPU interpreter lacks layout_cast and transposed SMEM refs.
    # Transpose the K tile after reading it out of simulated shared memory.
    monkeypatch.setattr(core, "layout_cast", lambda x, *a, **kw: x)
    monkeypatch.setattr(gpu, "layout_cast", lambda x, *a, **kw: x)
    monkeypatch.setattr(gpu, "transpose_ref", lambda ref, axes: ref)
    # The CPU interpreter has no tensor memory or register-operand WGMMA.
    # Keep both tile layouts and substitute just the hardware operations.
    def scores(query, keys, scratch):
        products = jnp.dot(query[...], keys[...].T, preferred_element_type=jnp.float32)
        if mma is Hopper:
            return products
        scratch[0][...] = products

    def accumulate(prior, pending, scale, weights, values, values_ready, scratch):
        gpu.barrier_wait(values_ready)
        update = jnp.dot(weights.astype(values.dtype), values[...], preferred_element_type=jnp.float32)
        return prior * scale[:, None] + update

    # Save one score tile so Blackwell can queue the next one.
    storage = (gpu.SMEM((mma.ROWS, mma.COLUMNS), jnp.float32),) if mma is Blackwell else ()
    monkeypatch.setattr(mma, "scratch", lambda width, dtype: storage)
    if mma is Blackwell:
        monkeypatch.setattr(mma, "wait_scores", lambda pending, scratch: scratch[0][...])
    monkeypatch.setattr(mma, "zero", lambda width: jnp.zeros((mma.ROWS, width), jnp.float32))
    monkeypatch.setattr(mma, "scores", scores)
    monkeypatch.setattr(mma, "accumulate", accumulate)
    monkeypatch.setattr(mma, "finish", lambda prior, pending, scratch: prior)
    q = jax.random.normal(jax.random.key(1), (2, 256, 2, width), jnp.bfloat16)
    k, v = jax.random.normal(jax.random.key(2), (2, 2, 256, 1, width), jnp.bfloat16)
    pad = None
    if padded:
        pad = jnp.arange(256)[None] >= jnp.array([[133], [256]])
        pad = pad.at[0, 159:163].set(False)
    expected = BaseAttentionBackend()(q, k, v, mask=mask, padding_mask=pad)
    # Only the attention kernel uses Mosaic. The tile list builder
    # runs in the ordinary Triton interpreter on CPU.
    monkeypatch.setattr(gpu, "kernel", partial(gpu.kernel, interpret=InterpretGPUParams()))
    actual, normalizer = pipeline.tiled_attention(q, k, v, pad, mask, mma, save_normalizer=True)
    assert normalizer.shape == (2, 2, 256) and normalizer.dtype == jnp.float32
    scores = jnp.einsum("bthd,bshd->bhts", q.astype(float), k.astype(float)) / width**0.5
    keep = Inputs(q, k, v, mask, pad, None).visibility()
    if keep is not None:
        scores = jnp.where(keep, scores, -jnp.inf)
    expected_log = jax.nn.logsumexp(scores, axis=-1)
    expected_log = jnp.where(jnp.isfinite(expected_log), expected_log * jnp.log2(jnp.e), 0)
    np.testing.assert_allclose(normalizer, expected_log, atol=2e-5)
    if padded:
        np.testing.assert_array_equal(normalizer[1], 0)
        np.testing.assert_array_equal(actual[1], 0)
    np.testing.assert_allclose(actual.astype(float), expected.astype(float),
                               atol=0.02, rtol=0.02)


@pytest.mark.parametrize("mask", [Mask(), Causal(), CausalWindow(window=95), Alternating(), SparseHistory(), Empty(), Neighborhood()])
def test_flex_pullback(monkeypatch, mask):
    """Check Triton's plain forward and gradients, including an all-padding row."""
    from jax.experimental import pallas as pl
    from theseus.model.utils import current_chip

    # Interpret all three Triton calls on the test device.
    monkeypatch.setattr(FlexAttention, "TRITON_CHIPS", (current_chip(),))
    pallas_call = pl.pallas_call
    monkeypatch.setattr(pl, "pallas_call", lambda *args, **kwargs:
                        pallas_call(*args, **(kwargs | {"interpret": True})))
    q, dy = jax.random.normal(jax.random.key(3), (2, 2, 256, 4, 64), jnp.bfloat16)
    k, v = jax.random.normal(jax.random.key(2), (2, 2, 256, 2, 64), jnp.bfloat16)
    pad = jnp.arange(256)[None] >= jnp.array([[69], [256]])

    def run(backend):
        def loss(q, k, v):
            y = backend.compute(Inputs(q, k, v, mask, pad, None))
            return jnp.sum(y.astype(float) * dy), y

        return jax.jit(jax.grad(loss, (0, 1, 2), has_aux=True))(q, k, v)

    actual = run(FlexAttention(forward="native"))
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(run(BaseAttentionBackend()))):
        np.testing.assert_allclose(a.astype(float), b.astype(float), atol=0.03, rtol=0.03)


@pytest.mark.parametrize("groups", [1, 8])
def test_normalize_before_fp16_gradient_cast(groups):
    """A uniform softmax divides a 131072 score derivative by 128 before casting."""
    q = jnp.zeros((1, 128, groups, 64), jnp.float16)
    k = jnp.ones((1, 128, 1, 64), q.dtype).at[:, ::2].set(-1)
    dy = jnp.full_like(q, 2048)
    pad = jnp.ones((1, 128), jnp.bool_)
    normalizer = jnp.full((1, groups, 128), 7., jnp.float32)
    dq, dk, dv = gradients.tiled_gradients(q, k, k, q, dy, pad, Mask(),
                                          normalizer, interpret=True)
    assert dk.shape == dv.shape == k.shape
    np.testing.assert_array_equal(dq, 16384)
    np.testing.assert_array_equal(dk, 0)
    np.testing.assert_array_equal(dv, groups * 2048)


@pytest.mark.parametrize("width", [32, 64, 128])
def test_configured_gradient_tiles(width):
    """Exercise the requested tile across both gradient loops and a window boundary."""
    from theseus.config import build, configuration, configure
    from theseus.model.attention.backend.flex.base import GradientTiles

    cfg = build(FlexAttention)
    cfg.architecture.attention.kernel.flex.backward_tile = width
    with configuration(cfg):
        backend = configure(FlexAttention)
    assert backend.backward_tile == width
    q = jnp.zeros((1, 128, 1, 64), jnp.bfloat16)
    pad = jnp.ones((1, 128), jnp.bool_)
    normalizer = jnp.log2(jnp.minimum(jnp.arange(1, 129), 95))[None, None, :]
    dq, dk, dv = gradients.tiled_gradients(
        q, q, q, q, jnp.ones_like(q), pad, CausalWindow(window=95), normalizer,
        tiles=GradientTiles(backend.backward_tile, backend.num_warps, backend.num_stages),
        interpret=True,
    )
    np.testing.assert_array_equal(dq, 0)
    np.testing.assert_array_equal(dk, 0)
    np.testing.assert_allclose(dv.astype(float).sum(1), 128, atol=0.25)


@pytest.mark.parametrize("rows", [64, 128])
def test_causal_schedule(rows):
    """Every row runs once. Start with the largest causal prefix."""
    plan = TileList.new(Causal(), 512, 1, rows, 128)
    blocks = list(range(512 // rows))
    assert [plan.query_tile(i) for i in blocks] == blocks[::-1]
    window = TileList.new(CausalWindow(window=95), 512, 1, rows, 128)
    assert [window.query_tile(i) for i in blocks] == blocks


@pytest.mark.parametrize("transpose", [False, True])
def test_tile_visibility(transpose):
    """Both gradient directions check the causal diagonal and exclude padded keys."""
    mask = Causal()
    plan = TileList.new(mask, 512, 1, 64, 128, transpose=transpose)
    i, j = jnp.arange(64)[:, None], jnp.arange(128)[None, :]
    if transpose:
        i, j = j, i
    valid = j > 2
    visible = plan.visibility(mask, i, j, 0, valid)
    np.testing.assert_array_equal(visible, valid & (j <= i))
