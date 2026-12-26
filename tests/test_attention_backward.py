"""Check the numerical tile loops separately from native tensor-core instructions."""

import jax
from jax import export
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model.attention.backend import BaseAttentionBackend, FlexAttention
from theseus.model.attention.backend.base import Inputs, QueryHeads
from theseus.model.attention.backend.flex.gradients.mosaic import Mosaic
from theseus.model.attention.backend.flex.mma.bwd import Blackwell, Hopper
from theseus.model.attention.backend.flex.gradients.base import ModifierVJP
from theseus.model.attention.modifier import ALiBi, FetchWith, Modifier, Softcap
from theseus.model.attention.mask import Causal, CausalWindow, Mask


class Stripes(Mask):
    """Leave the first block empty and assign the rest by query head."""

    def __call__(self, i, j, head=None):
        return (i >= 128) & (j // 64 % 2 == head % 2)


@pytest.fixture(params=[None, Softcap, ALiBi])
def modifier(request):
    """Use the same two-head configuration for lowering and numerical tests."""
    if request.param is None:
        return None
    cfg = build(ALiBi, Softcap)
    cfg.architecture.n_head = 2
    cfg.architecture.softcap = 1.5
    with configuration(cfg):
        return configure(request.param)


@pytest.mark.parametrize(
    "settings,backward",
    [
        ({}, "mosaic"),
        ({"backward": "mosaic"}, "mosaic"),
        ({"backward": "triton"}, "triton"),
        ({"backward_tile": 32}, "triton"),
        ({"num_warps": 8}, "triton"),
        ({"num_stages": 3}, "triton"),
    ],
)
def test_backward_selection(settings, backward, modifier):
    """Check which kernels the Flex pullback actually launches for each setting."""
    device = jax.sharding.AbstractDevice("NVIDIA H100", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    backend = FlexAttention(**settings)
    q = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 128, 1, 64), jnp.bfloat16)

    def apply(q, k, v):
        return backend.compute(Inputs.new(q, k, v, mask=Causal(), padding_mask=None, offset=None, modifier=modifier))

    def step(q, k, v, dy):
        y, backward = jax.vjp(apply, q, k, v)
        return y, *backward(dy)

    with jax.sharding.use_abstract_mesh(mesh):
        triton = export.DisabledSafetyCheck.custom_call("__gpu$xla.gpu.triton")
        ir = export.export(jax.jit(step), platforms=["cuda"], disabled_checks=(triton,))(
            q, k, k, q
        ).mlir_module()
    assert ir.count("custom_call @mosaic_gpu") == (3 if backward == "mosaic" else 1)
    assert ir.count("custom_call @__gpu$xla.gpu.triton") == (2 if backward == "triton" else 0)


@pytest.mark.parametrize(
    "mma,kind,instruction",
    [
        (Hopper, "NVIDIA H100", "wgmma"),
        (Blackwell, "NVIDIA B200", "tcgen05"),
    ],
)
@pytest.mark.parametrize("mask", [Causal(), CausalWindow(window=95), Stripes(), Mask()])
@pytest.mark.parametrize("width,padded", [(64, False), (128, True)])
@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_backward_lowering(mma, kind, instruction, mask, width, padded, dtype, monkeypatch):
    """Require native matrix products in both backward kernels without a forward call."""
    device = jax.sharding.AbstractDevice(kind, None, "gpu")
    # Mosaic checks local shared memory even when exporting for another GPU.
    monkeypatch.setattr(jax, "local_devices", lambda: [device])
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    q = jax.ShapeDtypeStruct((2, 256, 4, width), dtype)
    k = jax.ShapeDtypeStruct((2, 256, 2, width), dtype)
    pad = jax.ShapeDtypeStruct((2, 256), jnp.bool_) if padded else None

    def pullback(q, k, v, dy, pad, y, logsum):
        return Mosaic(mma).compute(
            q, k, v, y, dy, pad, mask, logsum, query_heads=QueryHeads(4)
        )

    logsum = jax.ShapeDtypeStruct((2, 4, 256), jnp.float32)
    with jax.sharding.use_abstract_mesh(mesh):
        ir = export.export(jax.jit(pullback), platforms=["cuda"])(
            q, k, k, q, pad, q, logsum
        ).mlir_module()
    kernels = [line for line in ir.splitlines() if "custom_call @mosaic_gpu" in line]
    assert len(kernels) == 2
    assert all(instruction in kernel for kernel in kernels)
    assert "gpu.triton" not in ir


@pytest.fixture(params=[Hopper, Blackwell])
def simulated_mma(monkeypatch, request):
    """Interpret the Mosaic loops on CPU, replacing hardware matrix products."""
    mma = request.param
    from jax.experimental.pallas import mosaic_gpu as gpu
    from jax._src.pallas.mosaic_gpu import core
    from jax._src.pallas.mosaic_gpu.interpret.params import force_gpu_interpret_mode
    from theseus.model.attention.backend.flex import tiles

    # The Mosaic simulator only accepts scalar memory indices. Let the
    # ordinary Pallas interpreter run the separate Triton compaction step.
    partition = tiles.partition_tiles

    def partition_keys(*args):
        """Run the same vector gathers and scatters used on the GPU."""
        with force_gpu_interpret_mode(None):
            return partition(*args)

    monkeypatch.setattr(tiles, "partition_tiles", partition_keys)

    monkeypatch.setattr(core, "layout_cast", lambda x, *a, **kw: x)
    monkeypatch.setattr(gpu, "layout_cast", lambda x, *a, **kw: x)
    monkeypatch.setattr(gpu, "load", lambda ref, idx, **kw: ref[...])
    monkeypatch.setattr(
        mma, "scratch", lambda width, dtype, count: (None,) * count
    )

    def products(fixed, current, normalize, scratch):
        logits, dp = (
            jnp.dot(a[...], b[...].T, preferred_element_type=jnp.float32)
            for a, b in zip(fixed, current)
        )
        return normalize(logits), dp

    def accumulate(state, products, scratch):
        return tuple(
            acc + jnp.dot(a, b[...], preferred_element_type=jnp.float32)
            for acc, (a, b) in zip(state, products, strict=True)
        )

    monkeypatch.setattr(mma, "score_products", products)
    monkeypatch.setattr(mma, "accumulate", accumulate)
    if mma is Blackwell:
        # Use the inherited loop over the two simulated products, without TMEM.
        monkeypatch.delattr(mma, "accumulate_gradients")
    monkeypatch.setattr(
        mma, "zero", lambda width, scratch: (jnp.zeros((mma.ROWS, width)),) * len(scratch)
    )
    monkeypatch.setattr(mma, "finish", lambda state, index, scratch: state[index])

    return mma


@pytest.mark.parametrize("mask", [Causal(), CausalWindow(window=95), Stripes(), Mask()])
@pytest.mark.parametrize("padded", [False, True])
def test_backward_math(simulated_mma, mask, padded, modifier):
    """Substitute only MMA and layout primitives, then compare against dense autodiff."""
    from jax._src.pallas.mosaic_gpu.interpret.params import force_gpu_interpret_mode

    q, dy = jax.random.normal(jax.random.key(3), (2, 2, 256, 2, 64), jnp.bfloat16)
    k, v = jax.random.normal(jax.random.key(2), (2, 2, 256, 1, 64), jnp.bfloat16)
    pad = None
    if padded:
        pad = jnp.arange(256)[None] >= jnp.array([[69], [256]])
        pad = pad.at[0, 159:163].set(False)

    def attention(q, k, v):
        return BaseAttentionBackend()(q, k, v, mask=mask, padding_mask=pad, modifier=modifier)

    y, backward = jax.vjp(attention, q, k, v)
    scores = (
        jnp.einsum(
            "bthd,bshd->bhts", q.astype(float), jnp.repeat(k, 2, axis=2).astype(float)
        )
        / 8
    )
    tile = None
    if modifier is not None:
        tile = ModifierVJP(modifier.build_modification(q, k, None), None)
        scores = modifier.apply_to_scores(scores, q, k, None, None)
    i = jnp.arange(256)
    visible = mask(i[:, None], i[None, :], head=jnp.arange(2)[:, None, None])
    if pad is not None:
        visible = visible & pad[:, None, None, :]
    logsum = jax.nn.logsumexp(jnp.where(visible, scores, -jnp.inf), axis=-1)
    logsum = jnp.where(jnp.isfinite(logsum), logsum * jnp.log2(jnp.e), 0)
    with force_gpu_interpret_mode():
        actual = Mosaic(simulated_mma).compute(
            q, k, v, y, dy, pad, mask, logsum, query_heads=QueryHeads(2), modifier=tile
        )
    for value, expected in zip(actual, backward(dy)):
        np.testing.assert_allclose(
            value.astype(float), expected.astype(float), atol=0.03, rtol=0.03
        )
        if padded:
            np.testing.assert_array_equal(value[1], 0)


@pytest.mark.parametrize("side", [FetchWith.QUERY, FetchWith.KEYVALUE])
def test_mosaic_modifier_gradients(simulated_mma, side):
    """Check repeated score uses, two prefetched arrays and a shared weight."""
    from jax._src.pallas.mosaic_gpu.interpret.params import force_gpu_interpret_mode

    class Residual(Modifier):
        """Scale a nonlinear correction by the query or key token."""

        FETCH_WITH = side

        def setup(self):
            self.gain = self.param("gain", jax.nn.initializers.ones, ())

        def __call__(self, scores, i, j, head=None, modifications=None):
            scale, bias = modifications
            return scores + self.gain * scale * jnp.tanh(scores + bias)

    q, dy = jax.random.normal(jax.random.key(3), (2, 1, 256, 2, 64), jnp.float16)
    k, v = jax.random.normal(jax.random.key(2), (2, 1, 256, 1, 64), jnp.float16)
    gain = jnp.array(0.7)
    data = tuple(jax.random.normal(jax.random.key(1), (2, 1, 256)))
    mask = CausalWindow(window=93)
    pad = jnp.arange(256)[None, :] >= 69
    inputs = Inputs.new(q, k, v, mask=mask, padding_mask=pad, offset=None)
    visible = inputs.visibility()

    def dense(q, k, v, gain, data):
        scores = jnp.einsum("bqhd,bkd->bhqk", q, k[:, :, 0], preferred_element_type=jnp.float32) / 8
        scale, bias = (x[:, None, :, None] if side is FetchWith.QUERY
                       else x[:, None, None, :] for x in data)
        scores += gain * scale * jnp.tanh(scores + bias)
        logits = jnp.where(visible, scores, -1e30)
        p = jnp.where(visible, jax.nn.softmax(logits), 0)
        y = jnp.einsum("bhqk,bkd->bqhd", p, v[:, :, 0])
        return y.astype(q.dtype), jax.nn.logsumexp(logits, axis=-1) * jnp.log2(jnp.e)

    y, backward, normalizer = jax.vjp(dense, q, k, v, gain, data, has_aux=True)
    bound = Residual().bind({"params": {"gain": gain}})
    modifier = ModifierVJP(bound.build_modification(q, k, data), None)
    with force_gpu_interpret_mode():
        dq, dk, dv, dm = Mosaic(simulated_mma).compute(
            q, k, v, y, dy, pad, mask, normalizer, query_heads=QueryHeads(2), modifier=modifier
        )
    actual = (dq, dk, dv, dm.variables["params"]["gain"], dm.data)
    for got, expected in zip(jax.tree.leaves(actual), jax.tree.leaves(backward(dy)), strict=True):
        # Modifier gradients stay in FP32 even when attention rounds its output.
        tolerance = 5e-5 if expected.dtype == jnp.float32 else 0.003
        np.testing.assert_allclose(got, expected, atol=tolerance, rtol=tolerance)
