"""Run Pallas in the CPU interpreter and check chip selection separately."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.attention import dwim
from theseus.model.attention.backend import (
    BaseAttentionBackend, Builtin, FA4, FlexAttention, JaxTPU, JaxHopper, Tlex,
)
from theseus.model.attention.backend.base import Inputs
from theseus.model.attention.mask import Causal, CausalWindow, Mask


def arrays(width, length=128):
    q = jax.random.normal(jax.random.key(6), (2, length, 2, width), jnp.bfloat16)
    k, v = jax.random.normal(jax.random.key(5), (2, 2, length, 1, width), jnp.bfloat16)
    return q, k, v


@pytest.mark.parametrize("rule", [Causal(), CausalWindow(window=25), Mask()])
@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("backend", [JaxTPU(), Tlex(backward="fused")])
@pytest.mark.parametrize("width", [128, 256])
def test_splash(rule, padded, backend, width):
    """Check both gradient paths with two KV tiles and fully hidden rows."""
    q, k, v = arrays(width, length=256)
    pad = None
    if padded:
        pad = jnp.arange(256)[None] >= jnp.array([[11], [256]])
        pad = pad.at[0, 32:82].set(False)
    dy = jax.random.normal(jax.random.key(7), q.shape, q.dtype)

    def run(fn):
        def forward(*args):
            return fn(Inputs(*args, rule, pad, None))

        y, backward = jax.vjp(forward, q, k, v)
        return y, *backward(dy)

    expected = run(BaseAttentionBackend().compute)
    sizes = backend._splash_block_sizes(q.shape[1], rule)
    actual = run(partial(backend._compute_splash_attention, sizes=sizes, interpret=True))
    for a, b in zip(actual, expected):
        np.testing.assert_allclose(
            a.astype(jnp.float32), b.astype(jnp.float32), atol=0.04, rtol=0.04
        )


@pytest.mark.parametrize("backend,kind,platform", [
    (JaxHopper, "NVIDIA H100", "gpu"), (JaxTPU, "TPU v6 lite", "tpu")
])
def test_dispatch(monkeypatch, backend, kind, platform):
    x = jnp.zeros((1, 128, 1, 128), backend.DTYPES[0])
    target = jax.sharding.AbstractDevice(kind, None, platform)
    mesh = jax.sharding.AbstractMesh((1,), ("examples",), abstract_device=target)
    monkeypatch.setenv("THESEUS_ATTN_BACKEND", "pallas")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(backend, "compute", lambda self, inputs: "selected")
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "portable")
    with jax.sharding.use_abstract_mesh(mesh):
        assert dwim(Inputs.new(x, x, x)) == "selected"
        other = x.astype(jnp.bfloat16 if backend is JaxHopper else jnp.float16)
        assert dwim(Inputs.new(other, other, other)) == "portable"
        monkeypatch.setenv("THESEUS_PURE_JAX", "1")
        assert dwim(Inputs.new(x, x, x)) == "portable"


@pytest.mark.parametrize("backend,kind,platform", [
    (JaxHopper, "NVIDIA H100", "gpu"),
    (JaxTPU, "TPU v4", "tpu"),
    (Tlex, "TPU v6 lite", "tpu"),
    (FA4, "NVIDIA L40", "gpu"),
    (FlexAttention, "NVIDIA L40", "gpu"),
])
def test_instance_rejects_decode(backend, kind, platform):
    x = jnp.zeros((1, 128, 1, 128), backend.DTYPES[0])
    assert backend.supports(Inputs.new(x, x, x)) is True
    op = Inputs.new(x[:, :1], x, x, offset=jnp.array(4))
    assert backend.supports(op) is False
    device = jax.sharding.AbstractDevice(kind, None, platform)
    mesh = jax.sharding.AbstractMesh((1,), ("examples",), abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        with pytest.raises(ValueError, match="does not support"):
            dwim(op, backend=backend())


def test_supports_uses_only_metadata():
    def check(x, pad):
        inputs = Inputs.new(x, x, x, mask=Causal(), padding_mask=pad)
        assert FlexAttention.supports(inputs) is True
        assert FA4.supports(inputs) is False
        assert FA4.supports(inputs._replace(padding_mask=None)) is True
        assert JaxTPU.supports(inputs) is True
        assert Tlex.supports(inputs) is True
        assert JaxHopper.supports(inputs) is False

    x = jax.ShapeDtypeStruct((1, 128, 1, 128), jnp.bfloat16)
    pad = jax.ShapeDtypeStruct((1, 128), jnp.bool_)
    assert not jax.make_jaxpr(check)(x, pad).jaxpr.eqns


@pytest.mark.parametrize("kind", ["NVIDIA B100", "NVIDIA B200"])
def test_blackwell_uses_cudnn_for_jax_hopper_request(monkeypatch, kind):
    monkeypatch.setenv("THESEUS_ATTN_BACKEND", "jax_hopper")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    x = jnp.ones((1, 128, 2, 64), jnp.float16)
    target = jax.sharding.AbstractDevice(kind, None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.setattr(jax.nn, "dot_product_attention",
                        lambda *args, **kwargs: kwargs["implementation"])
    with jax.sharding.use_abstract_mesh(mesh):
        assert dwim(Inputs.new(x, x, x)) == "cudnn"


def test_jax_hopper_training_config(monkeypatch):
    from jax.experimental.pallas.ops.gpu import attention_mgpu

    monkeypatch.setattr(attention_mgpu, "attention", lambda q, k, v, config: config)
    x = jnp.ones((1, 128, 2, 64), jnp.float16)
    inputs = Inputs(x, x, x, Mask(), None, None)
    assert JaxHopper().compute(inputs).has_backward_blocks
    for op in [Inputs.new(x, x, x, mask=Causal()),
               Inputs.new(x, x, x, padding_mask=jnp.arange(128)[None] > 5)]:
        assert JaxHopper.supports(op) is False


def test_configured_hopper_tiles(monkeypatch):
    """An explicit backend wins over the environment and reads the active config."""
    from jax.experimental.pallas.ops.gpu import attention_mgpu
    from theseus.config import build, configuration, configure

    cfg = build(JaxHopper, JaxTPU)
    kernel = cfg.architecture.attention.kernel
    assert kernel.block_q == "auto"
    assert kernel.jax_hopper.max_concurrent_steps == 2
    assert kernel.jax_tpu.block_kv_compute == "auto"
    with configuration(cfg):
        assert configure(JaxHopper).block_sizes(256).block_q == 64
        assert configure(JaxTPU).block_sizes(256).block_q == 128

    kernel.block_q = 128
    kernel.block_kv_dq = 128
    kernel.jax_hopper.max_concurrent_steps = 3
    monkeypatch.setenv("THESEUS_ATTN_BACKEND", "xla")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(attention_mgpu, "attention", lambda q, k, v, config: config)
    monkeypatch.setattr(jax.nn, "dot_product_attention",
                        lambda *args, **kw: kw["implementation"])
    x = jnp.ones((1, 256, 2, 64), jnp.float16)
    target = jax.sharding.AbstractDevice("NVIDIA H100", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("examples",), abstract_device=target)
    with configuration(cfg), jax.sharding.use_abstract_mesh(mesh):
        assert dwim(Inputs.new(x, x, x)) == "xla"
        assert dwim(Inputs.new(x, x, x), backend="builtin") == "cudnn"
        config = dwim(Inputs.new(x, x, x), backend="jax_hopper")
        assert config.block_q == config.block_kv_dq == 128
        assert config.max_concurrent_steps == 3
        short = x[:, :128]
        assert dwim(Inputs.new(short, short, short), backend="jax_hopper") == "cudnn"

    # JAX's local grid already owns both names. A shard must never use
    # its device index to choose a local example or head.
    for axis in ("batch", "heads"):
        mesh = jax.sharding.AbstractMesh((2,), (axis,), abstract_device=target)
        with configuration(cfg), jax.sharding.use_abstract_mesh(mesh):
            assert dwim(Inputs.new(x, x, x), backend="jax_hopper") == "cudnn"


def test_configured_splash_tiles(monkeypatch):
    """Check overridden Splash memory and compute sizes at the JAX call."""
    from jax.experimental.pallas.ops.tpu import splash_attention
    from theseus.config import build, configuration, configure

    cfg = build(JaxHopper, JaxTPU)
    kernel = cfg.architecture.attention.kernel
    kernel.block_kv = 256
    kernel.jax_tpu.block_kv_compute = 256
    x = jnp.ones((1, 256, 1, 128), jnp.bfloat16)
    inputs = Inputs(x, x, x, Causal(), None, None)
    calls = []

    def make_kernel(mask, *, block_sizes, **kwargs):
        calls.append(block_sizes)
        return lambda q, k, v: q

    monkeypatch.setattr(splash_attention, "make_splash_mha", make_kernel)
    with configuration(cfg):
        configure(JaxTPU).compute(inputs)
        assert calls[0].block_kv == calls[0].block_kv_compute == 256
        assert calls[0].block_q == 128
        kernel.block_kv = 128
        np.testing.assert_array_equal(configure(JaxTPU).compute(inputs),
                                      Builtin().compute(inputs))
        assert len(calls) == 1


def test_hopper_scales_queries_before_mosaic(monkeypatch):
    """Use JAX's own unscaled Mosaic reference to verify the wrapper on CPU."""
    from jax.experimental.pallas.ops.gpu import attention_mgpu

    def reference(q, k, v, config):
        return attention_mgpu.attention_reference(q, k, v)

    monkeypatch.setattr(attention_mgpu, "attention", reference)
    q, k, v = jax.random.normal(jax.random.key(42), (3, 1, 128, 2, 64), jnp.float16)
    actual = JaxHopper().compute(Inputs(q, k, v, Mask(), None, None))
    expected = BaseAttentionBackend()(q, k, v)
    np.testing.assert_allclose(actual.astype(float), expected.astype(float), atol=0.001)


@pytest.mark.parametrize("kind,mask,backend", [
    ("TPU v4", CausalWindow(window=64), "jax_tpu"),
    ("TPU v6 lite", CausalWindow(window=64), "jax_tpu"),
    ("TPU v4", Causal(), "auto"),
    ("TPU v5 lite", Mask(), "auto"),
    ("TPU v5", Causal(), "auto"),
])
@pytest.mark.parametrize("width", [128, 256])
def test_splash_training_export(monkeypatch, kind, mask, backend, width):
    """Lower both passes for a TPU target and check that Splash survives dispatch."""
    from jax import export

    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)

    def train(q, k, v, dy):
        def forward(q, k, v):
            return dwim(Inputs.new(q, k, v, mask=mask), backend=backend)

        output, pullback = jax.vjp(forward, q, k, v)
        return output, *pullback(dy)

    q = jax.ShapeDtypeStruct((1, 512, 4, width), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 512, 2, width), jnp.bfloat16)
    target = jax.sharding.AbstractDevice(kind, None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    with jax.sharding.use_abstract_mesh(mesh):
        program = export.export(jax.jit(train), platforms=["tpu"])(q, k, k, q)
    ir = program.mlir_module().lower()
    assert "splash" in ir and "tpu_custom_call" in ir


def test_auto_splash_respects_window_and_config(monkeypatch):
    """Only auto selection uses the configured window threshold."""
    from theseus.config import build, configuration

    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(JaxTPU, "compute", lambda self, inputs: "splash")
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "builtin")
    target = jax.sharding.AbstractDevice("TPU v6 lite", None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    x = jnp.zeros((2, 512, 4, 128), jnp.bfloat16)
    window = CausalWindow(window=128)
    cfg = build(JaxTPU)
    with configuration(cfg), jax.sharding.use_abstract_mesh(mesh):
        assert dwim(Inputs.new(x, x, x, mask=window)) == "builtin"
        assert dwim(Inputs.new(x, x, x, mask=window), backend="jax_tpu") == "splash"
        cfg.architecture.attention.kernel.jax_tpu.auto_window_min_tokens = 512
        assert dwim(Inputs.new(x, x, x, mask=window)) == "splash"
        assert dwim(Inputs.new(x, x, x, mask=CausalWindow(window=129))) == "builtin"
        cfg.architecture.attention.kernel.jax_tpu.auto_window_max_width = 256
        assert dwim(Inputs.new(x, x, x, mask=CausalWindow(window=129))) == "splash"
        assert dwim(Inputs.new(x, x, x, mask=Causal())) == "builtin"
        monkeypatch.setenv("THESEUS_PURE_JAX", "1")
        assert dwim(Inputs.new(x, x, x, mask=window)) == "builtin"


@pytest.mark.parametrize("device,length,mask,load,compute", [
    ("TPU v6 lite", 2048, Causal(), 1024, 256),
    ("TPU v6 lite", 2048, Mask(), 1024, 256),
    ("TPU v6 lite", 2048, CausalWindow(window=128), 512, 512),
    ("TPU v6 lite", 512, Causal(), 512, 512),
    ("TPU v6 lite", 640, Causal(), 128, 128),
    ("TPU v4", 2048, Causal(), 128, 128),
])
def test_splash_tile_selection(device, length, mask, load, compute):
    """Use only measured presets that divide the sequence and keep overrides."""
    target = jax.sharding.AbstractDevice(device, None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    with jax.sharding.use_abstract_mesh(mesh):
        sizes = JaxTPU()._splash_block_sizes(length, mask)
        assert sizes.block_q == sizes.block_kv == sizes.block_q_dq == load
        assert sizes.block_kv_dq == sizes.block_q_dkv == sizes.block_kv_dkv == load
        assert sizes.block_kv_compute == sizes.block_kv_dkv_compute == compute
        override = JaxTPU(block_kv=128, block_kv_compute=128)
        sizes = override._splash_block_sizes(length, mask)
        assert sizes.block_kv == sizes.block_kv_compute == 128

def test_tlex_causal_prefixes():
    """Compare all eight causal blocks and their gradients with dense attention."""
    q, k, v, dy = jax.random.normal(jax.random.key(21), (4, 1, 2048, 1, 128), jnp.bfloat16)

    def run(attend):
        def forward(q, k, v):
            return attend(Inputs.new(q, k, v, mask=Causal()))

        y, backward = jax.vjp(forward, q, k, v)
        return y, *backward(dy)

    expected = run(BaseAttentionBackend().compute)
    actual = run(partial(Tlex._compute_causal_attention, interpret=True))
    for x, y in zip(actual, expected, strict=True):
        x, y = x.astype(jnp.float32), y.astype(jnp.float32)
        assert float(jnp.linalg.norm(x - y) / jnp.linalg.norm(y)) < 0.01


@pytest.mark.parametrize("device", ["TPU v4", "TPU v5 lite", "TPU v5", "TPU v6 lite"])
def test_auto_dense_splash(monkeypatch, device):
    """Use Splash for supported TPU calls and Tlex for the measured v6e shape."""
    from theseus.config import build, configuration

    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(JaxTPU, "compute", lambda self, inputs: "splash")
    monkeypatch.setattr(Tlex, "_compute_causal_attention", staticmethod(lambda inputs: "causal"))
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "builtin")
    target = jax.sharding.AbstractDevice(device, None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    x = jnp.zeros((1, 2048, 2, 128), jnp.bfloat16)
    cfg = build(JaxTPU)
    with configuration(cfg), jax.sharding.use_abstract_mesh(mesh):
        assert dwim(Inputs.new(x, x, x)) == "splash"
        causal = Inputs.new(x, x, x, mask=Causal())
        assert dwim(causal) == ("causal" if device == "TPU v6 lite" else "splash")
        assert dwim(causal._replace(padding_mask=jnp.ones((1, 2048), dtype=bool))) == "splash"
        assert dwim(Inputs.new(x, x, x, mask=Causal(), offset=0)) == "builtin"
        assert dwim(Inputs.new(x, x, x), backend="builtin") == "builtin"
        cfg.architecture.attention.kernel.jax_tpu.auto_dense_min_tokens = 4096
        assert dwim(Inputs.new(x, x, x, mask=Causal())) == "builtin"


@pytest.mark.parametrize("length,load", [
    (512, None), (1024, 1024), (2048, 1024), (3072, None),
    (4096, 2048), (8192, None),
])
def test_tlex_backward_tiles(length, load):
    """Fuse at most two partial dQs while retaining the original forward tile."""
    target = jax.sharding.AbstractDevice("TPU v6 lite", None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    with jax.sharding.use_abstract_mesh(mesh):
        for mask in (Causal(), Mask(), CausalWindow(window=128)):
            original = JaxTPU()._splash_block_sizes(length, mask)
            sizes = Tlex()._splash_block_sizes(length, mask)
            if load is None or isinstance(mask, CausalWindow):
                assert sizes == original
                continue
            assert sizes.use_fused_bwd_kernel
            assert sizes.block_kv_dkv == load
            assert sizes.block_kv_dq is None and sizes.block_q_dq is None
            assert sizes.block_q == original.block_q
            assert sizes.block_kv == original.block_kv
            assert sizes.block_kv_compute == original.block_kv_compute


def test_tlex_selection(monkeypatch):
    """Explicit dQ tiles request two passes. An explicit backend always wins."""
    from theseus.config import build, configuration

    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(
        JaxTPU, "_compute_splash_attention",
        lambda self, inputs, sizes: (self.NAME, sizes.use_fused_bwd_kernel),
    )
    target = jax.sharding.AbstractDevice("TPU v6 lite", None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    x = jnp.zeros((1, 2048, 1, 128), jnp.bfloat16)
    cfg = build(JaxTPU, Tlex)
    with configuration(cfg), jax.sharding.use_abstract_mesh(mesh):
        kernel = cfg.architecture.attention.kernel
        kernel.tlex.backward = "fused"
        assert dwim(Inputs.new(x, x, x, mask=Causal())) == ("tlex", True)
        kernel.tlex.backward = "auto"
        kernel.block_q = 256
        assert dwim(Inputs.new(x, x, x, mask=Causal())) == ("tlex", True)
        kernel.block_q = "auto"
        assert dwim(Inputs.new(x, x, x), backend="jax_tpu") == ("jax_tpu", False)
        assert dwim(Inputs.new(x, x, x, mask=CausalWindow(window=64))) == ("tlex", False)
        kernel.tlex.backward = "separate"
        assert dwim(Inputs.new(x, x, x), backend="tlex") == ("tlex", False)
        kernel.tlex.backward = "auto"
        kernel.block_kv_dq = 512
        assert dwim(Inputs.new(x, x, x), backend="tlex") == ("tlex", False)
        kernel.tlex.backward = "fused"
        with pytest.raises(ValueError, match="dQ"):
            dwim(Inputs.new(x, x, x), backend="tlex")
        kernel.tlex.backward = "invalid"
        with pytest.raises(ValueError, match="backward"):
            dwim(Inputs.new(x, x, x), backend="tlex")


def test_tlex_explicit_loads():
    """Preserve custom loads, matrix sizes and the corresponding memory bound."""
    target = jax.sharding.AbstractDevice("TPU v6 lite", None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    with jax.sharding.use_abstract_mesh(mesh):
        custom = Tlex(block_kv_dkv=1024, block_kv_dkv_compute=512)
        for length, fused in [(2048, True), (4096, False)]:
            sizes = custom._splash_block_sizes(length, Causal())
            assert sizes.block_kv_dkv == 1024
            assert sizes.block_kv_dkv_compute == 512
            assert sizes.use_fused_bwd_kernel is fused
        assert Tlex(block_kv_dkv=768)._splash_block_sizes(2048, Mask()) is None


@pytest.mark.parametrize("kind,mask,backend", [
    ("TPU v6 lite", Causal(), "tlex"),
    ("TPU v6 lite", CausalWindow(window=64), "tlex"),
    ("TPU v4", CausalWindow(window=64), "jax_tpu"),
    ("TPU v4", Causal(), "jax_tpu"),
    ("TPU v5 lite", Mask(), "jax_tpu"),
    ("TPU v5", Causal(), "jax_tpu"),
])
def test_auto_splash_head_widths(monkeypatch, kind, mask, backend):
    """Skip ineligible heads quietly in auto. Explain explicit fallbacks."""
    from unittest.mock import Mock

    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    warning = Mock()
    monkeypatch.setattr(BaseAttentionBackend, "log_fallback", warning)
    monkeypatch.setattr(BaseAttentionBackend, "compute", lambda self, inputs: "reference")
    monkeypatch.setattr(
        jax.nn, "dot_product_attention", lambda q, k, v, **kwargs: jnp.zeros_like(q)
    )
    monkeypatch.setattr(
        JaxTPU, "_compute_splash_attention", lambda self, inputs, sizes: self.NAME
    )
    target = jax.sharding.AbstractDevice(kind, None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    q = jnp.zeros((1, 2048, 2, 256), jnp.bfloat16)
    short = q[..., :64]
    with jax.sharding.use_abstract_mesh(mesh):
        assert dwim(Inputs.new(q, q, q, mask=mask)) == backend
        assert dwim(Inputs.new(short, short, short, mask=mask)).shape == short.shape
        assert dwim(Inputs.new(q, q, short, mask=mask)) == "reference"
        warning.assert_not_called()
        assert dwim(Inputs.new(short, short, short, mask=mask), backend=backend).shape == short.shape
        warning.assert_called_once()
        assert warning.call_args.args[0] == backend
        assert "width" in warning.call_args.args[1]
