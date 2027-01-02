"""Cross-check dispatch, masking and differentiation independently of the models."""

from unittest.mock import Mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.base.chip import SUPPORTED_CHIPS
from theseus.config import build, configuration, configure
from theseus.model.attention import SelfAttention, dwim
from theseus.model.attention.backend import Builtin, BaseAttentionBackend, FA4, FlexAttention
from theseus.model.attention.backend.base import Inputs
from theseus.model.attention.mask import Causal, CausalWindow, Mask
from theseus.model.attention.modifier import ALiBi
from theseus.model.utils import chip, using_chip


class Alternating(Causal):
    def __call__(self, i, j, head=None):
        return (i >= j) & ((j + head) % 2 == 0)


@pytest.mark.parametrize("window", [0, -128])
def test_empty_causal_window(window):
    """Reject windows that would start beyond the last KV tile."""
    with pytest.raises(ValueError, match="at least one key"):
        CausalWindow(window=window)


@pytest.mark.parametrize("rule", [Mask(), Causal(), CausalWindow(window=3), Alternating()])
@pytest.mark.parametrize("kv_heads", [1, 2, 4])
@pytest.mark.parametrize("cached", [False, True])
@jax.default_matmul_precision("highest")
def test_reference_and_builtin(rule, kv_heads, cached):
    qlen = 2 if cached else 6
    offset = jnp.array(4) if cached else None
    q = jax.random.normal(jax.random.key(0), (2, qlen, 4, 8))
    k, v = jax.random.normal(jax.random.key(1), (2, 2, 6, kv_heads, 8))
    pad = jnp.array([[0, 0, 1, 1, 1, 1], [0] * 6])

    def run(backend):
        def loss(*args):
            y = backend(*args, mask=rule, padding_mask=pad, offset=offset)
            return jnp.sum(y ** 2), y

        (_, y), grads = jax.jit(jax.value_and_grad(loss, (0, 1, 2), has_aux=True))(q, k, v)
        np.testing.assert_array_equal(y[1], 0)
        for g in grads:
            np.testing.assert_array_equal(g[1], 0)
        return y, *grads

    for expected, actual in zip(run(BaseAttentionBackend()), run(Builtin())):
        np.testing.assert_allclose(actual, expected, atol=5e-6, rtol=1e-5)


def test_window_past_last_key_has_no_value_or_gradient():
    """A rectangular window can slide entirely past the available keys."""
    q = jnp.ones((1, 4, 1, 8))
    k = v = q[:, :2]

    def last_query(values):
        return Builtin()(q, k, values, mask=CausalWindow(window=2))[:, -1].sum()

    value, grad = jax.value_and_grad(last_query)(v)
    np.testing.assert_array_equal(value, 0)
    np.testing.assert_array_equal(grad, 0)


def test_window_preserves_alibi_at_large_distances():
    x = jnp.zeros((1, 512, 8, 64), jnp.bfloat16)
    q = x.at[:, 257].set(1)
    k = x.at[:, :2].set(16)
    padding = jnp.zeros((1, 512), bool).at[:, [0, 1, 257]].set(True)

    def read(v):
        y = Builtin()(q, k, v, mask=CausalWindow(window=300),
                      padding_mask=padding, modifier=ALiBi(n_head=8))
        return y[0, 257, 0, 0]

    value, grad = jax.value_and_grad(read)(x.at[:, 0].set(1))
    scores = np.array([128 - 257 / 2, 128 - 256 / 2, 0])
    expected = np.exp(scores[0]) / np.exp(scores).sum()
    np.testing.assert_allclose([float(value), float(grad[0, 0, 0, 0])], expected, atol=0.002)


def test_layout_and_wide_values():
    q = jnp.ones((1, 2, 4, 8))
    v = jnp.ones((1, 2, 4, 16))
    np.testing.assert_array_equal(dwim(Inputs.new(q, q, v)), v)
    with pytest.raises(ValueError, match="B,T,H,D"):
        Inputs.new(q[0], q, v)
    with pytest.raises(ValueError, match="divide"):
        Inputs.new(q, q[:, :, :3], v[:, :, :3])
    with pytest.raises(ValueError, match="padding"):
        Inputs.new(q, q, v, padding_mask=jnp.ones((1, 1, 1, 2)))
    with pytest.raises(TypeError, match="dtype"):
        Inputs.new(q, q, v.astype(jnp.bfloat16))


@pytest.mark.parametrize("platform,kind,key", [
    ("gpu", "NVIDIA GH200", "gh200"), ("gpu", "NVIDIA B100", "b100"),
    ("gpu", "NVIDIA H100 80GB HBM3", "h100"), ("gpu", "NVIDIA L40S", "l40s"),
    ("tpu", "TPU v4", "tpu-v4"), ("tpu", "TPU v6 lite", "tpu-v6e"),
])
def test_chip_guards(platform, kind, key):
    device = jax.sharding.AbstractDevice(kind, None, platform)
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        with chip(key):
            assert using_chip(SUPPORTED_CHIPS[key])
        with pytest.raises(RuntimeError, match="cpu"), chip("cpu"):
            pass


@pytest.fixture
def attention_log(monkeypatch):
    """Capture the first dispatch in a fresh process without relying on test order."""
    log = Mock()
    monkeypatch.setattr("theseus.model.attention.backend.base.logger", log)
    return log


def test_attention_initialization_is_quiet(attention_log):
    """The dummy batch must not consume the first real dispatch messages."""
    cfg = build(*SelfAttention.gather())
    cfg.architecture.n_embd = 32
    cfg.architecture.n_head = 4
    cfg.architecture.block_size = 8
    with configuration(cfg):
        # FP32 forces a cuDNN fallback even on a supported GPU.
        layer = configure(SelfAttention, backend="cudnn", attention_dtype="float32")
        x = jnp.ones((1, 8, 32))
        key = jax.random.key(0)
        jax.eval_shape(layer.init, key, x)
        variables = layer.init(key, x)
        attention_log.info.assert_not_called()
        attention_log.warning.assert_not_called()

        layer.apply(variables, x)
        layer.apply(variables, x)
        attention_log.info.assert_called_once_with("ATTENTION | selected backend {}", "xla")
        attention_log.warning.assert_called_once()


def test_cudnn_eligibility(monkeypatch, attention_log):
    """Warn once per odd length, only when it rules out cuDNN."""
    device = jax.sharding.AbstractDevice("NVIDIA B200", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    x = jnp.zeros((1, 8, 2, 64), jnp.bfloat16)
    pad = jnp.ones((1, 8), bool)
    op = Inputs(x, x, x, Causal(8, 8, 2), pad, None)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setenv("THESEUS_ATTN_BACKEND", "auto")
    warning = attention_log.warning
    calls = []

    def record(q, k, v, **kwargs):
        calls.append(kwargs["implementation"])
        return jnp.zeros_like(q)

    monkeypatch.setattr(jax.nn, "dot_product_attention", record)

    def selected(inputs):
        dwim(inputs)
        return calls.pop()

    with jax.sharding.use_abstract_mesh(mesh):
        assert selected(op) == "cudnn"
        assert selected(op._replace(mask=Mask())) == "cudnn"
        attention_log.info.assert_called_once_with("ATTENTION | selected backend {}", "cudnn")
        odd = op._replace(q=x[:, :7], k=x[:, :7], v=x[:, :7], padding_mask=None)
        # Auto chooses the supported implementation for each shape.
        assert selected(op._replace(mask=Alternating())) == "xla"
        assert selected(op._replace(mask=CausalWindow(window=1))) == "xla"
        assert selected(op._replace(mask=CausalWindow(window=3), offset=jnp.array(0))) == "xla"
        attention_log.info.assert_called_with("ATTENTION | selected backend {}", "xla")
        warning.assert_not_called()
        for case in [
            op._replace(q=x[:, :1]), op._replace(q=x.astype(jnp.float32), k=x.astype(jnp.float32), v=x.astype(jnp.float32)),
            op._replace(q=x[..., :7], k=x[..., :7], v=x[..., :7]),
        ]:
            assert selected(case) == "xla"
        monkeypatch.setenv("THESEUS_ATTN_BACKEND", "xla")
        assert selected(op) == "xla"
        assert selected(odd) == "xla"
        warning.assert_not_called()
        monkeypatch.setenv("THESEUS_ATTN_BACKEND", "auto")
        assert selected(odd) == "xla"
        warning.assert_called_once()
        message = warning.call_args.args[0].format(*warning.call_args.args[1:])
        assert "cuDNN" in message and "XLA" in message and "length, got 7" in message
        monkeypatch.setenv("THESEUS_ATTN_BACKEND", "cudnn")
        assert selected(odd._replace(mask=Mask())) == "xla"
        assert selected(odd._replace(padding_mask=pad[:, :7])) == "xla"
        warning.assert_called_once()
        assert selected(odd._replace(mask=CausalWindow(window=3))) == "xla"
        warning.assert_called_once()
        assert selected(op._replace(mask=CausalWindow(window=3))) == "cudnn"


@pytest.mark.parametrize("kind", ["H100", "H200", "GH200", "B100", "B200", "B300"])
def test_flex_with_standard_masks(monkeypatch, attention_log, kind):
    """Use Flex for aligned full and causal attention even without the CuTe wheel."""
    target = jax.sharding.AbstractDevice(f"NVIDIA {kind}", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.setattr("theseus.model.attention.backend.fa4.forward.flash_forward",
                        lambda *args, **kwargs: None)
    monkeypatch.setattr("theseus.model.attention.backend.flex.pipeline.tiled_attention",
                        lambda *args, **kwargs: (jnp.int32(1), None))
    monkeypatch.setattr(jax.nn, "dot_product_attention", lambda *a, **kw: kw["implementation"])
    x = jnp.ones((1, 128, 2, 64), jnp.bfloat16)
    cfg = build(ALiBi)
    cfg.architecture.n_head = x.shape[2]
    with configuration(cfg), jax.sharding.use_abstract_mesh(mesh):
        alibi = configure(ALiBi)
        short = x[:, :64]
        assert dwim(Inputs.new(short, short, short)) == "cudnn"
        attention_log.warning.assert_not_called()
        assert dwim(Inputs.new(x, x, x)) == 1
        assert dwim(Inputs.new(x, x, x, mask=Causal())) == 1
        attention_log.warning.assert_not_called()
        for mask in (Mask(), Causal()):
            modified = Inputs.new(x, x, x, mask=mask, modifier=alibi)
            assert dwim(modified) == 1
            assert dwim(Inputs.new(x, x, x, mask=mask), backend="flex") == 1
        attention_log.info.assert_called_with("ATTENTION | selected backend {}", "flex")
        assert dwim(Inputs.new(x, x, x), backend="cudnn") == "cudnn"
        attention_log.warning.assert_not_called()
        assert dwim(Inputs.new(short, short, short), backend="flex") == "cudnn"
        attention_log.warning.assert_called_once()
        assert "64" in attention_log.warning.call_args.args[-1]


@pytest.mark.parametrize("kind,expected", [
    ("L40", "auto"), ("H100", "auto"), ("B100", "auto"), ("B200", "auto"),
    ("B300", "auto"), ("A100-SXM4-80GB", "builtin"), ("RTX PRO 6000 Blackwell", "auto"),
])
@pytest.mark.parametrize("width", [64, 128])
def test_fa4_dispatch(monkeypatch, kind, width, expected):
    """Check aligned inputs, explicit FlashAttention and the pure JAX override."""
    target = jax.sharding.AbstractDevice(f"NVIDIA {kind}", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "builtin")
    monkeypatch.setattr(FA4, "compute", lambda self, inputs: "fa4")
    monkeypatch.setattr(FlexAttention, "compute", lambda self, inputs: "auto" if self.forward == "auto" else "override")
    q = jnp.ones((1, 2048, 4, width), jnp.bfloat16)
    k = q[:, :, :1]
    with jax.sharding.use_abstract_mesh(mesh):
        inputs = Inputs.new(q, k, k, mask=Mask())
        for mask in (Mask(), Causal(), CausalWindow(window=512)):
            assert dwim(inputs._replace(mask=mask)) == expected
            assert dwim(Inputs.new(q[:, :-128], k[:, :-128], k[:, :-128], mask=mask)) == expected
        assert dwim(inputs, backend="fa4") == "fa4"
        assert dwim(inputs, backend=FA4()) == "fa4"
        assert FA4()(q, k, k) == "fa4"
        monkeypatch.setenv("THESEUS_ATTN_BACKEND", "fa4")
        assert dwim(inputs) == "fa4"
        assert dwim(inputs, backend="flex") == "auto"
        monkeypatch.setenv("THESEUS_PURE_JAX", "1")
        assert dwim(inputs, backend="fa4") == "builtin"


def test_fa4_supports_only_unmodified_native_masks(monkeypatch, attention_log):
    """Reject unsupported instances and keep the normal named fallback."""
    from theseus.model.attention.core import Core

    assert FA4 in Core.components()
    target = jax.sharding.AbstractDevice("NVIDIA H100", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "builtin")
    q = jnp.zeros((1, 256, 4, 64), jnp.bfloat16)
    k = q[:, :, :1]
    x = q.astype(jnp.float32)
    op = Inputs.new(q, k, k, mask=Causal())
    for mask in (Mask(), Causal(), CausalWindow(window=32)):
        assert FA4.supports(op._replace(mask=mask))
    cases = [
        Inputs.new(x, x, x),
        Inputs.new(q, k, k[..., :32]),
        Inputs.new(q[..., :32], k[..., :32], k[..., :32]),
        Inputs.new(q[:, :64], k[:, :64], k[:, :64]),
        Inputs.new(q[:, :128], k, k),
        Inputs.new(q, k, k, modifier=ALiBi(n_head=4)),
        op._replace(offset=jnp.array(0)),
        op._replace(mask=Alternating()),
        op._replace(mask=jnp.ones((1, 1, 256, 256), bool)),
        op._replace(padding_mask=jnp.ones((1, 256), bool)),
    ]
    with jax.sharding.use_abstract_mesh(mesh):
        for inputs in cases:
            assert not FA4.supports(inputs)
            with pytest.raises(ValueError, match="FA4 does not support"):
                dwim(inputs, backend=FA4())
            assert dwim(inputs, backend="fa4") == "builtin"
    attention_log.warning.assert_called()


@pytest.mark.parametrize("kind,width,mask,threshold", [
    ("L40", 128, Mask(), 4096), ("L40", 64, Mask(), 12288),
    ("L40", 128, Causal(), 10240), ("L40", 64, Causal(), 16384),
    ("RTX PRO 6000 Blackwell", 128, Mask(), 16384),
])
def test_long_attention_dispatch(monkeypatch, kind, width, mask, threshold):
    """Only plain built-in masks switch to cuDNN at the measured length."""
    target = jax.sharding.AbstractDevice(f"NVIDIA {kind}", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "builtin")
    monkeypatch.setattr(FlexAttention, "compute", lambda self, inputs: "flex")
    with jax.sharding.use_abstract_mesh(mesh):
        for length, expected in ((threshold - 128, "flex"), (threshold, "builtin")):
            q = jax.ShapeDtypeStruct((1, length, 16, width), jnp.bfloat16)
            inputs = Inputs.new(q, q, q, mask=mask)
            assert dwim(inputs) == expected
            assert dwim(inputs, backend="flex") == "flex"
            assert dwim(inputs._replace(padding_mask=jnp.ones((1, length), bool))) == "flex"
            assert dwim(inputs._replace(mask=Alternating())) == "flex"
            assert dwim(inputs._replace(mask=CausalWindow(window=1024))) == "flex"


@pytest.mark.parametrize("kind", ["L40", "L40S", "RTX 6000 Ada Generation", "RTX PRO 6000 Blackwell", "GB10"])
@pytest.mark.parametrize("width,threshold", [(64, 2048), (128, 4096)])
def test_padded_causal_dispatch(monkeypatch, kind, width, threshold):
    """Select once from local shapes, even when every padding flag is true."""
    target = jax.sharding.AbstractDevice(f"NVIDIA {kind}", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "builtin")
    monkeypatch.setattr(FlexAttention, "compute", lambda self, inputs: "flex")
    expected = "builtin" if kind == "GB10" else "flex"
    q = jnp.ones((1, threshold, 4, width), jnp.bfloat16)
    k = q[:, :, :1]
    pad = jnp.ones((1, threshold), bool)
    with jax.sharding.use_abstract_mesh(mesh):
        padded = Inputs.new(q, k, k, mask=Causal(), padding_mask=pad)
        assert dwim(padded) == expected
        assert dwim(padded, backend="cudnn") == "builtin"
        assert dwim(Inputs.new(q, k, k, mask=Causal())) == expected
        assert dwim(Inputs.new(q, k, k, mask=Mask(), padding_mask=pad)) == expected
        for mask in (Alternating(), CausalWindow(window=128)):
            assert dwim(Inputs.new(q, k, k, mask=mask, padding_mask=pad)) == expected
            assert dwim(Inputs.new(q, k, k, mask=mask)) == expected
        short = q[:, :-128]
        shared = k[:, :-128]
        flags = pad[:, :-128]
        assert dwim(Inputs.new(short, shared, shared, mask=Causal(), padding_mask=flags)) == expected
        assert dwim(Inputs.new(short, short, short, mask=Causal(), padding_mask=flags)) == expected
        monkeypatch.setenv("THESEUS_PURE_JAX", "1")
        assert dwim(padded) == "builtin"


@pytest.mark.parametrize("kind,expected", [
    ("GB10", "cudnn"), ("GeForce RTX 5090", "cudnn"), ("RTX PRO 6000 Blackwell", "cudnn"),
    ("L40", "cudnn"), ("L40S", "cudnn"), ("RTX 6000 Ada Generation", "cudnn"),
    ("A100-SXM4-80GB", "cudnn"), ("A100-PCIE-40GB", "cudnn"),
    ("RTX A6000", "cudnn"), ("GeForce RTX 3090", "cudnn"),
    ("V100", "xla"), ("T4", "xla"),
])
def test_builtin_gpu_selection(monkeypatch, kind, expected):
    """Check Builtin on each GPU and automatic fallback for a partial tile."""
    target = jax.sharding.AbstractDevice(f"NVIDIA {kind}", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    dpa = Mock(side_effect=lambda q, k, v, **kw: q)
    monkeypatch.setattr(jax.nn, "dot_product_attention", dpa)
    x = jnp.ones((1, 128, 2, 64), jnp.bfloat16)
    with jax.sharding.use_abstract_mesh(mesh):
        for mask in (Mask(), Causal()):
            dwim(Inputs.new(x, x, x, mask=mask), backend="builtin")
            assert dpa.call_args.kwargs["implementation"] == expected
        # A partial tile goes through Builtin even on GPUs that support Flex.
        short = x[:, :64]
        dwim(Inputs.new(short, short, short, mask=CausalWindow(window=32)))
        assert dpa.call_args.kwargs["implementation"] == expected
        if expected == "cudnn":
            assert dpa.call_args.kwargs["is_causal"]
            assert dpa.call_args.kwargs["local_window_size"] == (31, 0)
        dwim(Inputs.new(short, short, short, mask=CausalWindow(window=1)))
        assert dpa.call_args.kwargs["implementation"] == "xla"
        dwim(Inputs.new(x, x, x), backend="xla")
        assert dpa.call_args.kwargs["implementation"] == "xla"
        fp32 = x.astype(jnp.float32)
        dwim(Inputs.new(fp32, fp32, fp32))
        assert dpa.call_args.kwargs["implementation"] == "xla"


@pytest.mark.parametrize("platform,kind,backend", [
    ("cpu", "cpu", "auto"), ("gpu", "NVIDIA GB10", "xla"), ("tpu", "TPU v6 lite", "auto"),
])
def test_xla_bert_padding(monkeypatch, attention_log, platform, kind, backend):
    """Share one BF16 padding bias across all BERT queries and heads."""
    target = jax.sharding.AbstractDevice(kind, None, platform)
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    dpa = Mock(wraps=jax.nn.dot_product_attention)
    monkeypatch.setattr(jax.nn, "dot_product_attention", dpa)
    q = jnp.ones((2, 8, 2, 64), jnp.bfloat16)
    pad = jnp.arange(8)[None, :] >= jnp.array([[2], [8]])
    with jax.sharding.use_abstract_mesh(mesh):
        y = dwim(Inputs.new(q, q, q, padding_mask=pad), backend=backend)
    attention_log.warning.assert_not_called()
    call = dpa.call_args.kwargs
    assert call["implementation"] == "xla"
    assert call["mask"] is None
    assert call["bias"].shape == (2, 1, 1, 8)
    assert call["bias"].dtype == q.dtype
    np.testing.assert_array_equal(y[0], 1)
    np.testing.assert_array_equal(y[1], 0)


def test_backend_catalog_enforced():
    with pytest.raises(TypeError, match="Chip"):
        class Invalid(BaseAttentionBackend):
            CHIPS = ("h100",)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_native_triangle_and_unrestricted(dtype):
    q, k, v = jax.random.normal(jax.random.key(4), (3, 1, 8, 2, 8), dtype)
    for mask in (Mask(), Causal()):
        np.testing.assert_allclose(
            dwim(Inputs.new(q, k, v, mask=mask)).astype(jnp.float32),
            BaseAttentionBackend()(q, k, v, mask=mask).astype(jnp.float32),
            atol=1e-6 if dtype == jnp.float32 else 0.015,
        )


@pytest.mark.parametrize("mask", [Mask(), Causal()])
def test_bf16_padding_gradients(mask):
    """Only the last key in the first sequence contributes to any output."""
    q = jnp.ones((2, 4, 2, 8), jnp.bfloat16)
    k = jnp.ones((2, 4, 1, 8), jnp.bfloat16)
    v = jnp.arange(k.size, dtype=k.dtype).reshape(k.shape)
    padding = jnp.array([[0, 0, 0, 1], [0, 0, 0, 0]])

    def attend(q, k, v):
        return dwim(Inputs.new(q, k, v, mask=mask, padding_mask=padding), backend="xla")

    y, backward = jax.vjp(attend, q, k, v)
    dq, dk, dv = backward(jnp.ones_like(y))
    first_query = 3 if isinstance(mask, Causal) else 0
    expected = jnp.zeros_like(q).at[0, first_query:].set(v[0, -1])
    np.testing.assert_array_equal(y, expected)
    np.testing.assert_array_equal(dq, 0)
    np.testing.assert_array_equal(dk, 0)
    reads = (q.shape[1] - first_query) * q.shape[2]
    np.testing.assert_array_equal(dv, jnp.zeros_like(v).at[0, -1].set(reads))


def test_visibility_during_decode():
    q = jnp.ones((1, 1, 2, 8))
    k = jnp.ones((1, 6, 1, 8))
    pad = jnp.array([[False, False, False, False, True, True]])
    op = Inputs(q, k, k, CausalWindow(window=3), pad, jnp.array(5))
    np.testing.assert_array_equal(
        op.visibility(), [[[[False, False, False, False, True, True]]]]
    )
