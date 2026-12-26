"""Check score modifiers against dense attention and automatic differentiation."""

from collections import OrderedDict
from unittest.mock import patch

import flax.linen as nn
from flax.core import freeze, unfreeze
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model.axes import Axes
from theseus.model.utils import using_chip
from theseus.model.attention import dwim
from theseus.model.attention.core import Core
from theseus.model.attention.backend import Builtin, FlexAttention, Tlex
from theseus.model.attention.backend.base import Inputs, QueryHeads
from theseus.model.attention.backend.flex.base import GradientTiles
from theseus.model.attention.backend.flex.tiles import TileList
from theseus.model.attention.backend.flex.gradients.base import ModifierVJP
from theseus.model.attention.backend.flex.gradients.trt import Triton
from theseus.model.attention.backend.flex.gradients import tiled_gradients
from theseus.model.attention.mask import Causal, CausalWindow
from theseus.model.attention.modifier import ALiBi, FetchWith, Modifier, Softcap


class Temperature(Modifier):
    """Scale scores by a learned gain and one temperature per query."""

    FETCH_WITH = FetchWith.QUERY

    def setup(self):
        """Learn the gain jointly with the other layer weights."""
        self.gain = self.param("gain", nn.initializers.ones, ())

    def __call__(self, scores, i, j, head=None, modifications=None):
        """Vary the temperature by head to exercise global head indices."""
        temperature = jax.tree.reduce(jnp.subtract, modifications)
        return scores * self.gain * temperature / (head + 1)


class KeyTemperature(Temperature):
    """Read the same data along the key axis."""

    FETCH_WITH = FetchWith.KEYVALUE


class KeyScores(KeyTemperature):
    """Replace the dot product with one learned score per key."""

    def __call__(self, scores, i, j, head=None, modifications=None):
        """Share one score in the activation dtype across all queries and heads."""
        return (self.gain * modifications).astype(self._activation_dtype)


@pytest.fixture
def alibi():
    """Use four query heads for full, grouped and cached attention."""
    cfg = build(ALiBi)
    cfg.architecture.n_head = 4
    with configuration(cfg):
        return configure(ALiBi)


@pytest.mark.parametrize("use_alibi", [False, True])
@pytest.mark.parametrize("queries, keys, kv_heads, width", [
    (16, 16, 2, 8), (1, 16, 4, 8), (16, 1, 2, 8), (12, 16, 4, 1),
])
def test_jit_fp16_attention(alibi, use_alibi, queries, keys, kv_heads, width):
    """Compile forward and backward for grouped attention and vector products."""
    modifier = alibi if use_alibi else None
    q = jax.random.normal(jax.random.key(0), (2, queries, 4, width), jnp.float16)
    k, v = jax.random.normal(jax.random.key(1), (2, 2, keys, kv_heads, width), jnp.float16)
    padding = jnp.arange(keys)[None, :] >= jnp.array([[keys // 4], [keys]])
    offset = jnp.array(max(keys - queries, 0))

    def loss(q, k, v, backend):
        y = dwim(
            Inputs.new(q, k, v, mask=Causal(), padding_mask=padding, offset=offset, modifier=modifier),
            backend=backend,
        )
        return y.astype(jnp.float32).sum(), y

    run = jax.jit(jax.grad(loss, argnums=(0, 1, 2), has_aux=True), static_argnames="backend")
    actual = run(q, k, v, "xla")
    expected = run(q, k, v, "reference")
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(got[1], 0)
        np.testing.assert_allclose(got, want, atol=0.004, rtol=0.004)


@pytest.mark.parametrize("module", [Temperature(), KeyTemperature(), KeyScores(activation_dtype="float32")])
@jax.default_matmul_precision("highest")
def test_modifier_gradients(module):
    """Compare both Flex gradient kernels with an independent dense softmax."""
    q, dy = jax.random.normal(jax.random.key(0), (2, 1, 128, 4, 32))
    k, v = jax.random.normal(jax.random.key(1), (2, 1, 128, 2, 32))
    data = jax.random.uniform(jax.random.key(2), (1, 128))
    gain = jnp.array(0.7)
    mask = CausalWindow(window=71)
    padding = jnp.arange(128)[None, :] >= 19
    modifier = module.bind({"params": {"gain": gain}})
    inputs = Inputs.new(q, k, v, mask=mask, padding_mask=padding, offset=None,
                        modifier=modifier, modifications=data)
    keep = inputs.visibility()

    def dense(q, k, v, gain, data):
        scores = jnp.einsum("bqhd,bkhd->bhqk", q, k.repeat(2, axis=2)) / jnp.sqrt(32)
        tokens = data[:, None, :, None] if module.FETCH_WITH is FetchWith.QUERY else data[:, None, None, :]
        if isinstance(module, KeyScores):
            scores = jnp.zeros_like(scores) + gain * tokens
        else:
            scores = scores * gain * tokens / jnp.arange(1, 5)[:, None, None]
        logits = jnp.where(keep, scores, -1e30)
        p = jnp.where(keep, jax.nn.softmax(logits), 0)
        y = jnp.einsum("bhqk,bkhd->bqhd", p, v.repeat(2, axis=2))
        return y, jax.nn.logsumexp(logits, axis=-1) * jnp.log2(jnp.e)

    y, backward, normalizer = jax.vjp(dense, q, k, v, gain, data, has_aux=True)
    actual = dwim(inputs)
    np.testing.assert_allclose(actual, y, atol=2e-6)
    tiled, logsum = Triton(GradientTiles(), interpret=True).forward(
        q, k, v, padding, mask, query_heads=QueryHeads(4),
        modifier=ModifierVJP(inputs.modification, None), save_normalizer=True,
    )
    np.testing.assert_allclose(tiled, y, atol=2e-6)
    np.testing.assert_allclose(logsum, jnp.where(keep.any(-1), normalizer, 0), atol=2e-6)
    dq, dk, dv, dm = tiled_gradients(q, k, v, tiled, dy, padding, mask, logsum,
                                     modification=inputs.modification, interpret=True)
    for got, expected in zip((dq, dk, dv, dm.variables["params"]["gain"], dm.data), backward(dy), strict=True):
        np.testing.assert_allclose(got, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16, jnp.float16])
def test_constant_query_temperature(dtype):
    """A row of identical scores has zero temperature gradient."""
    q = jnp.ones((1, 128, 2, 64), jnp.bfloat16)
    k = jnp.ones((1, 128, 1, 64), q.dtype)
    v = jax.random.normal(jax.random.key(1), k.shape, k.dtype)
    dy = jax.random.normal(jax.random.key(2), q.shape, q.dtype)
    module = Temperature().bind({"params": {"gain": jnp.array(0.25, dtype)}})
    inputs = module.build_modification(q, k, jnp.ones(q.shape[:2]))
    y, logsum = Triton(GradientTiles(), interpret=True).forward(
        q, k, v, None, Causal(), query_heads=QueryHeads(2),
        modifier=ModifierVJP(inputs, None), save_normalizer=True,
    )
    *_, dm = tiled_gradients(q, k, v, y, dy, None, Causal(), logsum,
                             modification=inputs, interpret=True)
    np.testing.assert_allclose(dm.variables["params"]["gain"], 0, atol=1e-4)
    np.testing.assert_allclose(dm.data, 0, atol=1e-5)


@pytest.mark.parametrize("use_alibi", [True, False])
@jax.default_matmul_precision("highest")
def test_decode_modifier(alibi, use_alibi):
    """The last cached query has the same absolute index as in prefill."""
    modifier = alibi if use_alibi else Softcap(cap=1.5)
    q, k, v = jax.random.normal(jax.random.key(0), (3, 2, 12, 4, 8))
    kwargs = dict(mask=Causal(), modifier=modifier, padding_mask=jnp.arange(12)[None, :] >= jnp.array([[2], [1]]))
    full = dwim(Inputs.new(q, k, v, **kwargs), backend="reference")
    last = dwim(Inputs.new(q[:, -1:], k, v, offset=jnp.array(11), **kwargs))
    np.testing.assert_allclose(last, full[:, -1:], atol=1e-6)


@pytest.mark.parametrize("padded", [False, True])
def test_cudnn_alibi_shares_bias_across_examples(alibi, padded):
    """A batch of identical biases needs only one copy until padding differs."""
    x = jnp.ones((2, 16, 4, 8), dtype=jnp.bfloat16)
    padding = jnp.arange(16)[None, :] >= jnp.array([[0], [3]]) if padded else None
    with (
        patch.object(Builtin, "_implementation", return_value="cudnn"),
        patch.object(jax.nn, "dot_product_attention", return_value=x) as attention,
    ):
        Builtin()(x, x, x, mask=Causal(), modifier=alibi, padding_mask=padding)
    bias = attention.call_args.kwargs["bias"]
    assert attention.call_args.kwargs["is_causal"]
    assert bias.shape == (2 if padded else 1, 4, 16, 16)
    assert bias.dtype == x.dtype
    if padded:
        # Empty prefixes are zeroed after attention. Their scores must stay finite.
        assert jnp.isfinite(bias[1, :, :3]).all()
        assert jnp.isneginf(bias[1, :, 3:, :3]).all()
        np.testing.assert_array_equal(bias[1, :, :, 3:], bias[0, :, :, 3:])


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
@pytest.mark.parametrize("use_alibi", [False, True])
def test_cudnn_excludes_high_scoring_keys(alibi, dtype, use_alibi):
    """Neither a future key nor a padded key can win with a score of 32768."""
    if not using_chip(*Builtin.CUDNN_CHIPS):
        pytest.skip("Requires cuDNN attention")
    modifier = alibi if use_alibi else None
    padding = jnp.arange(128)[None, :] >= jnp.array([[0], [1], [128]])
    q = jnp.zeros((3, 128, 4, 64), dtype).at[:, 1].set(64)
    k = jnp.zeros((3, 128, 2, 64), dtype).at[:, 2].set(64).at[1:, 0].set(64)
    v = (k != 0).astype(dtype)

    def step(q, k, v):
        inputs = Inputs.new(q, k, v, mask=Causal(), padding_mask=padding, modifier=modifier)
        y = dwim(inputs, backend="cudnn")
        return y[:, 1].sum(), y

    program = jax.jit(jax.value_and_grad(step, (0, 1, 2), has_aux=True)).lower(q, k, v)
    assert "cudnn" in program.as_text().lower()
    run = program.compile()
    (_, before), _ = run(q, k, jnp.zeros_like(v))
    (_, after), gradients = run(q, k, v)
    np.testing.assert_array_equal(after[:, 1], before[:, 1])
    for array in (after, *gradients):
        assert jnp.isfinite(array).all()
        np.testing.assert_array_equal(array[2], 0)
    np.testing.assert_array_equal(gradients[2][:, 2], 0)
    np.testing.assert_array_equal(gradients[2][1, 0], 0)


def test_modifier_requires_floating_variables():
    """Reject non-differentiable state before building the kernel pullback."""
    x = jnp.ones((1, 8, 2, 4))
    module = Modifier().bind({"stats": {"count": jnp.array(1)}})
    with pytest.raises(TypeError, match="count.*floating-point"):
        Inputs.new(x, x, x, modifier=module)


def test_modifier_requires_setup():
    """A detached modifier has no opportunity to create weights in __call__."""
    class Compact(Modifier):
        """Attempt to declare a weight in the score calculation."""

        @nn.compact
        def __call__(self, scores, i, j, head, modifications=None):
            return scores * self.param("gain", nn.initializers.ones, ())

    x = jnp.ones((1, 8, 2, 4))
    with pytest.raises(TypeError, match="@nn.compact.*setup"):
        Inputs.new(x, x, x, modifier=Compact())


def test_modifier_mesh():
    """Data follows examples and learned weights collect gradients from all heads."""
    if jax.device_count() < 4:
        pytest.skip("Use JAX_NUM_CPU_DEVICES=4")
    mesh = jax.make_mesh((2, 2), ("examples", "heads"), devices=jax.devices()[:4],
                         axis_types=(jax.sharding.AxisType.Auto,) * 2)
    rules = ((Axes.BATCH.value, "examples"), (Axes.N_ATTN.value, "heads"))
    q = jax.random.normal(jax.random.key(0), (2, 8, 4, 8))
    data = jax.random.normal(jax.random.key(1), (2, 8))

    def loss(x, gain, data):
        module = Temperature().bind({"params": {"gain": gain}})
        return Core().attend(Inputs.new(x, x, x, modifier=module, modifications=data)).sum()

    run = jax.jit(jax.value_and_grad(loss, argnums=(1, 2)))
    expected = run(q, jnp.array(0.5), data)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        actual = run(q, jnp.array(0.5), data)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5)


def test_modifier_scope():
    """The layer initializes and trains the modifier in its own parameter scope."""
    from theseus.model.attention import SelfAttention

    class ScaledAttention(SelfAttention):
        """Use a different temperature for each query."""
        MODIFIER = Temperature

    cfg = build(*ScaledAttention.gather())
    cfg.architecture.n_embd = 32
    cfg.architecture.n_head = 4
    cfg.architecture.dtype.activation = "float32"
    x = jax.random.normal(jax.random.key(1), (1, 8, 32))
    data = jnp.ones((1, 8))
    with configuration(cfg):
        layer = configure(ScaledAttention)
        params = layer.init(jax.random.key(0), x, modifications=data)["params"]
        grad = jax.grad(lambda p: layer.apply({"params": p}, x, modifications=data).sum())(params)
        assert abs(grad["modifier"]["gain"]) > 0


@pytest.mark.parametrize(
    "modifier, mapping",
    [(Temperature, dict), (KeyTemperature, dict), (KeyTemperature, freeze), (KeyTemperature, OrderedDict)],
)
@jax.default_matmul_precision("highest")
def test_cached_modifications(monkeypatch, modifier, mapping):
    """Keep key data across chunks, but pass only the incoming query data."""
    from theseus.model.attention import RopeAttention

    monkeypatch.setattr(RopeAttention, "MODIFIER", modifier)
    cfg = build(*RopeAttention.gather())
    cfg.architecture.n_embd = 32
    cfg.architecture.n_head = 4
    cfg.architecture.dtype.activation = "float32"
    x = jax.random.normal(jax.random.key(1), (2, 8, 32))
    keep = jnp.arange(8)[None, :] >= jnp.array([[2], [0]])
    data = {
        "token": jnp.arange(16).reshape(2, 8),
        "aux": {"scale": jax.random.uniform(jax.random.key(2), (2, 8))},
    }
    data = mapping(data)
    with configuration(cfg):
        layer = configure(RopeAttention)
        params = layer.init(jax.random.key(0), x, modifications=data)["params"]
        state = {"params": params}
        full = layer.apply(state, x, padding_mask=keep, modifications=data)

        @jax.jit
        def step(variables, tokens, padding, modifications):
            return layer.apply(
                variables, tokens, padding_mask=padding, modifications=modifications,
                cache_max_len=8, mutable=["cache"],
            )

        for start, end in [(0, 4), (4, 5), (5, 8)]:
            chunk = jax.tree.map(lambda a: a[:, start:end], data)
            actual, updates = step(state, x[:, start:end], keep[:, start:end], chunk)
            np.testing.assert_allclose(actual, full[:, start:end], atol=1e-6)
            cache = updates["cache"]
            assert cache["cache_index"] == end
            if modifier is KeyTemperature:
                saved = unfreeze(cache["cached_payload"]["modifications"])
                expected = unfreeze(data)
                assert jax.tree.structure(saved) == jax.tree.structure(expected)
                for value, source in zip(jax.tree.leaves(saved), jax.tree.leaves(expected), strict=True):
                    assert value.dtype == source.dtype
                    np.testing.assert_array_equal(value, jnp.where(jnp.arange(8) < end, source, 0))
            else:
                assert "cached_payload" not in cache
            state = {"params": params, **updates}

        _, rejected = step(state, x[:, :1], keep[:, :1], jax.tree.map(lambda a: a[:, :1], data))
        for old, new in zip(jax.tree.leaves(updates), jax.tree.leaves(rejected), strict=True):
            np.testing.assert_array_equal(old, new)
        if modifier is KeyTemperature:
            with pytest.raises(ValueError, match="tree structure"):
                step(state, x[:, :1], keep[:, :1], data["token"][:, :1])
            with pytest.raises(ValueError, match="incoming key"):
                step(state, x[:, :1], keep[:, :1], data)


def test_softcap_tlex():
    """Splash's built-in soft cap acts on scaled scores, including in backward."""
    q, k, v, dy = jax.random.normal(jax.random.key(6), (4, 1, 256, 1, 128), jnp.bfloat16)
    mask = Causal()
    modifier = Softcap(cap=1.5)
    backend = Tlex(backward="fused")
    sizes = backend._splash_block_sizes(256, mask)

    def splash(q, k, v):
        inputs = Inputs.new(q, k, v, mask=mask, padding_mask=None, offset=None, modifier=modifier)
        return backend._compute_splash_attention(inputs, sizes, interpret=True)

    def reference(q, k, v):
        return dwim(Inputs.new(q, k, v, mask=mask, modifier=modifier), backend="reference")

    y, backward = jax.vjp(splash, q, k, v)
    expected, pullback = jax.vjp(reference, q, k, v)
    for got, want in zip((y, *backward(dy)), (expected, *pullback(dy)), strict=True):
        np.testing.assert_allclose(got.astype(jnp.float32), want.astype(jnp.float32), atol=0.04, rtol=0.04)


def test_auto_tlex_modifier(monkeypatch):
    """Send learned scores to Tlex only when a head fits and the call is large."""
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.setattr(Tlex, "_compute_modified_attention", lambda self, inputs: "tlex")
    monkeypatch.setattr(Builtin, "_dense_attention", lambda self, inputs: "xla")
    chip = jax.sharding.AbstractDevice("TPU v6 lite", None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=chip)
    cfg = build(Tlex)
    x = jnp.zeros((1, 4096, 1, 128), jnp.bfloat16)
    gain = Temperature().bind({"params": {"gain": jnp.array(0.7)}})

    def inputs(length):
        head = x[:, :length]
        return Inputs.new(head, head, head, modifier=gain, modifications=jnp.ones((1, length)))

    with configuration(cfg), jax.sharding.use_abstract_mesh(mesh):
        assert dwim(inputs(512)) == "xla"
        assert dwim(inputs(512), backend="tlex") == "tlex"
        assert dwim(inputs(2048)) == "tlex"
        assert dwim(inputs(4096)) == "xla"
        cfg.architecture.attention.kernel.jax_tpu.auto_dense_min_tokens = 512
        assert dwim(inputs(512)) == "tlex"
        monkeypatch.setenv("THESEUS_PURE_JAX", "1")
        assert dwim(inputs(2048)) == "xla"


class RepeatedScore(Temperature):
    """Exercise addition of gradients when a score feeds two nonlinear terms."""

    def __call__(self, scores, i, j, head=None, modifications=None):
        return (scores * scores + jnp.tanh(scores)) * self.gain * modifications


@pytest.mark.parametrize("module", [
    Temperature(), KeyTemperature(), RepeatedScore(), KeyScores(), KeyScores(activation_dtype="float16"),
])
@pytest.mark.parametrize("backend", ["flex", "tlex"])
def test_native_modifier_gradients(module, backend, monkeypatch):
    """Compare learned weights, token data and grouped heads against dense attention."""
    tpu_fallback = backend == "tlex" and module.activation_dtype == "float16"
    interpret = backend == "tlex" and using_chip("cpu")
    chips = Tlex.CHIPS if backend == "tlex" else FlexAttention.CHIPS
    if not interpret and not using_chip(*chips):
        pytest.skip(f"{backend} requires a matching accelerator")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    # The third TPU query tile moves the key window past slot zero.
    length = 384 if backend == "tlex" else 256
    q, dy = jax.random.normal(jax.random.key(7), (2, 2, length, 4, 64), jnp.bfloat16)
    k, v = jax.random.normal(jax.random.key(8), (2, 2, length, 2, 64), q.dtype)
    data = jax.random.uniform(jax.random.key(9), (2, length))
    padding = jnp.arange(length)[None, :] >= jnp.array([[37], [length]])
    mask = CausalWindow(window=95)

    def step(q, k, v, data, gain, *, backend):
        def attend(q, k, v, data, gain):
            bound = module.bind({"params": {"gain": gain}})
            inputs = Inputs.new(
                q, k, v, mask=mask, padding_mask=padding, modifier=bound, modifications=data
            )
            if interpret and backend == "tlex":
                assert Tlex.supports(inputs) is (not tpu_fallback)
                if not tpu_fallback:
                    return Tlex()._compute_modified_attention(inputs, interpret=True)
            return dwim(inputs, backend=backend)

        y, backward = jax.vjp(attend, q, k, v, data, gain)
        return y, *backward(dy)

    args = q, k, v, data, jnp.array(0.7)
    program = jax.jit(step, static_argnames="backend").lower(*args, backend=backend)
    if backend == "flex":
        marker = "mosaic_gpu" if using_chip(*FlexAttention.MOSAIC_CHIPS) else "__gpu$xla.gpu.triton"
        assert program.as_text().count(f"custom_call @{marker}") == 3
    elif tpu_fallback:
        assert "custom_call @tpu_custom_call" not in program.as_text()
    elif not interpret:
        assert program.as_text().count("custom_call @tpu_custom_call") == 2
    reference = step(*args, backend="reference")
    for actual, expected in zip(program.compile()(*args), reference, strict=True):
        error = jnp.linalg.norm(actual.astype(jnp.float32) - expected.astype(jnp.float32))
        assert error <= 0.04 * jnp.linalg.norm(expected.astype(jnp.float32)) + 1e-4


@pytest.mark.parametrize(
    "chip,kernel",
    [
        ("NVIDIA H100", "mosaic_gpu"),
        ("NVIDIA B200", "mosaic_gpu"),
        ("NVIDIA L40", "__gpu$xla.gpu.triton"),
        ("NVIDIA GB10", "__gpu$xla.gpu.triton"),
        ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "__gpu$xla.gpu.triton"),
        ("TPU v6 lite", "tpu_custom_call"),
    ],
)
@pytest.mark.parametrize("module", [
    Temperature(), KeyTemperature(), RepeatedScore(), KeyScores(), KeyScores(activation_dtype="float16"),
])
def test_modifier_export(chip, kernel, module, monkeypatch):
    """Export the native forward and backward passes on a two-by-two mesh."""
    from jax import export

    tpu = kernel == "tpu_custom_call"
    device = jax.sharding.AbstractDevice(chip, None, "tpu" if tpu else "gpu")
    # Deliberately reuse the default local grid names as physical mesh axes.
    mesh = jax.sharding.AbstractMesh((2, 2), ("flex_batch", "flex_head"), abstract_device=device)
    rules = ((Axes.BATCH.value, "flex_batch"), (Axes.N_ATTN.value, "flex_head"))
    q = jax.ShapeDtypeStruct((2, 256, 4, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((2, 256, 2, 64), jnp.bfloat16)
    data = jax.ShapeDtypeStruct((2, 256), jnp.float32)
    gain = jax.ShapeDtypeStruct((), jnp.float32)

    def loss(q, k, v, data, gain):
        bound = module.bind({"params": {"gain": gain}})
        return Core().attend(
            Inputs.new(q, k, v, mask=Causal(), modifier=bound, modifications=data),
            backend="tlex" if tpu else "flex",
        ).sum()

    if kernel == "mosaic_gpu":
        # Mosaic reads the first local GPU's shared memory during export.
        # It must check the target GPU, even on a smaller development GPU.
        monkeypatch.setattr(jax, "local_devices", lambda: [device])

    with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(rules):
        program = jax.jit(jax.value_and_grad(loss, (0, 1, 2, 3, 4)))
        ir = export.export(
            program, platforms=["tpu" if tpu else "cuda"],
            disabled_checks=(export.DisabledSafetyCheck.custom_call("__gpu$xla.gpu.triton"),),
        )(q, k, k, data, gain).mlir_module()
    if tpu and module.activation_dtype == "float16":
        assert "custom_call @tpu_custom_call" not in ir
    else:
        assert ir.count(f"custom_call @{kernel}") == (2 if tpu else 3)
    assert "xla_replica_ids" not in ir


@pytest.mark.parametrize("chip, batch, grouped_axes", [
    ("NVIDIA GB10", 1, (0, 1, 2)),
    ("NVIDIA L40S", 4, (1, 2, 0)),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", 4, (1, 2, 0)),
])
@pytest.mark.parametrize("length, key_heads, history, group_tiles", [
    (2048, 24, None, False),  # K and V fit in L2.
    (2048, 48, None, True),
    (2048, 48, 128, False),  # Only the active window needs to fit.
    (8192, 8, None, False),  # Neighboring rows already run together.
])
def test_triton_grid_uses_local_kv_size(chip, batch, grouped_axes, length, key_heads, history, group_tiles):
    """Choose the order from this shard's K and V, including grouped heads."""
    device = jax.sharding.AbstractDevice(chip, None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    k = jax.ShapeDtypeStruct((batch, length, key_heads, 128), jnp.bfloat16)
    q = jax.ShapeDtypeStruct((batch, length, 48, 128), jnp.bfloat16)
    cfg = build(ALiBi)
    cfg.architecture.n_head = q.shape[2]
    with configuration(cfg):
        modifier = ModifierVJP(configure(ALiBi).build_modification(q, k, None), None)
    with jax.sharding.use_abstract_mesh(mesh):
        for rows, heads in ((128, 48), (64, 48), (64, key_heads)):
            tiles = TileList(length, rows, 64, history=history, lookahead=0)
            backward = rows == 64
            grid, axes = Triton.launch_grid(k, tiles, heads, modifier, backward=backward)
            assert tuple(grid[i] for i in axes) == (length // rows, batch, heads)
            expected = (0, 1, 2) if backward else grouped_axes
            assert axes == (expected if group_tiles else (2, 1, 0))
            assert Triton.launch_grid(k, tiles, heads, None, backward=backward)[1] == (0, 1, 2)


@pytest.mark.parametrize("chip,window_backend", [
    ("NVIDIA L40", "flex"), ("NVIDIA GB10", "builtin"),
    ("NVIDIA RTX PRO 6000 Blackwell Server Edition", "flex"),
])
def test_triton_modifier_choice(monkeypatch, chip, window_backend):
    """Keep the size thresholds for modified calls independent of window dispatch."""
    device = jax.sharding.AbstractDevice(chip, None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    monkeypatch.delenv("THESEUS_ATTN_BACKEND", raising=False)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(Builtin, "compute", lambda self, inputs: "builtin")
    monkeypatch.setattr(FlexAttention, "compute", lambda self, inputs: "flex")
    modifier = Softcap(cap=5.0)
    q = jnp.ones((1, 2048, 4, 64), jnp.bfloat16)
    k = q[:, :, :1]
    with jax.sharding.use_abstract_mesh(mesh):
        for mask in (Causal(), CausalWindow(window=129)):
            plain = Inputs.new(q, q, q, mask=mask)
            assert dwim(plain) == window_backend
            assert dwim(plain, backend="flex") == "flex"
        window = Inputs.new(q, k, k, mask=CausalWindow(window=128))
        assert dwim(window) == window_backend
        assert dwim(window._replace(padding_mask=jnp.ones((1, 2048), bool))) == window_backend
        assert dwim(window, backend="cudnn") == "builtin"
        assert dwim(Inputs.new(q, k, k, mask=window.mask, modifier=modifier)) == "builtin"
        assert dwim(Inputs.new(q, q, q, modifier=modifier)) == "flex"
        assert dwim(Inputs.new(q, k, k, modifier=modifier)) == "builtin"
        assert dwim(Inputs.new(q, k, k, modifier=modifier), backend="flex") == "flex"
        cfg = build(FlexAttention)
        cfg.architecture.attention.kernel.flex.auto_triton_min_kv_pairs = 0
        cfg.architecture.attention.kernel.flex.auto_triton_min_kv_tokens = 0
        with configuration(cfg):
            assert dwim(Inputs.new(q, k, k, mask=Causal())) == window_backend
            assert dwim(Inputs.new(q, k, k, modifier=modifier)) == "flex"
        monkeypatch.setenv("THESEUS_PURE_JAX", "1")
        assert dwim(window) == "builtin"
        assert dwim(Inputs.new(q, q, q, modifier=modifier)) == "builtin"
