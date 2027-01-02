"""Check checkpoint layouts, projection gradients and cached decoding."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model import attention
from theseus.model.attention.backend import BaseAttentionBackend
from theseus.model.attention.backend.base import Inputs
from theseus.model.models.bert import Bert
from theseus.model.parameterization import ParametrizationConfig


@pytest.fixture(autouse=True)
def full_precision_reference():
    """Compare FP32 checkpoints without TF32 rounding."""
    with jax.default_matmul_precision("highest"):
        yield


def tiny_config(layer, dtype="float32", *, components=()):
    """Build a small model through the same component discovery used by training."""
    cfg = build(*layer.gather(), *components)
    arch = cfg.architecture
    arch.n_embd = 32
    arch.n_head = 4
    arch.n_layers = 1
    arch.block_size = 10
    arch.dtype.activation = dtype
    if issubclass(layer, attention.GroupedSelfAttention):
        arch.n_kv_head = 2
        arch.head_dim = 16
        arch.pos_embed.partial_rotary_factor = 0.5
        arch.attention_bias = False
        arch.sliding_window = 3
    return cfg


@pytest.mark.parametrize("layer", [
    attention.SelfAttention, attention.RopeAttention,
    attention.GroupedSelfAttention, attention.Qwen35Attention,
])
def test_checkpoint_outputs_and_gradients(layer):
    """Load the same checkpoint into the reference and selected backend."""
    cfg = tiny_config(layer)
    x = jax.random.normal(jax.random.key(0), (2, 8, 32))
    mask = jnp.arange(8)[None, :] >= jnp.array([[0], [2]])
    cotangent = jax.random.normal(jax.random.key(2), x.shape) * mask[..., None]
    with configuration(cfg):
        reference = configure(layer, backend="reference")
        model = configure(layer)
        params = reference.init(jax.random.key(1), x, padding_mask=mask)["params"]
        if issubclass(layer, attention.GroupedSelfAttention):
            names = {"q_proj", "k_proj", "v_proj", "o_proj"}
            if layer is attention.Qwen35Attention:
                names |= {"q_norm", "k_norm"}
            assert set(params) == names
        else:
            assert set(params) == {"c_attn", "c_proj"}

        def run(layer):
            def forward(weights, tokens):
                return layer.apply({"params": weights}, tokens, padding_mask=mask)

            outputs, backward = jax.vjp(forward, params, x)
            return outputs[mask], backward(cotangent)

        actual, expected = run(model), run(reference)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize("layer", [
    attention.SelfAttention, attention.RopeAttention,
    attention.GroupedSelfAttention, attention.Qwen35Attention,
])
def test_padding_and_single_output_dropout(layer):
    """Only projected features receive dropout. Even a nonzero bias cannot fill padding."""
    cfg = tiny_config(layer)
    cfg.architecture.dropout = 0.5
    grouped = issubclass(layer, attention.GroupedSelfAttention)
    if grouped:
        cfg.architecture.attention_bias = True
    x = jax.random.normal(jax.random.key(1), (2, 8, 32))
    pad = jnp.arange(8)[None, :] >= jnp.array([[2], [1]])
    with configuration(cfg):
        model = configure(layer)
        variables = model.init(jax.random.key(2), x, deterministic=True, mutable=["params"])
        projection = variables["params"]["o_proj" if grouped else "c_proj"]
        projection["bias"] = jax.tree.map(jnp.ones_like, projection["bias"])
        output = model.apply(variables, x, padding_mask=pad, deterministic=True)
        dropped = model.apply(variables, x, padding_mask=pad, deterministic=False,
                              rngs={"dropout": jax.random.key(3)})
    np.testing.assert_array_equal(output[~pad], 0)
    np.testing.assert_array_equal(dropped[~pad], 0)
    assert jnp.any(dropped[pad] == 0) and jnp.any(dropped[pad] != 0)
    np.testing.assert_array_equal(dropped, jnp.where(dropped == 0, 0, 2 * output))


@pytest.mark.parametrize("layer,sliding", [
    (attention.RopeAttention, False),
    (attention.GroupedSelfAttention, False),
    (attention.GroupedSelfAttention, True),
    (attention.Qwen35Attention, False),
])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_cached_chunks_match_full_sequence(layer, sliding, dtype):
    """A left-padded prompt, a two-token chunk and one decode step share a cache."""
    cfg = tiny_config(layer, dtype)
    x = jax.random.normal(jax.random.key(0), (2, 8, 32))
    mask = (jnp.arange(8)[None, :] >= jnp.array([[2], [0]])).astype(jnp.int32)
    with configuration(cfg):
        model = configure(layer)
        params = model.init(jax.random.key(1), x)["params"]
        expected = model.apply({"params": params}, x, padding_mask=mask, sliding=sliding)
        variables = {"params": params}
        for start, end in [(0, 5), (5, 7), (7, 8)]:
            actual, updates = model.apply(
                variables, x[:, start:end], padding_mask=mask[:, start:end],
                cache_max_len=9, sliding=sliding, mutable=["cache"],
            )
            cache = updates["cache"]
            assert cache["cache_index"] == end
            assert cache["cached_padding_mask"].dtype == jnp.bool_
            np.testing.assert_array_equal(
                cache["cached_padding_mask"], jnp.pad(mask[:, :end], ((0, 0), (0, 9 - end)))
            )
            for key in ("cached_key", "cached_value"):
                assert cache[key].dtype == jnp.dtype(dtype)
                assert cache[key].shape[1:3] == (9, 2 if issubclass(layer, attention.GroupedSelfAttention) else 4)
            variables = {"params": params, **updates}
            np.testing.assert_allclose(
                actual.astype(float), expected[:, start:end].astype(float),
                atol=1e-6 if dtype == "float32" else 2e-4,
            )


def test_gpt_rotary_base_from_position_config():
    cfg = tiny_config(attention.RopeAttention)
    cfg.architecture.pos_embed.rope_theta = 256.0
    with configuration(cfg):
        projector = configure(attention.RopeAttention.PROJECTOR)
        frequencies = projector.bind({}).rope.inv_freq
    np.testing.assert_allclose(frequencies, [1.0, 0.25, 0.0625, 0.015625])


def test_grouped_llama3_rope_scaling():
    """Check the unchanged, interpolated and scaled bands against HF Llama 3."""
    from omegaconf import OmegaConf

    layer = attention.GroupedSelfAttention
    cfg = build(*layer.gather())
    scaling = {
        "rope_type": "llama3",
        "factor": 8.0,
        "low_freq_factor": 1.0,
        "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192,
    }
    cfg.architecture = OmegaConf.merge(
        cfg.architecture,
        {"head_dim": 128, "pos_embed": {"rope_theta": 500000.0, "rope_scaling": scaling}},
    )
    with configuration(cfg):
        projector = configure(layer.PROJECTOR)
        # JAX uses the module as a static argument when tracing.
        unscaled = configure(layer.PROJECTOR, rope_scaling=False)
        assert len({projector, unscaled}) == 2
        frequencies = projector.bind({}).rope.inv_freq
    np.testing.assert_allclose(
        frequencies[jnp.array([27, 32, 63])],
        [0.0039422759, 0.00052484602, 3.0689259e-7],
        rtol=1e-6,
    )


@pytest.mark.parametrize("settings, message", [
    ({"rope_type": "other"}, "Only llama3"),
    ({"rope_type": "llama3", "factor": 0, "low_freq_factor": 1,
      "high_freq_factor": 4, "original_max_position_embeddings": 8192}, "Invalid llama3"),
])
def test_invalid_rope_scaling(settings, message):
    """Reject unknown methods and invalid factors before rotating any token."""
    from theseus.model.layers.rope import RotaryPosEncoding

    with pytest.raises(ValueError, match=message):
        RotaryPosEncoding(128, rope_scaling=settings)


def test_grouped_window_configuration():
    """The model can override the configured sliding window on individual layers."""
    from theseus.model.attention.mask import Causal, CausalWindow

    with configuration(build(CausalWindow)):
        assert configure(CausalWindow).window == 128

    layer = attention.GroupedSelfAttention
    cfg = build(*layer.gather())
    arch = cfg.architecture
    arch.use_sliding_window = True
    arch.sliding_window = 3
    assert set(arch.attention) == {"backend", "kernel"}
    q = jnp.zeros((1, 8, 4, 16))
    with configuration(cfg):
        attention_layer = configure(layer)
        mask = attention_layer.build_mask(q, q)
        assert type(mask) is CausalWindow and mask.window == 3
        assert type(attention_layer.build_mask(q, q, sliding=False)) is Causal


def test_zero_query_scale_averages_the_visible_values_after_head_norm():
    cfg = tiny_config(attention.GroupedSelfAttention, components=(ParametrizationConfig,))
    cfg.architecture.qk_head_norm = True
    cfg.architecture.use_sliding_window = False
    cfg.optimization.parameterization.activation_scale.query = 0.0
    x = jax.random.normal(jax.random.key(0), (1, 5, 32))
    with configuration(cfg):
        layer = configure(attention.GroupedSelfAttention, backend="reference")
        variables = layer.init(jax.random.key(1), x)
        y = layer.apply(variables, x)
        params = variables["params"]
        v = x @ params["v_proj"]["kernel"].value
        mean = jnp.cumsum(v, axis=1) / jnp.arange(1, 6)[None, :, None]
        heads = jnp.repeat(mean.reshape(1, 5, 2, 16), 2, axis=2)
        expected = heads.reshape(1, 5, 64) @ params["o_proj"]["kernel"].value
    np.testing.assert_allclose(y, expected, atol=1e-7, rtol=1e-5)


def test_packed_checkpoint_without_head_count():
    """A packed GPT checkpoint without n_head uses the original 16 heads."""
    cfg = build(*attention.SelfAttention.gather())
    cfg.architecture.n_embd = 64
    cfg.architecture.dtype.activation = "float32"
    x = jax.random.normal(jax.random.key(0), (1, 4, 64))
    with configuration(cfg):
        model = configure(attention.SelfAttention)
        weights = model.init(jax.random.key(1), x, mutable=["params"])
        actual = model.apply(weights, x)
        cfg.architecture.n_head = 16
        expected = configure(attention.SelfAttention).apply(weights, x)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("layer,heads", [
    (attention.SelfAttention, 16),
    (attention.RopeAttention, 16),
    (attention.GroupedSelfAttention, 32),
])
def test_alibi_shares_projector_head_count(layer, heads):
    """The projector and ALiBi must agree on both default and configured head counts."""
    from theseus.model.attention.modifier import ALiBi

    class BiasedAttention(layer):
        MODIFIER = ALiBi

    cfg = build(*BiasedAttention.gather())
    with configuration(cfg):
        original = configure(BiasedAttention).bind({})
        assert original.projector.n_head == original.modifier.n_head == heads
        cfg.architecture.n_head = 8
        updated = configure(BiasedAttention).bind({})
        assert updated.projector.n_head == updated.modifier.n_head == 8


def test_layer_dispatch_and_cache_dtype(monkeypatch):
    """The selected attention dtype reaches the cache and backend together."""
    cfg = tiny_config(attention.RopeAttention, "bfloat16")
    assert cfg.architecture.attention.backend == "auto"
    assert cfg.architecture.attention.kernel.block_q == "auto"
    cfg.architecture.attention.backend = "reference"
    cfg.architecture.dtype.attention = "float32"
    monkeypatch.setenv("THESEUS_ATTN_BACKEND", "xla")
    calls = []

    def record(self, inputs):
        calls.append(inputs.dtype)
        return inputs.q

    monkeypatch.setattr(BaseAttentionBackend, "compute", record)
    with configuration(cfg):
        model = configure(attention.RopeAttention)
        x = jnp.ones((2, 4, 32), jnp.bfloat16)
        output, variables = model.init_with_output(jax.random.key(2), x)
        assert calls == [jnp.float32]
        assert output.dtype == jnp.bfloat16
        assert variables["cache"]["cached_key"].dtype == jnp.float32


@pytest.mark.parametrize("rope,checkpoint_loss", [
    (False, 1.042322039604187), (True, 1.0712456703186035),
])
def test_bert_checkpoint_and_bidirectional_mask(rope, checkpoint_loss):
    """Check the pre-migration BERT loss and every logit against dense attention."""
    cfg = tiny_config(Bert)
    cfg.architecture.bidirectional = True
    cfg.architecture.pos_embed.type = "rope" if rope else "learned"
    cfg.architecture.vocab_size = 64
    tokens = jnp.array([[0, 0, 9, 63, 3, 4]])
    padding = tokens != 0
    targets = jnp.where(tokens == 63, 7, -1)
    with configuration(cfg):
        cfg.architecture.attention.backend = "reference"
        reference = configure(Bert)
        params = reference.init(jax.random.key(8), tokens, padding_mask=padding)["params"]
        variables = {"params": params}
        expected = reference.apply(variables, tokens, targets, padding_mask=padding)
        cfg.architecture.attention.backend = "auto"
        model = configure(Bert)
        logits, loss = model.apply(variables, tokens, targets, padding_mask=padding)
        np.testing.assert_allclose(logits, expected[0], atol=2e-6)
        np.testing.assert_allclose(loss, expected[1], atol=2e-6)
        np.testing.assert_allclose(loss, checkpoint_loss, atol=2e-6)
        changed, _ = model.apply(variables, tokens.at[0, -1].set(5), padding_mask=padding)
        assert not np.allclose(logits[0, 3], changed[0, 3])
        with pytest.raises(ValueError, match="Bidirectional"):
            model.apply(variables, tokens, padding_mask=padding, mutable=["cache"])


@pytest.mark.parametrize("layer", [
    attention.SelfAttention, attention.RopeAttention, attention.GroupedSelfAttention,
    attention.Qwen35Attention,
])
def test_projector_requires_explicit_direction(layer):
    """Linen must share the checkpoint scope across both projection methods."""
    with configuration(tiny_config(layer)):
        model = configure(layer)
        projector = configure(layer.PROJECTOR)
        x = jnp.ones((1, 3, 32))
        params = {"params": model.init(jax.random.key(4), x)["params"]}
        with pytest.raises(NotImplementedError, match="input.*output"):
            projector.apply(params, x)
        heads = projector.apply(params, x, jnp.arange(3), method=projector.input)
        output = projector.apply(params, heads.q, method=projector.output)
        assert output.shape == x.shape
        np.testing.assert_allclose(jax.jit(model.apply)(params, x),
                                   model.apply(params, x), atol=1e-6)


def test_gated_core_scales_each_query_feature():
    """The core gates the attention result before the heads are merged."""
    from theseus.model.attention.core import Core, GatedCore
    from theseus.model.attention.mask import Causal
    from theseus.model.attention.projector import GatedProjections, Projections

    q = jnp.ones((1, 2, 2, 4))
    k = jnp.ones((1, 2, 1, 4))
    v = jnp.arange(8, dtype=jnp.float32).reshape(k.shape)
    gate = jnp.linspace(-2, 2, q.size).reshape(q.shape)
    options = dict(backend="reference", mask=Causal(), padding_mask=None, offset=None)
    attended, payload = Core()(Projections(q, k, v), **options)
    actual, gated_payload = GatedCore()(GatedProjections(q, k, v, gate), **options)
    assert payload is gated_payload is None
    np.testing.assert_allclose(actual, attended * jax.nn.sigmoid(gate))


@pytest.fixture
def delta_config():
    """Use unequal key and value widths and two value heads per key."""
    cfg = build(*attention.GatedDeltaNet.gather())
    arch = cfg.architecture
    arch.n_embd = 32
    arch.linear_num_key_heads = 2
    arch.linear_num_value_heads = 4
    arch.linear_key_head_dim = 8
    arch.linear_value_head_dim = 6
    arch.linear_conv_kernel_dim = 4
    arch.attention.delta_chunk_size = 4
    arch.dtype.activation = "float32"
    return cfg


def test_delta_cache_continues_across_chunk_boundaries(delta_config):
    """A short prompt, a token and a longer chunk share two fixed-size states."""
    layer = attention.GatedDeltaNet
    x = jax.random.normal(jax.random.key(12), (2, 10, 32))
    pad = jnp.arange(10)[None, :] >= jnp.array([[0], [3]])
    with configuration(delta_config):
        model = configure(layer)
        params = model.init(jax.random.key(2), x, mutable=["params"])
        full, saved = model.apply(params, x, padding_mask=pad, mutable=["cache"])
        unpadded = model.apply(params, x[1:, 3:])
        np.testing.assert_allclose(full[1:, 3:], unpadded, atol=1e-6)
        single = model.apply(params, x[1:], padding_mask=pad[1:])
        np.testing.assert_allclose(single[:, 3:], unpadded, atol=1e-6)
        state = {}
        for start, stop in [(0, 2), (2, 3), (3, 9), (9, 10)]:
            y, state = model.apply(
                {**params, **state}, x[:, start:stop], padding_mask=pad[:, start:stop],
                cache_max_len=2, mutable=["cache"],
            )
            np.testing.assert_allclose(y, full[:, start:stop], atol=1e-6)
            assert set(state["cache"]) == {"cached_payload"}
            payload = state["cache"]["cached_payload"]
            assert set(payload) == {"conv_state", "gd_state"}
            assert payload["conv_state"].shape == (2, 3, 56)
            assert payload["gd_state"].shape == (2, 4, 8, 6)
            assert payload["gd_state"].dtype == jnp.float32
        for key, value in payload.items():
            np.testing.assert_allclose(value, saved["cache"]["cached_payload"][key], atol=1e-6)
        with pytest.raises(ValueError, match="no softmax"):
            model.apply({**params, **state}, x[:, :1], modifications=x[:, :1, 0], mutable=["cache"])
        with pytest.raises(ValueError, match="full causal"):
            model.apply(params, x, attention_mask=jnp.ones((1, 1, 10, 10), bool))


@pytest.mark.parametrize("device", ["NVIDIA H100", "NVIDIA GB10"])
def test_delta_chunk_matches_token_recurrence(delta_config, device):
    """Check both chunk schedules and their gradients against the token update."""
    from theseus.model.attention.core import GatedDeltaCore
    from theseus.model.attention.projector import GatedDeltaProjections

    target = jax.sharding.AbstractDevice(device, None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    q, k, v, gate, g, beta = [
        jax.random.normal(key, (1, 7, 2, width))
        for key, width in zip(jax.random.split(jax.random.key(3), 6), [8, 8, 6, 6, 1, 1])
    ]
    heads = GatedDeltaProjections(q, k, v, gate, -jnp.abs(g[..., 0]), jax.nn.sigmoid(beta[..., 0]))
    initial = jax.random.normal(jax.random.key(4), (1, 2, 8, 6))
    with configuration(delta_config), jax.sharding.use_abstract_mesh(mesh):
        core = configure(GatedDeltaCore)
        params = core.init(jax.random.key(5), heads)

        def chunk(inputs, state):
            y, payload = core.apply(params, inputs, payload={"gd_state": state})
            return y, payload["gd_state"]

        def recurrent(inputs, state):
            def step(matrix, token):
                q, k = (x * jax.lax.rsqrt((x**2).sum(-1, keepdims=True) + 1e-6)
                        for x in (token.q, token.k))
                matrix = matrix * jnp.exp(token.log_decay)[..., None, None]
                error = token.v - jnp.einsum("bhk,bhkv->bhv", k, matrix)
                matrix += jnp.einsum("bh,bhk,bhv->bhkv", token.beta, k, error)
                y = jnp.einsum("bhk,bhkv->bhv", q, matrix) / jnp.sqrt(q.shape[-1])
                y *= jax.lax.rsqrt((y**2).mean(-1, keepdims=True) + 1e-6)
                return matrix, y * jax.nn.silu(token.gate)

            state, y = jax.lax.scan(step, state, jax.tree.map(lambda x: x.swapaxes(0, 1), inputs))
            return y.swapaxes(0, 1), state

        result, backward = jax.vjp(chunk, heads, initial)
        expected, reference = jax.vjp(recurrent, heads, initial)
        dy = jax.tree.map(jnp.ones_like, result)
        for a, b in zip(jax.tree.leaves((result, backward(dy))),
                        jax.tree.leaves((expected, reference(dy))), strict=True):
            np.testing.assert_allclose(a, b, atol=5e-6, rtol=2e-5)


def test_delta_fp16_normalization_gradients(delta_config):
    """A zero query on a padded token must not overflow the FP16 gradient."""
    delta_config.architecture.dtype.activation = "float16"
    with configuration(delta_config):
        model = configure(attention.GatedDeltaNet)
        x = jax.random.normal(jax.random.key(11), (2, 7, 32), dtype=jnp.float16)
        pad = jnp.arange(7)[None, :] >= jnp.array([[0], [3]])
        params = model.init(jax.random.key(8), x, mutable=["params"])

        def loss(p, tokens):
            return model.apply(p, tokens, padding_mask=pad).astype(jnp.float32).sum()

        grads = jax.jit(jax.grad(loss, argnums=(0, 1)))(params, x)
        for grad in jax.tree.leaves(grads):
            assert jnp.isfinite(grad).all()


def test_delta_rule_without_normalization():
    """The raw delta rule can continue from an existing matrix without a gate."""
    from theseus.model.attention.core import GatedDeltaCore

    core = GatedDeltaCore(chunk_size=2)
    q = k = jnp.full((1, 3, 1, 1), 2.0)
    v = jnp.arange(1, 4, dtype=jnp.float32).reshape(q.shape)
    decay = jnp.zeros(q.shape[:3])
    beta = jnp.full_like(decay, 0.25)
    # With k=2 and beta=1/4, the next matrix is v/2 regardless of its old value.
    state = jnp.full((1, 1, 1, 1), 10.0)
    for start, end in [(0, 2), (2, 3)]:
        y, state = core.delta_rule(
            q[:, start:end], k[:, start:end], v[:, start:end],
            decay[:, start:end], beta[:, start:end],
            state=state, use_qk_l2norm=False,
        )
        np.testing.assert_array_equal(y, v[:, start:end])
        np.testing.assert_array_equal(state, v[:, end - 1:end] / 2)


@pytest.mark.parametrize("layer", [attention.SelfAttention, attention.GroupedSelfAttention])
def test_padding_flags_and_attention_table_types(layer):
    """Numeric padding flags cast to bool. An attention table must already be boolean."""
    with configuration(tiny_config(layer)):
        model = configure(layer, dropout=0.0)
        x = jax.random.normal(jax.random.key(1), (1, 4, 32))
        params = model.init(jax.random.key(0), x, mutable=["params"])
        padding = jnp.array([[0, -2, 1, 3]])
        table = jnp.ones((1, 1, 4, 4), dtype=jnp.bool_)
        with pytest.raises(TypeError, match="deterministic.*padding_mask="):
            model.apply(params, x, padding != 0)
        with pytest.raises(ValueError, match="padding"):
            model.apply(params, x, padding_mask=table)
        with pytest.raises(ValueError, match="boolean attention"):
            model.apply(params, x, attention_mask=table.astype(jnp.int32))
        y = jax.jit(model.apply)(params, x, True, padding_mask=padding, attention_mask=table)
        z = model.apply(params, x.at[:, 0].set(9), padding_mask=padding != 0, attention_mask=table)
        np.testing.assert_allclose(y, z, atol=1e-6)


@pytest.mark.parametrize("gated", [True, False])
def test_grouped_attention_with_prepared_mask(gated):
    """Gating and normalization work independently, including with per-batch masks."""
    layer = attention.Qwen35Attention if gated else attention.GroupedSelfAttention
    cfg = tiny_config(layer)
    cfg.architecture.qk_head_norm = not gated
    x = jax.random.normal(jax.random.key(7), (2, 5, 32))
    positions = jnp.arange(5)
    table = jnp.stack([jnp.eye(5, dtype=bool), jnp.triu(jnp.ones((5, 5), bool))])[:, None]
    with configuration(cfg):
        reference = configure(layer, backend="reference")
        model = configure(layer)
        variables = reference.init(jax.random.key(2), x, mutable=["params"])
        expected = reference.apply(variables, x, attention_mask=table, positions=positions)
        actual = model.apply(variables, x, attention_mask=table, positions=positions)
        np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_trace_past_stateless_attention():
    """Only bound modules have paths that the debugger and analysis can capture."""
    import flax.linen as nn
    from theseus.analysis.trace import AnalysisTrace
    from theseus.model.attention.mask import CausalWindow
    from theseus.model.debug import Debugger

    cfg = tiny_config(attention.SelfAttention)
    x = jnp.ones((1, 4, 2, 8))
    model = nn.Sequential([nn.Dense(2)])
    params = model.init(jax.random.key(1), x)

    def forward():
        y = attention.dwim(Inputs.new(x, x, x, mask=CausalWindow(window=2)))
        return model.apply(params, y)

    paths = Debugger.find(forward, cfg, nn.Module)
    assert paths == [(), ("layers_0",)]
    with Debugger(forward, cfg, "layers_0") as (_, inputs):
        np.testing.assert_array_equal(inputs.inputs, x)
    trace = AnalysisTrace(forward, nn.Module, lambda paths: paths[-1], lambda _, args: args.inputs)
    np.testing.assert_array_equal(trace(), x)


@pytest.mark.parametrize("fields", ["keys", "values", "padding_mask", "both"])
def test_cache_keeps_payload_aligned_with_tokens(fields):
    """Store an extra vector per token, including through a rejected append."""
    layer = attention.SelfAttention
    with configuration(tiny_config(layer)):
        model = configure(layer)
        data = jnp.arange(16).reshape(2, 4, 2)

        @jax.jit
        def write(variables, chunk, offset):
            inputs = {}
            if fields in ("keys", "both"):
                inputs["keys"] = chunk[:, :, None, :]
            if fields in ("values", "both"):
                inputs["values"] = chunk[:, :, None, :] + 1
            if fields == "padding_mask":
                inputs["padding_mask"] = chunk[:, :, 0] > 0
            return model.apply(
                variables, **inputs, payload={"features": chunk}, offset=offset,
                cache_max_len=4, method=model.update_kv_cache,
                mutable=["cache", "cache_overflow"],
            )

        (keys, values, keep, payload), prompt = write({}, data[:, :3], None)
        assert (keys is None) == (fields not in ("keys", "both"))
        assert (values is None) == (fields not in ("values", "both"))
        assert not keep[:, 3].any()
        assert bool(keep[0, 0]) == (fields != "padding_mask")
        np.testing.assert_array_equal(payload["features"][:, 3], 0)
        offset = prompt["cache"]["cache_index"]
        for start in (-1, offset, 5):
            _, rejected = write(prompt, data[:, 2:], start)
            assert all(bool(flag) for flag in jax.tree.leaves(rejected["cache_overflow"]))
            jax.tree.map(np.testing.assert_array_equal, rejected["cache"], prompt["cache"])
        result, accepted = write(prompt, data[:, 3:], offset)
        np.testing.assert_array_equal(result[3]["features"], data)
        assert accepted["cache"]["cache_index"] == 4
        read = model.apply(accepted, method=model.update_kv_cache)
        for saved, returned in zip(jax.tree.leaves(read), jax.tree.leaves(result), strict=True):
            np.testing.assert_array_equal(saved, returned)


def test_cache_replaces_recurrent_state_without_allocating_token_slots():
    """A payload-only update replaces the state, even if a matrix looks like tokens."""
    layer = attention.SelfAttention
    with configuration(tiny_config(layer)):
        model = configure(layer)
        assert model.apply({}, method=model.update_kv_cache) == (None, None, None, None)

        @jax.jit
        def replace_state(variables, state):
            return model.apply(
                variables, payload=state, method=model.update_kv_cache, mutable=["cache"]
            )

        variables = {}
        for step in (1, 2):
            state = {"matrix": jnp.full((2, 4, 8, 8), step), "tail": jnp.full((2, 3, 16), step)}
            result, variables = replace_state(variables, state)
            assert set(variables["cache"]) == {"cached_payload"}
            assert result[:3] == (None, None, None)
            _, _, _, restored = model.apply(variables, method=model.update_kv_cache)
            for name, value in state.items():
                np.testing.assert_array_equal(result[3][name], value)
                np.testing.assert_array_equal(restored[name], value)


@pytest.mark.parametrize("length", [1, 2, 6])
@pytest.mark.parametrize("mutable", [["cache"], True])
def test_cache_overflow_preserves_all_entries(length, mutable):
    """Reject the entire chunk even if the first token would fit."""
    from loguru import logger
    from theseus.model.utils import can_log_cache_overflow

    layer = attention.RopeAttention
    with configuration(tiny_config(layer)):
        model = configure(layer)
        x = jax.random.normal(jax.random.key(0), (1, 6, 32))
        prompt = x[:, :5 if length == 1 else 4]
        state = model.init(jax.random.key(1), prompt, cache_max_len=5)
        # A process without CPU callbacks gets one warning at trace time.
        can_log_cache_overflow.cache_clear()
        warnings = []
        sink = logger.add(warnings.append, level="WARNING")
        try:
            _, updated = jax.jit(lambda state: model.apply(
                state, x[:, :length], mutable=mutable
            ))(state)
            jax.effects_barrier()
        finally:
            logger.remove(sink)
        assert any("KV cache overflow" in message for message in warnings)
        for name, value in state["cache"].items():
            np.testing.assert_array_equal(updated["cache"][name], value)


@pytest.mark.parametrize("capacity", [3, 8])
def test_generation_reports_cache_overflow_once_after_decode(capacity):
    """Check five decode steps with a full cache and with enough room."""
    from types import SimpleNamespace

    from loguru import logger
    from theseus.base.axis import Axis, ShardingPlan, ShardingPolicy
    from theseus.inference.base import InferenceJob

    layer = attention.RopeAttention
    tokens = jnp.array([[0, 3, 4]])
    key = jax.random.key(2)
    with configuration(tiny_config(layer)):
        model = configure(layer)
        params = model.init(key, jax.nn.one_hot(tokens, 32))["params"]

        def apply(variables, ids, targets, **kwargs):
            kwargs["cache_max_len"] = capacity
            logits, cache = model.apply(variables, jax.nn.one_hot(ids, 32), **kwargs)
            return (logits, None), cache

        job = SimpleNamespace(
            mesh=jax.make_mesh(
                (1, 1, 1), (Axis.DATA, Axis.EXPERT, Axis.SHARD), axis_types=(jax.sharding.AxisType.Auto,) * 3
            ),
            model=SimpleNamespace(sharding=ShardingPlan()),
            spec=SimpleNamespace(topology=SimpleNamespace(shard=ShardingPolicy())),
            forward=InferenceJob.forward,
        )
        state = SimpleNamespace(apply_fn=apply, params=params)

        def generate(ids):
            return InferenceJob._generate(job, state, key, ids, ids != 0, 9, 0., 1.)

        program = jax.make_jaxpr(generate)(tokens)
        scan, = [eq for eq in program.jaxpr.eqns if eq.primitive.name == "scan"]
        assert not scan.effects
        warnings = []
        sink = logger.add(warnings.append, level="WARNING")
        try:
            result = jax.jit(generate)(tokens)
            jax.effects_barrier()
        finally:
            logger.remove(sink)
        np.testing.assert_array_equal(result[:, :3], tokens)
        if "cpu" in (jax.config.jax_platforms or "cpu").split(","):
            assert sum("KV cache overflow" in msg for msg in warnings) == (capacity == 3)
        else:
            assert not program.effects


def test_custom_rotary_positions_do_not_change_cache_slots():
    """Rotary positions can skip and repeat while cache slots remain consecutive."""
    layer = attention.RopeAttention
    with configuration(tiny_config(layer)):
        model = configure(layer)
        x = jax.random.normal(jax.random.key(0), (2, 5, 32))
        positions = jnp.array([[0, 0, 2, 8, 8], [1, 2, 4, 9, 12]])
        pad = jnp.arange(5)[None, :] >= jnp.array([[1], [0]])
        state = model.init(jax.random.key(1), x[:, :3], positions=positions[:, :3],
                           padding_mask=pad[:, :3], cache_max_len=5)
        full = model.apply({"params": state["params"]}, x, positions=positions, padding_mask=pad)
        actual, updated = model.apply(state, x[:, 3:], positions=positions[:, 3:],
                                      mutable=["cache"])
        assert updated["cache"]["cache_index"] == 5
        np.testing.assert_allclose(actual, full[:, 3:], atol=1e-6)
