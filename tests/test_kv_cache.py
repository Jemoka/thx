"""KV cache parity tests.

For each model, verifies that token-by-token autoregressive generation
with KV cache produces identical logits to a single full-sequence
forward pass.

Migrated from scripts/test_kv_cache.py.
"""

from typing import Any

import numpy as np
import pytest
import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from theseus.config import build, configuration, configure
from theseus.model.models.base import GPT
from theseus.model.models.contrib import GPTNeoX, Llama, Marin, Qwen, Qwen3_5


def test_cached_prefill_uses_xla_for_unequal_sequence_lengths(monkeypatch):
    from theseus.model.attention.backend import Builtin

    calls = []

    def dot_product_attention(q, k, v, **kwargs):
        calls.append(kwargs["implementation"])
        return jnp.zeros_like(q)

    monkeypatch.setattr(jax.nn, "dot_product_attention", dot_product_attention)

    device = jax.sharding.AbstractDevice("NVIDIA H100", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=device)
    q = jnp.zeros((2, 8, 3, 64), jnp.bfloat16)
    k = v = jnp.zeros((2, 16, 3, 64), jnp.bfloat16)
    with jax.sharding.use_abstract_mesh(mesh):
        attention = Builtin(preferred_implementation="cudnn")
        attention(q, q, q)
        attention(q, k, v)

    assert calls == ["cudnn", "xla"]


def _kv_cache_parity(
    model_cls: type,
    model_kwargs: dict[str, Any],
    seq_len: int = 8,
    vocab_size: int = 128,
    atol: float = 1e-4,
) -> None:
    """Assert that cached autoregressive logits match full-sequence logits."""
    model = model_cls(**model_kwargs)
    key = jax.random.PRNGKey(42)
    dummy = jnp.zeros((1, 1), dtype=jnp.int32)
    variables = model.init(key, dummy)
    params = variables["params"]

    tokens = jax.random.randint(jax.random.PRNGKey(0), (1, seq_len), 0, vocab_size)

    # Full forward pass
    full_logits, _ = model.apply({"params": params}, tokens, deterministic=True)
    full_logits = np.array(full_logits)

    # Cached: prefill half, then one-by-one
    prefill_len = seq_len // 2
    (prefill_logits, _), cache = model.apply(
        {"params": params}, tokens[:, :prefill_len],
        deterministic=True, mutable=["cache"],
    )
    cached_logits = [np.array(prefill_logits[0, i]) for i in range(prefill_len)]

    for i in range(prefill_len, seq_len):
        (step_logits, _), cache = model.apply(
            {"params": params, **cache}, tokens[:, i : i + 1],
            deterministic=True, mutable=["cache"],
        )
        cached_logits.append(np.array(step_logits[0, 0]))

    cached_arr = np.stack(cached_logits, axis=0)
    max_diff = float(np.max(np.abs(full_logits[0] - cached_arr)))
    assert max_diff < atol, f"max_diff={max_diff} exceeds atol={atol}"


def _build_config_ctx(model_cls, overrides: dict):
    """Build a config context from model's component tree with overrides."""
    cfg = build(*model_cls.gather())
    OmegaConf.set_struct(cfg, False)
    for k, v in overrides.items():
        if k == "pos_embed":
            k = "pos_embed.type"
        elif k in ("rope_theta", "partial_rotary_factor"):
            k = f"pos_embed.{k}"
        elif k == "num_experts":
            k = "moe.n_experts"
        elif k == "num_experts_per_tok":
            k = "moe.n_experts_per_token"
        OmegaConf.update(cfg, f"architecture.{k}", v)
    OmegaConf.set_struct(cfg, True)
    return configuration(cfg)


class TestKVCacheGPT:
    @pytest.mark.parametrize("model_cls", [GPT, GPTNeoX, Llama, Marin, Qwen, Qwen3_5])
    def test_decode_options_reach_both_sublayers(self, model_cls):
        """Each block passes caller options to attention and its MLP."""
        import flax.linen as nn
        from theseus.model.attention import Attention
        from theseus.model.layers.mlp import MLP

        positions = jnp.array([[2, 4, 6]], dtype=jnp.int32)
        padding_mask = jnp.array([[True, True, True]])
        seen = []
        sliding = []

        def record(next_fun, args, kwargs, context):
            if context.method_name == "__call__" and isinstance(
                context.module, (Attention, MLP)
            ):
                assert kwargs["deterministic"] is True
                assert kwargs["positions"] is positions
                assert kwargs["padding_mask"] is padding_mask
                assert kwargs["effective_depth"] == 7
                seen.append(context.module.name)
                if model_cls is Qwen and context.module.name == "attn":
                    sliding.append(kwargs["sliding"])
            return next_fun(*args, **kwargs)

        settings = dict(n_layers=2, n_embd=16, block_size=8, vocab_size=16,
                        n_head=2, n_kv_head=2, head_dim=8, intermediate_size=32,
                        rope_theta=10000., partial_rotary_factor=1.,
                        bias=False, rms_norm_eps=1e-6)
        if model_cls is Qwen:
            settings.update(use_sliding_window=True, sliding_window=2, max_window_layers=1)
        with _build_config_ctx(model_cls, settings), nn.intercept_methods(record):
            model = configure(model_cls)
            variables = jax.eval_shape(
                lambda: model.init(
                    jax.random.key(0),
                    jnp.ones((1, 3), jnp.int32),
                    deterministic=True,
                    positions=positions,
                    padding_mask=padding_mask,
                    cache_max_len=5,
                    effective_depth=7,
                )
            )
        assert seen == ["attn", "mlp"] * 2
        if model_cls is Qwen:
            assert sliding == [False, True]
        for block in variables["cache"].values():
            assert block["attn"]["cached_key"].shape[1] == 5

    @pytest.mark.parametrize("mode", ["learned", "sinusoidal", "rope", "nope"])
    def test_left_padded_continuations(self, mode):
        """Two prompts occupy four slots but have different next positions."""

        tokens = jnp.array([[0, 0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5, 6]])
        mask = tokens != 0
        positions = jnp.array([[0, 0, 0, 1, 2, 3, 4], [0, 0, 1, 2, 3, 4, 5]])
        settings = dict(n_layers=2, n_head=2, n_embd=16, block_size=8,
                        vocab_size=16, pos_embed=mode, dtype={"activation": "float32"})
        with _build_config_ctx(GPT, settings):
            model = configure(GPT)
            params = model.init(jax.random.key(0), tokens, mutable=["params"])
            full, _ = model.apply(params, tokens, padding_mask=mask, deterministic=True)
            cache = {}
            for start, end in [(0, 4), (4, 5), (5, 7)]:
                (logits, _), cache = model.apply(
                    {**params, **cache}, tokens[:, start:end],
                    padding_mask=mask[:, :end] if start == 0 else None,
                    positions=positions[:, start:end],
                    cache_max_len=7, deterministic=True, mutable=["cache"],
                )
                np.testing.assert_allclose(logits, full[:, start:end], atol=1e-6)

    def test_gpt_rope(self):
        kwargs = dict(
            n_layers=2, n_embd=64, pos_embed="rope", block_size=32,
            dropout=0.0, vocab_size=128,
        )
        overrides = {**kwargs, "n_head": 4, "bias": True}
        with _build_config_ctx(GPT, overrides):
            _kv_cache_parity(GPT, kwargs, atol=2e-3)


class TestKVCacheLlama:
    def test_llama(self):
        kwargs = dict(
            n_layers=2, n_embd=64, n_head=4, n_kv_head=2,
            intermediate_size=128, block_size=32, vocab_size=128,
            dropout=0.0, attn_dropout=0.0, rope_theta=10000.0,
            rms_norm_eps=1e-6, bias=False, attention_bias=False,
        )
        with _build_config_ctx(Llama, kwargs):
            _kv_cache_parity(Llama, kwargs)


class TestKVCacheQwen:
    @pytest.mark.parametrize("window", [-1, 3])
    def test_qwen(self, window):
        kwargs = dict(
            n_layers=2, n_embd=64, n_head=4, n_kv_head=2,
            intermediate_size=128, block_size=32, vocab_size=128,
            dropout=0.0, attn_dropout=0.0, rope_theta=1e6,
            rms_norm_eps=1e-6, use_sliding_window=window > 0,
            sliding_window=window, max_window_layers=1, bias=False,
        )
        with _build_config_ctx(Qwen, kwargs):
            _kv_cache_parity(Qwen, kwargs)


class TestKVCacheGPTNeoX:
    @pytest.mark.parametrize("parallel", [True, False])
    def test_gpt_neox(self, parallel):
        kwargs = dict(
            n_layers=2, n_embd=64, n_head=4, n_kv_head=4,
            intermediate_size=128, block_size=32, vocab_size=128,
            dropout=0.0, attn_dropout=0.0, rope_theta=10000.0,
            partial_rotary_factor=0.25, layer_norm_eps=1e-5,
            bias=True, attention_bias=True, use_parallel_residual=parallel,
        )
        with _build_config_ctx(GPTNeoX, kwargs):
            _kv_cache_parity(GPTNeoX, kwargs)


# Hybrid (full + linear/gated-delta attention). Exercises both the GQA KV
# cache and the GatedDeltaNet recurrent/conv decode cache in one model.
_QWEN35_KWARGS = dict(
    n_layers=4,
    n_embd=64,
    n_head=4,
    n_kv_head=2,
    head_dim=16,
    intermediate_size=128,
    rope_theta=1e6,
    partial_rotary_factor=0.25,
    rms_norm_eps=1e-6,
    block_size=32,
    vocab_size=128,
    dropout=0.0,
    attn_dropout=0.0,
    bias=False,
    attention_bias=False,
    layer_types=[
        "linear_attention",
        "full_attention",
        "linear_attention",
        "full_attention",
    ],
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
)


class TestKVCacheQwen35:
    def test_qwen_3_5_dense(self):
        kwargs = dict(_QWEN35_KWARGS)
        with _build_config_ctx(Qwen3_5, kwargs):
            _kv_cache_parity(Qwen3_5, kwargs, atol=2e-3)

    def test_qwen_3_5_moe(self):
        from theseus.model.models.contrib.qwen_3_5_moe import Qwen3_5MoE

        kwargs = dict(
            _QWEN35_KWARGS,
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
        )
        with _build_config_ctx(Qwen3_5MoE, kwargs):
            _kv_cache_parity(Qwen3_5MoE, kwargs, atol=2e-3)
