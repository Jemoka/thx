"""Block selection, checkpoint paths and sublayer argument forwarding."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model.attention import RopeAttention, SelfAttention
from theseus.model.block import Block, RoPEBlock, ThoughtBlock
from theseus.model.models.base import GPT
from theseus.model.models.contrib import Qwen3_5, Qwen3_5MoE



@pytest.mark.parametrize("block_cls", [
    Block,
    ThoughtBlock,
])
def test_deterministic_block_needs_no_dropout_rng(block_cls):
    cfg = build(*block_cls.gather())
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 2
    cfg.architecture.dropout = 0.5
    x = jax.random.normal(jax.random.key(0), (1, 4, 16))
    kwargs = {"deterministic": True}
    if block_cls is ThoughtBlock:
        kwargs["cumulative_scores"] = jnp.zeros(x.shape[:2])
        kwargs["token_index"] = jnp.arange(x.shape[1])[None, :]

    with configuration(cfg):
        block = configure(block_cls)
        params = block.init(jax.random.key(1), x, **kwargs)["params"]
        output = block.apply({"params": params}, x, **kwargs)
        keyed_output = block.apply(
            {"params": params}, x, rngs={"dropout": jax.random.key(2)}, **kwargs
        )

    jax.tree.map(np.testing.assert_array_equal, output, keyed_output)


@pytest.mark.parametrize("block_cls", [Block, RoPEBlock])
def test_deterministic_block_forwards_padding_and_depth(block_cls):
    cfg = build(*block_cls.gather())
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 4
    cfg.architecture.dropout = 0.5
    x = jnp.arange(64, dtype=jnp.float32).reshape(1, 4, 16)
    mask = jnp.array([[False, True, True, True]])
    with configuration(cfg):
        block = configure(block_cls)
        variables = block.init(jax.random.key(0), x, deterministic=True)
        out = block.apply(
            {"params": variables["params"]},
            x,
            padding_mask=mask,
            deterministic=True,
            effective_depth=1,
        )
    assert jnp.isfinite(out).all()


@pytest.mark.parametrize("mode", ["rope", "learned", "sinusoidal", "nope"])
def test_gpt_selects_blocks_from_its_own_position_mode(mode):
    cfg = build(*GPT.gather())
    cfg.architecture.merge_with(
        dict(n_layers=2, n_embd=16, n_head=2, vocab_size=16, block_size=8)
    )
    cfg.architecture.pos_embed.type = "nope" if mode == "rope" else "rope"
    with configuration(cfg):
        model = configure(GPT, pos_embed=mode)
        tokens = jnp.arange(4)[None, :]
        variables = model.init(jax.random.key(0), tokens)
        blocks = model.bind(variables).blocks
        assert len(blocks) == 2
        for block in blocks:
            assert type(block) is (RoPEBlock if mode == "rope" else Block)
            assert type(block.attn) is (
                RopeAttention if mode == "rope" else SelfAttention
            )
        assert ("wpe" in variables["params"]) == (mode == "learned")


def test_mixed_stack_reuses_gpt_checkpoint_paths():
    class MixedGPT(GPT):
        def setup_blocks(self):
            return [
                configure(Block if i % 4 == 2 else RoPEBlock)
                for i in range(self.n_layers)
            ]

    cfg = build(*MixedGPT.gather())
    cfg.architecture.merge_with(
        dict(n_layers=5, n_embd=16, n_head=2, vocab_size=16, block_size=8)
    )
    tokens = jnp.arange(4)[None, :]
    with configuration(cfg):
        variables = configure(GPT).init(jax.random.key(0), tokens)
        model = configure(MixedGPT)
        blocks = model.bind(variables).blocks
        assert [type(b.attn) for b in blocks] == [
            RopeAttention, RopeAttention, SelfAttention, RopeAttention, RopeAttention
        ]
        logits, _ = model.apply({"params": variables["params"]}, tokens)
        assert jnp.isfinite(logits).all()


def test_setup_mlp_preserves_rotary_attention_and_checkpoint_paths():
    from theseus.model.layers.mlp import MLP

    class NarrowBlock(RoPEBlock):
        def setup_mlp(self):
            return configure(MLP, intermediate_size=8)

    cfg = build(*NarrowBlock.gather())
    cfg.architecture.merge_with(dict(n_embd=16, n_head=2))
    x = jnp.ones((1, 4, 16))
    with configuration(cfg):
        block = configure(NarrowBlock)
        variables = block.init(jax.random.key(0), x)
        assert isinstance(block.bind(variables).attn, RopeAttention)
        assert variables["params"]["mlp"]["c_fc"]["kernel"].value.shape == (16, 8)
        assert block.apply(variables, x).shape == x.shape


def test_setup_attention_uses_declared_settings_and_existing_weights():
    from theseus.model.attention.mask import CausalWindow

    class WindowAttention(RopeAttention):
        MASK = CausalWindow

    class WindowBlock(Block):
        @classmethod
        def components(cls):
            return [*super().components(), WindowAttention]

        def setup_attention(self):
            return configure(WindowAttention)

    cfg = build(*WindowBlock.gather())
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 2
    cfg.architecture.sliding_window = 1
    x = jax.random.normal(jax.random.key(0), (1, 4, 16))
    with configuration(cfg):
        variables = configure(RoPEBlock).init(jax.random.key(1), x, mutable=["params"])
        block = configure(WindowBlock)
        assert type(block.bind(variables).attn) is WindowAttention
        # With a one-token window, changing the first token cannot affect later ones.
        y = block.apply(variables, x)
        changed = block.apply(variables, x.at[:, 0].set(0))
        assert jnp.array_equal(y[:, 1:], changed[:, 1:])


@pytest.mark.parametrize("model_cls", [Qwen3_5, Qwen3_5MoE])
def test_qwen35_selects_blocks_in_checkpoint_order(model_cls):
    from theseus.model.attention import GatedDeltaNet, Qwen35Attention
    from theseus.model.layers import QwenMLP
    from theseus.model.moe.shared import SharedGatedMoE

    cfg = build(*model_cls.gather())
    cfg.architecture.merge_with(dict(n_layers=2, n_embd=16, vocab_size=16))
    with configuration(cfg):
        model = configure(model_cls, layer_types=["linear_attention", "full_attention"])
        variables = model.init(jax.random.key(0), jnp.array([[1]]), method=model.embed)
        linear, full = model.bind(variables).blocks
        assert type(linear) is not type(full)
        assert type(linear.attn) is GatedDeltaNet
        assert type(full.attn) is Qwen35Attention
        mlp = SharedGatedMoE if model_cls is Qwen3_5MoE else QwenMLP
        assert type(linear.mlp) is type(full.mlp) is mlp
        default = configure(model_cls).bind(variables)
        assert all(type(block) is type(full) for block in default.blocks)


def test_qwen35_moe_checkpoint_shards_experts_and_hidden_features_separately():
    import flax.linen as nn

    from theseus.base.axis import Axis

    cfg = build(Qwen3_5MoE)
    cfg.architecture.merge_with(dict(
        n_layers=1, n_embd=16, vocab_size=16, n_head=2, n_kv_head=1, head_dim=8,
        moe=dict(n_experts=6, n_experts_per_token=3),
        moe_intermediate_size=12, shared_expert_intermediate_size=20,
    ))
    with configuration(cfg):
        model = configure(Qwen3_5MoE)
        variables = jax.eval_shape(model.init, jax.random.key(0), jnp.array([[1]]))
        layer = model.bind(variables).blocks[0].mlp
        assert model.num_experts == layer.num_experts == 6
        assert model.num_experts_per_tok == layer.experts_per_token == 3

    mlp = variables["params"]["blocks_0"]["mlp"]
    assert mlp["router"]["kernel"].value.shape == (16, 6)
    assert mlp["experts"]["gate"]["kernel"].value.shape == (6, 16, 12)
    assert mlp["shared_expert"]["gate"]["kernel"].value.shape == (16, 20)
    assert mlp["shared_expert_gate"]["kernel"].value.shape == (16, 1)

    layout = nn.logical_to_mesh(
        nn.get_partition_spec(mlp), model.sharding.parameter_rules
    )
    assert tuple(layout["experts"]["gate"]["kernel"]) == (Axis.EXPERT, None, Axis.SHARD)
    assert tuple(layout["shared_expert"]["gate"]["kernel"]) == (None, Axis.SHARD)


@pytest.mark.parametrize("model_cls", [Qwen3_5, Qwen3_5MoE])
@pytest.mark.parametrize(
    "layer_types, error",
    [
        (["full_attention", "linear_atention"], "layer 1.*linear_atention"),
        (["linear_attention"], "Expected 2 layer_types entries, got 1"),
    ],
)
def test_qwen35_rejects_invalid_layer_types(model_cls, layer_types, error):
    cfg = build(*model_cls.gather())
    cfg.architecture.merge_with(dict(n_layers=2, n_embd=16, vocab_size=16))
    with configuration(cfg):
        model = configure(model_cls, layer_types=layer_types)
        with pytest.raises(ValueError, match=error):
            model.init(jax.random.key(0), jnp.array([[1]]), method=model.embed)
