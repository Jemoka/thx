"""Check that splitting the batch, experts or hidden features keeps Qwen logits.

Each row of the distributed batch repeats the same prompt. Every row should
match the result on one device. On four devices we divide the experts between
two pairs of devices. Each pair splits its experts' hidden features.

    JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 \
        uv run python scripts/smoke/qwen_3.5_moe_sharded_smoke.py
"""

import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as flax_nn
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from omegaconf import OmegaConf

from theseus.base.axis import BATCH_AXES, Axis
from theseus.config import patch, configure
from theseus.model.axes import model_axis_rules
from theseus.model.models.contrib.qwen_3_5_moe import Qwen3_5MoE


_ARCH = dict(
    n_layers=2,
    n_embd=64,
    n_head=4,
    n_kv_head=2,
    head_dim=16,
    intermediate_size=64,
    block_size=128,
    vocab_size=200,
    dropout=0.0,
    attn_dropout=0.0,
    pos_embed=dict(rope_theta=1e7, partial_rotary_factor=0.25),
    rms_norm_eps=1e-6,
    bias=False,
    attention_bias=False,
    layer_types=["linear_attention", "full_attention"],
    linear_num_value_heads=4,
    linear_num_key_heads=4,
    linear_key_head_dim=16,
    linear_value_head_dim=16,
    linear_conv_kernel_dim=4,
    moe=dict(n_experts=8, n_experts_per_token=2),
    moe_intermediate_size=32,
    shared_expert_intermediate_size=32,
    dtype={"param": "float32", "activation": "float32"},
)


def init_sharded(model: Qwen3_5MoE, mesh: Mesh) -> object:
    """Initialize Qwen with the same seed on each mesh.

    Args:
        model: Configured Qwen 3.5 MoE.
        mesh: Devices split across data, expert and tensor axes.

    Returns:
        Variables placed according to the model's parameter rules.
    """
    dummy = jnp.zeros((1, 1), dtype=jnp.int32)
    shapes = jax.eval_shape(model.init, jax.random.PRNGKey(0), dummy)
    pspec = flax_nn.get_partition_spec(shapes)
    sharding = flax_nn.logical_to_mesh_sharding(
        pspec, mesh, rules=model.sharding.parameter_rules
    )
    return jax.jit(model.init, out_shardings=sharding)(jax.random.PRNGKey(0), dummy)


def main() -> None:
    """Compare logits for a single prompt on each mesh."""
    devices = jax.devices()
    n = len(devices)
    print(f"jax devices: {n}")
    assert n >= 2, "smoke needs >=2 devices"

    rng = np.random.default_rng(0)
    base_idx = rng.integers(0, _ARCH["vocab_size"], size=(1, 16), dtype=np.int32)

    with patch() as th_cfg:
        th_cfg.architecture = OmegaConf.create(_ARCH)
        model = configure(Qwen3_5MoE)

        axes = (Axis.DATA, Axis.EXPERT, Axis.SHARD)
        mesh_single = Mesh(np.array([devices[0]]).reshape(1, 1, 1), axes)
        vars_single = init_sharded(model, mesh_single)
        out_single, _ = model.apply(vars_single, jnp.array(base_idx))
        out_single = np.array(out_single)
        print(f"single: out shape {out_single.shape}")

        layouts = [(1, 1, n), (n, 1, 1)]
        if n % 2 == 0:
            layouts.append((1, 2, n // 2))

        for data, expert, tensor in layouts:
            mesh = Mesh(np.array(devices).reshape(data, expert, tensor), axes)
            variables = init_sharded(model, mesh)
            batch = np.repeat(base_idx, data * expert, axis=0)
            placement = NamedSharding(mesh, PartitionSpec(BATCH_AXES))
            prompts = jax.device_put(batch, placement)
            with (
                jax.set_mesh(mesh),
                flax_nn.logical_axis_rules(model_axis_rules(model.sharding)),
            ):
                logits, _ = jax.jit(model.apply)(variables, prompts)
            difference = float(np.max(np.abs(np.array(logits) - out_single)))
            print(f"{mesh.shape} max difference from one device {difference:.5e}")
            assert difference < 1e-3, f"Logits diverged on {mesh.shape}"

    print("\nPASS: Sharded logits match the single-device baseline")


if __name__ == "__main__":
    main()
