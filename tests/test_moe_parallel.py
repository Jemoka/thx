"""Compare the same expert layer on one CPU and eight simulated H100 ranks.

Run with JAX_NUM_CPU_DEVICES=8. The CPU interprets the projection kernels
and uses dense all-to-all transfers between the simulated expert owners.
"""

from functools import partial
from itertools import product

import flax.linen as nn
import jax
from jax.extend import core
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from tests.test_moe_kernels import assert_moe_close, evaluate_moe, inputs, simulated_device
from theseus.base.axis import Axis, BATCH_AXES
from theseus.config import build, configuration, configure
from theseus.model.axes import model_axis_rules
from theseus.model.flextape import slap
from theseus.model.models import GPT
from theseus.model.moe import MoE


@pytest.fixture(scope="module")
def unsharded_moe(request):
    """Run one reference batch for each model shape and parameter dtype."""
    experts, width, hidden, param_dtype = request.param
    cfg = build(*MoE.gather())
    cfg.architecture.n_embd = width
    cfg.architecture.intermediate_size = hidden
    cfg.architecture.moe.n_experts = experts
    cfg.architecture.moe.n_experts_per_token = 2
    cfg.architecture.dtype.activation = "bfloat16"
    cfg.architecture.dtype.param = param_dtype
    cfg.architecture.bias = False

    with configuration(cfg):
        moe = configure(MoE)
        # With two choices per token, 65 tokens leave a partial tile.
        tokens = 65
        x, dy = inputs((8, tokens, width), (8, tokens, width))
        params = moe.init(jax.random.key(11), x, True)

        # Give each token a random ranking of the experts. Using distinct
        # logits avoids top-k ties that a different BF16 reduction could break.
        logits = jnp.linspace(-1, 1, experts, dtype=x.dtype)
        rankings = jnp.broadcast_to(logits, (*x.shape[:2], experts))
        rankings = jax.random.permutation(
            jax.random.key(71), rankings, axis=-1, independent=True
        )
        x = x.at[..., :experts].set(rankings)
        params["params"]["router"]["kernel"] = jnp.eye(x.shape[-1], experts, dtype=param_dtype)
        lengths = jnp.array([tokens, 0, 35, 1, 32, 59, 51, 47])
        mask = jnp.arange(tokens) < lengths[:, None]

        def apply(params, x, mask):
            return moe.apply(params, x, deterministic=True, padding_mask=mask)

        args = (params, x, dy, mask)
        reference = jax.jit(partial(evaluate_moe, apply))(*args)
        return cfg, apply, args, reference


@pytest.mark.skipif(
    jax.default_backend() != "cpu" or jax.local_device_count() < 8,
    reason="Use JAX_NUM_CPU_DEVICES=8 to interpret H100 kernels",
)
@pytest.mark.parametrize("simulated_device", ["h100"], indirect=True)
@pytest.mark.parametrize(
    "unsharded_moe,ep,tp,fsdp",
    [
        # Eight experts, width 512 and BF16 parameters for the full grid.
        *product([(8, 128, 512, "bfloat16")], [1, 2], [1, 2, 4], [False, True]),
        pytest.param((8, 128, 512, "float32"), 2, 2, True, id="fp32-stored-weights"),
        # Splitting a narrower expert gives 192 hidden features per rank.
        pytest.param((8, 512, 384, "bfloat16"), 2, 2, True, id="narrow-experts"),
        pytest.param((128, 128, 128, "bfloat16"), 8, 1, False, id="128-experts-on-8-owners"),
    ],
    indirect=["unsharded_moe"],
)
def test_moe_parallelism(unsharded_moe, simulated_device, ep, tp, fsdp):
    """Check expert and tensor sharding, both projections and all gradients."""
    cfg, apply, args, reference = unsharded_moe
    weights, _, _, mask = args
    ddp = 8 // (ep * tp)
    devices = np.array(jax.local_devices()[:8]).reshape(ddp, ep, tp)
    mesh = Mesh(devices, (Axis.DATA, Axis.EXPERT, Axis.SHARD))

    with configuration(cfg), jax.set_mesh(mesh):
        plan = GPT().sharding
        params = nn.logical_to_mesh_sharding(
            nn.get_partition_spec(weights), mesh,
            rules=plan.update_rules if fsdp else plan.parameter_rules,
        )
        tokens = NamedSharding(mesh, P(BATCH_AXES))
        placed = jax.device_put(args, (params, tokens, tokens, tokens))

        # FSDP splits stored weights across replicas. Each dot still uses
        # the entire slice belonging to its expert and tensor rank.
        shards = ddp * ep * tp if fsdp else ep * tp
        for weight in jax.tree.leaves(placed[0]["params"]["experts"]):
            assert weight.addressable_data(0).size == weight.size // shards

        with nn.logical_axis_rules(model_axis_rules(plan)):
            train = jax.jit(
                partial(evaluate_moe, slap(apply)),
                out_shardings=(tokens, (params, tokens)),
            )
            traced = train.trace(*placed)
            actual = traced.lower().compile()(*placed)

    assert_moe_close(reference, actual)
    # Padding has no route, so its output and gradient must be exactly zero.
    output, (_, token_grad) = actual
    for values in (output, token_grad):
        np.testing.assert_array_equal(np.asarray(values)[~np.asarray(mask)], 0)

    assert_expert_exchange(traced.jaxpr.jaxpr, cfg.architecture, ep, tp)


def assert_expert_exchange(graph, architecture, ep, tp):
    """Check the local matrices and the token transfers in one layer's gradient.

    Args:
        graph: Training Jaxpr with the GPU kernels interpreted on CPU.
        architecture: Configuration of the layer's input and hidden dimensions.
        ep: Number of devices sharing the experts.
        tp: Number of devices sharing each hidden vector.
    """
    # Count the first round separately from the overflow loops. The CPU
    # transfer has shape [peers, tokens, width]. Router scores have rank two.
    pending = [(graph, False)]
    calls, transfers, overflow = set(), [], []
    while pending:
        body, in_loop = pending.pop()
        for eq in body.eqns:
            if eq.primitive.name == "pallas_call":
                # The output's transpose also gathers, with the axes reversed.
                calls.add((eq.params["name"], eq.invars[1].aval.shape))
            if eq.primitive.name == "all_to_all" and eq.outvars[0].aval.ndim == 3:
                (overflow if in_loop else transfers).append(eq.outvars[0].aval.shape[-1])
            nested = in_loop or eq.primitive.name == "while"
            pending.extend((child, nested) for child in core.jaxprs_in_params(eq.params))
    experts = architecture.moe.n_experts // ep
    hidden = architecture.intermediate_size // tp
    width = architecture.n_embd
    assert ("permute_project", (experts, width, hidden)) in calls
    assert ("project_combine", (experts, hidden, width)) in calls
    assert transfers == ([width] * 4 if ep > 1 else [])
    # An extra round needs two forward transfers. Backward dispatches
    # the inputs again, sends output gradients and returns input gradients.
    assert overflow == ([width] * 5 if ep > 1 else [])
