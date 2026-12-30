"""Check which expert dependencies move with the tokens during dispatch."""

from functools import partial

import flax.linen as nn
from flax.linen.spmd import with_logical_constraint
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_moe_kernels import (
    assert_local_projections, assert_moe_close, evaluate_moe, inputs, simulated_device,
)
from theseus.model.axes import Axes
from theseus.model.flextape import slap, slot, trace
from theseus.model.flextape.flextapes import RestoredMatmul
from theseus.model.moe import MoE
from theseus.model.moe.ragged_vmap import Group, Split, linen, ragged_vmap
from theseus.model.moe.ragged_vmap.linen import Placement


def apply_experts(expert, x, ids, scores, keep, args, in_axes, out_axes=Split(0), num_experts=4):
    """Run a token function between the same routing steps as a dropless MoE.

    Args:
        expert: Function accepting one token and its other arguments.
        x: Embeddings shaped [senders, tokens, width].
        ids: Expert indices shaped [senders, tokens, choices].
        scores: Router weights in the same order as ids.
        keep: Mask shaped [senders, tokens]. True keeps a token.
        args: Additional inputs. Split inputs are already in packed order.
        in_axes: Markers for the token followed by each additional input.
        out_axes: Markers for each result of the expert.
        num_experts: Number of groups in the expert parameters.

    Returns:
        The weighted token answers and any requested group results.
    """
    moe = MoE(num_experts=num_experts, experts_per_token=ids.shape[-1])
    packed, positions, weights, counts = jax.vmap(moe.pack_and_sort)(x, scores, ids, keep)
    layout = (Axes.BATCH.value, None, Axes.N_EMBD.value)
    placement = Placement(Axes.N_EXPERT.value, Axes.BATCH.value, counts)
    packed = with_logical_constraint(packed, layout)
    operands = placement.constrain(in_axes, (packed, *args))
    mapped = ragged_vmap(expert, counts, in_axes, out_axes)
    results = placement.constrain(out_axes, mapped(*operands), batched_groups=True)

    def restore(axis, answer):
        if isinstance(axis, Split):
            rows = with_logical_constraint(answer, layout)
            return jax.vmap(moe.combine)(rows, positions, weights)
        return answer

    return jax.tree.map(restore, out_axes, results)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two data replicas")
@pytest.mark.parametrize("axis", [Axes.N_EXPERT, Axes.BATCH, Axes.N_EMBD_FF])
def test_unused_placement(axis):
    """A plain token map can run on a mesh that omits another layer's axes."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("replicas",))
    rules = ((axis.value, "other"),)

    @slap
    def square(x, counts):
        return ragged_vmap(jnp.square, counts)(x)

    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        result = jax.jit(square)(jnp.array([2., 3., 4.]), jnp.array([1, 1]))
    np.testing.assert_array_equal(result, [4., 9., 0.])


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert owners")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
def test_custom_gradient_across_rounds(simulated_device):
    """Replay a checkpointed activation with the expert author's backward rule."""
    @jax.custom_vjp
    def activate(x, gain):
        return jnp.sqrt(x) * gain

    def backward(saved, dy):
        # Deliberately different from differentiating the forward calculation.
        x, gain = saved
        return 3 * gain * dy / jnp.sqrt(x), jnp.sqrt(x) * dy / 4

    activate.defvjp(lambda x, gain: (activate(x, gain), (x, gain)), backward)
    checkpointed = jax.checkpoint(activate)

    def expert(x, weight, gain):
        return checkpointed(x @ weight, gain) @ weight.T

    def route(params, x, ids):
        weights, gains, scores = params
        return apply_experts(
            expert, x, ids, scores, None, (weights, gains), (Split(0), Group(0), Group(0))
        )

    # Both senders choose the two experts on the second device. Its first
    # round holds 256 rows, so 260 assignments force a second round.
    x = jnp.full((2, 65, 1), 4, jnp.bfloat16)
    ids = jnp.broadcast_to(jnp.array([2, 3], jnp.int32), (2, 65, 2))
    weights = jnp.ones((4, 1, 1), x.dtype)
    gains = jnp.array([[1], [1], [2], [4]], x.dtype)
    params = weights, gains, jnp.full(ids.shape, 0.5)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owner",))
    rules = ((Axes.BATCH.value, "owner"), (Axes.N_EXPERT.value, "owner"))
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(route, params, x, ids)
        assert_local_projections(graph)
        train = jax.jit(partial(evaluate_moe, slap(route)))
        y, ((dw, dgain, dscores), dx) = train(params, x, jnp.ones_like(x), ids)

    # The two answers are 4 and 8. Each contributes half its derivative.
    np.testing.assert_array_equal(y, 6)
    np.testing.assert_array_equal(dx, 4.5)
    np.testing.assert_array_equal(dscores, jnp.broadcast_to(jnp.array([4, 8]), ids.shape))
    # Each gain receives 1/4 per token. The first projection contributes
    # three times the gain to the weight gradient. The second adds the gain again.
    tokens = x.shape[0] * x.shape[1]
    np.testing.assert_array_equal(dgain.ravel(), [0, 0, tokens / 4, tokens / 4])
    np.testing.assert_array_equal(dw.ravel(), [0, 0, tokens * 8, tokens * 16])


@pytest.mark.skipif(jax.device_count() < 4, reason="Requires two owners and two replicas")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
def test_literal_inside_replica_map(simulated_device):
    """Replay the expert's scalar multiplier on the devices that own its weights."""
    P = jax.sharding.PartitionSpec
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("replica", "owner"))
    rules = ((Axes.BATCH.value, "owner"), (Axes.N_EXPERT.value, "owner"))

    @partial(
        jax.shard_map, mesh=mesh, axis_names={"replica"}, check_vma=False,
        in_specs=(P(), P("replica"), P("replica")), out_specs=P("replica"),
    )
    def route(matrix, tokens, ids):
        def expert(token, weight):
            w = weight.astype(token.dtype)
            return ((token @ w) * -0.5) @ w.T

        scores = jnp.full(ids.shape, 0.5)
        return apply_experts(expert, tokens, ids, scores, None, (matrix,), (Split(0), Group(0)))

    x, dy, matrix = inputs((4, 3, 8), (4, 3, 8), (4, 8, 8))
    ids = jnp.broadcast_to(jnp.array([[0, 1], [2, 3], [3, 0]]), (4, 3, 2))
    matrix = matrix.astype(jnp.float32)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        expected = jax.jit(partial(evaluate_moe, route))(matrix, x, dy, ids)
        graph, _ = trace(route, matrix, x, ids)
        # The replica map wraps the exchange between owners.
        assert sum(eq.primitive.name == "shard_map" for eq in slot.equations(graph)) == 2
        actual = jax.jit(partial(evaluate_moe, slap(route)))(matrix, x, dy, ids)
    assert_moe_close(expected, actual)


@pytest.mark.skipif(jax.device_count() < 4, reason="Requires two owners and two replicas")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
@pytest.mark.parametrize("model_rules", [(), ((Axes.N_EXPERT.value, "replica"),)])
@pytest.mark.parametrize("score_dtype", [None, jnp.bfloat16], ids=["python", "bf16"])
def test_linen_chooses_its_own_expert_axis(simulated_device, model_rules, score_dtype):
    """Keep the matrix on the requested owner even with a different model default."""
    class TiedExpert(nn.Module):
        def __call__(self, token, matrix):
            """Apply one expert's matrix in both directions."""
            return (token @ matrix) @ matrix.T

    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("owner", "replica"))
    rules = (("groups", "owner"), ("senders", ("owner", "replica")), *model_rules)
    experts = linen.ragged_vmap(
        TiedExpert,
        variable_axes={},
        split_rngs={},
        in_axes=(Split(0), Group(-1)),
        shard_groups_by="groups",
        shard_batch_by="senders",
    )()
    layer = MoE(num_experts=4, experts_per_token=2)

    def route(params, x, ids):
        matrices, scores = params
        packed, positions, weights, counts = jax.vmap(layer.pack_and_sort)(x, scores, ids)
        layout = (Axes.BATCH.value, None, Axes.N_EMBD.value)
        packed = with_logical_constraint(packed, layout)
        rows = experts.apply({}, packed, matrices, group_sizes=counts)
        rows = with_logical_constraint(rows, layout)
        return jax.vmap(layer.combine)(rows, positions, weights)

    x, dy, matrices = inputs((4, 3, 8), (4, 3, 8), (8, 8, 4))
    ids = jnp.broadcast_to(jnp.array([[0, 1], [1, 2], [3, 0]]), (4, 3, 2))
    params = matrices, jnp.full(ids.shape, 0.5, score_dtype)
    expected = jax.jit(partial(evaluate_moe, route))(params, x, dy, ids)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(route, params, x, ids)
        exchange, = (eq for eq in graph.eqns if eq.primitive.name == "shard_map")
        # The matrix has a leading replica axis followed by its group axis.
        assert jax.sharding.PartitionSpec("replica", "owner") in exchange.params["in_specs"]
        actual = jax.jit(partial(evaluate_moe, slap(route)))(params, x, dy, ids)
    assert_moe_close(expected, actual)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
@pytest.mark.parametrize(
    "offset_axis, offset_shape, extra_result",
    [
        pytest.param(Group(0), (4, 128), None, id="captured-scale"),
        pytest.param(Split(0), (2, 128, 128), None, id="packed-residual"),
        # One scalar per assignment stored as [sender, feature, assignment].
        pytest.param(Split(1), (2, 1, 128), None, id="nonleading-packed-scalar"),
        pytest.param(Group(0), (4, 128), Group(0), id="expert-statistic"),
        pytest.param(Group(0), (4, 128), Split(0), id="second-token-answer"),
    ],
)
def test_expert_dependencies(simulated_device, offset_axis, offset_shape, extra_result):
    """Replay the token calculation on each owner and differentiate every input."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))

    # The first sender routes some tokens to two experts on the same owner.
    # Expert 1 receives no tokens but still contributes its own statistic.
    choices = jnp.array([[[3, 2], [2, 0]], [[0, 3], [3, 0]]], jnp.int32)
    # Two choices per token fill a 128-row projection tile before masking.
    ids = jnp.tile(choices, (1, 32, 1))
    keep = jnp.arange(64) < jnp.array([[57], [39]])
    scores = jnp.broadcast_to(jnp.array([0.25, 0.75], jnp.float32), ids.shape)

    # Each expert rotates features by a different amount before adding its offset.
    x, dy, offset, scale = inputs((2, 64, 128), (2, 64, 128), offset_shape, (128,))
    up = jnp.stack([jnp.roll(jnp.eye(128, dtype=x.dtype), i, axis=1) for i in range(4)])
    down = up.swapaxes(-1, -2)
    params = up, down, offset, scale, scores

    def call(params, x, ids, keep):
        up, down, offset, scale, scores = params

        def expert(token, up, down, offset, multiplier):
            # The captured scale needs a gradient. The Python constant can
            # be folded into the calculation before the two boundaries match.
            hidden = (token @ up + offset) * scale * multiplier
            answer = hidden @ down
            if isinstance(extra_result, Group):
                return answer, offset.mean()
            if isinstance(extra_result, Split):
                return answer, hidden
            return answer

        return apply_experts(
            expert, x, ids, scores, keep, (up, down, offset, 0.5),
            in_axes=(Split(0), Group(0), Group(0), offset_axis, None),
            out_axes=Split(0) if extra_result is None else (Split(0), extra_result),
        )

    if isinstance(extra_result, Group):
        dy = dy, jnp.ones((2, 4), dtype=x.dtype)
    elif isinstance(extra_result, Split):
        dy = dy, -dy
    args = params, x, dy, ids, keep
    expected = jax.jit(partial(evaluate_moe, call))(*args)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(call, params, x, ids, keep)
        exchanges = [eq for eq in graph.eqns if eq.primitive.name == "shard_map"]
        # A second returned activation may need an independent exchange.
        allowed_exchanges = (1, 2) if isinstance(extra_result, Split) else (1,)
        assert len(exchanges) in allowed_exchanges
        assert not any(eq.primitive.name == "ragged_dot_general" for eq in slot.equations(graph))
        actual = jax.jit(partial(evaluate_moe, slap(call)))(*args)
    assert_moe_close(expected, actual)

    if isinstance(extra_result, Group):
        # Both senders ask for expert 1's mean even though neither routed to it.
        _, (parameter_grads, _) = actual
        _, _, offset_grad, _, _ = parameter_grads
        np.testing.assert_array_equal(offset_grad[1], len(ids) / offset.shape[-1])


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
@pytest.mark.parametrize("sender_axis", [None, 1, 2], ids=["shared", "middle", "last"])
def test_split_input_sender_axis(simulated_device, sender_axis):
    """Read a shared packed residual or select one for each sender."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    moe = MoE(num_experts=4, experts_per_token=2)
    # Both senders fill the first owner's buffer, forcing a second round.
    senders, tokens, choices, width = 2, 128, 2, 128
    ids = jnp.broadcast_to(jnp.array([0, 1]), (senders, tokens, choices))
    scores = jnp.broadcast_to(jnp.array([0.25, 0.75]), ids.shape)
    x, dy, residual = inputs((senders, tokens, width), (senders, tokens, width),
                             (tokens * choices, width))
    if sender_axis is None:
        # Both senders read the same column and contribute to its gradient.
        residual = residual.T
        packed_axis = Split(1)
    else:
        # Give the two senders opposite residuals for each assignment.
        residual = jnp.stack((residual, -residual), axis=sender_axis)
        packed_axis = Split(0)
    weights = jnp.broadcast_to(jnp.eye(width, dtype=x.dtype), (4, width, width))

    def call(params, x, ids):
        weights, residual, scores = params
        packed, positions, scores, counts = jax.vmap(moe.pack_and_sort)(x, scores, ids)
        layout = (Axes.BATCH.value, None, Axes.N_EMBD.value)
        placement = Placement(Axes.N_EXPERT.value, Axes.BATCH.value, counts)
        packed = placement.constrain(Split(0), with_logical_constraint(packed, layout))

        def sender(rows, sizes, offsets):
            project = ragged_vmap(
                lambda token, w, offset: (token @ w + offset) @ w,
                sizes, (Split(0), Group(0), packed_axis),
            )
            return project(rows, weights, offsets)

        apply = jax.vmap(sender, in_axes=(0, 0, sender_axis))
        answers = apply(packed, counts, residual)
        answers = placement.constrain(Split(0), answers, batched_groups=True)
        answers = with_logical_constraint(answers, layout)
        return jax.vmap(moe.combine)(answers, positions, scores)

    params = weights, residual, scores
    expected = jax.jit(partial(evaluate_moe, call))(params, x, dy, ids)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(call, params, x, ids)
        assert sum(eq.primitive.name == "shard_map" for eq in graph.eqns) == 1
        actual = jax.jit(partial(evaluate_moe, slap(call)))(params, x, dy, ids)
    assert_moe_close(expected, actual)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
@pytest.mark.parametrize("tokens", [65, 128])
def test_split_inputs_across_rounds(simulated_device, tokens):
    """Keep each choice's key, index, mask and residual when one owner needs two rounds."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    senders, choices, width = 2, 2, 128
    assignments = (senders, tokens * choices)

    # Experts 0 and 1 live on the first owner. Both senders need that
    # owner, and their combined assignments exceed one projection chunk.
    ids = jnp.broadcast_to(jnp.array([0, 1]), (senders, tokens, choices))
    keep = jnp.arange(tokens) < jnp.array([[tokens], [tokens - 1]])
    scores = jnp.broadcast_to(jnp.array([0.25, 0.75]), ids.shape)
    x, dy, residual = inputs((senders, tokens, width), (senders, tokens, width),
                             (*assignments, width))
    weights = jnp.broadcast_to(jnp.eye(width, dtype=x.dtype), (4, width, width))
    keys = jax.random.split(jax.random.key(3), assignments)
    signed = jax.random.randint(jax.random.key(4), assignments, -8, 8, dtype=jnp.int32)
    unsigned = jax.random.bits(jax.random.key(5), assignments, jnp.uint32)
    enabled = jax.random.bernoulli(jax.random.key(6), shape=assignments)

    def call(params, x, ids, keep, keys, signed, unsigned, enabled):
        weights, scores, residual = params

        def expert(token, matrix, residual, key, delta, label, enabled):
            keep_feature = jax.random.bernoulli(key, shape=token.shape) ^ enabled
            shift = delta + (label % 17).astype(delta.dtype)
            hidden = token @ matrix + residual + shift.astype(token.dtype)
            return jnp.where(keep_feature, hidden, 0) @ matrix.T

        return apply_experts(
            expert, x, ids, scores, keep, (weights, residual, keys, signed, unsigned, enabled),
            in_axes=(Split(0), Group(0), Split(0), Split(0), Split(0), Split(0), Split(0)),
        )

    params = weights, scores, residual
    extras = ids, keep, keys, signed, unsigned, enabled
    expected = jax.jit(partial(evaluate_moe, call))(params, x, dy, *extras)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(call, params, x, *extras)
        assert sum(eq.primitive.name == "shard_map" for eq in graph.eqns) == 1
        actual = jax.jit(partial(evaluate_moe, slap(call)))(params, x, dy, *extras)
    assert_moe_close(expected, actual)


@pytest.mark.skipif(jax.device_count() < 4, reason="Requires four expert ranks")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
def test_sum_across_expert_owners(simulated_device):
    """Keep the small contribution when two large expert outputs cancel."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    tokens = jnp.ones((4, 65, 128), jnp.bfloat16)
    scores = jnp.ones((4, 65, 3), jnp.float32)
    keep = jnp.ones(tokens.shape[:2], jnp.bool_)

    # BF16 rounds 256 + 1 to 256. Both the answer and the input
    # gradient should retain the 1 after adding the third contribution.
    gains = jnp.tile(jnp.array([256, 1, -256], tokens.dtype), 4)
    up = jnp.broadcast_to(jnp.eye(128, dtype=tokens.dtype), (len(gains), 128, 128))
    down = up * gains[:, None, None]

    def call(weights, x, ids, scores, keep):
        return apply_experts(
            lambda x, up, down: (x @ up) @ down, x, ids, scores, keep,
            weights, in_axes=(Split(0), Group(0), Group(0)), num_experts=len(gains),
        )

    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        run = jax.jit(partial(evaluate_moe, slap(call)))
        # The same three gains can come from distinct owners or one owner.
        # Each active owner receives at least 260 rows, forcing overflow.
        for choices in ([0, 4, 8], [0, 1, 2]):
            ids = jnp.broadcast_to(jnp.array(choices), scores.shape)
            graph, _ = trace(call, (up, down), tokens, ids, scores, keep)
            assert sum(eq.primitive.name == "shard_map" for eq in graph.eqns) == 1
            y, (_, dx) = run((up, down), tokens, tokens, ids, scores, keep)
            np.testing.assert_array_equal(y, tokens)
            np.testing.assert_array_equal(dx, tokens)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert owners")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
def test_weight_gradients_across_slices(simulated_device):
    """Keep a small gradient when a busy expert processes its rows in pieces."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))

    # Both senders choose the first expert. Its last 257 tokens take
    # several passes of at most 128 rows. In BF16, adding 1 to 256
    # rounds back to 256. The two large contributions should cancel.
    x = jnp.ones((2, 257, 1), jnp.bfloat16)
    ids = jnp.zeros(x.shape, jnp.int32)
    scores = jnp.ones(ids.shape, jnp.float32)
    weight = jnp.ones((8, 1, 1), x.dtype)
    scale = jnp.array(1, x.dtype)
    dy = jnp.zeros_like(x).at[1, jnp.array([0, 128, 256]), 0].set(
        jnp.array([256, 1, -256], x.dtype)
    )

    def route(params, x, ids):
        up, down, scale, scores = params
        return apply_experts(
            lambda x, up, down, scale: ((x @ up) * scale) @ down,
            x, ids, scores, None, (up, down, scale),
            in_axes=(Split(0), Group(0), Group(0), None), num_experts=len(up),
        )

    params = (weight, weight, scale, scores)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(route, params, x, ids)
        assert sum(eq.primitive.name == "shard_map" for eq in graph.eqns) == 1
        train = jax.jit(partial(evaluate_moe, slap(route)))
        y, ((dup, ddown, dscale, dscores), dx) = train(params, x, dy, ids)

    expected = jnp.zeros_like(weight).at[0].set(1)
    np.testing.assert_array_equal(y, x)
    np.testing.assert_array_equal(dx, dy)
    np.testing.assert_array_equal(dscores, dy)
    np.testing.assert_array_equal(dup, expected)
    np.testing.assert_array_equal(ddown, expected)
    np.testing.assert_array_equal(dscale, 1)


@pytest.mark.skipif(jax.device_count() < 4, reason="Requires four expert owners")
@pytest.mark.parametrize("simulated_device", ["h100"], indirect=True)
def test_one_expert_per_owner(simulated_device):
    """Recompute a busy expert in pieces and sum both uses of its weight."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]), ("owner",))
    rules = ((Axes.BATCH.value, "owner"), (Axes.N_EXPERT.value, "owner"))
    x = jnp.ones((4, 256, 1), jnp.bfloat16)
    ids = jnp.broadcast_to(jnp.array([0, 3]), (4, 256, 2))
    weights = jnp.array([1, 2, 2, 3], x.dtype).reshape(4, 1, 1)
    params = weights, jnp.full(ids.shape, 0.5)

    def route(params, x, ids):
        weights, scores = params
        return apply_experts(
            lambda x, w: (x @ w) @ w.T, x, ids, scores, None,
            (weights,), (Split(0), Group(0)),
        )

    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        train = jax.jit(partial(evaluate_moe, slap(route)))
        args = params, x, jnp.ones_like(x), ids
        traced = train.trace(*args)
        y, ((dw, dscores), dx) = traced.lower().compile()(*args)

    # Every token gets half of 1 squared and half of 3 squared. Both
    # uses of each weight contribute half its value per token.
    np.testing.assert_array_equal(y, 5)
    np.testing.assert_array_equal(dx, 5)
    np.testing.assert_array_equal(dscores, jnp.broadcast_to(jnp.array([1, 9]), ids.shape))
    tokens = x.shape[0] * x.shape[1]
    np.testing.assert_array_equal(dw.ravel(), [tokens, 0, 0, 3 * tokens])

    # Both busy experts receive 1,024 rows. Two senders fit in the first
    # round. Recompute the other 512 rows in more than one piece.
    replay_rows, round_rows = sorted(
        eq.outvars[0].aval.shape[0] for eq in slot.equations(traced.jaxpr)
        if eq.primitive.name == "pallas_call" and eq.params["name"] == "ragged_dot"
    )
    assert x.shape[1] <= replay_rows < 2 * x.shape[1] <= round_rows


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
def test_score_gradient_precision(simulated_device):
    """Round a router score to BF16 and accumulate its gradient in FP32."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    # The first sender chooses two experts on the same device.
    # The second always chooses experts on different devices.
    choices = jnp.array([[[0, 1], [2, 3]], [[0, 2], [3, 1]]], jnp.int32)
    ids = jnp.tile(choices, (1, 32, 1))
    keep = jnp.ones(ids.shape[:2], dtype=jnp.bool_)
    # Halfway between 0.5 and the next BF16 number. Round to 0.5 before
    # multiplying. Rounding only the product would give a different answer.
    next_score = jnp.nextafter(jnp.bfloat16(0.5), jnp.bfloat16(1.0))
    halfway = (0.5 + next_score.astype(jnp.float32)) / 2
    scores = jnp.broadcast_to(jnp.array([0., halfway], jnp.float32), ids.shape)

    # Each expert returns the original token, so the derivative is the
    # same dot product for either choice, even when its score is zero.
    identity = jnp.broadcast_to(jnp.eye(128, dtype=jnp.bfloat16), (4, 128, 128))
    # The inputs fit exactly in BF16, but their products can require
    # more bits. Summing in FP32 gives the exact integer dot product.
    rng = np.random.default_rng(17)
    x, dy = jnp.asarray(rng.integers(-31, 32, (2, *keep.shape, 128)), jnp.bfloat16)
    expected = (x.astype(jnp.float32) * dy.astype(jnp.float32)).sum(axis=-1)
    expected = jnp.broadcast_to(expected[..., None].astype(jnp.bfloat16), scores.shape)

    def call(up, down, x, scores, ids, keep):
        return apply_experts(
            lambda x, up, down: (x @ up) @ down, x, ids, scores, keep,
            (up, down), in_axes=(Split(0), Group(0), Group(0)),
        )

    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        args = identity, identity, x, scores, ids, keep
        graph, _ = trace(call, *args)
        assert_local_projections(graph)
        # A stand-alone output projection and a shared dispatch should
        # give the same score gradient, even with different reduction orders.
        for layer in (slap(call), slap(call, default=False, tapes=[RestoredMatmul])):
            output, backward = jax.vjp(jax.jit(layer), *args)
            _, _, dx, score_grad, _, _ = backward(dy)
            np.testing.assert_array_equal(output, x * 0.5)
            np.testing.assert_array_equal(dx, dy * 0.5)
            np.testing.assert_array_equal(score_grad, expected.astype(jnp.float32))


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two data replicas")
@pytest.mark.parametrize("simulated_device", ["h100", "tpu-v6e"], indirect=True)
def test_replica_local_projections(simulated_device):
    """Keep both dots local even when neither touches the permutation."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("replicas",))
    rules = ((Axes.BATCH.value, "replicas"),)

    def expert(token, up, down):
        hidden = jax.nn.relu(token) @ up
        return token + hidden @ down

    def route(params, x, ids, keep):
        return apply_experts(
            expert, x, ids, jnp.full(ids.shape, 0.5), keep, params,
            in_axes=(Split(0), Group(0), Group(0)),
        )

    # Each replica has its own tokens and a copy of every expert's weights.
    # The second replica has fewer real tokens, so their group counts differ.
    x, dy, up, down = inputs((2, 64, 8), (2, 64, 8), (4, 8, 16), (4, 16, 8))
    ids = jnp.broadcast_to(jnp.array([[[0, 1]], [[0, 3]]]), (2, 64, 2))
    keep = jnp.arange(64) < jnp.array([[64], [35]])
    args = (up, down), x, dy, ids, keep
    expected = jax.jit(partial(evaluate_moe, route))(*args)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(route, (up, down), x, ids, keep)
        operations = [eq.primitive.name for eq in slot.equations(graph)]
        assert operations.count("custom_vjp_call") == 2
        assert "ragged_dot_general" not in operations
        assert "all_to_all" not in operations
        actual = jax.jit(partial(evaluate_moe, slap(route)))(*args)
    assert_moe_close(expected, actual)
