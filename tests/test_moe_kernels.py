"""Test expert projections and both gradients against JAX's ragged dot."""

from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.base.chip import SUPPORTED_CHIPS
from theseus.config import build, configuration, configure
from theseus.model.axes import Axes
from theseus.model.flextape import slap, slot, trace
from theseus.model.flextape.flextapes import LocalExperts, PermutedMatmul, RestoredMatmul
from theseus.model.layers.mlp import MLP
from theseus.model.moe import MoE
from theseus.model.moe.ragged_vmap import Group, Split, ragged_vmap
from theseus.model.moe.kernels import PermuteProject, ProjectCombine, RaggedDot
from theseus.model.moe.kernels.utils import TPU
from theseus.model.utils import base


@pytest.fixture(params=["l40", "h100", "b6000", "tpu-v6e"])
def simulated_device(request, monkeypatch):
    """Interpret the same programs used by the accelerator FlexTape."""
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    monkeypatch.setattr(base, "current_chip", lambda: SUPPORTED_CHIPS[request.param])
    for kernel in (RaggedDot, PermuteProject, ProjectCombine):
        simulated = kernel(interpret=True)
        monkeypatch.setattr(kernel, "__call__", partial(kernel.__call__, simulated))
    return request.param


def inputs(*shapes):
    """Small integer inputs make the expected BF16 results exactly reproducible."""
    rng = np.random.default_rng(71)
    return [jnp.asarray(rng.integers(-2, 3, shape), jnp.bfloat16) for shape in shapes]


def compare_gradients(project, args, grad, cases):
    """Check value, input gradient and parameter gradients for each routing."""
    def evaluate(fn, args, counts, grad):
        out, backward = jax.vjp(lambda *values: fn(*values, counts), *args)
        return out, *backward(grad)

    expected = jax.jit(partial(evaluate, project))
    actual = jax.jit(partial(evaluate, slap(project)))
    for sizes in cases:
        counts = jnp.asarray(sizes, jnp.int32)
        for left, right in zip(expected(args, counts, grad), actual(args, counts, grad), strict=True):
            np.testing.assert_array_equal(left, right)


def test_ragged_dot(simulated_device):
    """Cover whole tiles, shared tiles, empty groups and a partially full buffer."""
    x, w, grad = inputs((256, 128), (4, 128, 256), (256, 256))
    counts = jnp.array([63, 0, 66, 1], jnp.int32)
    graph, _ = trace(jax.lax.ragged_dot, x, w, counts)
    assert [eq.primitive.name for eq in graph.eqns] == ["custom_vjp_call"]
    compare_gradients(
        jax.lax.ragged_dot,
        (x, w),
        grad,
        [counts, [0, 0, 256, 0], [128, 0, 0, 128], [0, 0, 0, 0], [5, 0, 7, 11]],
    )


@pytest.mark.parametrize("width", [128, 131])
def test_ragged_dot_pads_only_the_local_features(simulated_device, width):
    """Trim both partial feature tiles before returning outputs and gradients."""
    x, w, grad = inputs((128, width), (4, width, 255), (128, 255))
    counts = jnp.array([9, 0, 23, 4], jnp.int32)
    graph, _ = trace(jax.lax.ragged_dot, x, w, counts)
    assert any(eq.primitive.name == "custom_vjp_call" for eq in graph.eqns)
    compare_gradients(jax.lax.ragged_dot, (x, w), grad, [counts, [0, 0, 0, 128]])


def test_ragged_dot_keeps_jax_for_unsupported_signatures(simulated_device, monkeypatch):
    """Leave partial row tiles, explicit precision and the pure JAX setting alone."""
    x, w = inputs((128, 128), (4, 128, 256))
    counts = jnp.array([9, 0, 23, 4], jnp.int32)
    for rows, weights in [(x[:-1], w), (x.astype(float), w.astype(float))]:
        graph, _ = trace(jax.lax.ragged_dot, rows, weights, counts)
        assert graph.eqns[-1].primitive.name == "ragged_dot_general"
    precise = partial(jax.lax.ragged_dot, preferred_element_type=jnp.float32)
    graph, _ = trace(precise, x, w, counts)
    assert graph.eqns[-1].primitive.name == "ragged_dot_general"
    monkeypatch.setenv("THESEUS_PURE_JAX", "1")
    graph, _ = trace(jax.lax.ragged_dot, x, w, counts)
    assert graph.eqns[-1].primitive.name == "ragged_dot_general"


@pytest.mark.parametrize("width,hidden", [(128, 256), (131, 255)])
def test_permute_project(simulated_device, width, hidden):
    """Use the same token more than once, including on a group boundary."""
    x, w, dy = inputs((128, width), (4, width, hidden), (256, hidden))
    ids = jnp.asarray(np.random.default_rng(43).permutation(256) % 128, jnp.int32)
    ids = ids.at[:3].set(jnp.array([-1, -512, 128]))

    def project(x, w, ids, counts):
        return jax.lax.ragged_dot(x[ids], w, counts)

    counts = jnp.array([63, 0, 66, 1], jnp.int32)
    graph, _ = trace(project, x, w, ids, counts, default=False, tapes=[PermutedMatmul])
    calls = [eq.primitive.name for eq in graph.eqns]
    assert calls.count("custom_vjp_call") == 1 and "gather" not in calls

    compare_gradients(project, (x, w, ids), dy, [counts, [0, 0, 0, 0], [5, 0, 7, 244]])


@pytest.mark.parametrize("width,hidden", [(128, 256), (131, 255)])
def test_project_combine(simulated_device, width, hidden):
    """Check the router score gradient even when a choice has zero weight."""
    x, w, dy = inputs((256, width), (4, width, hidden), (128, hidden))
    rng = np.random.default_rng(56)
    order = jnp.asarray(rng.permutation(256), jnp.int32)
    order = order.at[0].add(-256).at[1].set(256).at[2].set(-512)
    scores = jnp.asarray(rng.integers(0, 5, size=(128, 2)), jnp.float32) / 4

    def combine(x, w, order, scores, counts):
        projected = jax.lax.ragged_dot(x, w, counts)
        rows = jnp.zeros_like(projected).at[order].set(projected, unique_indices=True)
        choices = rows.reshape(*scores.shape, rows.shape[-1])
        # This sum is outside the fused projection. Use FP32 for the score
        # gradient so that adding the integer products in any order is exact.
        weighted = choices.astype(jnp.float32) * scores[..., None]
        return weighted.astype(rows.dtype).sum(axis=1)

    counts = jnp.array([7, 0, 192, 57], jnp.int32)
    args = (x, w, order, scores)
    graph, _ = trace(combine, *args, counts, default=False, tapes=[RestoredMatmul])
    names = [eq.primitive.name for eq in graph.eqns]
    assert "custom_vjp_call" in names and "scatter" not in names
    assert "reduce_sum" in names

    compare_gradients(combine, args, dy, [counts, [3, 0, 5, 127], [0, 0, 0, 0]])


def test_independent_boundaries_with_shared_inputs(simulated_device):
    """Two projections share a gather, and a residual still needs the packed input."""
    x, up, gate, down = inputs((64, 128), (3, 128, 256), (3, 128, 256), (3, 256, 128))
    order = jnp.asarray(np.random.default_rng(16).permutation(128), jnp.int32)
    counts = jnp.array([33, 0, 87], jnp.int32)

    def expert(x, up, gate, down):
        hidden = (x @ up) * jax.nn.silu(x @ gate)
        return hidden @ down, x + 1

    def call(x, up, gate, down, order, counts):
        run = ragged_vmap(expert, counts, (Split(0), Group(0), Group(0), Group(0)))
        rows, residual = run(x[order // 2], up, gate, down)
        return jnp.zeros_like(rows).at[order].set(rows, unique_indices=True) + residual

    args = (x, up, gate, down, order, counts)
    for tapes, expected in [([PermutedMatmul], 2), ([RestoredMatmul], 1),
                            ([PermutedMatmul, RestoredMatmul], 3)]:
        graph, _ = trace(call, *args, default=False, tapes=tapes)
        names = [eq.primitive.name for eq in graph.eqns]
        assert names.count("custom_vjp_call") == expected
        assert names.count("ragged_dot_general") == 3 - expected
    def evaluate(fn):
        output, backward = jax.vjp(lambda *tensors: fn(*tensors, order, counts), *args[:4])
        return output, backward(jnp.ones_like(output))

    assert_moe_close(jax.jit(partial(evaluate, call))(), jax.jit(partial(evaluate, slap(call)))())


def test_nonunique_writes_stay_in_jax(simulated_device):
    """The inverse permutation kernel needs a unique destination for every row."""
    def write(x, w, counts, order):
        y = jax.lax.ragged_dot(x, w, counts)
        return jnp.zeros_like(y).at[order].add(y)

    x, w = inputs((128, 128), (2, 128, 128))
    graph, _ = trace(write, x, w, jnp.array([64, 64]), jnp.arange(128) // 2,
                     default=False, tapes=[RestoredMatmul])
    assert "scatter-add" in str(graph) and "ragged_dot_general" in str(graph)


def test_unrelated_sort_does_not_prove_unique_choices(simulated_device):
    """A different sort in the graph says nothing about the scatter indices."""
    def combine(x, w, counts, choices, scores):
        y = jax.lax.ragged_dot(x[0], w, counts[0])[None]
        target = jnp.zeros((1, 64, 128), y.dtype)

        def restore(rows, indices, scores, target):
            weighted = rows * scores[:, None].astype(rows.dtype)
            return target.at[indices // 2].add(weighted)

        sorted_choices = jax.vmap(jnp.argsort)(choices)
        return (jax.vmap(restore)(y, choices, scores, target),
                jax.vmap(restore)(y, sorted_choices, scores, target))

    x, w = inputs((1, 128, 128), (2, 128, 128))
    choices = jnp.zeros((1, 128), dtype=jnp.int32)
    args = x, w, jnp.array([[64, 64]]), choices, jnp.ones((1, 128))
    graph, _ = trace(combine, *args, default=False, tapes=[RestoredMatmul])
    names = [eq.primitive.name for eq in graph.eqns]
    assert names.count("custom_vjp_call") == 1
    assert names.count("scatter-add") == 1
    assert names.count("ragged_dot_general") == 1

    # With 64-bit indexing even this int32 sort returns an int64
    # permutation. Leave both scatters to JAX in that case.
    with jax.enable_x64(True):
        graph, _ = trace(combine, *args, default=False, tapes=[RestoredMatmul])
    names = [eq.primitive.name for eq in graph.eqns]
    assert names.count("custom_vjp_call") == 0
    assert names.count("scatter-add") == 2


#### complete expert layers ####


def assert_sender_projections(graph, expected=2):
    """Each selected boundary owns one exchange and one local projection."""
    maps = [eq for eq in graph.eqns if eq.primitive.name == "shard_map"]
    assert len(maps) == expected
    # Sorting the router's scores and sorting the selected IDs are separate.
    packing = [eq for eq in graph.eqns if eq.params.get("name") == "argsort"
               and eq.invars[0].aval.dtype == jnp.int32]
    assert len(packing) == 1
    for operation in maps:
        body = operation.params["jaxpr"]
        assert any(eq.primitive.name == "all_to_all" for eq in body.eqns)
        loop, = (eq for eq in body.eqns if eq.primitive.name == "scan")
        calls = [eq for eq in slot.equations(loop.params["jaxpr"])
                 if eq.primitive.name == "custom_vjp_call" and len(eq.invars) == 4]
        assert len(calls) == 1


def assert_local_projections(graph):
    """Check that both local projections run between dispatch and return."""
    exchange, = (eq.params["jaxpr"] for eq in graph.eqns if eq.primitive.name == "shard_map")
    calls = [eq.params["call_jaxpr"] for eq in exchange.eqns
             if eq.primitive.name == "custom_vjp_call"]
    if base.using_chip(*TPU):
        # The sender adds its choices after the last reply.
        rounds, restore = calls
        assert any(eq.primitive.name == "reduce_sum" for eq in slot.equations(restore))
        steps = []
        for eq in slot.equations(rounds):
            wrapped = eq.primitive.name == "custom_vjp_call"
            operations = slot.equations(eq.params["call_jaxpr"]) if wrapped else [eq]
            for op in operations:
                assert op.primitive.name != "ragged_dot_general"
                if op.primitive.name == "pallas_call":
                    steps.append("project")
                elif op.primitive.name in ("all_to_all", "ragged_all_to_all"):
                    # The CPU fallback sends destinations separately from rows.
                    if op.invars[0].aval.ndim > 1:
                        steps.append("exchange" if wrapped else "fill")

        # Each round writes the answer back into its original assignment
        # slot. Both execute the same projections, including inner dots.
        projections = steps.count("project") // 2
        assert projections >= 2
        body = ["exchange"] + ["project"] * projections
        assert steps == [*body, "exchange"] * 2
        return

    # GPU owners return one weighted answer per token.
    rounds, = calls
    dispatch, *operations, combine = (eq.params["call_jaxpr"] for eq in slot.equations(rounds)
                                      if eq.primitive.name == "custom_vjp_call")
    for transfer in (dispatch, combine):
        assert any(eq.primitive.name in {"all_to_all", "ragged_all_to_all"}
                   for eq in slot.equations(transfer))
    # The two outer projections take row indices as their fourth input.
    # Nested grouped projections can use other kernels between them.
    calls = [op for op in operations if len(op.jaxpr.invars) == 4]
    for call, name in zip(calls, ("permute_project", "project_combine"), strict=True):
        kernel, = (eq for eq in slot.equations(call)
                   if eq.primitive.name == "pallas_call")
        # MegaBlox on TPU leaves the Pallas kernel unnamed.
        assert kernel.params["name"] in (None, name)
    assert not any(eq.primitive.name == "ragged_dot_general" for eq in graph.eqns)


def evaluate_moe(fn, params, x, dy, *masks):
    """Return the layer output and gradients for its parameters and tokens."""
    y, backward = jax.vjp(lambda p, x: fn(p, x, *masks), params, x)
    return y, backward(dy)


def assert_moe_close(reference, fused):
    """Allow BF16 rounding from adding the same rows in a different order."""
    for a, b in zip(jax.tree.leaves(reference), jax.tree.leaves(fused), strict=True):
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        assert np.linalg.norm(a - b) <= 0.015 * np.linalg.norm(a)


@pytest.mark.parametrize("bias", [False, True])
def test_expert_projections(simulated_device, bias, monkeypatch):
    """Exercise both fused boundaries in the actual MoE, including its router."""
    config = build(*MoE.gather())
    config.architecture.n_embd = 128
    config.architecture.intermediate_size = 128
    config.architecture.dtype.activation = "bfloat16"
    config.architecture.dtype.param = "float32" if bias else "bfloat16"
    config.architecture.bias = bias
    config.architecture.moe.n_experts = 4
    with configuration(config):
        moe = configure(MoE)
        x, dy = inputs((2, 32, 128), (2, 32, 128))
        params = moe.init(jax.random.key(11), x, True)
        mask = jnp.arange(32) < jnp.array([[31], [11]])

        def call(p, x, mask):
            return moe.apply(p, x, deterministic=True, padding_mask=mask)

        graph, _ = trace(call, params, x, mask, default=False, tapes=[PermutedMatmul, RestoredMatmul])
        names = [e.primitive.name for e in graph.eqns]
        assert names.count("custom_vjp_call") == 2
        assert "ragged_dot_general" not in names
        expected = jax.jit(partial(evaluate_moe, call))
        actual = jax.jit(partial(evaluate_moe, slap(call)))
        for keep in (mask, jnp.zeros_like(mask)):
            reference = expected(params, x, dy, keep)
            fused = actual(params, x, dy, keep)
            assert_moe_close(reference, fused)

        monkeypatch.setenv("THESEUS_PURE_JAX", "1")
        graph, _ = trace(call, params, x, mask)
        assert sum(e.primitive.name == "ragged_dot_general" for e in graph.eqns) == 2


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("activation", [jax.nn.gelu, jnp.tanh, jax.nn.relu, jax.nn.softplus])
@pytest.mark.parametrize("choices", [2, 3])
def test_expert_exchange(simulated_device, activation, choices):
    """Send a token to one or both ranks and sum the gradients of all choices."""
    class Expert(MLP):
        def __call__(self, x, deterministic=False):
            return self.c_proj(activation(self.c_fc(x)))

    class ActivationMoE(MoE):
        @classmethod
        def components(cls):
            return [Expert]

        def setup_experts(self):
            return self.make_experts_with(Expert)

    config = build(*ActivationMoE.gather())
    config.architecture.n_embd = config.architecture.intermediate_size = 128
    config.architecture.dtype.activation = config.architecture.dtype.param = "bfloat16"
    config.architecture.bias = False
    config.architecture.moe.n_experts = 4
    config.architecture.moe.n_experts_per_token = choices
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]).reshape(1, 2), ("data", "ep"))
    rules = ((Axes.BATCH.value, ("data", "ep")), (Axes.N_EXPERT.value, "ep"))
    with configuration(config):
        moe = configure(ActivationMoE)
        x, dy = inputs((2, 128, 128), (2, 128, 128))
        params = moe.init(jax.random.key(11), x, True)
        params["params"]["router"]["kernel"] = jnp.eye(128, 4, dtype=x.dtype)
        # Top two select experts 3 and 2 on rank 1. Top three also selects
        # expert 1 on rank 0. The two senders have different padding.
        x = x.at[:, :, :4].set(jnp.arange(4, dtype=x.dtype))
        mask = jnp.arange(128) < jnp.array([[128], [53]])

        def call(p, x, mask):
            return moe.apply(p, x, deterministic=True, padding_mask=mask)

        reference = jax.jit(partial(evaluate_moe, call))(params, x, dy, mask)
        with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
            rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("ep"))
            x, dy, mask = jax.device_put((x, dy, mask), (rows, rows, rows))
            graph, _ = trace(call, params, x, mask, default=False, tapes=[PermutedMatmul, RestoredMatmul])
            assert_sender_projections(graph)
            paired, _ = trace(call, params, x, mask, default=False, tapes=[LocalExperts])
            assert_local_projections(paired)
            fused = jax.jit(partial(evaluate_moe, slap(call)))(params, x, dy, mask)
        assert_moe_close(reference, fused)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
def test_masked_projection_weight_gradient(simulated_device):
    """A counted choice that reads zeros must never multiply a NaN by its gradient."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    # The first sender chooses two experts on one owner. The second
    # sends each token to both owners. All choices count toward the dot.
    tokens = 65
    ids = jnp.tile(jnp.array([[0, 1], [2, 0]], jnp.int32), (1, tokens))
    x, w, dy = inputs((2, tokens, 128), (4, 128, 128), (2, 2 * tokens, 128))
    # Mask both choices of the first token and just one of the second.
    # The first token's original value should never reach any expert.
    x = x.at[:, 0].set(jnp.nan)
    valid = jnp.ones_like(ids, dtype=jnp.bool_).at[:, :3].set(False)

    def project(w, x, ids, valid):
        counts = jax.vmap(lambda row: jnp.bincount(row, length=len(w)))(ids)
        order = jax.vmap(jnp.argsort)(ids)
        keep = jnp.take_along_axis(valid, order, axis=1)
        return PermutedMatmul.match(x, w, counts, order, keep)

    args = w, x, dy, ids, valid
    expected = jax.jit(partial(evaluate_moe, project))(*args)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(project, w, x, ids, valid, default=False, tapes=[PermutedMatmul])
        assert_sender_projections(graph, expected=1)
        fused = slap(project, default=False, tapes=[PermutedMatmul])
        actual = jax.jit(partial(evaluate_moe, fused))(*args)
    assert_moe_close(expected, actual)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("tokens", [64, 65])
def test_independent_sender_projections(simulated_device, tokens):
    """Enable either boundary alone, including padding, biases and router gradients."""
    config = build(*MoE.gather())
    config.architecture.n_embd = config.architecture.intermediate_size = 128
    config.architecture.dtype.activation = "bfloat16"
    config.architecture.dtype.param = "float32"
    config.architecture.bias = True
    config.architecture.moe.n_experts = 4
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    with configuration(config):
        moe = configure(MoE)
        x, dy = inputs((2, tokens, 128), (2, tokens, 128))
        params = moe.init(jax.random.key(3), x, True)
        mask = jnp.arange(tokens) < jnp.array([[tokens], [0]])

        def call(p, x, keep):
            return moe.apply(p, x, deterministic=True, padding_mask=keep)

        with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
            rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("owners"))
            x, dy, mask = jax.device_put((x, dy, mask), (rows, rows, rows))
            reference = jax.jit(partial(evaluate_moe, call))(params, x, dy, mask)
            for tapes in ([], [PermutedMatmul], [RestoredMatmul], [PermutedMatmul, RestoredMatmul]):
                graph, _ = trace(call, params, x, mask, default=False, tapes=tapes)
                assert_sender_projections(graph, expected=len(tapes))
                dots = [eq for eq in slot.equations(graph) if eq.primitive.name == "ragged_dot_general"]
                assert len(dots) == 2 - len(tapes)
                if tapes:
                    rewritten = slap(call, default=False, tapes=tapes)
                    actual = jax.jit(partial(evaluate_moe, rewritten))(params, x, dy, mask)
                    assert_moe_close(reference, actual)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
def test_local_bias_and_sender_keys(simulated_device):
    """Each owner must use the right bias, sender key and position within the expert."""
    class Expert(MLP):
        @nn.compact
        def __call__(self, x, deterministic=False):
            hidden = jax.nn.gelu(self.c_fc(x))
            hidden = nn.Dropout(rate=0.25)(hidden, deterministic=deterministic)
            return self.c_proj(hidden)

    class DropoutMoE(MoE):
        @classmethod
        def components(cls):
            return [Expert]

        def setup_experts(self):
            return self.make_experts_with(Expert)

    config = build(*DropoutMoE.gather())
    config.architecture.n_embd = config.architecture.intermediate_size = 128
    config.architecture.dtype.activation = "bfloat16"
    config.architecture.dtype.param = "float32"
    config.architecture.bias = True
    config.architecture.moe.n_experts = 4
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    with configuration(config):
        moe = configure(DropoutMoE)
        x, dy = inputs((2, 64, 128), (2, 64, 128))
        params = moe.init(jax.random.key(3), x, True)
        experts = params["params"]["experts"]
        for layer in ("c_fc", "c_proj"):
            experts[layer]["bias"] = jnp.broadcast_to(
                jnp.array([-0.5, 0.125, 0.25, 0.75])[:, None], (4, 128)
            )
        mask = jnp.arange(64) < jnp.array([[53], [37]])

        def call(p, x, keep):
            return moe.apply(p, x, deterministic=False, padding_mask=keep,
                             rngs={"dropout": jax.random.key(97)})

        with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
            rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("owners"))
            x, dy, mask = jax.device_put((x, dy, mask), (rows, rows, rows))
            graph, _ = trace(call, params, x, mask, default=False, tapes=[LocalExperts])
            assert_local_projections(graph)
            reference = jax.jit(partial(evaluate_moe, call))(params, x, dy, mask)
            actual = jax.jit(partial(evaluate_moe, slap(call)))(params, x, dy, mask)
            assert_moe_close(reference, actual)


@pytest.mark.skipif(jax.device_count() < 4, reason="Requires two expert and two tensor ranks")
def test_expert_with_nested_mlp_and_pooling(simulated_device):
    """Keep both fused projections around a residual MLP and per-token convolution."""
    class Expert(MLP):
        def setup(self):
            super().setup()
            self.inner = configure(MLP, n_embd=self._intermediate_features, intermediate_size=512)
            self.conv = nn.Conv(features=1, kernel_size=(3,), padding="SAME",
                                dtype=self._activation_dtype, param_dtype=self._param_dtype)

        def __call__(self, x, deterministic=False):
            x = nn.gelu(self.c_fc(x))
            x = x + self.inner(x, deterministic=deterministic)
            x = self.conv(x[None, :, None])[0, :, 0]

            # Keep each pair's maximum at its original feature index.
            pairs = x.reshape(-1, 2)
            positions = 2 * jnp.arange(len(pairs)) + jnp.argmax(pairs, axis=1)
            pooled = nn.max_pool(x[None, :, None], (2,), strides=(2,))
            x = jnp.zeros_like(x).at[positions].set(pooled[0, :, 0])
            return self.c_proj(x)

    class PoolingMoE(MoE):
        @classmethod
        def components(cls):
            return [Expert]

        def setup_experts(self):
            return self.make_experts_with(Expert)

    config = build(*PoolingMoE.gather())
    config.architecture.n_embd = 128
    config.architecture.intermediate_size = 256
    config.architecture.dtype.activation = config.architecture.dtype.param = "bfloat16"
    config.architecture.bias = False
    config.architecture.moe.n_experts = 4
    config.architecture.moe.n_experts_per_token = 2
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("ep", "tp"))
    rules = ((Axes.BATCH.value, "ep"), (Axes.N_EXPERT.value, "ep"), (Axes.N_EMBD_FF.value, "tp"))
    with configuration(config):
        moe = configure(PoolingMoE)
        x, dy = inputs((2, 128, 128), (2, 128, 128))
        params = moe.init(jax.random.key(11), x, True)
        mask = jnp.arange(128) < jnp.array([[128], [53]])

        def call(p, x, mask):
            return moe.apply(p, x, deterministic=True, padding_mask=mask)

        reference = jax.jit(partial(evaluate_moe, call))(params, x, dy, mask)
        with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
            rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("ep"))
            x, dy, mask = jax.device_put((x, dy, mask), (rows, rows, rows))
            graph, _ = trace(call, params, x, mask, default=False, tapes=[PermutedMatmul, RestoredMatmul])
            assert_sender_projections(graph)
            paired, _ = trace(call, params, x, mask, default=False, tapes=[LocalExperts])
            assert_local_projections(paired)
            fused = jax.jit(partial(evaluate_moe, slap(call)))(params, x, dy, mask)
        assert_moe_close(reference, fused)


@pytest.mark.parametrize("parts", [2, 8])
@pytest.mark.parametrize("width,hidden", [(128, 512), (256, 256), (512, 384), (160, 160), (2880, 2880)])
def test_abstract_gpu_projection_placement(parts, width, hidden, monkeypatch):
    """Trace mixed precision, renamed mesh axes and local tile sizes on H100."""
    from jax.extend import core

    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    cfg = build(*MoE.gather())
    cfg.architecture.n_embd = width
    cfg.architecture.intermediate_size = hidden
    cfg.architecture.moe.n_experts = 4 * parts
    device = jax.sharding.AbstractDevice("NVIDIA H100", None, "gpu")
    mesh = jax.sharding.AbstractMesh((parts, 2), ("owners", "columns"),
                                     axis_types=(jax.sharding.AxisType.Auto,) * 2,
                                     abstract_device=device)
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"),
             (Axes.N_EMBD_FF.value, "columns"))
    with configuration(cfg):
        moe = configure(MoE)
        x = jax.ShapeDtypeStruct((parts, 128, width), jnp.bfloat16)
        params = jax.eval_shape(lambda x: moe.init(jax.random.key(0), x, True), x)
        with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(rules):
            sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("owners"))
            x = jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding)
            def call(p, x):
                return moe.apply(p, x, True)

            graph, _ = trace(call, params, x, default=False, tapes=[PermutedMatmul, RestoredMatmul])
            paired, _ = trace(call, params, x)
    # Both exchanges must see only this rank's four experts and half
    # the hidden width. Splitting just the dot gathers the full width.
    entry, exit_projection = (eq.params["jaxpr"] for eq in graph.eqns
                              if eq.primitive.name == "shard_map")
    local_hidden = hidden // 2
    assert entry.invars[1].aval.shape == (4, width, local_hidden)
    assert exit_projection.invars[1].aval.shape == (4, local_hidden, width)
    assert entry.outvars[0].aval.shape == exit_projection.invars[0].aval.shape == (1, 256, local_hidden)
    # The shared exchange never sends hidden rows. The two independent
    # rules remain available if either side of the map fails to match.
    for program, widths in ((graph, [width, width, local_hidden, local_hidden]),
                            (paired, [width, width])):
        calls, transfers = {}, []
        pending = [program.jaxpr]
        while pending:
            body = pending.pop()
            for eq in body.eqns:
                if eq.primitive.name == "pallas_call":
                    calls[eq.params["name"]] = eq.outvars[0].aval.shape
                    assert eq.invars[1].aval.shape[0] == 4
                if eq.primitive.name == "ragged_all_to_all":
                    # Each peer gets one contiguous block. GPU programs can
                    # copy several slices of that block concurrently.
                    source, destination = (v.aval for v in eq.invars[:2])
                    values_per_peer = min(source.size, destination.size) // parts
                    slices = max(1, min(32, values_per_peer // 16_384))
                    assert all(v.aval.shape == (parts * slices,) for v in eq.invars[2:])
                    transfers.append(eq.outvars[0].aval.shape[-1])
                    if program is paired:
                        # One chunk holds 384 choices, with at most one copy
                        # of any sender's 128 tokens. Each choice also needs
                        # a score and four bytes of row index in the header.
                        max_tokens = min(128 * parts, 384)
                        header_rows = parts + (384 * 5 + width - 1) // width
                        owner_rows = max(v.aval.shape[0] for v in eq.invars[:2])
                        assert owner_rows == max_tokens + header_rows + 1
            pending.extend(core.subjaxprs(body))
        # The shared exchange reserves one extra tile for uneven traffic.
        rows = 256 if program is graph else 256 + 128
        # Finish a partial column tile only inside the kernels. Neither
        # the model nor the transfers should see the extra columns.
        columns = 64
        projected = local_hidden + (-local_hidden % columns)
        restored = width + (-width % columns)
        assert calls == {"permute_project": (rows, projected), "project_combine": (rows, restored)}
        assert sorted(transfers) == sorted(widths)
