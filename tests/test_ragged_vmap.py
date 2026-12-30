"""Compare ragged_vmap with a separate vmap for each group."""

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from theseus.base.axis import BATCH_AXES
from theseus.base import Axis, ShardingPolicy, SUPPORTED_CHIPS, Topology
from theseus.config import build, configuration, configure
from theseus.model.axes import Axes, model_axis_rules
from theseus.model.layers.mlp import MLP
from theseus.model.models import GPT
from theseus.model.moe.ragged_vmap import Group, Split, axis_index, ragged_vmap


#### map semantics ####


def test_usage_example():
    sizes = jnp.array([2, 1])
    x = jnp.array([[1.], [2.], [3.]])
    weights = jnp.array([[[10.]], [[100.]]])
    project = ragged_vmap(lambda x, w: x @ w, sizes, (Split(0), Group(0)))
    np.testing.assert_array_equal(project(x, weights), [[10.], [20.], [300.]])


@pytest.mark.parametrize("dtype, scale", [(jnp.bfloat16, 0.5), (jnp.int16, 2)])
def test_shared_python_scalar_keeps_token_precision(dtype, scale):
    """Match the ordinary JAX promotion rules for weakly typed inputs."""
    x = jnp.arange(6, dtype=dtype).reshape(3, 2)
    mapped = ragged_vmap(lambda row, s: row * s, jnp.array([1, 2]), (Split(0), None))
    for actual in (mapped(x, scale), jax.jit(mapped)(x, scale)):
        assert actual.dtype == (x * scale).dtype
        np.testing.assert_array_equal(actual, x * scale)


def test_axis_tree_prefixes_negative_axes_and_shared_result():
    def apply(batch, scale, bias):
        y = batch["x"] * scale + batch["y"] + bias
        return {"rows": y, "summary": (scale, bias)}

    mapped = ragged_vmap(
        apply, jnp.array([2, 1]), (Split(-1), Group(1), None),
        {"rows": Split(1), "summary": (Group(-1), None)},
    )
    x = jnp.arange(6).reshape(2, 3)
    scale = jnp.array([[1, 2], [3, 4]])
    actual = jax.jit(mapped)({"x": x, "y": x}, scale, 5)
    expected = x * scale[:, [0, 0, 1]] + x + 5
    np.testing.assert_array_equal(actual["rows"], expected)
    scales, shared = actual["summary"]
    np.testing.assert_array_equal(scales, scale)
    assert shared == 5


def test_only_group_and_shared_operands():
    f = ragged_vmap(lambda x, y: (x + y, y), jnp.array([0, 3]),
                    (Group(1), None), (Group(0), Group(0)))
    x = jnp.arange(8).reshape(4, 2)
    rows, duplicate = f(x, jnp.arange(4))
    np.testing.assert_array_equal(rows, x.T + jnp.arange(4))
    np.testing.assert_array_equal(duplicate, [np.arange(4)] * 2)


@pytest.mark.parametrize("fn", [
    jax.nn.relu, jax.nn.silu, jax.nn.softplus, jax.nn.gelu, jax.nn.glu,
    lambda x: jnp.where(x < 0, x * x, x),
    lambda x: x - x.mean(axis=0),
    lambda x: x.sum(axis=0),
    lambda x: jax.nn.softmax(x, axis=-1),
    lambda x: x[1:3],
    lambda x: jnp.flip(x, axis=0),
    lambda x: x + jnp.arange(x.shape[0]),
    lambda x: jnp.stack(jnp.split(x, 2)),
    lambda x: jnp.concatenate(jnp.unstack(x.reshape(2, 2))),
    lambda x: jnp.broadcast_to(x.sum(0), x.shape),
    lambda x: x.reshape(2, 2).transpose(1, 0),
    lambda x: jnp.pad(x, (0, 1)),
    lambda x: jnp.sort(x),
    lambda x: jnp.cumsum(x),
    lambda x: jax.lax.top_k(x, 2)[0],
    lambda x: x.at[1].set(0),
    lambda x: jax.lax.cond(x.sum() > 0, jnp.sin, jnp.cos, x),
    lambda x: jax.lax.scan(lambda h, v: (h + v, h + v), 0., x)[1],
    jax.lax.optimization_barrier,
])
def test_token_operations_and_gradients(fn):
    x = jnp.arange(-8, 16, dtype=jnp.float32).reshape(6, 4) / 5

    def loss(x, mapped):
        if mapped:
            y = ragged_vmap(fn, jnp.array([2, 0, 3]))(x)
        else:
            rows = jax.vmap(fn)(x[:5])
            y = jnp.concatenate([rows, jnp.zeros_like(rows[:1])])
        return (y * jnp.arange(y.size).reshape(y.shape)).sum(), y

    evaluate = jax.jit(jax.value_and_grad(loss, has_aux=True), static_argnums=1)
    for a, b in zip(jax.tree.leaves(evaluate(x, True)), jax.tree.leaves(evaluate(x, False)), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)


def test_custom_gradient_uses_jax_batching():
    @jax.custom_vjp
    def scale(x):
        return x * 2

    scale.defvjp(lambda x: (scale(x), None), lambda _, dy: (3 * dy,))
    run = ragged_vmap(scale, jnp.array([1, 2]))
    dx = jax.jit(jax.grad(lambda x: run(x).sum()))(jnp.ones(4))
    np.testing.assert_array_equal(dx, [3., 3., 3., 0.])


def test_token_positions_with_empty_groups_and_unused_tail():
    sizes = jnp.array([0, 2, 0, 1, 0])

    @jax.jit
    def token(x):
        return axis_index("t"), x.sum(0)

    mapped = ragged_vmap(token, sizes, axis_name="t")
    positions, features = mapped(jnp.arange(8).reshape(4, 2))
    np.testing.assert_array_equal(positions, [0, 1, 0, 0])
    np.testing.assert_array_equal(features, [1, 5, 9, 0])


def test_singular_derivative_on_unused_input():
    run = ragged_vmap(jnp.sqrt, jnp.array([1, 0, 1]))
    grad = jax.jit(jax.grad(lambda x: run(x).sum()))
    np.testing.assert_array_equal(grad(jnp.array([1., 4., 0.])), [.5, .25, 0.])


def test_unbound_name():
    run = ragged_vmap(lambda x: axis_index("other"), jnp.array([1]), axis_name="tokens")
    with pytest.raises(NameError, match="other"):
        run(jnp.ones(1))


#### projections ####


@pytest.mark.parametrize("weights_first", [False, True])
def test_nonleading_split_and_group_axes(weights_first):
    x = jnp.arange(40, dtype=jnp.float32).reshape(2, 5, 4)
    w = jnp.arange(24, dtype=jnp.float32).reshape(4, 2, 3)

    @jax.checkpoint
    def project(x, w):
        y = (w.T @ x.T).T if weights_first else x @ w
        return y

    f = ragged_vmap(project, jnp.array([3, 2]), (Split(1), Group(1)),
                    Split(-1))
    expected = jnp.concatenate([x[:, :3] @ w[:, 0], x[:, 3:] @ w[:, 1]], axis=1)
    rows = jax.jit(f)(x, w)
    np.testing.assert_allclose(rows, expected.transpose(0, 2, 1))
    assert "ragged_dot_general" in str(jax.make_jaxpr(f)(x, w))


def test_batched_projections_share_group_weights():
    x = jax.random.normal(jax.random.key(0), (3, 5, 4))
    weights = jax.random.normal(jax.random.key(1), (3, 4, 2))
    sizes = jnp.array([[1, 2, 2], [0, 4, 0], [5, 0, 0]])

    def project(x, weights, sizes):
        return ragged_vmap(lambda x, w: x @ w, sizes, (Split(0), Group(0)))(x, weights)

    graph = jax.make_jaxpr(project)(x, weights, sizes)
    loop, = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "scan"]
    dot, = [eq for eq in loop.params["jaxpr"].eqns if eq.primitive.name == "ragged_dot_general"]
    # The GPU and TPU compilers require an unbatched ragged dot.
    assert [v.aval.shape for v in dot.invars] == [(5, 4), weights.shape, (3,)]

    def loss(x, weights, batched):
        if batched:
            y = project(x, weights, sizes)
        else:
            y = jnp.stack([project(rows, weights, counts) for rows, counts in zip(x, sizes)])
        return jnp.square(y).sum(), y

    run = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True), static_argnums=2)
    expected, actual = run(x, weights, False), run(x, weights, True)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)


def test_leading_batch_axes_keep_examples_separate():
    counts = jnp.array([[[2, 1], [1, 2]], [[0, 0], [1, 1]]])
    tokens = jnp.broadcast_to(jnp.array([[1.], [2.], [3.]]), (2, 2, 3, 1))
    weights = jnp.array([[[10.]], [[100.]]])

    def project(x, w, shared):
        y = x @ w
        return y, shared

    run = ragged_vmap(project, counts, (Split(0), Group(0), None),
                      (Split(0), None))
    rows, shared = jax.jit(run)(tokens, weights, 42)
    np.testing.assert_array_equal(rows[..., 0], [
        [[10, 20, 300], [10, 200, 300]], [[0, 0, 0], [10, 200, 0]]
    ])
    assert shared.shape == () and shared == 42


def test_each_example_must_fit_its_own_buffer():
    run = ragged_vmap(jnp.sin, jnp.array([[0, 0], [1, 3]]))
    with pytest.raises(ValueError, match="fit"):
        run(jnp.ones((2, 3, 1)))


@pytest.mark.parametrize("dtype", [jnp.int8, jnp.uint8])
def test_offsets_can_exceed_the_largest_individual_count(dtype):
    """The third group ends at row 360, beyond either byte representation."""
    rows = jnp.ones((400, 1))
    weights = jnp.arange(1., 4.).reshape(3, 1, 1)

    def loss(w, counts):
        project = ragged_vmap(lambda x, w: x @ w, counts, (Split(0), Group(0)))
        y = project(rows, w)
        return y.sum(), y

    counts = jnp.array([120, 120, 120], dtype=dtype)
    (_, y), dw = jax.jit(jax.value_and_grad(loss, has_aux=True))(weights, counts)
    np.testing.assert_array_equal(y[:, 0], np.repeat([1, 2, 3, 0], [120, 120, 120, 40]))
    np.testing.assert_array_equal(dw[:, 0, 0], [120, 120, 120])


def test_flax_mlp_matches_individual_experts():
    cfg = build(MLP)
    cfg.architecture.n_embd = 8
    cfg.architecture.dtype.activation = "float32"
    with configuration(cfg):
        mlp = configure(MLP)
        x = jax.random.normal(jax.random.key(2), (9, 8))
        keys = jax.random.split(jax.random.key(3), 3)
        params = jax.vmap(mlp.init, in_axes=(0, None))(keys, x[:1])
        sizes = jnp.array([2, 0, 6])

        def loss(params, x, mapped):
            if mapped:
                y = ragged_vmap(mlp.apply, sizes, (Group(0), Split(0)))(params, x)
            else:
                y = jnp.concatenate([
                    mlp.apply(jax.tree.map(lambda p: p[0], params), x[:2]),
                    mlp.apply(jax.tree.map(lambda p: p[2], params), x[2:8]),
                    jnp.zeros_like(x[:1]),
                ])
            return jnp.square(y).sum(), y

        run = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True), static_argnums=2)
        actual, expected = run(params, x, True), run(params, x, False)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=2e-5)
        graph = jax.make_jaxpr(loss, static_argnums=2)(params, x, True)
        assert sum(eq.primitive.name == "ragged_dot_general" for eq in graph.jaxpr.eqns) == 2


#### invalid specifications ####


@pytest.mark.parametrize("sizes,spec,error", [
    ([1, 2], 0, TypeError), ([1, 2], Split(-3), ValueError),
    ([1, 2], Group(0), ValueError), ([-1, 2], Split(0), ValueError),
    ([3, 2], Split(0), ValueError), ([1., 2.], Split(0), TypeError),
    ([[1, 2]], Split(0), ValueError),
])
def test_invalid_inputs(sizes, spec, error):
    with pytest.raises(error):
        ragged_vmap(jnp.sin, jnp.array(sizes), spec)(jnp.ones((3, 4)))


@pytest.mark.parametrize("axis", [None, Group(0), Split(2), 0])
def test_invalid_output_axis(axis):
    with pytest.raises((TypeError, ValueError)):
        ragged_vmap(jnp.sin, jnp.array([1, 2]), out_axes=axis)(jnp.ones((3, 4)))


#### sharding ####


@pytest.mark.skipif(jax.device_count() != 4, reason="Run with JAX_NUM_CPU_DEVICES=4")
@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("fsdp", [False, True])
def test_projection_across_devices(tp, fsdp):
    """The middle group spans device boundaries whenever data is split."""
    policy = ShardingPolicy(tp=tp, fsdp=fsdp)
    mesh = Topology.new(SUPPORTED_CHIPS["cpu"], shard=policy).mesh
    plan = GPT().sharding
    axes = P(Axes.N_EXPERT.value, Axes.N_EMBD.value, Axes.N_EMBD_FF.value)
    storage = nn.logical_to_mesh_sharding(
        axes, mesh, rules=plan.update_rules if fsdp else plan.parameter_rules
    )
    assert storage.spec == P(Axis.EXPERT, None, (Axis.SHARD, Axis.DATA) if fsdp else Axis.SHARD)
    rows = NamedSharding(mesh, P(BATCH_AXES, None))
    output = NamedSharding(mesh, P(BATCH_AXES, Axis.SHARD))
    shared = NamedSharding(mesh, P())

    x = jnp.arange(64, dtype=jnp.float32).reshape(16, 4) / 64
    w = jnp.arange(96, dtype=jnp.float32).reshape(3, 4, 8) / 64
    sizes = jnp.array([3, 8, 5])

    def loss(x, w, sizes):
        with jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(
            model_axis_rules(plan)
        ):
            assert nn.logical_to_mesh_axes(tuple(axes)) == P(Axis.EXPERT, None, Axis.SHARD)
            w = nn.with_logical_constraint(w, tuple(axes))
            y = ragged_vmap(lambda x, w: x @ w, sizes, (Split(0), Group(0)))(x, w)
            return jnp.square(y).sum(), y

    def reference(x, w):
        y = jnp.concatenate([x[:3] @ w[0], x[3:11] @ w[1], x[11:] @ w[2]])
        return jnp.square(y).sum(), y

    run = jax.jit(
        jax.value_and_grad(loss, argnums=(0, 1), has_aux=True),
        in_shardings=(rows, storage, shared),
        out_shardings=((shared, output), (rows, storage)),
    )
    result = run(jax.device_put(x, rows), jax.device_put(w, storage), jax.device_put(sizes, shared))
    expected = jax.value_and_grad(reference, argnums=(0, 1), has_aux=True)(x, w)
    layouts = (shared, output, rows, storage)
    for actual, want, layout in zip(jax.tree.leaves(result), jax.tree.leaves(expected), layouts, strict=True):
        assert actual.sharding.is_equivalent_to(layout, actual.ndim)
        np.testing.assert_allclose(actual, want, atol=2e-5, rtol=2e-5)
