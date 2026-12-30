"""Compare packed Linen modules with the same modules under nn.vmap."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model.axes import Axes
from theseus.model.layers.mlp import MLP
from theseus.model.moe.ragged_vmap import Group, Split
from theseus.model.moe.ragged_vmap.linen import ragged_vmap


#### parameters ####


def test_mlp_matches_padded_vmap():
    cfg = build(MLP)
    cfg.architecture.n_embd = 8
    cfg.architecture.dtype.activation = "float32"
    options = dict(
        axis_size=3,
        split_rngs={"params": True, "dropout": True},
        metadata_params={"partition_name": Axes.N_EXPERT.value},
    )
    with configuration(cfg):
        packed = configure(ragged_vmap(
            MLP, variable_axes={"params": Group(0)}, in_axes=(Split(0), None), **options
        ))
        padded = configure(nn.vmap(
            MLP, variable_axes={"params": 0}, in_axes=(0, None), **options
        ))
        key = jax.random.key(0)
        sizes = jnp.array([2, 0, 3])
        x = jax.random.normal(key, (6, 8))
        variables = packed.init(key, x, True, group_sizes=sizes)
        expected = padded.init(key, jnp.zeros((3, 3, 8)), True)
        assert nn.get_partition_spec(variables) == nn.get_partition_spec(expected)
        assert variables["params"]["c_fc"]["kernel"].names[0] == Axes.N_EXPERT.value
        for a, b in zip(jax.tree.leaves(variables), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-8)

        def loss(variables, x, sizes, use_packed):
            if use_packed:
                y = packed.apply(variables, x, True, group_sizes=sizes)
            else:
                rows = jnp.stack([x[:3], jnp.zeros_like(x[:3]), x[2:5]])
                outputs = padded.apply(variables, rows, True)
                y = jnp.concatenate([outputs[0, :2], outputs[2], jnp.zeros_like(x[:1])])
            return jnp.square(y).sum(), y

        run = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True), static_argnums=3)
        actual = run(variables, x, sizes, True)
        reference = run(expected, x, sizes, False)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(reference), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=2e-5)
        graph = jax.make_jaxpr(loss, static_argnums=3)(variables, x, sizes, True)
        assert sum(eq.primitive.name == "ragged_dot_general" for eq in graph.jaxpr.eqns) == 2


def test_shared_parameters():
    project = ragged_vmap(
        nn.Dense, variable_axes={"params": None}, split_rngs={"params": False}
    )(features=4)
    sizes = jnp.array([1, 2])
    x = jnp.ones((3, 8))
    variables = project.init(jax.random.key(0), x, group_sizes=sizes)
    expected = nn.Dense(features=4).apply(variables, x)
    np.testing.assert_allclose(project.apply(variables, x, group_sizes=sizes), expected)


def test_group_axis_at_end_of_partitioned_kernel_and_bias():
    """The expert axis is third in the kernel and second in the bias."""
    project = ragged_vmap(
        nn.Dense,
        variable_axes={"params": Group(-1)},
        split_rngs={"params": True},
        metadata_params={"partition_name": "expert"},
    )(
        features=5,
        kernel_init=nn.with_logical_partitioning(nn.initializers.ones, ("input", "output")),
        bias_init=nn.with_logical_partitioning(nn.initializers.zeros, ("output",)),
    )
    sizes = jnp.array([1, 0, 2])
    x = jnp.ones((4, 2))
    variables = project.init(jax.random.key(0), x, group_sizes=sizes)
    kernel = variables["params"]["kernel"]
    bias = variables["params"]["bias"]
    assert kernel.names == ("input", "output", "expert")
    assert kernel.value.shape == (2, 5, 3)
    assert bias.names == ("output", "expert")
    assert bias.value.shape == (5, 3)
    y = project.apply(variables, x, group_sizes=sizes)
    np.testing.assert_array_equal(y[:3], 2)
    np.testing.assert_array_equal(y[3], 0)


def test_mixed_inputs_and_outputs_keep_their_axes_and_gradients():
    """Both token inputs share the routing order across two examples."""
    class Expert(nn.Module):
        def __call__(self, x, residual, gain, scale, *, add_residual):
            if add_residual:
                x = x + residual
            return x * gain * scale, gain, scale

    experts = ragged_vmap(
        Expert,
        variable_axes={},
        split_rngs={},
        in_axes=(Split(0), Split(0), Group(0), None),
        out_axes=(Split(0), Group(0), None),
    )()
    sizes = jnp.array([[2, 0, 0], [0, 1, 2]])
    x = jnp.array([[1., 2., 3.], [4., 5., 6.]])
    gains = jnp.array([2., 3., 4.])

    def loss(x, residual, gains, scale):
        y, by_group, shared = experts.apply(
            {}, x, residual, gains, scale, add_residual=True, group_sizes=sizes
        )
        return y.sum(), (y, by_group, shared)

    run = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True))
    scale = 2.
    residual = jnp.ones_like(x)
    (_, (y, by_group, shared)), (dx, dr, dg, ds) = run(x, residual, gains, scale)
    hidden = x + residual
    gain_per_token = jnp.array([[2., 2., 0.], [3., 4., 4.]])
    np.testing.assert_array_equal(y, hidden * gain_per_token * scale)
    np.testing.assert_array_equal(by_group, jnp.stack([gains, gains]))
    np.testing.assert_array_equal(shared, scale)
    np.testing.assert_array_equal(dx, scale * gain_per_token)
    np.testing.assert_array_equal(dr, dx)
    sum_per_group = jnp.array([hidden[0, :2].sum(), hidden[1, 0], hidden[1, 1:].sum()])
    np.testing.assert_array_equal(dg, scale * sum_per_group)
    np.testing.assert_array_equal(ds, (hidden * gain_per_token).sum())


#### mutable state and random keys ####


def test_mutable_collection_uses_its_own_axis():
    class Counter(nn.Module):
        @nn.compact
        def __call__(self, x):
            count = self.variable("stats", "count", jnp.zeros, x.shape)
            count.value += 1
            return count.value

    counters = ragged_vmap(
        Counter, variable_axes={"stats": Group(1)}, split_rngs={}, out_axes=Group(0)
    )()
    x = jnp.arange(12).reshape(3, 4)
    sizes = jnp.array([1, 0, 2])
    variables = counters.init({}, x, group_sizes=sizes)
    result, updated = counters.apply(variables, x, group_sizes=sizes, mutable=["stats"])
    expected = jnp.ones((3, 4))
    np.testing.assert_array_equal(variables["stats"]["count"], expected.T)
    np.testing.assert_array_equal(updated["stats"]["count"], 2 * expected.T)
    np.testing.assert_array_equal(result, 2 * expected)


def test_token_dependent_update_cannot_write_one_value_per_group():
    """A token value cannot overwrite a statistic shared with other tokens."""
    class Accumulate(nn.Module):
        @nn.compact
        def __call__(self, x):
            total = self.variable("stats", "total", jnp.zeros, ())
            total.value += x.sum()
            return x

    experts = ragged_vmap(Accumulate, variable_axes={"stats": Group(0)}, split_rngs={})()
    with pytest.raises(ValueError, match="one result per token"):
        experts.init({}, jnp.ones((2, 3)), group_sizes=jnp.array([2]))


@pytest.mark.parametrize("split", [True, False])
def test_dropout_uses_group_local_row_numbers(split):
    dropout = ragged_vmap(
        nn.Dropout, variable_axes={}, split_rngs={"dropout": split}
    )(rate=0.5)

    @jax.jit
    def run(key, sizes):
        return dropout.apply(
            {}, jnp.ones((5, 64)), group_sizes=sizes, deterministic=False, rngs={"dropout": key}
        )

    sizes = jnp.array([2, 0, 2])
    key = jax.random.key(1)
    result = run(key, sizes)
    assert np.array_equal(result[:2], result[2:4]) == (not split)
    assert not np.array_equal(result[0], result[1])
    assert not np.array_equal(result, run(jax.random.key(2), sizes))
    np.testing.assert_array_equal(result[2:4], run(key, jnp.array([1, 0, 2]))[1:3])
    np.testing.assert_array_equal(result[4], 0)


@pytest.mark.parametrize("split", [True, False])
def test_batched_dropout_uses_independent_example_keys(split):
    dropout = ragged_vmap(
        nn.Dropout, variable_axes={}, split_rngs={"dropout": split}, axis_size=2
    )(rate=0.5)
    x = jnp.ones((2, 3, 64))
    sizes = jnp.array([[2, 1], [2, 1]])
    rngs = {"dropout": jax.random.key(1)}
    y = dropout.apply({}, x, group_sizes=sizes, deterministic=False, rngs=rngs)
    assert not np.array_equal(y[0], y[1])
    np.testing.assert_array_equal(dropout.apply({}, x, group_sizes=sizes, deterministic=True), x)


def test_group_count_mismatch():
    project = ragged_vmap(
        nn.Dense, variable_axes={"params": Group(0)}, split_rngs={"params": True}, axis_size=2
    )(features=4)
    with pytest.raises(ValueError, match="Expected 2 groups, got 1"):
        project.init(jax.random.key(0), jnp.ones((3, 8)), group_sizes=jnp.array([3]))


#### group placement ####


@pytest.mark.skipif(jax.device_count() < 4, reason="Run with JAX_NUM_CPU_DEVICES=4")
@pytest.mark.parametrize("senders", [2, 4])
def test_group_weights_across_data_and_expert_shards(senders):
    if jax.device_count() < 2 * senders:
        pytest.skip("Four senders in each data replica need eight devices")

    class Expert(nn.Module):
        @nn.compact
        def __call__(self, x):
            return x * self.param("scale", nn.initializers.ones, ())

    experts = ragged_vmap(
        Expert, variable_axes={"params": Group(0)}, split_rngs={},
        shard_groups_by="groups", shard_batch_by="examples",
    )()

    sizes = jnp.array([[2, 1, 0, 1], [1, 0, 2, 1], [0, 1, 0, 0], [0, 2, 0, 0]])
    rows = jnp.array([[1., 2., 3., 4.], [5., 6., 7., 8.], [9., 0., 0., 0.], [10., 11., 0., 0.]])

    def loss(scales, x, counts):
        y = experts.apply({"params": {"scale": scales}}, x, group_sizes=counts)
        return y.sum(), y

    copies = senders // 2
    rows = jnp.repeat(rows, copies, axis=0)
    sizes = jnp.repeat(sizes, copies, axis=0)
    mesh = jax.make_mesh((2, senders), ("data", "expert"), axis_types=(jax.sharding.AxisType.Auto,) * 2)
    with jax.set_mesh(mesh), nn.logical_axis_rules((("groups", "expert"), ("examples", ("data", "expert")))):
        # Each sender starts with its own counts. Only the parameter is
        # split by group. The rows split across both mesh axes.
        graph = jax.make_jaxpr(loss)(jnp.arange(1., 5.), rows, sizes)
        specs = [
            (eq.invars[0].aval.shape, eq.params["sharding"].spec)
            for eq in graph.jaxpr.eqns if eq.primitive.name == "sharding_constraint"
        ]
        assert any(shape == (4,) and spec[0] == "expert" for shape, spec in specs)
        assert not any(shape == sizes.shape and spec[1] == "expert"
                       for shape, spec in specs)
        assert sum(shape == rows.shape and spec[0] == ("data", "expert")
                   for shape, spec in specs) == 2
        assert not any(eq.primitive.name in ("shard_map", "scan", "dynamic_slice")
                       for eq in graph.jaxpr.eqns)
        run = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
        (_, y), (dw, dx) = run(jnp.arange(1., 5.), rows, sizes)
    scales = jnp.array([[1, 1, 2, 4], [1, 3, 3, 4], [2, 0, 0, 0], [2, 2, 0, 0]])
    np.testing.assert_array_equal(dx, jnp.repeat(scales, copies, axis=0))
    np.testing.assert_array_equal(y, dx * rows)
    np.testing.assert_array_equal(dw, copies * jnp.array([8, 33, 13, 12]))


@pytest.mark.skipif(jax.device_count() < 2, reason="Run with JAX_NUM_CPU_DEVICES=2")
def test_bfloat16_weight_gradients_across_data_replicas():
    project = ragged_vmap(
        nn.Dense, variable_axes={"params": Group(0)}, split_rngs={"params": True},
        shard_groups_by="groups", shard_batch_by="batch",
    )(features=1, use_bias=False, param_dtype=jnp.bfloat16)
    x = jnp.ones((2, 3, 1), jnp.bfloat16)
    sizes = jnp.array([[1, 2], [0, 1]])
    params = project.init(jax.random.key(0), x, group_sizes=sizes)

    def loss(params, x, sizes):
        return project.apply(params, x, group_sizes=sizes).sum()

    mesh = jax.make_mesh((2, 1, 1), ("data", "expert", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 3)
    with jax.set_mesh(mesh), nn.logical_axis_rules((("groups", "expert"), ("batch", "data"))):
        grad = jax.jit(jax.grad(loss))(params, x, sizes)
    np.testing.assert_array_equal(grad["params"]["kernel"].ravel(), [1, 3])


@pytest.mark.skipif(jax.device_count() < 2, reason="Run with JAX_NUM_CPU_DEVICES=4")
@pytest.mark.parametrize("shard_groups_by,shard_batch_by", [(None, None), ("groups", None), (None, "examples"), ("groups", "examples")])
def test_group_placement(shard_groups_by, shard_batch_by):
    class Project(nn.Module):
        @nn.compact
        def __call__(self, x):
            y = nn.Dense(3)(x)
            return y, y > 0

    module = ragged_vmap(
        Project, variable_axes={"params": Group(1)}, split_rngs={"params": True},
        in_axes=Split(1), out_axes=(Split(-1), Split(-1)),
        shard_groups_by=shard_groups_by, shard_batch_by=shard_batch_by,
    )()
    x = jax.random.normal(jax.random.key(0), (2, 4, 8))
    sizes = jnp.array([[5, 1, 0, 1], [0, 0, 0, 8]])
    key = jax.random.key(1)
    variables = module.init(key, x[0], group_sizes=sizes[0])

    def loss(params, x, sizes):
        rows, mask = module.apply(params, x, group_sizes=sizes)
        return jnp.square(rows).sum(), (rows, mask)

    run = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    expected = jax.jit(run)(variables, x, sizes)
    mesh = jax.make_mesh((2,), ("devices",), axis_types=(jax.sharding.AxisType.Auto,))
    with jax.set_mesh(mesh), nn.logical_axis_rules((("groups", "devices"), ("examples", "devices"))):
        params = jax.jit(lambda x, sizes: module.init(key, x, group_sizes=sizes))(x, sizes)
        graph = jax.make_jaxpr(loss)(params, x, sizes)
        assert not any(eq.primitive.name in ("shard_map", "dynamic_slice") for eq in graph.jaxpr.eqns)
        specs = [(eq.invars[0].aval.shape, eq.params["sharding"].spec)
                 for eq in graph.jaxpr.eqns if eq.primitive.name == "sharding_constraint"]
        if shard_batch_by:
            assert any(shape == x.shape and spec[0] == "devices" for shape, spec in specs)
        if shard_groups_by:
            assert any(shape == (4, sizes.shape[-1], 3) and spec[1] == "devices" for shape, spec in specs)
        actual = jax.jit(run)(params, x, sizes)
        if shard_groups_by:
            with pytest.raises(ValueError, match="Cannot split 3 groups evenly"):
                module.init(key, x[0], group_sizes=jnp.array([4, 2, 2]))

    for a, b in zip(jax.tree.leaves((params, actual)), jax.tree.leaves((variables, expected)), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-6, rtol=2e-5)
