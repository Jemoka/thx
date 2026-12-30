"""Round trips for whole-matrix optimizer layouts."""

import flax.linen as nn
from flax.core import meta
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.base import Axis
from theseus.model.axes import get_axis_partitions
from theseus.training.optimizers.muon import MuonTransform
from theseus.training.optimizers.utils import MatrixGroup


def test_matrix_axes_share_one_mesh_axis():
    """A mesh axis can split only one dimension, in rule priority order."""
    mesh = jax.sharding.AbstractMesh((4,), ("tp",))
    rules = (("row", "tp"), ("column", "tp"))
    with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(rules):
        assert get_axis_partitions(("column", "row")) == {"row": 4}


@pytest.mark.parametrize(
    "axis, partitions", [(None, 1), (Axis.SHARD, 2), ((Axis.SHARD, Axis.DATA), 4)]
)
@pytest.mark.parametrize("count", [1, 4, 5])
def test_matrix_layout_preserves_experts_and_discards_padding(count, axis, partitions):
    mesh = jax.sharding.AbstractMesh((2, 2), (Axis.DATA, Axis.SHARD))
    rules = (("out", axis),)
    matrices = jnp.arange(count * 8).reshape(count, 2, 4)
    params = {
        "experts": nn.LogicallyPartitioned(matrices, ("expert", "in", "out")),
    }
    leaves, structure = jax.tree.flatten(params, is_leaf=meta.is_axis_metadata)
    with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(rules):
        group, = MatrixGroup.groups(leaves)
    stack = group.stack(leaves)
    group.unstack(stack, leaves)
    assert stack.shape == (count + (-count % partitions), 2, 4)
    np.testing.assert_array_equal(stack[:count], matrices)
    np.testing.assert_array_equal(stack[count:], 0)
    restored = jax.tree.unflatten(structure, leaves)
    assert jax.tree.structure(restored) == jax.tree.structure(params)
    np.testing.assert_array_equal(restored["experts"].value, matrices)


def test_matrix_layout_groups_only_compatible_leaves():
    values = [
        jnp.ones((4, 4)),
        jnp.ones((4, 2)),
        jnp.full((4, 4), 3.0),
        jnp.ones((4, 4), jnp.bfloat16),
        jnp.ones((4, 4)),
    ]
    leaves = [nn.LogicallyPartitioned(x, ("in", "out")) for x in values]
    leaves[-1] = nn.LogicallyPartitioned(values[-1], ("out", "in"))
    mesh = jax.sharding.AbstractMesh((2,), ("a",))
    with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules((("out", "a"),)):
        groups = MatrixGroup.groups(leaves)
    assert [g.indices for g in groups] == [(0, 2), (1,), (3,), (4,)]
    stacks = [group.stack(leaves) for group in groups]
    assert [s.shape for s in stacks] == [(2, 4, 4), (4, 2), (4, 4), (4, 4)]
    for group, stack in zip(groups, stacks, strict=True):
        group.unstack(stack, leaves)
    for leaf, value in zip(leaves, values, strict=True):
        np.testing.assert_array_equal(leaf.value, value)
        assert leaf.value.dtype == value.dtype


def test_unsharded_matrices_keep_their_original_rank():
    leaves = [jnp.ones((4, 2)), jnp.zeros((4, 2)), jnp.ones((3, 4, 2))]
    groups = MatrixGroup.groups(leaves)
    assert [g.indices for g in groups] == [(0,), (1,), (2,)]
    for group, leaf in zip(groups, leaves, strict=True):
        assert group.stack(leaves) is leaf


@pytest.mark.skipif(jax.device_count() != 4, reason="Run with JAX_NUM_CPU_DEVICES=4")
@pytest.mark.parametrize(
    "count, layout, local_shape",
    [
        (5, (None, None, None), (5, 8, 4)),
        (5, (None, "a", None), (3, 8, 4)),
        (5, (None, None, ("a", "b")), (2, 8, 4)),
        (5, (None, "a", "b"), (1, 2, 8, 4)),
        (6, ("a", "b", None), (1, 2, 8, 4)),
    ],
)
def test_muon_inherits_kernel_partitions(count, layout, local_shape):
    """Reassign only the kernel's partitions, even when two axes split."""
    mesh = jax.sharding.Mesh(np.array(jax.devices()).reshape(2, 2), ("a", "b"))
    names = ("expert", "row", "column")
    rules = tuple(zip(names, layout, strict=True))
    values = jax.random.normal(jax.random.key(4), (count, 8, 4))
    tx = MuonTransform()
    reference, _ = tx.update(values, tx.init(values))

    def step(value):
        kernel = nn.LogicallyPartitioned(value, names)
        group, = MatrixGroup.groups([kernel])
        update, _ = tx.update(kernel, tx.init(kernel))
        return group.stack([kernel]), update.value

    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(*layout))
    kernel = jax.device_put(values, sharding)
    with jax.sharding.use_abstract_mesh(mesh.abstract_mesh), nn.logical_axis_rules(rules):
        stack, update = jax.jit(step)(kernel)
    assert stack.addressable_shards[0].data.shape == local_shape
    assert update.sharding.is_equivalent_to(sharding, values.ndim)
    np.testing.assert_allclose(update, reference, atol=2e-5, rtol=2e-5)
