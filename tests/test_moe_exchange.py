"""Check sparse token transfers against the full routing table."""

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
import pytest

from theseus.base.chip import SUPPORTED_CHIPS
from theseus.model.moe.kernels.exchange import ContiguousExchange, IndexedExchange
from theseus.model.moe.ragged_vmap import Group
from theseus.model.moe.utils import ExpertExchange
from theseus.model.utils import base


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("kernel, chip", [(IndexedExchange, "h100"), (ContiguousExchange, "tpu-v6e")])
def test_two_device_exchange_example(kernel, chip, monkeypatch):
    """Send each token to two remote experts and differentiate both choices."""
    monkeypatch.setattr(base, "current_chip", lambda: SUPPORTED_CHIPS[chip])

    def project(rows, sizes, permutation, positions, matrices):
        if permutation is None:
            return jax.lax.ragged_dot(rows, matrices, sizes)
        read, write = permutation
        answers = jax.lax.ragged_dot(rows[read], matrices, sizes)
        return jnp.zeros_like(answers).at[write].set(answers)

    # Experts 0 and 2 read the first feature. Experts 1 and 3 read the second.
    dtype = jnp.bfloat16
    x = jnp.array([[[4, 8]], [[12, 16]]], dtype)
    matrices = jnp.array([[[1], [0]], [[0], [1]]] * 2, dtype)
    counts = jnp.array([[0, 0, 1, 1], [1, 1, 0, 0]])
    order = jnp.array([[0, 1], [0, 1]])
    valid = jnp.ones_like(order, dtype=bool)
    scores = jnp.array([[0.25, 0.75], [0.5, 0.5]], dtype)
    exchange = kernel(
        project=project,
        answer=jax.ShapeDtypeStruct((1,), dtype),
        batch=("ep",),
        owners=("ep",),
        parameters=((Group(0), None),),
    )
    mesh = jax.make_mesh((2,), ("ep",), axis_types=(jax.sharding.AxisType.Auto,))
    with jax.set_mesh(mesh):
        y, backward = jax.vjp(jax.jit(exchange), x, counts, order, valid, scores, matrices)
        dx, _, _, _, dscores, dmatrices = backward(jnp.ones_like(y))

    np.testing.assert_array_equal(y, [[[7]], [[14]]])
    np.testing.assert_array_equal(dx, [[[0.25, 0.75]], [[0.5, 0.5]]])
    np.testing.assert_array_equal(dscores, [[4, 8], [12, 16]])
    np.testing.assert_array_equal(dmatrices, [[[6], [8]], [[6], [8]], [[1], [2]], [[3], [6]]])


@pytest.mark.parametrize(
    "width, packet", [(2048, (8, 256)), (1024, (8, 128)), (256, (2, 128)), (131, (1, 131))]
)
def test_tpu_transfer_preserves_whole_tokens(width, packet):
    """Align the TPU buffers while leaving each peer's offsets in token units."""
    peers = 2
    mesh = jax.sharding.AbstractMesh(
        (peers,), ("owners",), axis_types=(jax.sharding.AxisType.Auto,),
        abstract_device=jax.sharding.AbstractDevice("TPU v6 lite", None, "tpu"),
    )
    split = P("owners")
    placement = jax.sharding.NamedSharding(mesh, split)
    with jax.sharding.use_abstract_mesh(mesh):
        # Nine outgoing rows and seventeen incoming rows each need a partial tile.
        sending = ExpertExchange.buffer_rows(9)
        receiving = ExpertExchange.buffer_rows(17)

        @jax.shard_map(mesh=mesh, in_specs=split, out_specs=split, check_vma=False)
        def transfer(rows, dispatch, reply):
            return ExpertExchange.exchange_blocks(("owners",), rows, receiving, dispatch, reply)

        rows = jax.ShapeDtypeStruct((peers * sending, width), jnp.bfloat16, sharding=placement)
        offsets = jax.ShapeDtypeStruct((peers * peers,), jnp.int32, sharding=placement)
        route = (offsets, offsets, offsets, offsets)
        graph = jax.make_jaxpr(transfer)(rows, route, route)

    (body,) = (eq.params["jaxpr"] for eq in graph.eqns if eq.primitive.name == "shard_map")
    (exchange,) = (eq.params["call_jaxpr"] for eq in body.eqns if eq.primitive.name == "custom_vjp_call")
    (call,) = (eq for eq in exchange.eqns if eq.primitive.name == "ragged_all_to_all")
    assert call.invars[0].aval.shape == (16, *packet)
    assert call.invars[1].aval.shape == (24, *packet)
    assert all(v.aval.shape == (peers,) for v in call.invars[2:])
    assert graph.out_avals[0].shape == (peers * 24, width)


@pytest.mark.skipif(jax.device_count() < 8, reason="Run with JAX_NUM_CPU_DEVICES=8")
@pytest.mark.parametrize("choices", [1, 3, 9])
def test_exchange_and_transpose(choices):
    """Return and differentiate each token once per participating device."""
    devices, experts_per_device = 8, 16
    tokens, width = 17, 3
    mesh = jax.make_mesh((devices,), ("owners",), axis_types=(jax.sharding.AxisType.Auto,))
    split = P("owners")

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(split, split, split), out_specs=(split, split))
    def exchange(x, ids, answers):
        owners = ids[0] // experts_per_device
        selected = jnp.stack([owners == rank for rank in range(devices)])
        received = jax.lax.all_to_all(selected, "owners", split_axis=0, concat_axis=0)
        plan = ExpertExchange(("owners",), selected.any(axis=-1), received)
        return plan.dispatch(x[0])[None], plan.combine(answers[0])[None]

    rng = np.random.default_rng(20)
    ids = rng.integers(devices * experts_per_device, size=(devices, tokens, choices))
    # All senders have a token whose experts share one device. Negative
    # IDs select no device. The last sender has no tokens to dispatch.
    ids[:, 0] = np.arange(choices)
    ids[:, 1] = -1
    ids[-1] = -1
    owner = ids // experts_per_device
    selected = np.stack([(owner == i).any(axis=-1) for i in range(devices)])
    mask = selected[..., None]  # [owners, senders, tokens, 1]

    x = rng.integers(-8, 9, size=(devices, tokens, width)).astype(np.float32)
    y = rng.integers(-8, 9, size=(devices, *x.shape)).astype(np.float32)
    # Unused rows cannot affect real answers or their gradients.
    y = np.where(mask, y, np.nan)
    (rows, output), backward = jax.vjp(lambda x, y: exchange(x, ids, y), x, y)
    np.testing.assert_array_equal(rows, np.where(mask, x, 0))
    np.testing.assert_array_equal(output, np.where(mask, y, 0).sum(axis=0))

    dx, dy = backward((jnp.asarray(y), jnp.asarray(x)))
    np.testing.assert_array_equal(dx, output)
    np.testing.assert_array_equal(dy, rows)


@pytest.mark.skipif(jax.device_count() < 4, reason="Run with JAX_NUM_CPU_DEVICES=4")
@pytest.mark.parametrize("row_axes", [(), ("data",), ("owners",), ("data", "owners")])
def test_replicated_dispatch_gradient(row_axes):
    """Sum each row's gradients across exactly the devices sharing that row."""
    axes = ("data", "owners")
    mesh = jax.make_mesh((2, 2), axes, axis_types=(jax.sharding.AxisType.Auto,) * 2)
    split = P(axes)

    @jax.jit
    @jax.shard_map(mesh=mesh, in_specs=(P(row_axes), split), out_specs=split)
    def dispatch(x, owners):
        selected = jnp.stack([owners[0] == rank for rank in range(mesh.shape["owners"])])
        received = jax.lax.all_to_all(selected, "owners", split_axis=0, concat_axis=0)
        plan = ExpertExchange(("owners",), selected.any(axis=-1), received)
        return plan.dispatch(x[0])[None]

    # Each sender routes three tokens. A token contributes once for each
    # distinct owner, even when both choices go to the same device.
    owners = np.array([
        [[0, 1], [0, 0], [1, 1]],
        [[0, 0], [1, 0], [0, 1]],
        [[1, 0], [1, 1], [1, 1]],
        [[1, 1], [0, 0], [0, 1]],
    ])
    counts = 1 + (owners[..., 0] != owners[..., 1])
    replicas = tuple(i for i, axis in enumerate(axes) if axis not in row_axes)
    tokens = owners.shape[1]
    per_sender = counts.reshape(*mesh.devices.shape, tokens)
    expected = per_sender.sum(axis=replicas).reshape(-1, tokens, 1)
    rows = jnp.ones(expected.shape)
    with jax.set_mesh(mesh):
        gradient = jax.grad(lambda x: dispatch(x, owners).sum())(rows)
    np.testing.assert_array_equal(gradient, expected)
