"""Compare the packed control flow to mapping one token at a time."""

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.moe.ragged_vmap import Group, Split, ragged_vmap, axis_index


def assert_packed(fn, tokens, weights):
    """Check values and both gradients against separate calls with no padding."""
    sizes = jnp.array([2, 0, 2])
    mapped = ragged_vmap(fn, sizes, (Split(0), Group(0)))

    def reference(x, w):
        params = jax.tree.map(lambda v: v[jnp.array([0, 0, 2, 2])], w)
        result = jax.vmap(fn)(x[:4], params)
        return jax.tree.map(lambda y: jnp.concatenate((y, jnp.zeros_like(y[:1]))), result)

    def evaluate(run):
        def loss(x, w):
            y = run(x, w)
            return sum(jnp.square(v).sum() for v in jax.tree.leaves(y)), y
        return jax.jit(jax.value_and_grad(loss, (0, 1), has_aux=True))(tokens, weights)

    for actual, expected in zip(jax.tree.leaves(evaluate(mapped)),
                                jax.tree.leaves(evaluate(reference)), strict=True):
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)

    return jax.make_jaxpr(mapped)(tokens, weights)


def test_broadcast_and_shared_constant():
    bias = jnp.arange(4.)
    x = jnp.arange(15.).reshape(5, 3)
    w = jnp.arange(36.).reshape(3, 3, 4)
    graph = assert_packed(lambda x, w: jnp.tanh(x @ w + bias), x, w)
    assert "ragged_dot_general" in str(graph)


def test_tied_projections_keep_the_experts_feature_shape():
    """Expose two matrix multiplies while the expert sees separate heads."""
    def expert(x, w):
        hidden = jnp.einsum("i,ihd->hd", x, w)
        return jnp.einsum("ihd,hd->i", w, jnp.tanh(hidden))

    tokens = jax.random.normal(jax.random.key(0), (5, 7))
    weights = jax.random.normal(jax.random.key(1), (3, 7, 2, 4))
    graph = assert_packed(expert, tokens, weights)
    projections = [eq for eq in graph.eqns if eq.primitive.name == "ragged_dot_general"]
    assert [eq.invars[1].aval.shape for eq in projections] == [(3, 7, 8), (3, 8, 7)]


def test_scan_with_conditional_and_checkpoint():
    def apply(x, w):
        def step(carry, item):
            y = jax.lax.cond(
                item[0] > 0,
                lambda t: t @ w,
                lambda t: jax.checkpoint(jnp.sin)(t) + w[0],
                item,
            )
            return carry + y, y

        return jax.lax.scan(step, jnp.zeros_like(x[0]), x)


    x = jax.random.normal(jax.random.key(0), (5, 4, 3))
    w = jax.random.normal(jax.random.key(1), (3, 3, 3))
    graph = assert_packed(apply, x, w)
    loop, = (eq for eq in graph.eqns if eq.primitive.name == "scan")
    body = loop.params["jaxpr"]
    dot, = (eq for eq in body.eqns if eq.primitive.name == "ragged_dot_general")
    assert dot.invars[1].aval.shape == w.shape
    assert all(v.aval.shape != (5, 3, 3) for eq in graph.eqns for v in eq.outvars)
    assert "remat2" in str(body)


def test_while_captures_different_operands():
    def repeat(limit, increment):
        return jax.lax.while_loop(lambda x: x < limit, lambda x: x + increment, 0)

    run = ragged_vmap(repeat, jnp.array([2, 1]), (Split(0), Group(0)))
    actual = jax.jit(run)(jnp.array([1, 5, 7, 100]), jnp.array([2, 3]))
    np.testing.assert_array_equal(actual, [2, 6, 9, 0])


def test_nonleading_axes_inside_jit():
    project = ragged_vmap(
        jax.jit(lambda x, w: x @ w), jnp.array([[2, 3], [1, 4]]),
        (Split(-1), Group(1)),
    )
    x = jnp.arange(30.).reshape(2, 3, 5)
    w = jnp.arange(24.).reshape(3, 2, 4)
    expected = jnp.stack([jnp.concatenate((row.T[:i] @ w[:, 0], row.T[i:] @ w[:, 1]))
                          for row, i in zip(x, [2, 1])])
    np.testing.assert_array_equal(project(x, w), expected)


@pytest.mark.parametrize("steps", [0, 3])
def test_scan_carry_propagates_across_steps(steps):
    def apply(x, w):
        def step(carry, item):
            a, b = carry
            return (b, item @ w), a + b
        initial = jnp.zeros(3)
        return jax.lax.scan(step, (initial, initial), x, reverse=True, unroll=2)

    x = jax.random.normal(jax.random.key(0), (5, steps, 3))
    w = jax.random.normal(jax.random.key(1), (3, 3, 3))
    assert_packed(apply, x, w)


def test_empty_group_result_depends_on_scan_carry():
    """A later scan step can read a carry whose final value is discarded."""
    def expert(x, weight):
        def step(carry, _):
            previous, current = carry
            return (current, current + 1), None

        (previous, _), _ = jax.lax.scan(step, (weight, weight), None, length=3)
        return x * previous, previous

    run = ragged_vmap(
        expert, jnp.array([2, 0, 1]),
        in_axes=(Split(0), Group(0)),
        out_axes=(Split(0), Group(0)),
    )
    x = jnp.array([1., 2., 3.])
    weights = jnp.array([2., 3., 5.])
    (tokens, groups), backward = jax.vjp(jax.jit(run), x, weights)
    np.testing.assert_array_equal(tokens, [4, 8, 21])
    np.testing.assert_array_equal(groups, [4, 5, 7])

    # The middle weight contributes once through the requested group result.
    _, dw = backward((jnp.ones_like(tokens), jnp.ones_like(groups)))
    np.testing.assert_array_equal(dw, [4, 1, 4])


def test_batched_projection_in_checkpointed_scan():
    """Each example has its own counts and uses the same two matrices."""
    def expert(x, weight):
        @jax.checkpoint
        def project(state, _):
            return state @ weight, None

        return jax.lax.scan(project, x, None, length=2)[0]

    counts = jnp.array([[[2, 0], [1, 1]], [[0, 2], [1, 1]]])
    assignments = jnp.array([[[0, 0], [0, 1]], [[1, 1], [0, 1]]])
    run = ragged_vmap(expert, counts, (Split(0), Group(0)))
    tokens = jnp.arange(24., dtype=jnp.float32).reshape(2, 2, 2, 3)
    weights = jnp.arange(18., dtype=jnp.float32).reshape(2, 3, 3)

    def reference(x, weights):
        selected = weights[assignments]
        return jnp.einsum("...i,...ij,...jk->...k", x, selected, selected)

    def evaluate(fn):
        y, backward = jax.vjp(jax.jit(fn), tokens, weights)
        return y, *backward(jnp.ones_like(y))

    for got, want in zip(evaluate(run), evaluate(reference), strict=True):
        np.testing.assert_array_equal(got, want)


def test_outer_vmap_shares_counts_across_checkpointed_scans():
    """Map different weights and biases over the same three packed tokens."""
    counts = jnp.array([1, 2])
    x = jnp.arange(6., dtype=jnp.float32).reshape(3, 2)
    weights = jnp.arange(16., dtype=jnp.float32).reshape(2, 2, 2, 2)
    biases = jnp.array([1., 2., 3.])

    def mapped(weights, bias):
        def expert(token, weight):
            @jax.checkpoint
            def step(state, _):
                return state @ weight + bias, None

            return jax.lax.scan(step, token, None, length=2)[0]

        return ragged_vmap(expert, counts, (Split(0), Group(0)))(x, weights)

    # The inner vmap varies only a captured bias. The outer one varies
    # the expert matrices. Neither vmap supplies a batch of counts.
    run = jax.vmap(jax.vmap(mapped, (None, 0)), (0, None))

    def reference(weights, biases):
        matrices = weights[:, jnp.array([0, 1, 1])]
        rows = jnp.einsum("ti,btij->btj", x, matrices)[:, None] + biases[:, None, None]
        return jnp.einsum("bsti,btij->bstj", rows, matrices) + biases[:, None, None]

    def evaluate(fn):
        y, backward = jax.vjp(jax.jit(fn), weights, biases)
        return y, *backward(jnp.ones_like(y))

    for got, want in zip(evaluate(run), evaluate(reference), strict=True):
        np.testing.assert_array_equal(got, want)


def test_per_example_gradients_through_checkpointed_projections():
    """Keep each example's weight gradient separate, including its empty expert."""
    tokens = jnp.arange(16., dtype=jnp.float32).reshape(2, 4, 2)
    weights = jnp.arange(12., dtype=jnp.float32).reshape(3, 2, 2)
    counts = jnp.array([[2, 0, 1], [0, 1, 2]])

    def expert(x, w):
        @jax.checkpoint
        def step(row, _):
            return row @ w, None

        return jax.lax.scan(step, x, None, length=2)[0]

    def loss(x, w, sizes):
        apply = ragged_vmap(expert, sizes, (Split(0), Group(0)))
        return jnp.sum(apply(x, w))

    # Differentiate before batching. Taking one gradient of the batched
    # loss would add the two examples' contributions to each weight.
    train = jax.value_and_grad(loss, (0, 1))
    actual = jax.jit(jax.vmap(train, (0, None, 0)))(tokens, weights, counts)

    def reference(x, w, groups):
        return jax.vmap(expert)(x[:3], w[groups]).sum()

    groups = jnp.array([[0, 0, 2], [1, 2, 2]])
    direct = jax.value_and_grad(reference, (0, 1))
    expected = jax.vmap(direct, (0, None, 0))(tokens, weights, groups)
    for got, want in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(got, want)


def test_casting_shared_expert_weights_does_not_copy_them_per_sender():
    """Keep the matrix operand independent of each sender's active groups."""
    def expert(x, weight):
        weight = weight.astype(x.dtype)
        weight = jax.lax.with_sharding_constraint(weight, jax.sharding.PartitionSpec())
        return x @ weight

    counts = jnp.array([[1, 2, 0], [0, 1, 1]])
    x = jnp.ones((2, 3, 4), dtype=jnp.bfloat16)
    weights = jnp.ones((3, 4, 8), dtype=jnp.float32)
    run = ragged_vmap(expert, counts, (Split(0), Group(0)))
    with jax.set_mesh(jax.sharding.Mesh(np.asarray(jax.devices()), ("data",))):
        graph = jax.make_jaxpr(run)(x, weights).jaxpr

    # A matrix-sized select reads and writes every weight for every sender.
    # The cast and sharding constraint alone should feed the projection.
    for eq in graph.eqns:
        for value in eq.outvars:
            assert value.aval.shape != (len(x), *weights.shape)
            if eq.primitive.name == "select_n":
                assert value.aval.shape != weights.shape


def test_shared_predicate_and_token_index_inside_scan():
    def apply(x, w, flag):
        def step(carry, item):
            y = jax.lax.cond(flag, lambda: item @ w, lambda: w[0])
            return carry + y + axis_index("rows"), y
        return jax.lax.scan(step, jnp.zeros(3), x)[0]

    run = ragged_vmap(apply, jnp.array([2, 1]), (Split(0), Group(0), None), axis_name="rows")
    x = jnp.ones((4, 2, 3))
    w = jnp.stack((jnp.eye(3), 2 * jnp.eye(3)))
    np.testing.assert_array_equal(jax.jit(run)(x, w, True), [[2]*3, [4]*3, [4]*3, [0]*3])
    np.testing.assert_array_equal(jax.jit(run)(x, w, False), [[2,0,0], [4,2,2], [4,0,0], [0]*3])


def test_nested_expert_with_scan():
    class Expert(nn.Module):
        @nn.compact
        def __call__(self, x):
            x = nn.gelu(nn.Dense(32)(x))
            x = x + nn.Dense(32)(nn.gelu(nn.Dense(64)(x)))
            x = nn.Conv(1, (3,), padding="SAME")(x[None, :, None])[0, :, 0]

            # Put each pair's maximum back at the original feature index.
            positions = 2 * jnp.arange(16) + jnp.argmax(x.reshape(-1, 2), axis=1)
            pooled = nn.max_pool(x[None, :, None], (2,), strides=(2,))
            x = jnp.zeros_like(x).at[positions].set(pooled[0, :, 0])

            # Scan features of one token. Only the stacked result escapes.
            def step(carry, item):
                y = jax.lax.cond(item[0] > 0, jnp.sin, jax.checkpoint(jnp.cos), item)
                return carry + y, carry + y

            _, rows = jax.lax.scan(step, jnp.zeros(8), x.reshape(4, 8))
            return nn.Dense(16)(rows.reshape(-1))

    expert = Expert()
    tokens = jax.random.normal(jax.random.key(0), (5, 16))
    keys = jax.random.split(jax.random.key(1), 3)
    weights = jax.vmap(expert.init, (0, None))(keys, tokens[0])
    graph = assert_packed(lambda x, w: expert.apply(w, x), tokens, weights)
    assert sum(eq.primitive.name == "ragged_dot_general" for eq in graph.eqns) == 4
