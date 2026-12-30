"""Unused rows must contribute nothing when JAX sums parameter gradients."""

from functools import partial

import flax.linen as nn
import jax
from jax.experimental import checkify
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_moe_boundaries import apply_experts
from tests.test_moe_kernels import assert_local_projections, evaluate_moe, simulated_device
from theseus.model.axes import Axes
from theseus.model.flextape import slap, trace
from theseus.model.flextape.flextapes import LocalExperts
from theseus.model.moe.ragged_vmap import Group, Split, ragged_vmap


#### gradients of shared and grouped parameters ####


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_each_token_contributes_to_a_popular_experts_bias(dtype):
    """Sum one contribution per token, even past the last consecutive integer."""
    tokens = 4096
    counts = jnp.array([tokens, 0])
    add_bias = ragged_vmap(lambda x, b: x + b, counts, (Split(0), Group(0)))
    rows = jnp.zeros(tokens, dtype)
    bias = jnp.zeros(len(counts), dtype)

    output, backward = jax.vjp(jax.jit(add_bias), rows, bias)
    _, grad = backward(jnp.ones_like(output))
    assert output.dtype == grad.dtype == dtype
    np.testing.assert_array_equal(grad, [tokens, 0])


@pytest.mark.parametrize("axis", [Split(0), Group(0)])
@pytest.mark.parametrize("dtype, large", [(jnp.bfloat16, 256), (jnp.float16, 2048)])
def test_shared_scale_keeps_small_gradients(axis, dtype, large):
    """Sum contributions to a shared weight before rounding its gradient."""
    counts = jnp.ones(512, jnp.int32)
    values = jnp.ones((len(counts), 1), dtype)
    weight = jnp.array(1, dtype)
    scale = ragged_vmap(
        lambda x, w: (x * w, w), counts, (axis, None), (axis, axis)
    )

    # At this magnitude adding one rounds back to the same number.
    # The positive and negative terms should cancel and leave the one.
    dy = jnp.zeros_like(values).at[jnp.array([0, 128, 256]), 0].set(
        jnp.array([large, 1, -large], dtype)
    )
    (scaled, copies), backward = jax.vjp(jax.jit(scale), values, weight)
    dx, dw = backward((dy, dy[:, 0]))
    assert scaled.dtype == copies.dtype == dx.dtype == dw.dtype == dtype
    np.testing.assert_array_equal(dx, dy)
    # One contribution comes from multiplying by w. Returning w in every
    # row contributes a second one.
    np.testing.assert_array_equal(dw, 2)


def test_shared_scale_with_padded_and_empty_examples():
    """Discard the derivative of sqrt(0) before summing over tokens."""
    sizes = jnp.array([[1, 1], [0, 0]])
    rows = jnp.array([[4., 16., 0.], [0., 0., 0.]])
    run = ragged_vmap(lambda x, scale: jnp.sqrt(x * scale), sizes, (Split(0), None))

    y, backward = jax.vjp(jax.jit(run), rows, 1.)
    dx, dscale = backward(jnp.ones_like(y))
    np.testing.assert_array_equal(y, [[2, 4, 0], [0, 0, 0]])
    np.testing.assert_array_equal(dx, [[.25, .125, 0], [0, 0, 0]])
    assert dscale == 3


@pytest.mark.parametrize("expert", [
    pytest.param(lambda x, w: jnp.sqrt(x @ w), id="singular-derivative"),
    pytest.param(lambda x, w: jnp.log(x) @ w, id="infinite-input"),
])
def test_shared_matrix_matches_unpadded_projection(expert):
    """A padded row may reach the dot with a nonfinite input or gradient."""
    rows = jnp.array([[1., 4.], [9., 16.], [0., 0.]])
    weights = jnp.eye(2)
    run = ragged_vmap(expert, jnp.array([2]), (Split(0), None))

    def reference(x, w):
        actual = jax.vmap(expert, in_axes=(0, None))(x[:2], w)
        return jnp.pad(actual, ((0, 1), (0, 0)))

    def evaluate(fn):
        args = rows, weights
        y, backward = jax.vjp(fn, *args)
        _, tangent = jax.jvp(fn, args, jax.tree.map(jnp.ones_like, args))
        return y, tangent, *backward(jnp.ones_like(y))

    for got, want in zip(evaluate(jax.jit(run)), evaluate(reference), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-6, equal_nan=False)


def test_empty_expert_contributes_only_to_its_group_output():
    """The empty expert's weight affects its own output but no token's output."""
    def expert(x, w, scale):
        # Logging the scale should not differentiate sqrt(0) for an
        # empty expert. Its own weight still contributes to the statistic.
        root = jnp.sqrt(w * scale)
        return x * root, w + 1 + jax.lax.stop_gradient(root)

    run = ragged_vmap(
        expert, jnp.array([1, 0, 1]),
        in_axes=(Split(0), Group(0), None),
        out_axes=(Split(0), Group(0)),
    )
    weights = jnp.array([1., 0., 4.])
    (rows, groups), backward = jax.vjp(jax.jit(run), jnp.array([4., 8.]), weights, 1.)
    dx, dw, dscale = backward((jnp.ones_like(rows), jnp.ones_like(groups)))
    np.testing.assert_array_equal(rows, [4, 16])
    np.testing.assert_array_equal(groups, [3, 1, 7])
    np.testing.assert_array_equal(dx, [1, 2])
    np.testing.assert_array_equal(dw, [3, 1, 3])
    assert dscale == 10


def test_empty_expert_weights_cannot_change_another_projection():
    """A dense lowering can otherwise multiply an unused log(0) by zero."""
    run = ragged_vmap(
        lambda x, w: x @ jnp.log(w), jnp.array([1, 0, 1]), (Split(0), Group(0))
    )
    rows = jnp.array([[4.], [8.], [0.]])
    weights = jnp.array([[[1.]], [[0.]], [[2.]]])
    y, backward = jax.vjp(jax.jit(run), rows, weights)
    dx, dw = backward(jnp.ones_like(y))
    np.testing.assert_allclose(y[:, 0], [0, 8 * np.log(2), 0])
    np.testing.assert_allclose(dx[:, 0], [0, np.log(2), 0])
    np.testing.assert_array_equal(dw[:, 0, 0], [4, 0, 4])


def test_shared_parameter_with_no_tokens():
    """An empty map has zero gradient even when the shared calculation is singular."""
    run = ragged_vmap(lambda x, s: x * jnp.sqrt(s), jnp.array([0]), (Split(0), None))
    y, backward = jax.vjp(jax.jit(run), jnp.ones(2), 0.)
    dx, ds = backward(jnp.ones_like(y))
    np.testing.assert_array_equal(y, [0, 0])
    np.testing.assert_array_equal(dx, [0, 0])
    assert ds == 0


def test_valid_zero_keeps_its_singular_derivative():
    """Only the second zero is padding. Preserve JAX's derivative at the first."""
    run = ragged_vmap(lambda x, s: jnp.sqrt(x * s), jnp.array([1]), (Split(0), None))
    y, backward = jax.vjp(jax.jit(run), jnp.zeros(2), 1.)
    dx, ds = backward(jnp.ones_like(y))
    np.testing.assert_array_equal(dx, [np.inf, 0])
    assert jnp.isnan(ds)


#### inactive branches and loops ####


def test_inactive_branch_contributes_no_gradient():
    """Expert zero receives a token but never uses the square root branch."""
    def expert(x, w, scale):
        return jax.lax.cond(x > 0, lambda: jnp.sqrt(w * scale), lambda: -x)

    run = ragged_vmap(expert, jnp.array([1, 0, 1]), (Split(0), Group(0), None))
    weights = jnp.array([0., 0., 4.])
    y, backward = jax.vjp(jax.jit(run), jnp.array([-1., 1., 0.]), weights, 1.)
    dx, dw, dscale = backward(jnp.ones_like(y))
    np.testing.assert_array_equal(y, [1, 2, 0])
    np.testing.assert_array_equal(dx, [-1, 0, 0])
    np.testing.assert_array_equal(dw, [0, 0, .25])
    assert dscale == 1


def test_grouped_projection_skips_inactive_branch_rows():
    """Negating the second token should contribute zero to the weight gradient."""
    def expert(x, w):
        return jax.lax.cond(x[0] > 0, lambda: jnp.sqrt(x) @ w, lambda: -x)

    run = ragged_vmap(expert, jnp.array([2]), (Split(0), Group(0)))
    rows = jnp.array([[4.], [-1.], [0.]])
    y, backward = jax.vjp(jax.jit(run), rows, jnp.ones((1, 1, 1)))
    dx, dw = backward(jnp.ones_like(y))
    np.testing.assert_array_equal(y[:, 0], [2, 1, 0])
    np.testing.assert_array_equal(dx[:, 0], [.25, -1, 0])
    np.testing.assert_array_equal(dw, [[[2]]])


@pytest.mark.parametrize("axis, sizes, start", [
    pytest.param(Group(0), [1, 0, 1], [1, 0, 1], id="empty-expert"),
    pytest.param(None, [0], 0, id="empty-map"),
])
def test_unused_inputs_cannot_keep_a_while_loop_running(axis, sizes, start):
    """Every real token is done before the loop starts."""
    def expert(x, start):
        def advance(state):
            step, _ = state
            return step + 1, 1.0 / step

        _, value = jax.lax.while_loop(lambda state: state[0] < 1, advance, (start, 1.))
        return value * x

    # Only unused entries start at zero. If they enter the loop, the first
    # and only iteration raises a division error even if its result is discarded.
    run = ragged_vmap(expert, jnp.array(sizes), (Split(0), axis))
    checked = checkify.checkify(run, errors=checkify.div_checks)
    error, y = jax.jit(checked)(jnp.ones(2), jnp.array(start))
    error.throw()
    np.testing.assert_array_equal(y, [1, 1] if sum(sizes) else [0, 0])


#### local expert fusion ####


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert ranks")
@pytest.mark.parametrize("simulated_device", ["h100"], indirect=True)
def test_local_expert_padding_preserves_shared_gradient(simulated_device):
    """Dispatch introduces unused rows even when every input token is real."""
    def expert(x, up, down, scale):
        hidden = (x @ up).astype(jnp.float32)
        return jnp.sqrt(hidden * scale).astype(x.dtype) @ down

    def routed(params, x, ids):
        up, down, scale, scores = params
        keep = jnp.ones(x.shape[:2], dtype=bool)
        return apply_experts(
            expert, x, ids, scores, keep, (up, down, scale),
            (Split(0), Group(0), Group(0), None),
        )

    def reference(params, x, ids):
        up, down, scale, scores = params
        # Run all four experts to get [sender, token, expert, feature].
        answers = jax.vmap(expert, in_axes=(None, 0, 0, None), out_axes=2)(
            x, up, down, scale
        )
        # Select the pair requested by each token.
        selected = jnp.take_along_axis(answers, ids[..., None], axis=2)
        return (selected * scores[..., None].astype(x.dtype)).sum(axis=2)

    # Each token visits one expert on each device. All experts receive tokens.
    ids = jnp.tile(jnp.array([[0, 2], [1, 3]], dtype=jnp.int32), (2, 32, 1))
    scores = jnp.full(ids.shape, .5, dtype=jnp.float32)
    x = jnp.ones((*ids.shape[:2], 128), dtype=jnp.bfloat16)
    weights = jnp.stack([jnp.eye(128, dtype=x.dtype)] * 4)
    params = weights, weights, jnp.array(1.), scores
    args = params, x, jnp.ones_like(x), ids

    expected = jax.jit(partial(evaluate_moe, reference))(*args)
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:2]), ("owners",))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        graph, _ = trace(routed, params, x, ids, default=False, tapes=[LocalExperts])
        assert_local_projections(graph)
        fused = slap(routed, default=False, tapes=[LocalExperts])
        actual = jax.jit(partial(evaluate_moe, fused))(*args)
    jax.tree.map(np.testing.assert_array_equal, actual, expected)
