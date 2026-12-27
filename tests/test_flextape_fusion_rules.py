"""Exercise the sparse training rules with masks, gradients and dense fallbacks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from theseus.model.flextape import FlexTape, slap
from theseus.model.flextape.visitor import Visitor
from theseus.model.flextape.flextapes import (
    fusion_diffusion as diffusion,
    fusion_experts as experts,
    fusion_final as final,
    fusion_policy as policy,
    fusion_rows as rows,
    fusion_scores as scores,
)
from theseus.model.flextape.flextapes.fusion_gather import MaskedGather


def _check(rule: type[FlexTape], *args: Array) -> None:
    """Require a real rewrite and compare every floating input's derivative."""
    graph = jax.make_jaxpr(rule.match)(*args)
    assert Visitor(rule).visit(graph) is not graph
    indices = tuple(
        i for i, x in enumerate(args) if jnp.issubdtype(x.dtype, jnp.floating)
    )

    def evaluate(fn):
        """Use unequal upstream gradients to catch permutations of the labels."""

        def loss(*inputs):
            """Weight each score independently and use a fractional scalar multiplier."""
            value = fn(*inputs)
            factors = jnp.linspace(-0.125, 1.25, value.size).reshape(value.shape)
            return (value * factors).sum(), value

        return jax.jit(jax.value_and_grad(loss, indices, has_aux=True))(*args)

    expected = evaluate(rule.match)
    actual = evaluate(slap(rule.match, default=False, tapes=[rule]))
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(a, b, atol=3e-6, rtol=2e-5)


@pytest.fixture
def batch() -> tuple[Array, Array, Array]:
    """Use two sequences with noncontiguous labels and different starting offsets."""
    x = jnp.sin(jnp.arange(48, dtype=jnp.float32)).reshape(2, 8, 3)
    w = jnp.cos(jnp.arange(21, dtype=x.dtype)).reshape(7, 3)
    y = jnp.array([[-1, 0, -1, 3, -1, -1, -1, -1], [-1, -1, -1, -1, 2, -1, 4, 1]])
    return x, w, y


@pytest.mark.parametrize(
    "rule",
    [
        MaskedGather,
        scores.SelectFirst,
        scores.SelectFirstMasked,
        scores.RecomputeSelected,
        scores.SaveExponentials,
        scores.ReplayScores,
        scores.WeightedChange,
        scores.GlobalMaximum,
        scores.LocalMaximum,
        scores.ReplayLocal,
        scores.OnlineScores,
    ],
)
def test_selected_probability(rule: type[FlexTape]) -> None:
    """Normalize across two blocks and include valid negative class indices."""
    values = jnp.sin(jnp.arange(8192, dtype=jnp.float32)).reshape(2, 2, 2048)
    _check(rule, values, jnp.array([[0, 1024], [-1, -2048]]))


def test_masked_gather_jvp() -> None:
    """Preserve the forward derivative for narrow labels and invalid indices."""
    values = (
        jnp.sin(jnp.arange(1200, dtype=jnp.float32))
        .reshape(4, 300)
        .astype(jnp.bfloat16)
    )
    labels = jnp.array([0, -1, -128, 127], jnp.int8)
    change = jnp.cos(values)
    for ids in (labels, jnp.array([0, -300, 300, -301])):
        expected = jax.jvp(lambda s: MaskedGather.match(s, ids), (values,), (change,))
        actual = jax.jvp(lambda s: MaskedGather.run(s, ids), (values,), (change,))
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "rule",
    [
        rows.SelectedRows,
        rows.EarlyRows,
        rows.OrderedRows,
        rows.ReplayRows,
        rows.RankedRows,
        rows.ReplayRankedRows,
        rows.SequenceRows,
        rows.WindowRows,
        rows.TopRows,
        rows.SuffixRows,
        rows.BlockRows,
    ],
)
def test_selected_training_rows(
    rule: type[FlexTape], batch: tuple[Array, Array, Array]
) -> None:
    """Keep ignored positions out of the mean, including whole blocks."""
    x, w, y = batch
    if rule is rows.BlockRows:
        x = jnp.tile(x, (1, 8, 1))
        y = jnp.pad(y, ((0, 0), (0, 56)), constant_values=-1)
    _check(rule, x, w, y)


@pytest.mark.parametrize(
    "rule", [rows.OrderedRows, rows.EarlyRows, rows.WindowRows, rows.BlockRows]
)
def test_empty_and_dense_rows(
    rule: type[FlexTape], batch: tuple[Array, Array, Array]
) -> None:
    """Check both branches with a single executable and a changing label count."""
    x, w, y = batch
    step = jax.jit(jax.value_and_grad(slap(rule.match, default=False, tapes=[rule]), (0, 1)))
    for labels in (jnp.full_like(y, -1), jnp.maximum(y, 0), y.at[0, 7].set(3)):
        expected = jax.value_and_grad(rule.match, (0, 1))(x, w, labels)
        actual = step(x, w, labels)
        for a, b in zip(
            jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
        ):
            np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize(
    "rule",
    [
        diffusion.MaskedRows,
        diffusion.EarlyMaskedRows,
        diffusion.EarlyMaskedGather,
        diffusion.EarlyMaskedReplay,
        diffusion.ReplaySequenceNoise,
        diffusion.ShortSequenceNoise,
        diffusion.ReplayShortNoise,
    ],
)
def test_noise_levels(rule: type[FlexTape], batch: tuple[Array, Array, Array]) -> None:
    """Differentiate each noise level, preserving the original padding count."""
    x, w, y = batch
    levels = jnp.array([[0.18], [0.42]])
    padding = jnp.ones_like(y, jnp.bool_).at[0, 7].set(False)
    _check(rule, x, w, y, levels, padding)


@pytest.mark.parametrize(
    "rule",
    [
        policy.ActionRows,
        policy.SelectActions,
        policy.ReplayActions,
        policy.SumActions,
        policy.StableSumActions,
    ],
)
def test_clipped_policy(
    rule: type[FlexTape], batch: tuple[Array, Array, Array]
) -> None:
    """Check the reference gradient remains zero and clipping uses the same rewards."""
    x, w, y = batch
    old = jnp.full(y.shape, -2.0)
    reward = x[..., 0]
    _check(rule, x, w, x[::-1], w[::-1], old, reward, jnp.maximum(0, y), y != -1)


@pytest.mark.parametrize(
    "rule",
    [
        final.GPTRows,
        final.EarlyGPTRows,
        final.GPTOnly,
        final.EarlyGPTOnly,
        final.ReplayGPTRows,
        final.EarlyReplayGPTRows,
    ],
)
def test_gpt_last_layer(
    rule: type[FlexTape], batch: tuple[Array, Array, Array]
) -> None:
    """Use a nonstandard intermediate width and distinct biases."""
    x, w, y = batch
    up = w[:5].T
    a = jnp.ones(3)
    _check(rule, x, a, w[1], up, up[1], up.T, w[2], a, w[3], w, y)


@pytest.mark.parametrize(
    "rule",
    [
        experts.GatedRows,
        experts.JoinedGatedRows,
        experts.ReplayGatedRows,
        experts.JoinedReplayRows,
        experts.ReplayGatedHead,
    ],
)
def test_gated_last_layer(
    rule: type[FlexTape], batch: tuple[Array, Array, Array]
) -> None:
    """Select the residual and gate inputs together before the final projection."""
    x, w, y = batch
    scale = jnp.ones(3)
    _check(rule, x, scale, w[:5].T, w[2:].T, w[:5], scale, w, y)


@pytest.mark.parametrize(
    "rule",
    [
        experts.SharedRows,
        experts.ReplaySharedGate,
        experts.ReplaySharedScale,
        experts.ReplaySharedBoth,
    ],
)
def test_shared_last_layer(
    rule: type[FlexTape], batch: tuple[Array, Array, Array]
) -> None:
    """Check separate gradients for residual, routed output and shared input."""
    x, w, y = batch
    _check(
        rule,
        x,
        x[::-1],
        x[:, ::-1],
        w[:2].T,
        w[2:4].T,
        w[:2],
        w[3:4].T,
        jnp.ones(3),
        w,
        y,
    )


def test_gather_preserves_cross_entropy(batch: tuple[Array, Array, Array]) -> None:
    """Replace only the direct gather and leave the tiled loss unchanged."""
    from theseus.model.flextape.flextapes.unembed import ChunkedUnembed
    from theseus.model.loss import cross_entropy

    x, w, y = batch
    logits = (x @ w.T).astype(jnp.bfloat16)
    original = jax.make_jaxpr(cross_entropy)(logits, y)
    assert Visitor(MaskedGather).visit(original) is not original
    direct = jax.jit(jax.value_and_grad(cross_entropy))
    rewritten = jax.jit(jax.value_and_grad(slap(cross_entropy, default=False, tapes=[MaskedGather])))
    for a, b in zip(direct(logits, y), rewritten(logits, y), strict=True):
        np.testing.assert_array_equal(a, b)
    dense = jax.make_jaxpr(rows.SelectedRows.match)(x, w, y)
    tiled = Visitor(ChunkedUnembed).visit(dense)
    assert tiled is not dense
    assert Visitor(MaskedGather).visit(tiled) is tiled


def test_gather_requires_one_class_per_token() -> None:
    """Keep multi-class and broadcast gathers out of the single-index rule."""

    def selected(x: Array, classes: Array) -> Array:
        """Read one or more class probabilities from each row."""
        return jnp.take_along_axis(jax.nn.log_softmax(x), classes[..., None], axis=-1)

    scores = jnp.ones((3, 7))
    broadcast = jax.make_jaxpr(selected)(scores, jnp.zeros(1, dtype=jnp.int32))
    assert Visitor(MaskedGather).visit(broadcast) is broadcast
    multi = jax.make_jaxpr(
        lambda x, y: jnp.take_along_axis(jax.nn.log_softmax(x), y, axis=-1)
    )(scores, jnp.zeros((3, 2), jnp.int32))
    assert Visitor(MaskedGather).visit(multi) is multi


def test_sparse_rows_preserve_mesh() -> None:
    """Do not gather labeled rows across replicas or model shards."""
    mesh = jax.sharding.AbstractMesh(
        (2, 2), ("batch", "model"), axis_types=(jax.sharding.AxisType.Auto,) * 2
    )
    args = (
        jax.ShapeDtypeStruct((4, 8, 3), jnp.float32),
        jax.ShapeDtypeStruct((6, 3), jnp.float32),
        jax.ShapeDtypeStruct((4, 8), jnp.int32),
    )
    with jax.sharding.use_abstract_mesh(mesh):
        graph = jax.make_jaxpr(rows.SelectedRows.match)(*args)
        assert Visitor(rows.SelectedRows).visit(graph) is graph
