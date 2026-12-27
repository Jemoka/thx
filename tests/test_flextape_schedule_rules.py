"""Check projection schedules with independent gradients for each output."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import FlexTape, slap
from theseus.model.flextape.flextapes.schedule_affine import (
    ScaleFromWeight,
    ShiftFromBias,
)
from theseus.model.flextape.flextapes.schedule_parallel import (
    JoinAllProducts,
    JoinForwardAndInputs,
    JoinInputGradients,
    JoinInputsAndWeights,
)
from theseus.model.flextape.flextapes.schedule_prefix import (
    ShareMLP,
    ShareNormalization,
    ShareProjection,
    ShareSecondNormalization,
)
from theseus.model.flextape.flextapes.schedule_vocabulary import (
    DelayProducts,
    JoinChunks,
    ScaleFeatures,
    ScaleScores,
    UnrollChunks,
)
from theseus.model.unembed import NUM_TOKENS_PER_PROJECTION_CHUNK


def _rows(*shape: int) -> jax.Array:
    """Produce reproducible, signed test inputs."""
    return jnp.asarray(
        np.random.default_rng(sum(shape)).normal(size=shape), jnp.float32
    )


def _check(rule: type[FlexTape], *args: jax.Array) -> None:
    """Compare outputs and pullbacks with different gradients on each branch."""
    expected, original = jax.vjp(rule.match, *args)
    actual, replaced = jax.vjp(rule.run, *args)
    seeds = jax.tree.unflatten(
        jax.tree.structure(expected),
        [_rows(*v.shape) * (i + 1) for i, v in enumerate(jax.tree.leaves(expected))],
    )
    for a, b in zip(
        jax.tree.leaves((expected, original(seeds))),
        jax.tree.leaves((actual, replaced(seeds))),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize(
    "rule",
    [JoinInputGradients, JoinForwardAndInputs, JoinInputsAndWeights, JoinAllProducts],
)
def test_shared_weight(rule: type[FlexTape]) -> None:
    """Accumulate the contributions of unequal branches into the same matrix."""
    x = _rows(2, 3, 5)
    _check(rule, x, x + 0.5, _rows(5, 7))
    _check(rule, x[0, 0], x[0, 0] + 0.5, _rows(5, 7))


@pytest.mark.parametrize("rule", [ShiftFromBias, ScaleFromWeight])
def test_affine(rule: type[FlexTape]) -> None:
    """Exercise a nonzero shift and a rectangular projection."""
    _check(rule, _rows(2, 3, 5), _rows(5), _rows(5) + 0.4, _rows(5, 7), _rows(7))


def test_identical_branches() -> None:
    """Check every operation in the shared branch with independent output gradients."""
    x = _rows(2, 3, 5)
    _check(ShareNormalization, x)
    _check(ShareMLP, x, _rows(5, 7), _rows(7, 5))
    _check(ShareSecondNormalization, x)
    _check(ShareProjection, x, _rows(5, 7))


@pytest.mark.parametrize(
    "rule", [DelayProducts, ScaleFeatures, ScaleScores, JoinChunks, UnrollChunks]
)
def test_vocabulary(rule: type[DelayProducts]) -> None:
    """Keep both output gradients, including a non-unit loss scale and skipped labels."""
    n = NUM_TOKENS_PER_PROJECTION_CHUNK // 2 + 3 if rule.multiple_chunks else 5
    x, w = _rows(2, n, 3), _rows(7, 3)
    t = (jnp.arange(2 * n).reshape(2, n) % 8) - 1
    for scores, loss in ((True, True), (True, False), (False, True)):

        def objective(project: Any, a: jax.Array, b: jax.Array) -> jax.Array:
            """Select which returned arrays contribute to the gradient."""
            z, l = project(a, b, t)
            return (z.sum() if scores else 0.0) + (l / 3 if loss else 0.0)

        evaluate = jax.value_and_grad(objective, argnums=(1, 2))
        for a, b in zip(
            jax.tree.leaves(evaluate(rule.match, x, w)),
            jax.tree.leaves(evaluate(rule.run, x, w)),
            strict=True,
        ):
            np.testing.assert_allclose(a, b, atol=2e-5, rtol=2e-5)


def test_different_matrices() -> None:
    """Do not combine equal shapes with different weights."""

    def separate(x: jax.Array, y: jax.Array, u: jax.Array, v: jax.Array) -> Any:
        """Use distinct weights in each branch."""
        return x @ u, y @ v

    x, w = _rows(3, 5), _rows(5, 7)
    args = x, -x, w, w + 1
    actual = jax.jit(slap(separate, default=False, tapes=[JoinAllProducts]))(*args)
    np.testing.assert_allclose(actual, separate(*args))


def test_scalar_in_normalization_search() -> None:
    """A scalar loss has no feature axis to normalize."""
    loss = jax.jit(slap(jnp.square, default=False, tapes=[ShareNormalization, ShareSecondNormalization]))
    np.testing.assert_equal(float(loss(jnp.asarray(3.0))), 9.0)
