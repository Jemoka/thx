"""Check expert routing rewrites against the model's own implementation."""

from inspect import unwrap
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from theseus.model.flextape import FlexTape, slap
from theseus.model.flextape.flextapes import (
    routemoe_pack as pack,
    routemoe_combine as combine,
    routemoe_router as router,
    routemoe_single as single,
)
from theseus.model.flextape.visitor import Visitor
from theseus.model.moe.base import MoE
from theseus.model.moe.shared import SharedGatedMoE


def _check(
    fn: Any, rule: type[FlexTape], args: tuple[Array, ...], tol: float = 0
) -> None:
    """Require a real match and compare the outputs and reverse derivatives."""
    graph = jax.make_jaxpr(fn)(*args)
    assert Visitor(rule).visit(graph) is not graph
    actual = slap(fn, default=False, tapes=[rule])

    def evaluate(f: Any) -> tuple[Array, Any]:
        """Use unequal output gradients to expose swapped slots."""
        y, pullback = jax.vjp(jax.jit(f), *args)
        grad = jnp.linspace(-1, 1, y.size, dtype=y.dtype).reshape(y.shape)
        return y, pullback(grad)

    for a, b in zip(
        jax.tree.leaves(evaluate(fn)), jax.tree.leaves(evaluate(actual)), strict=True
    ):
        if a.dtype != jax.dtypes.float0:
            np.testing.assert_allclose(
                np.asarray(a, dtype=float),
                np.asarray(b, dtype=float),
                atol=tol,
                rtol=tol,
            )


@pytest.mark.parametrize(
    "rule",
    [
        pack.GatherTokens,
        pack.GatherTokenGradients,
        pack.ScatterThenGather,
        pack.SortPackedChoices,
        pack.CountBeforeSort,
        pack.FillUnusedSlots,
        pack.WriteUniqueSlots,
        pack.WriteBlockedSlots,
        pack.WriteScannedSlots,
        pack.ReadBlockedSlots,
        pack.ReadFirstArrivals,
    ],
)
def test_pack(rule: type[FlexTape]) -> None:
    """Repeated experts, partial blocks and capacity drops must preserve arrival order."""

    def original(x: Array, ids: Array) -> Array:
        """Call the real packing method with two slots per expert."""
        result: Array = unwrap(MoE._pack_assignments)(
            SimpleNamespace(num_experts=4), x, jnp.ones(ids.shape), ids, 2
        )[0]
        return result

    _check(
        original,
        rule,
        (
            jnp.arange(15, dtype=jnp.float32).reshape(5, 3),
            jnp.array([[2, 2], [0, 2], [1, 0], [0, 2], [1, 0]], jnp.int32),
        ),
        1e-6,
    )


@pytest.mark.parametrize(
    "rule",
    [
        combine.GatherExpertGradients,
        combine.SumExpertRows,
        combine.SumScannedRows,
        combine.SumBlockedRows,
        combine.SumPackedRows,
        combine.MaskExpertRows,
        combine.ContractExpertRows,
        combine.GatherBothWays,
        combine.RegatherExpertRows,
        combine.ExpertWeightGradients,
    ],
)
def test_combine(rule: type[FlexTape]) -> None:
    """Check output and weight gradients with duplicate choices and unused slots."""
    ids = jnp.array([[2, 2, 0, 0], [0, 1, 1, 1], [1, 1, 0, 0]], jnp.int32)
    out = jnp.arange(40, dtype=jnp.float32).reshape(4, 2, 5)
    w = jnp.linspace(0.1, 0.95, ids.size).reshape(ids.shape)
    _check(
        combine.GatherExpertGradients.match,
        rule,
        (out, w, ids),
        0 if rule is combine.GatherExpertGradients else 1e-5,
    )


@pytest.mark.parametrize(
    "rule",
    [
        router.ReuseTopScores,
        router.ReuseTopFourScores,
        router.ReplaySelectedScores,
        router.SparseScoreGradients,
        router.NormalizeSelectedScores,
        router.SparseProbabilityGradients,
        router.SparseFourProbabilityGradients,
    ],
)
def test_router(rule: type[router.ReuseTopScores]) -> None:
    """Check the ranking and derivative of the normalized weights."""
    model = SharedGatedMoE if issubclass(rule, router.NormalizeSelectedScores) else MoE

    def original(x: Array) -> Array:
        """Read the weights returned by the actual routing method."""
        result: Array = unwrap(model._select_experts)(
            SimpleNamespace(num_experts=10, k=rule.k), x
        )[0]
        return result

    _check(original, rule, (jnp.sin(jnp.arange(30)).reshape(3, 10),), 1e-6)


def test_single() -> None:
    """Exercise both passes of top-one selection and tied scores."""
    x = jnp.array([[0.0, 0.0, -1.0], [1.0, 2.0, 3.0]])
    for rule in (single.CountWinners, single.SelectOne, single.SingletonSoftmax):
        args = x[:, :1] if rule is single.SingletonSoftmax else x
        graph = jax.make_jaxpr(rule.match)(args)
        assert Visitor(rule).visit(graph) is not graph
        for a, b in zip(
            jax.tree.leaves(rule.match(args)),
            jax.tree.leaves(rule.run(args)),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("capacity", [1, 3, 6])
def test_gather_expert_gradients_bfloat16(capacity: int) -> None:
    """Preserve exact BF16 forward, expert gradients and FP32 weight gradients."""
    ids = jnp.array([[1, 1, 2, 1], [0, 0, 0, 1], [2, 2, 2, 1]], jnp.int32)
    out = (
        jnp.sin(jnp.arange(4 * capacity * 9))
        .astype(jnp.bfloat16)
        .reshape(4, capacity, 9)
    )
    w = jnp.cos(jnp.arange(ids.size)).reshape(ids.shape)
    _check(
        combine.GatherExpertGradients.match,
        combine.GatherExpertGradients,
        (out, w, ids),
    )
