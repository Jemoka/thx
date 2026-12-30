"""Check fixed-slot routing rules and the independent dropless projections."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from tests.test_moe_boundaries import apply_experts
from tests.test_moe_kernels import assert_moe_close, evaluate_moe, simulated_device
from theseus.model.flextape import FlexTape, slap, trace
from theseus.model.flextape.flextapes import (
    PermutedMatmul,
    RestoredMatmul,
    routemoe_pack as pack,
    routemoe_combine as combine,
    routemoe_router as router,
    routemoe_single as single,
)
from theseus.model.flextape.visitor import Visitor
from theseus.model.moe.ragged_vmap import Group, Split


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

    tokens = jnp.arange(15, dtype=jnp.float32).reshape(5, 3)
    ids = jnp.array([[2, 2], [0, 2], [1, 0], [0, 2], [1, 0]], jnp.int32)
    buffer = jnp.zeros((4, 2, 3), tokens.dtype)
    # Expert 2 gets two copies of token 0. Neither slot is free for token 1.
    expected = jnp.stack([
        tokens[[1, 2], :],
        tokens[[2, 4], :],
        tokens[[0, 0], :],
        buffer[3],
    ])
    np.testing.assert_array_equal(pack.GatherTokens.match(tokens, ids, buffer), expected)
    _check(pack.GatherTokens.match, rule, (tokens, ids, buffer), 1e-6)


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
    def original(x: Array) -> Array:
        """Rank probabilities or gather the highest logits before normalizing."""
        if issubclass(rule, router.NormalizeSelectedScores):
            probabilities = jax.nn.softmax(x, axis=-1)
            best, _ = jax.lax.top_k(probabilities, rule.k)
            return best / best.sum(-1, keepdims=True)
        _, ids = jax.lax.top_k(x, rule.k)
        selected = jnp.take_along_axis(x, ids, axis=-1)
        return jax.nn.softmax(selected, axis=-1)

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


@pytest.mark.parametrize("simulated_device", ["h100"], indirect=True)
def test_dropless_final_token(simulated_device):
    """A busy expert still answers the last token, including in the backward pass."""
    # The first two tokens choose expert 0 twice. The last token must
    # still receive answers from both experts 0 and 1.
    ids = jnp.array([[[0, 0], [0, 0], [0, 1]]], jnp.int32)
    scores = jnp.array([[[0.5, 0.5], [0.5, 0.5], [0.25, 0.75]]])
    x = jnp.arange(12, dtype=jnp.bfloat16).reshape(1, 3, 4) / 8
    gate = jnp.ones((4, 4, 3), x.dtype) / 4
    up = jnp.arange(48, dtype=x.dtype).reshape(4, 4, 3) / 32
    down = up.swapaxes(1, 2)
    params = gate, up, down, scores

    def expert(token, gate, up, down):
        return (jax.nn.silu(token @ gate) * (token @ up)) @ down

    def route(params, tokens, ids):
        """Run all choices and keep the final token, as in prompt prefill."""
        gate, up, down, scores = params
        axes = (Split(0), Group(0), Group(0), Group(0))
        answers = apply_experts(expert, tokens, ids, scores, None, (gate, up, down), axes)
        return answers[:, -1:, :]

    def reference(params, tokens):
        """Compute just the last token's two answers without sorting."""
        gate, up, down, scores = params
        last = tokens[:, -1:, :]
        first = expert(last, gate[0], up[0], down[0])
        second = expert(last, gate[1], up[1], down[1])
        weights = scores[:, -1:, :].astype(last.dtype)
        return first * weights[..., :1] + second * weights[..., 1:]

    graph, _ = trace(
        route, params, x, ids, default=False, tapes=[PermutedMatmul, RestoredMatmul]
    )
    # The two input projections and the output projection fuse independently.
    names = [eq.primitive.name for eq in graph.eqns]
    assert names.count("custom_vjp_call") == 3
    assert "ragged_dot_general" not in names
    dy = jnp.ones_like(x[:, -1:, :])
    expected = evaluate_moe(reference, params, x, dy)
    actual = jax.jit(partial(evaluate_moe, slap(route)))(params, x, dy, ids)
    assert_moe_close(expected, actual)
