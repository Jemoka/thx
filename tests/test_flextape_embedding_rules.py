"""Exercise token and position rewrites through the FlexTape visitor."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.flextape import slap, trace
from theseus.model.flextape.flextapes import embedding, embedding_hot, embedding_sorted
from theseus.model.flextape.flextapes import embedding_positions as positions


def _rules(*modules):
    """Collect the embedding rules defined in each tested module."""
    return [
        rule for module in modules for rule in vars(module).values()
        if isinstance(rule, type) and rule.__module__ == module.__name__
        and issubclass(rule, embedding.WideEmbedding)
    ]


def _check(fn, rules, table, ids):
    """Compare forward and reverse under nonuniform integer-valued cotangents."""
    wrapped = slap(fn, default=False, tapes=rules)
    expected, original = jax.vjp(jax.jit(fn), table, ids)
    actual, rewritten = jax.vjp(jax.jit(wrapped), table, ids)
    grad = (jnp.arange(actual.size) % 7 - 3).reshape(actual.shape).astype(table.dtype)
    np.testing.assert_array_equal(expected, actual)
    np.testing.assert_array_equal(original(grad)[0], rewritten(grad)[0])


@pytest.mark.parametrize("rule", _rules(embedding, embedding_hot, embedding_sorted))
def test_embedding_rows(rule):
    """Include repeats, a partial final window and invalid row numbers."""
    table = jnp.arange(117, dtype=jnp.float32).reshape(39, 3)
    ids = jnp.array([[0, -1, -39, 1, 1, 1, 1], [1, 1, -40, 39, 38, 1, 4]])
    fn = lambda w, i: jnp.take(w, i, axis=0)
    program, _ = trace(fn, table, ids, default=False, tapes=[rule])
    assert [eq.primitive.name for eq in program.jaxpr.eqns] == ["custom_vjp_call"]
    _check(fn, [rule], table, ids)


@pytest.mark.parametrize("rule", _rules(positions))
def test_position_rows(rule):
    """Compare full, left-padded, fully padded and interrupted sequences."""
    table = jnp.arange(27, dtype=jnp.bfloat16).reshape(9, 3)
    mask = jnp.array([[0, 0, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]], dtype=bool)
    for valid in (mask, mask.at[1, 2].set(False), jnp.ones_like(mask)):
        _check(positions.LearnedPositions.match, [rule], table, valid)


def test_positions_before_tokens():
    """Replace the full position expression before the remaining token lookup."""
    def learned(w, p, ids, mask):
        """Combine token and learned position vectors."""
        return jnp.take(w, ids, axis=0) + positions.LearnedPositions.match(p, mask)

    ids = jnp.array([[0, 0, 2, 1], [1, 2, 3, 2]])
    mask = ids != 0
    word = jnp.ones((10, 5))
    pos = jnp.ones((4, 5))
    program, _ = trace(learned, word, pos, ids, mask, default=False, tapes=[embedding_hot.PadEmbedding])
    assert sum(eq.primitive.name == "custom_vjp_call" for eq in program.jaxpr.eqns) == 1
    rules = [embedding_hot.PadEmbedding, positions.PaddedPositions]
    program, _ = trace(learned, word, pos, ids, mask, default=False, tapes=rules)
    assert sum(eq.primitive.name == "custom_vjp_call" for eq in program.jaxpr.eqns) == 2


@pytest.mark.parametrize("rule", [embedding_hot.ShortEmbedding, embedding_hot.AdaptiveEmbedding, embedding_sorted.PackedEmbedding])
def test_single_row_table(rule):
    """Exercise the dense mask path on a one-row vocabulary."""
    _check(embedding.WideEmbedding.match, [rule], jnp.ones((1, 4)), jnp.zeros(37, dtype=jnp.int32))
