"""Check projection tiles at the end of a partially filled expert buffer."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_moe_kernels import simulated_device
from theseus.base.chip import SUPPORTED_CHIPS
from theseus.model.moe import utils
from theseus.model.moe.kernels import PermuteProject, ProjectCombine, RaggedDot
from theseus.model.utils import base


@pytest.mark.parametrize("target", ["b100", "b200"])
def test_blackwell_projection_without_local_gpu(monkeypatch, target):
    """Trace a full Blackwell tile and its transpose on a CPU compiler host."""
    monkeypatch.setattr(base, "current_chip", lambda: SUPPORTED_CHIPS[target])
    # A compiler host knows the target chip but has no GPU core count of its own.
    monkeypatch.setattr(jax, "local_devices", lambda: [object()])
    rows = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    weights = jax.ShapeDtypeStruct((2, 256, 256), jnp.bfloat16)
    counts = jax.ShapeDtypeStruct((2,), jnp.int32)

    def project(x, w, sizes, grad):
        y, backward = jax.vjp(lambda x, w: RaggedDot()(x, w, sizes), x, w)
        return y, backward(grad)

    graph = jax.make_jaxpr(project)(rows, weights, counts, rows)
    kernels = [eq.params["name"] for eq in graph.eqns if eq.primitive.name == "pallas_call"]
    assert kernels.count("ragged_dot") == 2
    assert kernels.count("ragged_weight_gradient") == 1


def test_partial_block_keeps_the_full_precision_sum(monkeypatch):
    """Round once after all blocks, including the last partial block."""
    # Use two rows per block so the small contribution between 256 and
    # -256 would disappear if each block rounded its sum to BF16.
    monkeypatch.setattr(utils, "VALUES_PER_SCATTER", 2)
    destinations = jnp.array([0, 1, 0, 1, 0, 1, 2])
    rows = jnp.array([256, 1, 1, 2, -256, 3, 99], jnp.bfloat16)[:, None]
    zeros = jnp.zeros((2, 1), rows.dtype)
    result, backward = jax.vjp(jax.jit(utils.sum_rows), zeros, destinations, rows)
    np.testing.assert_array_equal(result[:, 0], [1, 6])
    # Row 2 lies past the output, so the last update receives no gradient.
    _, _, gradients = backward(jnp.array([[4], [5]], rows.dtype))
    np.testing.assert_array_equal(gradients[:, 0], [4, 5, 4, 5, 4, 5, 0])


def test_tpu_overlapping_feature_tiles():
    """An overlapping final tile must not count any gradient twice."""
    # With 129 features, the two 128-column tiles share 127 columns.
    # Use different column values to catch an incorrect starting offset.
    features = jnp.arange(129, dtype=jnp.float32)
    base = jnp.stack([features, -features])
    destinations = jnp.array([0, 1, 0, 2])
    rows = jnp.stack([features, features + 1, features + 2, features + 3])

    device = jax.sharding.AbstractDevice("TPU v6 lite", None, "tpu")
    mesh = jax.sharding.AbstractMesh((1,), ("owners",), abstract_device=device)
    with jax.sharding.use_abstract_mesh(mesh):
        result, backward = jax.vjp(jax.jit(utils.sum_rows), base, destinations, rows)
        dbase, _, drows = backward(base)

    np.testing.assert_array_equal(result[0], 3 * features + 2)
    np.testing.assert_array_equal(result[1], jnp.ones_like(features))
    np.testing.assert_array_equal(dbase, base)
    # The last update falls past the buffer and receives no gradient.
    np.testing.assert_array_equal(drows[:3], base[destinations[:3]])
    np.testing.assert_array_equal(drows[3], jnp.zeros_like(features))


def test_unaligned_tile_at_end_of_buffer(simulated_device):
    """Only assigned rows contribute, even when an earlier tile overlaps the load."""
    # The 65-row group starts at row 11. Its second tile has just one
    # valid row, and a full load starting there would run past row 127.
    counts = jnp.array([11, 0, 65, 43, 0], dtype=jnp.int32)
    order = jnp.arange(128, dtype=jnp.int32)[::-1]
    live = order[:, None] < counts.sum()

    # Both projections are identities. Poison the unused rows and matrices
    # so accidental contributions survive even if multiplied by zero.
    identity = jnp.eye(128, dtype=jnp.bfloat16)
    matrices = jnp.where(counts[:, None, None] > 0, identity, jnp.nan)
    ones = jnp.ones((128, 128), dtype=identity.dtype)
    tokens = jnp.where(live, ones, jnp.nan)

    def project(x, up, down):
        hidden = PermuteProject()(x, up, counts, order)
        return ProjectCombine()(hidden, down, counts, order)

    output, backward = jax.vjp(jax.jit(project), tokens, matrices, matrices)
    dx, dup, ddown = backward(tokens)
    expected = jnp.where(live, ones, 0)
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(dx, expected)
    # Each active row contributes an outer product of two all-ones vectors.
    for gradient in (dup, ddown):
        np.testing.assert_array_equal(gradient, counts[:, None, None] * ones)
