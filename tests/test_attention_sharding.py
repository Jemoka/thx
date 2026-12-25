"""Check that the tiled kernels run inside the model's logical mesh."""

import flax.linen as nn
import jax
from jax import export
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.axes import Axes
from theseus.model.attention.core import Core
from theseus.model.attention.backend.base import Inputs
from theseus.model.attention.backend import BaseAttentionBackend
from theseus.model.attention.mask import Mask


class HeadBlocks(Mask):
    """Each head reads one of four 64-key blocks."""

    def __call__(self, i, j, head=None):
        """Select blocks using the global head number."""
        return j // 64 == head % 4


RULES = ((Axes.BATCH.value, "examples"), (Axes.N_ATTN.value, "heads"))


def test_first_mask_plan_inside_shard_map():
    """Build the global tile list on a cold trace with both mesh axes active."""
    from theseus.model.attention.backend.flex.tiles import TileList

    if jax.device_count() < 4:
        pytest.skip("Use JAX_NUM_CPU_DEVICES=4 to exercise mesh partitions")
    mesh = jax.make_mesh((2, 2), ("examples", "heads"), devices=jax.devices()[:4],
                         axis_types=(jax.sharding.AxisType.Auto,) * 2)
    mask = HeadBlocks()
    q = jnp.zeros((2, 256, 12, 1))

    checked_shapes = []

    class ReadTileIndex(BaseAttentionBackend):
        """Return the first key tile of each head on this device."""

        @classmethod
        def supports(cls, inputs):
            checked_shapes.append(inputs.q.shape[:3])
            return True

        def compute(self, inputs):
            """Look up the global mask plan from the local query heads."""
            q, heads = inputs.q, inputs.query_heads
            tiles = TileList.new(inputs.mask, q.shape[1], heads, 64, 64)
            indices = jnp.asarray(tiles.indices).reshape(heads.count, -1)
            ids = heads.first + jnp.arange(q.shape[2])
            return q + indices[ids, 0, None]

    with jax.set_mesh(mesh), nn.logical_axis_rules(RULES):
        run = jax.jit(lambda x: ReadTileIndex()(x, x, x, mask=mask))
        np.testing.assert_array_equal(run(q)[0, 0, :, 0], np.arange(12) % 4)
        assert checked_shapes == [(1, 256, 6)]


@pytest.mark.parametrize("tp,kv", [(1, 4), (2, 4), (2, 1), (4, 2), (4, 4)])
def test_local_attention_and_gradients(tp, kv):
    """Exercise local batches, grouped and replicated KV heads and global head IDs."""
    if jax.device_count() < 4:
        pytest.skip("Use JAX_NUM_CPU_DEVICES=4 to exercise mesh partitions")
    mesh = jax.make_mesh((4 // tp, tp), ("examples", "heads"), devices=jax.devices()[:4],
                         axis_types=(jax.sharding.AxisType.Auto,) * 2)
    q = jax.random.normal(jax.random.key(0), (4, 8, 8, 4))
    k, v = jax.random.normal(jax.random.key(1), (2, 4, 8, kv, 4))
    pad = jnp.arange(8)[None, :] >= jnp.arange(4)[:, None]

    class HeadPrefix(Mask):
        """Head h reads the first h+1 keys."""

        def __call__(self, i, j, head=None):
            """Use the global head number, even within a shard."""
            return j <= head

    def loss(q, k, v, sharded):
        if sharded:
            y = Core().attend(
                Inputs.new(q, k, v, mask=HeadPrefix(), padding_mask=pad),
                backend="reference",
            )
        else:
            mask = jnp.arange(8)[None, None, :] <= jnp.arange(8)[:, None, None]
            y = BaseAttentionBackend().compute(Inputs(q, k, v, mask[None], pad, None))
        return (y * q).sum(), y

    with jax.set_mesh(mesh), nn.logical_axis_rules(RULES):
        run = jax.jit(jax.value_and_grad(loss, (0, 1, 2), has_aux=True), static_argnums=3)
        actual, expected = run(q, k, v, True), run(q, k, v, False)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, atol=3e-5, rtol=1e-5)


@pytest.mark.parametrize("backend,chip,platform,marker,width", [
    ("flex", "NVIDIA H100", "gpu", "wgmma", 128),
    ("flex", "NVIDIA B200", "gpu", "tcgen05", 128),
    ("flex", "NVIDIA L40", "gpu", "gpu.triton", 128),
    ("jax_hopper", "NVIDIA H100", "gpu", "wgmma", 128),
    ("jax_tpu", "TPU v6 lite", "tpu", "splash", 128),
    ("tlex", "TPU v6 lite", "tpu", "splash", 128),
    ("tlex", "TPU v6 lite", "tpu", "splash", 256),
])
def test_distributed_kernel_lowering(backend, chip, platform, marker, width, monkeypatch):
    """Keep attention local to each device in both passes."""
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    if backend == "jax_hopper":
        from types import SimpleNamespace
        from jax.experimental.pallas.ops.gpu import attention_mgpu

        # Cross-compilation on CPU still queries the target's CUDA version.
        if attention_mgpu.cuda_versions is None:
            monkeypatch.setattr(attention_mgpu, "cuda_versions",
                                SimpleNamespace(cuda_runtime_get_version=lambda: 13000))
    device = jax.sharding.AbstractDevice(chip, None, platform)
    if marker in ("wgmma", "tcgen05"):
        # Mosaic checks local shared memory even when exporting for another GPU.
        monkeypatch.setattr(jax, "local_devices", lambda: [device])
    # JAX's Hopper kernel calls its local batch index "batch". It can
    # run on a renamed mesh. On Theseus' mesh it must fall back safely.
    names = ("dp", "tp") if backend == "jax_hopper" else ("batch", "shard")
    mesh = jax.sharding.AbstractMesh((2, 2), names, abstract_device=device)
    rules = ((Axes.BATCH.value, names[0]), (Axes.N_ATTN.value, names[1]))
    dtype = jnp.float16 if backend == "jax_hopper" else jnp.bfloat16
    length = 2048 if backend == "tlex" else 256
    q = jax.ShapeDtypeStruct((4, length, 8, width), dtype)
    k = jax.ShapeDtypeStruct((4, length, 4, width), dtype)
    mask = HeadBlocks() if backend == "flex" else Mask()

    def loss(q, k, v):
        return Core().attend(Inputs.new(q, k, v, mask=mask), backend=backend).sum()

    with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(rules):
        program = jax.jit(jax.value_and_grad(loss, (0, 1, 2)))
        module = export.export(
            program, platforms=["cuda" if platform == "gpu" else "tpu"],
            disabled_checks=(export.DisabledSafetyCheck.custom_call("__gpu$xla.gpu.triton"),),
        )(q, k, k).mlir_module().lower()
        assert marker in module and "shard_map" in module
        # A local grid index must never ask NCCL for a peer pointer.
        assert "xla_replica_ids" not in module
        if backend == "tlex":
            # One forward call and one call for all three gradients.
            assert module.count("custom_call @tpu_custom_call") == 2
        if marker == "gpu.triton":
            assert module.count("custom_call @__gpu$xla.gpu.triton") == 3
        elif backend == "flex":
            assert "gpu.triton" not in module
            assert module.count("custom_call @mosaic_gpu") == 3


@pytest.mark.parametrize("bias", [False, True])
def test_packed_heads_keep_checkpoint_layout(bias):
    """A flat checkpoint produces the same per-head QKV on renamed mesh axes."""
    from theseus.config import build, configuration, configure
    from theseus.model.attention.projector import Projector

    if jax.device_count() < 4:
        pytest.skip("Use JAX_NUM_CPU_DEVICES=4 to exercise mesh partitions")
    mesh = jax.make_mesh((2, 2), ("examples", "heads"), devices=jax.devices()[:4],
                         axis_types=(jax.sharding.AxisType.Auto,) * 2)
    x = jax.random.normal(jax.random.key(0), (4, 32, 64))
    cfg = build(*Projector.gather())
    cfg.architecture.n_head = 8
    cfg.architecture.n_embd = 64
    cfg.architecture.bias = bias
    cfg.architecture.dtype.activation = "float32"
    with configuration(cfg):
        layer = configure(Projector)
        params = layer.init(jax.random.key(1), x, None, method=layer.input)
    weights = params["params"]["c_attn"]
    assert ("bias" in weights) == bias
    kernel = weights["kernel"].value
    assert kernel.shape == (64, 192)
    expected = x @ kernel
    if bias:
        expected += weights["bias"]
    expected = expected.reshape(4, 32, 3, 8, 8)
    with configuration(cfg), jax.set_mesh(mesh), nn.logical_axis_rules(RULES):
        output = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("examples", None, "heads", None))
        project = jax.jit(lambda params, x: layer.apply(params, x, None, method=layer.input),
                          out_shardings=output)
        heads = project(params, x)
    for i, projected in enumerate((heads.q, heads.k, heads.v)):
        np.testing.assert_allclose(projected, expected[:, :, i], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("batch,head,head_rule", [
    ("examples", None, "heads"),
    (None, "heads", "heads"),
    ("examples", "heads", "heads"),
    (None, "examples", ("examples", "heads")),
    (None, "heads", ("heads", "examples")),
])
def test_outer_shard_map(batch, head, head_rule):
    """Outer and inner maps must agree on the query offset and global head number."""
    from jax.sharding import PartitionSpec as P

    if jax.device_count() < 4:
        pytest.skip("Use JAX_NUM_CPU_DEVICES=4 to exercise nested maps")
    mesh = jax.make_mesh((2, 2), ("examples", "heads"), devices=jax.devices()[:4],
                         axis_types=(jax.sharding.AxisType.Auto,) * 2)
    rules = RULES if head_rule == "heads" else ((Axes.N_ATTN.value, head_rule),)
    spec = P(batch, None, head, None)
    q, dy = jax.random.normal(jax.random.key(0), (2, 4, 2, 8, 4))
    k, v = jax.random.normal(jax.random.key(1), (2, 4, 8, 4, 4))
    pad = jnp.arange(8)[None, :] >= jnp.arange(4)[:, None]
    offset = jnp.asarray(5, jnp.int32)

    class HeadWindow(Mask):
        """Head h can look back h tokens from the current query."""

        def __call__(self, i, j, head=None):
            """Use the absolute query position and global head index."""
            return (j <= i) & (i - j <= head)

    def attend(q, k, v, pad, offset):
        return Core().attend(
            Inputs.new(q, k, v, mask=HeadWindow(), padding_mask=pad, offset=offset),
            backend="reference",
        )

    def outputs_and_gradients(fn):
        y, backward = jax.vjp(jax.jit(fn), q, k, v, pad, offset)
        return y, *backward(dy)[:3]

    expected = outputs_and_gradients(attend)
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        outer = jax.shard_map(
            attend, mesh=mesh, axis_names={batch, head} - {None},
            in_specs=(spec, spec, spec, P(batch, None), P()),
            out_specs=spec, check_vma=False,
        )
        actual = outputs_and_gradients(outer)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_allclose(a, b, atol=3e-5, rtol=1e-5)
