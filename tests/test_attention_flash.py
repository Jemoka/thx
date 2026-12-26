"""Exercise FA4's block metadata on CPU and its JAX call on CUDA."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.attention import dwim
from theseus.model.attention.backend import FA4, FlexAttention
from theseus.model.attention.backend.base import Inputs, QueryHeads
from theseus.model.attention.backend.fa4.utils import flash_arch, heuristic_inputs
from theseus.model.attention.backend.flex.blocks import TilePattern, block_lists
from theseus.model.attention.backend.flex.interleave import key_groups
from theseus.model.attention.mask import Causal, CausalWindow, Mask
from theseus.model.utils import using_chip


class Stripes(Mask):
    """Leave an empty query block, then skip alternating key blocks by head."""

    def __call__(self, i, j, head=None):
        return (i >= 256) & (j // 128 % 2 == head % 2)


class Interleaved(Mask):
    groups: int = 2

    def __call__(self, i, j, head=None):
        return (i + head) % self.groups == j % self.groups


class ExceptionAtEnd(Interleaved):
    """Swap two keys in the last row so every tile still has the same count."""

    def __call__(self, i, j, head=None):
        visible = super().__call__(i, j, head)
        return visible ^ ((i == 511) & (j >= 510) & (head == 3))


class Partial(Stripes):
    def __call__(self, i, j, head=None):
        return super().__call__(i, j, head) & (j != 9)


def test_fa4_planner_inputs():
    """Both passes see local token totals and separate query and KV head counts."""
    q = jax.ShapeDtypeStruct((2, 512, 8, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((2, 512, 2, 64), q.dtype)
    plan = heuristic_inputs(90, q, k)
    assert plan["device_arch"] == 90
    assert plan["dtype"] == "torch.bfloat16"
    assert plan["head_dim"] == plan["head_dim_v"] == 64
    assert (plan["num_heads"], plan["num_heads_kv"]) == (8, 2)
    assert plan["batch_size"] == 2
    assert plan["total_q"] == plan["total_k"] == 1024
    assert plan["max_seqlen_q"] == plan["max_seqlen_k"] == 512
    assert plan["disable_2cta"] is True


@pytest.mark.parametrize("rows,columns", [(64, 64), (128, 128), (256, 128)])
def test_sparse_lists(rows, columns):
    heads = QueryHeads(4, jnp.int32(1))
    shape = (2, 512, 2, 64)
    blocks = block_lists(Stripes(), shape, heads, rows, columns)
    assert blocks.rule is None
    counts, indices = blocks.counts, blocks.indices
    assert counts.dtype == indices.dtype == jnp.int32
    for b, h, row in np.ndindex(counts.shape):
        expected = [] if row * rows < 256 else [
            i for i in range(512 // columns) if (i * columns // 128) % 2 == 1 - h
        ]
        np.testing.assert_array_equal(indices[b, h, row, :counts[b, h, row]], expected)
    partial = block_lists(Partial(), shape, heads, rows, columns)
    assert partial.rule.packed_tile == (rows, columns)
    assert not np.any(partial.partial_counts[:, 0])
    np.testing.assert_array_equal(partial.partial_counts[:, 1, 256 // rows:], 1)
    np.testing.assert_array_equal(partial.partial_indices[:, 1, 256 // rows:, 0], 0)
    assert block_lists(Stripes(), shape, heads, 192, columns) is None
    assert block_lists(Stripes(), shape, heads, columns, rows,
                       transpose=True, min_tokens=512) is None


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("mask", [Mask(), Causal(), CausalWindow(window=73), Partial()])
def test_padded_lists(mask, transpose):
    """Verify changing padding on one compiled traversal, including an empty batch item."""
    shape = (2, 512, 2, 64)
    rows, columns = (64, 128) if transpose else (128, 64)

    @jax.jit
    def lists(padding, first):
        """Expose the buffers that the CuTe kernel will actually receive."""
        return block_lists(
            mask, shape, QueryHeads(4, first), rows, columns, padding, transpose=transpose
        ).operands()

    j = np.arange(512)
    for first, padding in (
        (0, np.stack([j < 0, (j >= 97) & (j != 129)])),
        (1, np.stack([(j < 372) & (j != 31), j % 5 != 0])),
    ):
        (partial, masked, aux), full, indices = jax.device_get(lists(padding, first))
        bits = np.unpackbits(aux[-1].view(np.uint8), axis=-1, bitorder="little")
        np.testing.assert_array_equal(bits, padding)
        for batch, head in np.ndindex(2, 2):
            h = 0 if full.shape[1] == 1 else head
            visible = np.broadcast_to(mask(j[:, None], j, head=first + head), (512, 512))
            pairs = visible & padding[batch]
            if transpose:
                pairs = pairs.T
            tiles = pairs.reshape(512 // rows, rows, 512 // columns, columns)
            for row, tile in enumerate(tiles):
                complete = indices[batch, h, row, :full[batch, h, row]]
                checked = masked[batch, h, row, :partial[batch, h, row]]
                expected = np.flatnonzero(tile.all((0, 2)))
                np.testing.assert_array_equal(complete, expected)
                visited = np.concatenate([complete, checked])
                assert len(visited) == len(np.unique(visited))
                assert set(np.flatnonzero(tile.any((0, 2)))).issubset(visited)
            if type(mask) is Partial:
                pages, words, _ = aux
                flags = np.unpackbits(words.view(np.uint8), axis=-1, bitorder="little")
                restored = flags[pages[head]].transpose(0, 2, 1, 3).reshape(512, 512)
                selected = np.repeat(np.repeat(pages[head] > 0, 128, 0), 64, 1)
                np.testing.assert_array_equal(restored[selected], visible[selected])


@pytest.mark.parametrize("mask", [Mask(), Causal(), CausalWindow(window=259)])
@pytest.mark.parametrize("keys,queries", [(64, 64), (128, 64)])
def test_backward_runs(mask, keys, queries):
    """Check each implicit run against a dense mask with gaps and empty tiles."""
    j = np.arange(768)
    padding = np.stack([j >= 213, (j < 575) & (j != 11)])
    plan = block_lists(
        mask, (2, 768, 4, 128), QueryHeads(4), keys, queries, jnp.asarray(padding), transpose=True
    )
    step = plan.rule.query_step
    assert step == (0 if type(mask) is Mask else keys // queries)
    assert plan.indices is None
    assert (plan.partial_indices is None) == (type(mask) is not CausalWindow)
    allowed = np.broadcast_to(mask(j[:, None], j), (768, 768))
    for batch, row in np.ndindex(2, 768 // keys):
        start = row * keys
        pairs = (allowed & padding[batch])[:, start:start + keys].reshape(-1, queries, keys)
        full = int(plan.counts[batch, 0, row])
        count = int(plan.partial_counts[batch, 0, row])
        complete = (row + 1) * step + np.arange(full)
        checked = row * step + np.arange(count)
        if plan.partial_indices is not None:
            checked = np.asarray(plan.partial_indices[batch, 0, row, :count])
        np.testing.assert_array_equal(complete, np.flatnonzero(pairs.all((1, 2))))
        visits = np.concatenate([checked, complete])
        assert len(visits) == len(set(visits))
        assert set(np.flatnonzero(pairs.any((1, 2)))).issubset(visits)


def test_dense_partial_mask_uses_native_flex():
    """Avoid storing a bit for every pair when every tile needs a mask."""
    assert TilePattern.new(Interleaved(), 2048, 2, 128, 128) is None


@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("groups", [2, 4])
def test_interleaved_shard(groups, padded, monkeypatch):
    """Check an offset GQA shard and both inverse permutations on CPU."""
    mask = Interleaved(groups=groups)
    assert key_groups(ExceptionAtEnd(), 512, 4) is None
    assert key_groups(mask, 128, 4) is None
    q, dy = jax.random.normal(jax.random.key(10), (2, 1, 512, 2, 8))
    k, v = jax.random.normal(jax.random.key(11), (2, 1, 512, 1, 8))
    flags = jnp.arange(512)[None, :] % 6 == 1 if padded else None

    def dense(rule, tiles, q, k, v, padding, heads):
        assert type(rule) is Mask
        assert q.shape[:3] == (groups if padded else 1, 512 // groups, 2 if padded else groups * 2)
        return dwim(Inputs.new(q, k, v, padding_mask=padding), backend="reference")

    monkeypatch.setattr("theseus.model.attention.backend.flex.base.flex_attention", dense)

    def step(q, k, v, first, packed):
        def forward(q, k, v):
            inputs = Inputs.new(q, k, v, mask=mask, padding_mask=flags)
            inputs = inputs._replace(query_heads=QueryHeads(4, first))
            return FlexAttention().compute(inputs) if packed else dwim(inputs, backend="reference")

        y, back = jax.vjp(forward, q, k, v)
        return y, *back(dy)

    run = jax.jit(step, static_argnums=(4,))
    # Compare FP32 reference reductions without TF32 rounding on GPU.
    with jax.default_matmul_precision("highest"):
        for first in (0, 1):
            packed = run(q, k, v, first, True)
            dense_result = run(q, k, v, first, False)
            for actual, ref in zip(packed, dense_result, strict=True):
                np.testing.assert_allclose(actual, ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mask", [
    Mask(), Causal(), CausalWindow(window=35), Stripes(), Partial(), Interleaved(),
    Interleaved(groups=4),
])
@pytest.mark.parametrize("dtype,width", [(jnp.bfloat16, 128), (jnp.float16, 64)])
def test_fa4_native(mask, dtype, width, monkeypatch):
    if not using_chip(*FlexAttention.CHIPS):
        pytest.skip("Requires a supported CUDA GPU")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    q, dy = jax.random.normal(jax.random.key(0), (2, 2, 512, 4, width), dtype)
    k, v = jax.random.normal(jax.random.key(1), (2, 2, 512, 2, width), dtype)

    def run(backend):
        def forward(q, k, v):
            return dwim(Inputs.new(q, k, v, mask=mask), backend=backend)

        def step(q, k, v):
            y, backward = jax.vjp(forward, q, k, v)
            return y, *backward(dy)

        program = jax.jit(step).lower(q, k, v)
        if backend != "reference":
            arch = flash_arch()
            assert arch is not None
            # Count forward and backward independently of the numerical check.
            forward = True
            if width == 64 and type(mask) is CausalWindow and arch in (89, 90):
                forward = False
            backward = forward and (width == 128 or (arch in (89, 90, 100, 103, 120)
                        and type(mask) in (Mask, Causal, Interleaved)))
            assert program.as_text().lower().count("nvjaxcutlasscall") == int(forward) + int(backward)
        return program.compile()(q, k, v)

    # Custom predicates, including the fully aligned case, belong to Flex.
    backend = "flex"
    if width == 128:
        backend = "fa4" if type(mask) in (Mask, Causal, CausalWindow) else FlexAttention(forward="fa4")
    actual = run(backend)
    for a, b in zip(actual, run("reference"), strict=True):
        ref = b.astype(jnp.float32)
        relative = jnp.linalg.norm(a.astype(jnp.float32) - ref) / jnp.linalg.norm(ref)
        assert float(relative) < (0.04 if dtype == jnp.bfloat16 else 0.012)
    if isinstance(mask, Stripes):
        for x in actual[:2]:
            np.testing.assert_array_equal(x[:, :256], 0)


@pytest.mark.parametrize("mask", [Mask(), Causal(), CausalWindow(window=259), Partial(), Interleaved()])
def test_changing_padding(mask, monkeypatch):
    """Reuse the same compiled forward and pullback with different real keys."""
    if not using_chip(*FlexAttention.CHIPS):
        pytest.skip("Requires a supported CUDA GPU")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    q, dy = jax.random.normal(jax.random.key(20), (2, 2, 512, 4, 128), jnp.bfloat16)
    k, v = jax.random.normal(jax.random.key(21), (2, 2, 512, 2, 128), q.dtype)

    def step(q, k, v, dy, flags, backend):
        def forward(q, k, v):
            return dwim(Inputs.new(q, k, v, mask=mask, padding_mask=flags), backend=backend)

        out, pullback = jax.vjp(forward, q, k, v)
        return out, *pullback(dy)

    run = jax.jit(step, static_argnums=(5,))
    j = jnp.arange(512)
    flags = jnp.stack([j < 0, j >= 137])
    kernel = FlexAttention(forward="fa4", backward="fa4")
    program = run.lower(q, k, v, dy, flags, kernel)
    assert program.as_text().lower().count("nvjaxcutlasscall") == 2
    compiled = program.compile()
    for pad in (flags, jnp.stack([j % 5 != 0, j // 128 % 2 == 1])):
        actual = compiled(q, k, v, dy, pad)
        expected = run(q, k, v, dy, pad, "reference")
        for a, b in zip(actual, expected, strict=True):
            ref = np.asarray(b, dtype=np.float32)
            error = np.linalg.norm(np.asarray(a, dtype=np.float32) - ref)
            assert error < 0.04 * np.linalg.norm(ref)
        for grad in actual[2:]:
            np.testing.assert_array_equal(np.asarray(grad)[~np.asarray(pad)], 0)
        if pad is flags:
            for value in actual:
                np.testing.assert_array_equal(value[0], 0)


@pytest.mark.parametrize("mode", ["auto", "native", "fa4"])
def test_forward_fallback(mode, monkeypatch):
    """Only a native override bypasses the FA4 mask check altogether."""
    target = jax.sharding.AbstractDevice("NVIDIA H100", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    attempts = []

    def unavailable(*args, **kwargs):
        attempts.append(args[3])
        return None

    monkeypatch.setattr("theseus.model.attention.backend.fa4.forward.flash_forward", unavailable)
    monkeypatch.setattr("theseus.model.attention.backend.flex.pipeline.tiled_attention",
                        lambda *args, **kwargs: (jnp.int32(7), None))
    q = jnp.ones((1, 256, 2, 64), jnp.bfloat16)
    mask = Causal()
    with jax.sharding.use_abstract_mesh(mesh):
        for padding in (None, jnp.ones((1, 256), bool)):
            inputs = Inputs.new(q, q, q, mask=mask, padding_mask=padding)
            assert dwim(inputs, backend=FlexAttention(forward=mode)) == 7
    assert attempts == ([] if mode == "native" else [mask, mask])


@pytest.mark.parametrize("mask,kv", [(Interleaved(groups=4), 1), (Stripes(), 2), (Partial(), 1)])
def test_fa4_head_shards(mask, kv, monkeypatch):
    """Head 3 starts the second shard. Check shared and split KV gradients."""
    import flax.linen as nn
    from theseus.model.axes import Axes
    from theseus.model.attention.core import Core

    if jax.device_count() < 2 or not using_chip(*FlexAttention.CHIPS):
        pytest.skip("Requires two matching CUDA GPUs")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    mesh = jax.make_mesh((1, 2), ("batch", "shard"), devices=jax.devices()[:2],
                         axis_types=(jax.sharding.AxisType.Auto,) * 2)
    rules = ((Axes.BATCH.value, "batch"), (Axes.N_ATTN.value, "shard"))
    q, dy = jax.random.normal(jax.random.key(4), (2, 1, 512, 6, 64), jnp.bfloat16)
    k, v = jax.random.normal(jax.random.key(5), (2, 1, 512, kv, 64), q.dtype)

    def step(q, k, v, dy, sharded):
        def forward(q, k, v):
            padding = jnp.arange(512)[None, :] % 7 != 0 if type(mask) is Partial else None
            inputs = Inputs.new(q, k, v, mask=mask, padding_mask=padding)
            if sharded:
                return Core().attend(inputs, backend=FlexAttention(forward="fa4"))
            return dwim(inputs, backend="reference")

        y, back = jax.vjp(forward, q, k, v)
        return y, *back(dy)

    from jax.sharding import NamedSharding, PartitionSpec as P

    expected = jax.jit(step, static_argnums=(4,))(q, k, v, dy, False)
    # Place inputs on their final owners. The only collective needed is
    # summing dK and dV when both devices read the same KV head.
    q_spec = NamedSharding(mesh, P(None, None, "shard"))
    kv_spec = q_spec if kv == 2 else NamedSharding(mesh, P())
    args = jax.device_put(jax.device_get((q, k, v, dy)), (q_spec, kv_spec, kv_spec, q_spec))
    with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
        run = jax.jit(step, static_argnums=(4,), out_shardings=(q_spec, q_spec, kv_spec, kv_spec))
        program = run.lower(*args, True)
        text = program.as_text().lower()
        assert "nvjaxcutlasscall" in text
        assert "sdy.manual_computation" in text or "shard_map" in text
        actual = program.compile()(*args)
    for a, b in zip(actual, expected, strict=True):
        ref = np.asarray(b, dtype=np.float32)
        error = np.linalg.norm(np.asarray(a, dtype=np.float32) - ref)
        assert error < 0.04 * np.linalg.norm(ref)


@pytest.mark.parametrize("padded", [False, True])
def test_one_key_per_query(padded, monkeypatch):
    """A one-token window copies each KV value to all three of its readers."""
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    target = jax.sharding.AbstractDevice("NVIDIA H100", None, "gpu")
    mesh = jax.sharding.AbstractMesh((1,), ("batch",), abstract_device=target)
    k, v = jax.random.normal(jax.random.key(0), (2, 1, 256, 2, 64), jnp.bfloat16)
    q = jnp.ones((1, 256, 6, 64), k.dtype)
    flags = jnp.arange(256)[None, :] % 2 == 1 if padded else None

    def forward(q, k, v):
        inputs = Inputs.new(q, k, v, mask=CausalWindow(window=1), padding_mask=flags)
        return dwim(inputs, backend="flex" if padded else "fa4")

    with jax.sharding.use_abstract_mesh(mesh):
        y, back = jax.vjp(forward, q, k, v)
        dq, dk, dv = back(q)
    visible = flags[:, :, None, None] if padded else True
    np.testing.assert_array_equal(y, jnp.repeat(jnp.where(visible, v, 0), 3, axis=2))
    np.testing.assert_array_equal(dq, 0)
    np.testing.assert_array_equal(dk, 0)
    np.testing.assert_array_equal(dv, jnp.where(visible, jnp.full_like(v, 3), 0))


@pytest.mark.parametrize("mask", [Stripes(), CausalWindow(window=1), CausalWindow(window=1024)])
def test_fa4_single_block(mask, monkeypatch):
    """A single 128-token stripe is empty. Windows can be smaller or larger than a tile."""
    if not using_chip(*FlexAttention.CHIPS):
        pytest.skip("Requires a supported CUDA GPU")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    q, k, v, dy = jax.random.normal(jax.random.key(6), (4, 1, 128, 3, 128), jnp.bfloat16)

    def step(q, k, v, backend):
        def forward(q, k, v):
            return dwim(Inputs.new(q, k, v, mask=mask), backend=backend)

        y, back = jax.vjp(forward, q, k, v)
        return y, *back(dy)

    run = jax.jit(step, static_argnums=(3,))
    backend = "fa4" if type(mask) is CausalWindow else FlexAttention(forward="fa4")
    compiled = run.lower(q, k, v, backend)
    if type(mask) is CausalWindow:
        calls = compiled.as_text().lower().count("nvjaxcutlasscall")
        assert calls == (0 if mask.window == 1 else 2)
    actual = compiled.compile()(q, k, v)
    if type(mask) is CausalWindow and mask.window == 1:
        for a, b in zip(actual, (v, jnp.zeros_like(q), jnp.zeros_like(k), dy), strict=True):
            np.testing.assert_array_equal(a, b)
        return
    expected = run(q, k, v, "reference")
    for a, b in zip(actual, expected, strict=True):
        diff = jnp.linalg.norm(a.astype(jnp.float32) - b.astype(jnp.float32))
        assert diff <= 0.04 * jnp.linalg.norm(b.astype(jnp.float32))


@pytest.mark.parametrize("mask", [Mask(), Causal(), CausalWindow(window=35)])
@pytest.mark.parametrize("dtype,width", [(jnp.bfloat16, 128), (jnp.float16, 64)])
def test_fa4_direct_lowering(mask, dtype, width, monkeypatch):
    """Require the same complete StableHLO for direct and Flex CuTe calls."""
    from theseus.config import build, configuration

    if not using_chip(*FA4.CHIPS):
        pytest.skip("Requires a supported CUDA GPU")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    q = jax.ShapeDtypeStruct((2, 512, 4, width), dtype)
    k = jax.ShapeDtypeStruct((2, 512, 2, width), dtype)

    def lower(backend, train):
        def step(q, k, v, dy):
            def attend(q, k, v):
                return dwim(Inputs.new(q, k, v, mask=mask), backend=backend)

            if not train:
                return attend(q, k, v)
            y, back = jax.vjp(attend, q, k, v)
            return y, *back(dy)

        return jax.jit(step).lower(q, k, k, q).as_text()

    # Neither the Flex forward setting nor its gradient override affects FA4.
    config = build(FlexAttention)
    config.architecture.attention.kernel.flex.forward = "native"
    config.architecture.attention.kernel.flex.backward = "triton"
    with configuration(config):
        for train in (False, True):
            direct = lower("fa4", train)
            assert direct.lower().count("nvjaxcutlasscall") == 1 + int(train)
            assert direct == lower(FA4(), train)
            assert direct == lower(FlexAttention(forward="fa4", backward="fa4"), train)
