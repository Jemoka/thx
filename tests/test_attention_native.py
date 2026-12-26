"""Exercise native attention on the matching accelerator and reject silent fallback."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.attention import dwim
from theseus.model.attention.backend import Builtin, FlexAttention, JaxHopper, JaxTPU, Tlex
from theseus.model.attention.backend.base import Inputs
from theseus.model.attention.mask import Causal, CausalWindow, Mask
from theseus.model.utils import using_chip


class LocalWithFirstKey(Mask):
    """Read a full 128-token block and key zero from a distant block."""

    def __call__(self, i, j, head=None):
        """Keep the first key visible across gaps between blocks."""
        return (i // 128 == j // 128) | (j == 0)


@pytest.mark.parametrize("backend,chips,dtype,mask,marker,width", [
    ("jax_hopper", JaxHopper.CHIPS, jnp.float16, Mask(), "mosaic_gpu", 128),
    ("jax_tpu", JaxTPU.CHIPS, jnp.bfloat16, Causal(), "splash", 128),
    ("jax_tpu", JaxTPU.CHIPS, jnp.bfloat16, Causal(), "splash", 256),
    ("tlex", Tlex.CHIPS, jnp.bfloat16, Causal(), "splash", 128),
    ("tlex", Tlex.CHIPS, jnp.bfloat16, Causal(), "tlex_causal", 128),
    ("tlex", Tlex.CHIPS, jnp.bfloat16, Causal(), "splash", 256),
    ("flex", FlexAttention.MOSAIC_CHIPS, jnp.bfloat16, Mask(), "mosaic_gpu", 128),
    ("flex", FlexAttention.MOSAIC_CHIPS, jnp.bfloat16, Causal(), "mosaic_gpu", 128),
    ("flex", FlexAttention.MOSAIC_CHIPS, jnp.bfloat16, CausalWindow(window=95), "mosaic_gpu", 128),
    ("flex", FlexAttention.MOSAIC_CHIPS, jnp.bfloat16, LocalWithFirstKey(), "mosaic_gpu", 128),
    ("flex", FlexAttention.MOSAIC_CHIPS, jnp.float16, CausalWindow(window=181), "mosaic_gpu", 128),
    ("flex", FlexAttention.TRITON_CHIPS, jnp.bfloat16, Causal(), "gpu.triton", 128),
    ("flex", FlexAttention.TRITON_CHIPS, jnp.bfloat16, LocalWithFirstKey(), "gpu.triton", 64),
    ("flex", FlexAttention.TRITON_CHIPS, jnp.float16, CausalWindow(window=181), "gpu.triton", 128),
    ("builtin", Builtin.CUDNN_CHIPS, jnp.bfloat16, Causal(), "cudnn", 128),
    ("builtin", Builtin.CUDNN_CHIPS, jnp.bfloat16, CausalWindow(window=95), "cudnn", 64),
    ("builtin", Builtin.CUDNN_CHIPS, jnp.bfloat16, Mask(), "cudnn", 128),
])
def test_native_forward_and_gradients(backend, chips, dtype, mask, marker, width, monkeypatch):
    """Check forward, dQ, dK and dV on the selected accelerator."""
    if not using_chip(*chips):
        pytest.skip(f"{backend} requires a matching accelerator")
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    length = 2048 if backend == "tlex" else 512
    q, dy = jax.random.normal(jax.random.key(0), (2, 2, length, 4, width), dtype)
    kv_heads = 4 if marker == "tlex_causal" else 2
    k, v = jax.random.normal(jax.random.key(1), (2, 2, length, kv_heads, width), dtype)
    padding = None
    if backend in ("flex", "builtin", "tlex") and marker != "tlex_causal":
        padding = jnp.arange(length)[None, :] >= jnp.array([[0], [137]])

    if backend == "builtin" and isinstance(mask, CausalWindow):
        padding = padding.at[0, 100:210].set(False)
    if backend == "flex":
        backend = FlexAttention(forward="native")

    def run(name):
        def forward(q, k, v):
            return dwim(Inputs.new(q, k, v, mask=mask, padding_mask=padding), backend=name)

        def step(q, k, v):
            y, backward = jax.vjp(forward, q, k, v)
            return y, *backward(dy)

        program = jax.jit(step).lower(q, k, v)
        if name == backend:
            assert marker in program.as_text().lower()
        return program.compile()(q, k, v)

    result = run(backend)
    if backend == "tlex":
        np.testing.assert_array_equal(result[0], run("jax_tpu")[0])

    for name, actual, expected in zip(
        ("y", "dq", "dk", "dv"), result, run("reference"), strict=True
    ):
        if backend == "builtin" and isinstance(mask, CausalWindow) and name in ("y", "dq"):
            np.testing.assert_array_equal(actual[0, 100 + mask.window - 1:210], 0)
        target = expected.astype(jnp.float32)
        difference = actual.astype(jnp.float32) - target
        relative = jnp.linalg.norm(difference) / jnp.linalg.norm(target)
        assert float(relative) < (0.04 if dtype == jnp.bfloat16 else 0.012)
        # Unrestricted queries can read real keys even at padded query positions.
        if padding is not None and (isinstance(mask, Causal) or name in ("dk", "dv")):
            np.testing.assert_array_equal(actual[1, :137], 0)
