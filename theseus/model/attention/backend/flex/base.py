"""FlexAttention checks the input layout and calls flex_attention.

Inference and training share one forward pass. Training keeps the row
normalizers for tiled_gradients, which reconstructs the probabilities
one tile at a time. The unmodified path saves no modifier inputs.
"""

from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp

from theseus.base.chip import Chip, SUPPORTED_CHIPS
from theseus.config import field
from theseus.model.utils import using_chip
from ...mask import Mask
from ..base import Inputs, ModifierInputs, QueryHeads
from ..builtin import Builtin


if TYPE_CHECKING:
    from .mma import MatrixProducts


Gradients = (
    tuple[jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, ModifierInputs]
)


@partial(jax.custom_vjp, nondiff_argnums=(0, 1))
def flex_attention(
    mask: Mask,
    tiles: "GradientTiles",
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    padding_mask: jax.Array | None,
    heads: QueryHeads,
    modification: ModifierInputs | None = None,
) -> jax.Array:
    """Run Flex attention and its custom gradient on one device.

    Args:
        mask: Which query-key pairs each head can read.
        tiles: Block sizes and implementation for the backward pass.
        q: Queries shaped [batch, tokens, query heads, features].
        k: Keys shaped [batch, tokens, key heads, features].
        v: Values with the same shape as k.
        padding_mask: [batch, tokens] flags. True marks a real key.
        heads: Global head count and the first local query head.
        modification: Optional score modifier, weights and token data.

    Returns:
        Attended values with the shape and dtype of q.
    """
    y, _ = FlexAttention._forward(
        mask, tiles, q, k, v, padding_mask, heads, modification
    )
    return y


def _forward_with_inputs(
    mask: Mask,
    tiles: "GradientTiles",
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    padding_mask: jax.Array | None,
    heads: QueryHeads,
    modification: ModifierInputs | None = None,
) -> tuple[jax.Array, tuple[Any, ...]]:
    y, log_normalizer = FlexAttention._forward(
        mask, tiles, q, k, v, padding_mask, heads, modification, save_normalizer=True
    )
    assert log_normalizer is not None
    return y, (q, k, v, y, padding_mask, log_normalizer, heads, modification)


def _attention_gradients(
    mask: Mask, tiles: "GradientTiles", saved_inputs: tuple[Any, ...], dy: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, None, None, ModifierInputs | None]:
    from .gradients import tiled_gradients

    q, k, v, y, padding_mask, log_normalizer, heads, modification = saved_inputs
    gradients = tiled_gradients(
        q,
        k,
        v,
        y,
        dy,
        padding_mask,
        mask,
        log_normalizer,
        query_heads=heads,
        tiles=tiles,
        modification=modification,
    )
    dq, dk, dv = gradients[:3]
    return dq, dk, dv, None, None, gradients[3] if len(gradients) == 4 else None


flex_attention.defvjp(_forward_with_inputs, _attention_gradients)


class FlexAttention(Builtin):
    """Stream the visible KV tiles for each query tile.

    Mosaic uses WGMMA on Hopper and TCGen05 on Blackwell. Both backward
    passes read the same mask and one saved normalization value per row.
    Triton computes scores and gradients on Ada, GB10 and
    RTX PRO 6000 Blackwell.
    Full, causal, windowed and custom index masks use the same pipeline.
    """

    DTYPES = (jnp.bfloat16, jnp.float16)
    TCGEN05_CHIPS: ClassVar[tuple[Chip, ...]] = tuple(
        SUPPORTED_CHIPS[name]
        for name in ("b100", "b200", "b300")
        if name in SUPPORTED_CHIPS
    )
    MOSAIC_CHIPS: ClassVar[tuple[Chip, ...]] = (
        tuple(SUPPORTED_CHIPS[c] for c in ("h100", "h200", "gh200")) + TCGEN05_CHIPS
    )
    TRITON_CHIPS: ClassVar[tuple[Chip, ...]] = tuple(
        SUPPORTED_CHIPS[c] for c in ("ada6000", "l40", "l40s", "gb10", "b6000")
    )
    CHIPS = MOSAIC_CHIPS + TRITON_CHIPS

    auto_triton_min_kv_tokens: int = field(
        "architecture/attention/kernel/flex/auto_triton_min_kv_tokens", default=8192
    )
    auto_triton_min_kv_pairs: int = field(
        "architecture/attention/kernel/flex/auto_triton_min_kv_pairs", default=1 << 24
    )

    backward: str = field("architecture/attention/kernel/flex/backward", default="auto")
    backward_tile: int = field(
        "architecture/attention/kernel/flex/backward_tile",
        default=64,
    )
    num_warps: int = field("architecture/attention/kernel/flex/num_warps", default=4)
    num_stages: int = field("architecture/attention/kernel/flex/num_stages", default=2)

    @staticmethod
    def _mosaic_grid_names() -> tuple[str, str, str]:
        """Keep local block indices distinct from device indices.

        JAX resolves mesh axes before Mosaic grid axes. Reusing a mesh
        name would index a local array with the device number.
        """
        mesh = jax.sharding.get_abstract_mesh()
        names = ("flex_batch", "flex_head", "flex_tile")
        while set(names).intersection(mesh.axis_names):
            batch, head, tile = names
            names = f"_{batch}", f"_{head}", f"_{tile}"
        return names

    @classmethod
    def _forward(
        cls,
        mask: Mask,
        tiles: "GradientTiles",
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        padding_mask: jax.Array | None,
        heads: QueryHeads,
        modification: ModifierInputs | None,
        *,
        save_normalizer: bool = False,
    ) -> tuple[jax.Array, jax.Array | None]:
        """Use the same chip-specific forward pass for inference and training."""
        if using_chip(*cls.TRITON_CHIPS):
            from .gradients.base import ModifierVJP
            from .gradients.trt import Triton

            modifier = (
                None if modification is None else ModifierVJP(modification, heads.first)
            )
            return Triton(tiles).forward(
                q,
                k,
                v,
                padding_mask,
                mask,
                query_heads=heads,
                modifier=modifier,
                save_normalizer=save_normalizer,
            )

        from .pipeline import tiled_attention

        return tiled_attention(
            q,
            k,
            v,
            padding_mask,
            mask,
            cls.matrix_products().forward,
            query_heads=heads,
            modification=modification,
            save_normalizer=save_normalizer,
        )

    @classmethod
    def matrix_products(cls) -> "MatrixProducts":
        """Choose the chip's tensor-core operations.

        Returns:
            A matched pair of forward and backward matrix operations.
        """
        from .mma import MatrixProducts, bwd, fwd

        if using_chip(*cls.TCGEN05_CHIPS):
            return MatrixProducts(fwd.Blackwell, bwd.Blackwell)
        return MatrixProducts(fwd.Hopper, bwd.Hopper)

    @classmethod
    def supports(cls, inputs: Inputs) -> bool:
        """Check whether Flex can process these inputs.

        Args:
            inputs: Validated heads, mask and optional score changes.

        Returns:
            True for supported self-attention with scalar modifier parameters.
        """
        return cls._supports_self_attention_layout(inputs, widths=(64, 128)) and (
            inputs.modification is None
            or all(
                not jnp.ndim(x) for x in jax.tree.leaves(inputs.modification.variables)
            )
        )

    def compute(self, inputs: Inputs) -> jax.Array:
        """Run Flex on supported self-attention inputs.

        Args:
            inputs: This device's validated queries, keys, values and masks.

        Returns:
            Values shaped [batch, queries, query heads, value width].
        """
        assert isinstance(inputs.mask, Mask)
        q, k, v = inputs.q, inputs.k, inputs.v
        use_triton = using_chip(*self.TRITON_CHIPS)
        self.log_selection("flex (triton)" if use_triton else "flex")
        tiles = GradientTiles(
            self.backward_tile, self.num_warps, self.num_stages, self.backward
        )
        if self.backward not in ("auto", "mosaic", "triton"):
            raise ValueError("Flex backward must be auto, mosaic or triton")
        if self.backward == "mosaic" and tiles.has_custom_triton_settings:
            raise ValueError(
                "Custom backward_tile, num_warps and num_stages require Triton"
            )
        if (
            tiles.width not in (32, 64, 128)
            or tiles.warps not in (1, 2, 4, 8)
            or tiles.stages < 1
        ):
            raise ValueError(
                "Flex needs 32, 64 or 128 tokens per gradient tile, 1–8 power-of-two warps and positive stages"
            )
        if use_triton:
            # At 128 features, two stages of 64-token tiles fit shared memory.
            # Even with pipelining disabled Q and K need separate storage.
            defaults = GradientTiles()
            footprint = tiles.width * q.shape[-1] * max(2, tiles.stages)
            if footprint > defaults.width * 128 * defaults.stages:
                self.warn_fallback(
                    "custom Triton tiles",
                    "these tiles exceed the shared memory budget",
                    "default tile width and stage count",
                )
                tiles = tiles._replace(width=defaults.width, stages=defaults.stages)
        return flex_attention(
            inputs.mask,
            tiles,
            q,
            k,
            v,
            inputs.padding_mask,
            inputs.query_heads or QueryHeads(q.shape[2]),
            inputs.modification,
        )


class GradientTiles(NamedTuple):
    """Triton settings for Flex and its backward pass.

    width counts the queries and keys in a square gradient tile.
    Triton doubles the rows and halves the columns in forward when
    the sequence fits. This lets each KV load serve twice as many queries.
    """

    width: int = FlexAttention.backward_tile
    warps: int = FlexAttention.num_warps
    stages: int = FlexAttention.num_stages
    implementation: str = FlexAttention.backward

    @property
    def has_custom_triton_settings(self) -> bool:
        """Return whether any Triton tuning field differs from its Flex default."""
        return (
            self.width != FlexAttention.backward_tile
            or self.warps != FlexAttention.num_warps
            or self.stages != FlexAttention.num_stages
        )
