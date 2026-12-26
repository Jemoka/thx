"""Customize which tokens attend to each other and how their scores are computed.

Flex chooses a forward and backward implementation for the mask, layout
and GPU. Training saves the logarithm of each query's softmax denominator.
The backward pass uses it to recover probabilities for one tile at a time,
so the full matrix of attention weights never needs to be saved.
"""

from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from theseus.base.chip import Chip, SUPPORTED_CHIPS
from theseus.config import field
from theseus.model.utils import using_chip
from ...mask import Mask
from ..base import Inputs, ModifierInputs, QueryHeads
from ..builtin import Builtin
from ..fa4.utils import FlashLSE, canonical_mask
from .blocks import block_lists


if TYPE_CHECKING:
    from .mma import MatrixProducts


#### public types ####


Gradients = (
    tuple[jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, ModifierInputs]
)
"""Gradients of queries, keys and values, optionally followed by score gradients."""


#### public functions ####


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
    """Compute self-attention with custom masks and differentiable score modifiers.

    The mask decides which keys each query can attend to on each head.
    The modifier changes each pair's scaled dot product before softmax.
    For example, a mask can keep the first token visible even after it
    leaves a sliding window. A modifier can then favor nearby keys by
    subtracting a penalty proportional to distance.

    Flex skips blocks of keys that the mask hides from every query in
    a block. It applies the modifier inside the attention kernel, so
    neither pass stores the full score matrix. JAX computes gradients
    for q, k, v and the modifier's weights and token data.

    This function takes one device's share of the heads. Use
    `FlexAttention()(q, k, v, mask=mask, modifier=modifier)` to validate
    the inputs and distribute them across devices.

    Args:
        mask: A Mask whose call `mask(i, j, head)` returns True when
            query i can attend to key j on the given head.
        tiles: Forward and backward kernel choices and Triton tile settings.
        q: Queries shaped [batch, tokens, query heads, features]. Use
            float16 or bfloat16, a multiple of 128 tokens and 64 or 128
            features per head.
        k: Keys shaped [batch, tokens, key heads, features]. Each key
            head serves an equal number of consecutive query heads.
        v: Values shaped like k. All three arrays share one dtype.
        padding_mask: Boolean flags shaped [batch, tokens]. False excludes
            a key even when the mask allows it. Pass None for no padding.
        heads: Total query heads across devices and the global index of
            this device's first query head.
        modification: Optional result of `Modifier.build_modification()`.
            The modifier must act on each score independently.

    Returns:
        Attended values with the shape and dtype of q. A query with no
        visible keys returns a zero vector.
    """
    y, _ = FlexAttention.compute_forward(
        mask, tiles, q, k, v, padding_mask, heads, modification
    )
    return y


#### public classes ####


class FlexAttention(Builtin):
    """Run self-attention with a user-defined mask and optional score modifier.

    Pass a `Mask` to control visibility and a `Modifier` to change scores
    before softmax. Flex chooses a kernel for each pass based on the GPU
    and the rules you supply. With FlashAttention, Flex lists fully
    visible tiles separately from tiles that need individual mask checks.
    Padding can change those lists on every call. Score modifiers run in
    Mosaic or Triton so JAX can also differentiate their weights and data.

    Example:
        Let each query attend to the first token, itself and the preceding
        127 tokens. ALiBi penalizes distant keys at a different rate on
        each head.

            from theseus.model.attention.backend import FlexAttention
            from theseus.model.attention.mask import Mask
            from theseus.model.attention.modifier import ALiBi

            class WindowWithFirstToken(Mask):
                def __call__(self, i, j, head=None):
                    return (j == 0) | ((j <= i) & (i - j < 128))

            bias = ALiBi(n_head=q.shape[2])
            y = FlexAttention()(q, k, v, mask=WindowWithFirstToken(), modifier=bias)

    Attributes:
        forward: Use "auto" to choose a kernel, "fa4" to request
            FlashAttention or "native" for Mosaic or Triton.
        backward: Gradient kernel preference. One of "auto", "fa4",
            "mosaic" or "triton". The two passes can use different kernels.
        backward_tile: Tokens along each side of a Triton gradient tile.
        num_warps: Groups of 32 GPU threads per Triton thread block.
        num_stages: Number of stages in the Triton memory pipeline.
        auto_triton_min_kv_tokens: Minimum number of keys across the local
            batch and key heads for automatic Triton selection with a modifier.
        auto_triton_min_kv_pairs: Minimum number of local query-key pairs
            for that choice, counting each shared key head once.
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
    AUTO_TRITON_CHIPS: ClassVar[tuple[Chip, ...]] = tuple(
        SUPPORTED_CHIPS[c] for c in ("ada6000", "l40", "l40s", "gb10", "b6000")
    )
    TRITON_CHIPS: ClassVar[tuple[Chip, ...]] = AUTO_TRITON_CHIPS + tuple(
        SUPPORTED_CHIPS[c]
        for c in (
            "a100",
            "a100-pcie-40gb",
            "a5000",
            "a6000",
            "rtx3090",
            "rtx5090",
        )
    )
    CHIPS = MOSAIC_CHIPS + TRITON_CHIPS

    auto_triton_min_kv_tokens: int = field(
        "architecture/attention/kernel/flex/auto_triton_min_kv_tokens", default=8192
    )
    auto_triton_min_kv_pairs: int = field(
        "architecture/attention/kernel/flex/auto_triton_min_kv_pairs", default=1 << 24
    )

    forward: str = field("architecture/attention/kernel/flex/forward", default="auto")
    backward: str = field("architecture/attention/kernel/flex/backward", default="auto")
    backward_tile: int = field(
        "architecture/attention/kernel/flex/backward_tile",
        default=64,
    )
    num_warps: int = field("architecture/attention/kernel/flex/num_warps", default=4)
    num_stages: int = field("architecture/attention/kernel/flex/num_stages", default=2)

    #### public methods ####

    @staticmethod
    def mosaic_grid_names() -> tuple[str, str, str]:
        """Choose names for the three axes of a Mosaic kernel launch.

        JAX looks up device mesh names before kernel axis names. Reusing
        a mesh name could select a batch item by device number.

        Returns:
            Names for the batch, head and tile axes that differ from
            every axis in the active device mesh.
        """
        mesh = jax.sharding.get_abstract_mesh()
        names = ("flex_batch", "flex_head", "flex_tile")
        while set(names).intersection(mesh.axis_names):
            batch, head, tile = names
            names = f"_{batch}", f"_{head}", f"_{tile}"
        return names

    @classmethod
    def compute_forward(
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
    ) -> tuple[jax.Array, jax.Array | FlashLSE | None]:
        """Choose a forward kernel and optionally save its softmax statistics.

        Flex first checks whether FlashAttention can express the mask on
        this GPU. Mosaic or Triton can handle individual masked pairs,
        padded keys and changes to the scores.

        Args:
            mask: Rule for which keys each query can read.
            tiles: Kernel preferences and Triton tile settings.
            q: Queries shaped [batch, tokens, query heads, features].
            k: Keys shaped [batch, tokens, key heads, features].
            v: Values with the same shape as k.
            padding_mask: Optional [batch, tokens] flags. False hides a key.
            heads: Global query head count and the first local query head.
            modification: Optional score modifier, weights and token data.
            save_normalizer: Request the logarithm of the softmax denominator
                for every query so the backward pass can recover probabilities.

        Returns:
            Attended values shaped like q and the saved row statistics.
            FlashAttention always returns natural logarithms in FlashLSE.
            Mosaic and Triton return base-two logarithms when requested
            and None otherwise.
        """
        if tiles.forward != "native":
            if modification is None:
                from ..fa4.forward import flash_forward

                result = flash_forward(
                    q,
                    k,
                    v,
                    mask,
                    force=tiles.forward == "fa4",
                    padding_mask=padding_mask,
                    blocks=partial(block_lists, mask, q.shape, heads),
                )
                if result is not None:
                    cls.log_selection("flex (fa4)")
                    return result
            if tiles.forward == "fa4":
                cls.log_fallback(
                    "fa4", "the GPU, installed wheels or mask need native Flex", "flex"
                )

        if using_chip(*cls.TRITON_CHIPS):
            cls.log_selection("flex (triton)")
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

        cls.log_selection("flex")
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
        """Choose the matrix operations for the native Mosaic kernels.

        Both passes must agree on how the GPU distributes each tile
        among its threads. Hopper and Blackwell use different instructions.

        Returns:
            A matched pair of forward and backward matrix operations.
        """
        from .mma import MatrixProducts, bwd, fwd

        if using_chip(*cls.TCGEN05_CHIPS):
            return MatrixProducts(fwd.Blackwell, bwd.Blackwell)
        return MatrixProducts(fwd.Hopper, bwd.Hopper)

    @classmethod
    def supports(cls, inputs: Inputs) -> bool:
        """Check the input layout for Flex without running a GPU kernel.

        Args:
            inputs: Validated heads, mask and optional score changes.

        Returns:
            True for FP16 or BF16 self-attention with a Mask, no offset,
            a multiple of 128 tokens and matching head widths of 64 or 128.
            Each learned score parameter must be a scalar.
        """
        return cls._supports_self_attention_layout(inputs, widths=(64, 128)) and (
            inputs.modification is None
            or all(
                not jnp.ndim(x) for x in jax.tree.leaves(inputs.modification.variables)
            )
        )

    def compute(self, inputs: Inputs) -> jax.Array:
        """Run self-attention with the selected forward and gradient kernels.

        A one-token window copies the corresponding value or returns
        zero if that key is padding. Flex can also group interleaved
        tokens that attend independently, run attention on the shorter
        sequences and restore the original token order.

        Args:
            inputs: This device's validated queries, keys, values and masks.

        Returns:
            Values shaped [batch, queries, query heads, value width].

        Raises:
            ValueError: A kernel name or Triton setting is invalid, or
                custom Triton settings conflict with the gradient kernel.
        """
        mask = inputs.mask
        assert isinstance(mask, Mask)
        q, k, v = inputs.q, inputs.k, inputs.v
        use_triton = using_chip(*self.TRITON_CHIPS)
        if self.forward not in ("auto", "native", "fa4"):
            raise ValueError("Flex forward must be auto, native or fa4")
        tiles = GradientTiles(
            self.backward_tile,
            self.num_warps,
            self.num_stages,
            self.backward,
            self.forward,
        )
        if self.backward not in ("auto", "mosaic", "triton", "fa4"):
            raise ValueError("Flex backward must be auto, mosaic, triton or fa4")
        if self.backward in ("mosaic", "fa4") and tiles.has_custom_triton_settings:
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
                self.log_fallback(
                    "custom Triton tiles",
                    "these tiles exceed the shared memory budget",
                    "default tile width and stage count",
                )
                tiles = tiles._replace(width=defaults.width, stages=defaults.stages)
        heads = inputs.query_heads or QueryHeads(q.shape[2])
        padding = inputs.padding_mask
        if self.forward != "native" and inputs.modification is None:
            normalized = canonical_mask(mask, q.shape[1])
            if normalized is None:
                # With one key per query, neither Q nor K affects the result.
                if padding is not None:
                    v = jnp.where(padding[:, :, None, None], v, 0)
                return jnp.repeat(v, q.shape[2] // v.shape[2], axis=2)

            from .interleave import fold_batch, fold_heads, key_groups, permute_queries

            mask = normalized
            order = key_groups(mask, q.shape[1], heads.count)
            if order is not None:
                groups = order.shape[1]
                self.log_selection("flex (interleaved)")
                packed = permute_queries(
                    q, np.argsort(order, axis=1).astype(np.int32), heads
                )
                # Padding is shared across heads. Give each group a separate
                # batch entry only when it needs its own padding flags.
                fold = fold_heads if padding is None else fold_batch
                local_heads = q.shape[2] * (groups if padding is None else 1)
                y = flex_attention(
                    Mask(parent=None),
                    tiles,
                    fold(packed, groups),
                    fold(k, groups),
                    fold(v, groups),
                    None if padding is None else fold_batch(padding, groups),
                    QueryHeads(local_heads),
                )
                if padding is not None:
                    y = y.reshape(q.shape[0], groups, *y.shape[1:]).swapaxes(1, 2)
                return permute_queries(y.reshape(q.shape), order, heads)
        return flex_attention(
            mask,
            tiles,
            q,
            k,
            v,
            padding,
            heads,
            inputs.modification,
        )


class GradientTiles(NamedTuple):
    """Carry the kernel choices from the attention call into its gradient.

    Attributes:
        width: Queries and keys per side of a square Triton gradient tile.
            The forward kernel can double the rows and halve the columns
            so each key and value load serves twice as many queries.
        warps: Groups of 32 GPU threads per Triton thread block.
        stages: Number of stages in the Triton memory pipeline.
        implementation: Requested backward kernel or "auto".
        forward: Requested forward kernel or "auto".
    """

    width: int = FlexAttention.backward_tile
    warps: int = FlexAttention.num_warps
    stages: int = FlexAttention.num_stages
    implementation: str = FlexAttention.backward
    forward: str = FlexAttention.forward

    #### public methods ####

    @property
    def has_custom_triton_settings(self) -> bool:
        """Check whether the caller tuned the Triton kernel.

        Returns:
            True if the tile width, warp count or pipeline depth differs
            from its default. These settings require a Triton backward pass.
        """
        return (
            self.width != FlexAttention.backward_tile
            or self.warps != FlexAttention.num_warps
            or self.stages != FlexAttention.num_stages
        )


#### private functions ####


# JAX passes the saved tuple directly between these two custom VJP rules.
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
    """Save the inputs, output and row statistics needed by the Flex gradient rule."""
    y, log_normalizer = FlexAttention.compute_forward(
        mask, tiles, q, k, v, padding_mask, heads, modification, save_normalizer=True
    )
    assert log_normalizer is not None
    return y, (q, k, v, y, padding_mask, log_normalizer, heads, modification)


def _attention_gradients(
    mask: Mask, tiles: "GradientTiles", saved_inputs: tuple[Any, ...], dy: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, None, None, ModifierInputs | None]:
    """Unpack the saved forward pass and return gradients in JAX argument order."""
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
