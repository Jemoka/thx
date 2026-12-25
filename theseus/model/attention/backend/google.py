"""JAX Mosaic attention on Hopper and Splash attention on TPU."""

from typing import TYPE_CHECKING, ClassVar, NamedTuple, cast

import jax
import jax.numpy as jnp

from theseus.base.chip import SUPPORTED_CHIPS
from theseus.config import field
from theseus.model.utils import using_chip
from ..mask import Causal, CausalWindow, Mask
from ..modifier import Softcap
from .base import Inputs
from .builtin import Builtin


if TYPE_CHECKING:
    from jax.experimental.pallas.ops.tpu import splash_attention as splash


class BlockSizes(NamedTuple):
    """Query and KV tile lengths in tokens for JAX's three attention passes."""

    block_q: int
    block_kv: int
    block_q_dq: int
    block_kv_dq: int
    block_q_dkv: int
    block_kv_dkv: int


class TiledAttention(Builtin):
    """Configure how many queries and keys the kernel processes at a time.

    block_q and block_kv control the forward pass. The _dq and _dkv
    suffixes control the passes that compute query and key/value gradients.
    Each "auto" uses a tile chosen for the chip and mask.
    """

    DEFAULT_BLOCK_SIZE: ClassVar[int]

    block_q: int | str = field("architecture/attention/kernel/block_q", default="auto")
    block_kv: int | str = field(
        "architecture/attention/kernel/block_kv", default="auto"
    )
    block_q_dq: int | str = field(
        "architecture/attention/kernel/block_q_dq", default="auto"
    )
    block_kv_dq: int | str = field(
        "architecture/attention/kernel/block_kv_dq", default="auto"
    )
    block_q_dkv: int | str = field(
        "architecture/attention/kernel/block_q_dkv", default="auto"
    )
    block_kv_dkv: int | str = field(
        "architecture/attention/kernel/block_kv_dkv", default="auto"
    )

    def _automatic_block_size(self, sequence_length: int, mask: Mask | None) -> int:
        return self.DEFAULT_BLOCK_SIZE

    @staticmethod
    def _tile_length(value: int | str, default: int) -> int:
        if value == "auto":
            return default
        if type(value) is not int or value < 1:
            raise ValueError(
                f"Expected a positive tile length or 'auto', got {value!r}"
            )
        return value

    def block_sizes(
        self, sequence_length: int, mask: Mask | None = None
    ) -> BlockSizes | None:
        """Choose the query and key block sizes for each pass.

        Args:
            sequence_length: Number of tokens on this device.
            mask: Optional mask used to choose the default sizes.

        Returns:
            Forward and backward block sizes, or None for incomplete blocks.
        """
        default = self._automatic_block_size(sequence_length, mask)
        sizes = BlockSizes(
            block_q=self._tile_length(self.block_q, default),
            block_kv=self._tile_length(self.block_kv, default),
            block_q_dq=self._tile_length(self.block_q_dq, default),
            block_kv_dq=self._tile_length(self.block_kv_dq, default),
            block_q_dkv=self._tile_length(self.block_q_dkv, default),
            block_kv_dkv=self._tile_length(self.block_kv_dkv, default),
        )
        if any(
            value % self.DEFAULT_BLOCK_SIZE or sequence_length % value
            for value in sizes
        ):
            return None
        return sizes


class JaxHopper(TiledAttention):
    """Use JAX's Hopper attention kernel when it supports training on these inputs."""

    # This kernel emits Hopper-specific sm_90a WGMMA instructions.
    # JAX 0.10.2 accepts BF16 at the API but allocates FP16 V in shared
    # memory. Its probability-times-V WGMMA then rejects the mixed operands.
    DTYPES = (jnp.float16,)
    CHIPS = tuple(SUPPORTED_CHIPS[c] for c in ("h100", "h200", "gh200"))

    DEFAULT_BLOCK_SIZE = 64
    max_concurrent_steps: int = field(
        "architecture/attention/kernel/jax_hopper/max_concurrent_steps", default=2
    )
    compute_wgs_bwd: int = field(
        "architecture/attention/kernel/jax_hopper/compute_wgs_bwd", default=1
    )

    @classmethod
    def supports(cls, inputs: Inputs) -> bool:
        """Check whether JAX Mosaic can train on these local heads.

        Args:
            inputs: Validated heads, mask and optional score changes.

        Returns:
            True for unpadded full attention with no mesh grid collision.
        """
        # JAX resolves mesh names before the kernel's local grid names.
        grid = {"batch", "heads", "q_seq", "kv_seq", "wg"}
        return (
            inputs.modification is None
            and inputs.padding_mask is None
            and grid.isdisjoint(jax.sharding.get_abstract_mesh().axis_names)
            and cls._supports_self_attention_layout(
                inputs, widths=(64, 128), masks=(Mask,)
            )
        )

    def compute(self, inputs: Inputs) -> jax.Array:
        """Run JAX's Hopper kernel or use built-in attention.

        Args:
            inputs: This device's validated queries, keys, values and masks.

        Returns:
            Values shaped [batch, queries, query heads, value width].
        """
        q, k = inputs.q, inputs.k
        sizes = self.block_sizes(q.shape[1])
        # Two warpgroups split the forward query rows. The backward pass
        # splits query rows for dQ and key rows for dK/dV.
        if (
            sizes is None
            or self.max_concurrent_steps < 2
            or self.compute_wgs_bwd not in (1, 2)
            or q.shape[1] % (2 * sizes.block_q)
            or q.shape[1] % (self.compute_wgs_bwd * sizes.block_q_dq)
            or k.shape[1] % (self.compute_wgs_bwd * sizes.block_kv_dkv)
        ):
            self.warn_fallback(
                "jax_hopper", "the Mosaic tile or warp group settings do not fit"
            )
            return super().compute(inputs)
        try:
            from jax.experimental.pallas.ops.gpu import attention_mgpu
        except ImportError:
            self.warn_fallback("jax_hopper", "JAX Mosaic attention is unavailable")
            return super().compute(inputs)
        config = attention_mgpu.TuningConfig(
            **sizes._asdict(),
            max_concurrent_steps=self.max_concurrent_steps,
            compute_wgs_bwd=self.compute_wgs_bwd,
        )
        # Mosaic computes softmax(Q @ K.T) directly. Scale Q before
        # entering the kernel so its backward pass includes the same factor.
        self.log_selection("jax_hopper")
        return cast(
            jax.Array,
            attention_mgpu.attention(q * (q.shape[-1] ** -0.5), k, inputs.v, config),
        )


class JaxTPU(TiledAttention):
    """Run Splash on TPU with a full, causal or sliding-window mask.

    On v6e, auto loads larger KV tiles for dense attention than for
    windows. block_kv_compute and block_kv_dkv_compute control how many
    keys each forward or backward matrix product consumes from a load.
    Explicit tile lengths take precedence over measured defaults.
    """

    NAME: ClassVar[str] = "jax_tpu"
    DTYPES = (jnp.bfloat16,)
    CHIPS = tuple(
        SUPPORTED_CHIPS[c] for c in ("tpu-v4", "tpu-v5e", "tpu-v5p", "tpu-v6e")
    )

    DEFAULT_BLOCK_SIZE = 128
    DEFAULT_DENSE_MIN_TOKENS: ClassVar[int] = DEFAULT_BLOCK_SIZE
    auto_dense_min_tokens: int | str = field(
        "architecture/attention/kernel/jax_tpu/auto_dense_min_tokens", default="auto"
    )
    auto_window_min_tokens: int = field(
        "architecture/attention/kernel/jax_tpu/auto_window_min_tokens", default=2048
    )
    auto_window_max_width: int = field(
        "architecture/attention/kernel/jax_tpu/auto_window_max_width", default=128
    )
    block_kv_compute: int | str = field(
        "architecture/attention/kernel/jax_tpu/block_kv_compute", default="auto"
    )
    block_kv_dkv_compute: int | str = field(
        "architecture/attention/kernel/jax_tpu/block_kv_dkv_compute", default="auto"
    )

    # KV tokens per load and per matrix product, measured on Trillium.
    # A window can skip more blocks with the smaller load.
    _V6E_DENSE: ClassVar[tuple[int, int]] = (1024, 256)
    _V6E_WINDOW: ClassVar[tuple[int, int]] = (512, 512)

    def _automatic_block_size(self, sequence_length: int, mask: Mask | None) -> int:
        if using_chip("tpu-v6e"):
            dense, _ = self._V6E_DENSE
            window, _ = self._V6E_WINDOW
            if type(mask) is not CausalWindow and sequence_length % dense == 0:
                return dense
            if sequence_length % window == 0:
                return window
        return self.DEFAULT_BLOCK_SIZE

    def _compute_tile_length(self, value: int | str, block: int) -> int:
        default = self.DEFAULT_BLOCK_SIZE
        if using_chip("tpu-v6e"):
            for load, compute in (self._V6E_DENSE, self._V6E_WINDOW):
                if block == load:
                    default = compute
        return self._tile_length(value, default)

    def _splash_block_sizes(
        self, length: int, mask: Mask
    ) -> "splash.BlockSizes | None":
        from jax.experimental.pallas.ops.tpu import splash_attention as splash

        sizes = self.block_sizes(length, mask)
        if sizes is None:
            return None
        kv = self._compute_tile_length(self.block_kv_compute, sizes.block_kv)
        dkv = self._compute_tile_length(self.block_kv_dkv_compute, sizes.block_kv_dkv)
        # Each load must contain a whole number of aligned compute tiles.
        for load, compute in ((sizes.block_kv, kv), (sizes.block_kv_dkv, dkv)):
            if compute % self.DEFAULT_BLOCK_SIZE or load % compute:
                return None
        return splash.BlockSizes(
            **sizes._asdict(), block_kv_compute=kv, block_kv_dkv_compute=dkv
        )

    @classmethod
    def supports(cls, inputs: Inputs) -> bool:
        """Check whether Splash supports this attention call.

        Args:
            inputs: Validated heads, mask and optional score changes.

        Returns:
            True for supported masks and widths with ordinary scores or Softcap.
        """
        return (
            inputs.modification is None or type(inputs.modification.module) is Softcap
        ) and cls._supports_self_attention_layout(
            inputs, widths=(128, 256), masks=(Mask, Causal, CausalWindow)
        )

    def compute(self, inputs: Inputs) -> jax.Array:
        """Run Splash or use built-in attention when a block cannot fit.

        Args:
            inputs: This device's validated queries, keys, values and masks.

        Returns:
            Values shaped [batch, queries, query heads, value width].
        """
        assert isinstance(inputs.mask, Mask)
        sizes = self._splash_block_sizes(inputs.q.shape[1], inputs.mask)
        if sizes is None:
            self.warn_fallback(self.NAME, "the Splash tile settings do not fit")
            return super().compute(inputs)
        self.log_selection(self.NAME)
        return self._compute_splash_attention(inputs, sizes)

    def _compute_splash_attention(
        self, inputs: Inputs, sizes: "splash.BlockSizes", *, interpret: bool = False
    ) -> jax.Array:
        from jax.experimental.pallas.ops.tpu import splash_attention as splash

        q, k, v, mask = inputs[:4]
        shape = (q.shape[1], k.shape[1])
        splash_mask: splash.Mask
        if type(mask) is CausalWindow:
            splash_mask = splash.LocalMask(
                shape, window_size=(mask.window - 1, 0), offset=0
            )
        elif type(mask) is Causal:
            splash_mask = splash.CausalMask(shape)
        else:
            splash_mask = splash.FullMask(shape)
        modifier = inputs.modification.module if inputs.modification else None
        kernel = splash.make_splash_mha(
            splash.MultiHeadMask([splash_mask] * q.shape[2]),
            block_sizes=sizes,
            attn_logits_soft_cap=modifier.cap
            if isinstance(modifier, Softcap)
            else None,
            head_shards=1,
            q_seq_shards=1,
            interpret=interpret,
        )
        # Splash consumes [heads,tokens,width] and expects pre-scaled queries.
        operands = (
            (q * (q.shape[-1] ** -0.5)).swapaxes(1, 2),
            k.swapaxes(1, 2),
            v.swapaxes(1, 2),
        )
        if inputs.padding_mask is None:
            return cast(jax.Array, jax.vmap(kernel)(*operands).swapaxes(1, 2))

        # Every query belongs to segment one. Only real keys join it.
        valid = inputs.padding_mask.astype(jnp.int32)
        segments = splash.SegmentIds(jnp.ones_like(valid), valid)
        y = jax.vmap(kernel)(*operands, segments).swapaxes(1, 2)

        # Splash uses a finite mask value, so empty rows need explicit zeros.
        # Count visible keys in each window without a query-by-key table.
        if type(mask) is Mask:
            readable = jnp.any(valid, axis=1, keepdims=True)
        else:
            count = jnp.cumsum(valid, axis=1)
            if type(mask) is CausalWindow and mask.window < shape[1]:
                count -= jnp.pad(count[:, : -mask.window], ((0, 0), (mask.window, 0)))
            readable = count > 0
        return jnp.where(readable[..., None, None], y, 0)
