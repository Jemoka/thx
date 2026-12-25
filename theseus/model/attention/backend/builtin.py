"""Choose a JAX DPA implementation before lowering either branch."""

from typing import ClassVar, Literal

import jax
import jax.numpy as jnp

from theseus.base.chip import Chip, SUPPORTED_CHIPS
from theseus.model.utils import using_chip
from ..mask import Causal, CausalWindow, Mask
from ..modifier import ALiBi
from .base import BaseAttentionBackend, Inputs


class Builtin(BaseAttentionBackend):
    """JAX DPA with conservative fallback for unsupported layouts."""

    # cuDNN SDPA requires Ampere or newer. Builtin itself also runs on CPU and TPU.
    CUDNN_CHIPS: ClassVar[tuple[Chip, ...]] = tuple(
        SUPPORTED_CHIPS[name]
        for name in (
            "a100",
            "a100-pcie-40gb",
            "a5000",
            "a6000",
            "rtx3090",
            "ada6000",
            "l40",
            "l40s",
            "h100",
            "h200",
            "gh200",
            "b100",
            "b200",
            "b300",
            "b6000",
            "rtx5090",
            "gb10",
        )
        if name in SUPPORTED_CHIPS
    )
    preferred_implementation: Literal["xla", "cudnn"] | None = None

    @classmethod
    def _supports_self_attention_layout(
        cls,
        inputs: Inputs,
        *,
        widths: tuple[int, ...],
        masks: tuple[type[Mask], ...] | None = None,
    ) -> bool:
        """Check the dtype, shape and mask for tiled self-attention."""
        q, k, v = inputs.q, inputs.k, inputs.v
        return (
            super().supports(inputs)
            and inputs.offset is None
            and q.shape[1] == k.shape[1]
            and q.shape[1] % 128 == 0
            and q.shape[-1] in widths
            and v.shape[-1] == q.shape[-1]
            and isinstance(inputs.mask, Mask)
            and (masks is None or type(inputs.mask) in masks)
        )

    def _implementation(self, inputs: Inputs) -> Literal["xla", "cudnn"]:
        """Select a DPA lowering valid for both forward and backward."""
        q, k = inputs.q, inputs.k
        if self.preferred_implementation == "xla":
            return "xla"
        length = q.shape[1]
        if not using_chip(*self.CUDNN_CHIPS):
            reason = "this chip does not support the cuDNN attention path"
        elif q.dtype not in (jnp.float16, jnp.bfloat16):
            reason = f"cuDNN attention requires FP16 or BF16, got {q.dtype}"
        elif length != k.shape[1]:
            reason = "the query and key lengths differ"
        elif q.shape[-1] > 128 or q.shape[-1] % 8:
            reason = f"head width {q.shape[-1]} must be a multiple of 8 up to 128"
        elif type(inputs.mask) is not Mask and (
            type(inputs.mask) not in (Causal, CausalWindow) or inputs.offset is not None
        ):
            reason = "cuDNN requires full or unshifted causal attention"
        elif type(inputs.mask) is CausalWindow and (
            inputs.mask.window == 1 or inputs.modification is not None
        ):
            reason = "cuDNN windows require at least two keys and no score modifier"
        elif length % 2:
            # JAX 0.10.2 rejects odd lengths even without an attention bias.
            self.warn_fallback(
                "cuDNN",
                f"backward requires an even sequence length, got {length}",
                "XLA",
            )
            return "xla"
        else:
            return "cudnn"

        if self.preferred_implementation == "cudnn":
            self.warn_fallback("cuDNN", reason, "XLA")
        return "xla"

    def compute(self, inputs: Inputs) -> jax.Array:
        """Run JAX attention. Queries without readable keys return zeros.

        Args:
            inputs: This device's validated queries, keys, values and masks.

        Returns:
            Values shaped [batch, queries, query heads, value width].
        """
        if inputs.v.shape[-1] != inputs.q.shape[-1]:
            self.warn_fallback(
                self.preferred_implementation or "builtin",
                "the query and value head widths differ",
                "reference",
            )
            return super().compute(inputs)
        modification = inputs.modification
        if modification is not None and type(modification.module) is not ALiBi:
            if self.preferred_implementation == "cudnn":
                self.warn_fallback(
                    "cuDNN", "only ALiBi has a cuDNN bias lowering", "XLA"
                )
            self.log_selection("xla")
            return self._dense_attention(inputs)

        implementation = self._implementation(inputs)
        self.log_selection(implementation)
        if implementation == "xla" and inputs.dtype == jnp.float16:
            # JAX requests F16_F16_F32 for Q @ K.T. CPU rejects that precision
            # under JIT. GPU also rejects it when either matrix is a vector.
            # Grouped attention stacks the queries sharing each KV head.
            q, k = inputs.q, inputs.k
            rows = q.shape[1] * (q.shape[2] // k.shape[2])
            if using_chip("cpu") or 1 in (rows, k.shape[1], q.shape[-1]):
                return self._dense_attention(inputs)

        bias = None
        if modification is not None:
            # ALiBi adds a fixed bias. Evaluating it at zero gives cuDNN that bias.
            first = inputs.query_heads.first if inputs.query_heads else None
            bias = modification.module.bind(modification.variables).apply_to_scores(
                jnp.zeros((), jnp.float32), inputs.q, inputs.k, inputs.offset, first
            )
            # All examples share [heads, queries, keys] until padding differs.
            bias = bias[None, ...]

        padding = inputs.padding_mask
        window = None
        visible_keys = None
        has_visible_key = None
        if implementation == "cudnn":
            native_causal = type(inputs.mask) is not Mask
            if (
                type(inputs.mask) is CausalWindow
                and inputs.mask.window < inputs.k.shape[1]
            ):
                window = inputs.mask.window
            if padding is not None:
                if native_causal:
                    counts = jnp.cumsum(padding, axis=1)
                    if window is not None:
                        before = jnp.pad(counts[:, :-window], ((0, 0), (window, 0)))
                        counts = counts - before
                    readable = counts > 0
                else:
                    readable = jnp.any(padding, axis=1, keepdims=True)
                has_visible_key = readable[:, :, None]

                # A finite penalty can lose to a large dot product. Give empty
                # rows finite scores, then zero their outputs after attention.
                batch, queries = inputs.q.shape[:2]
                keep = padding[:, None, :] | ~readable[:, :, None]
                keep = jnp.broadcast_to(keep, (batch, queries, inputs.k.shape[1]))
                bias = jnp.where(keep[:, None], 0.0 if bias is None else bias, -jnp.inf)
            if bias is not None:
                bias = bias.astype(inputs.dtype)
        else:
            native_causal = (
                type(inputs.mask) is Causal
                and inputs.offset is None
                and padding is None
            )
            if type(inputs.mask) is Mask and padding is not None:
                visible_keys = padding[:, None, None, :]
            elif type(inputs.mask) is not Mask and not native_causal:
                visible_keys = inputs.visibility()
            if visible_keys is not None:
                has_visible_key = jnp.any(visible_keys, axis=-1).transpose(0, 2, 1)
                if (
                    bias is None
                    and inputs.dtype == jnp.bfloat16
                    and (type(inputs.mask) is Mask or using_chip("cpu"))
                ):
                    # Preserve BERT's BF16 rounding and shared padding row on XLA.
                    minimum = jnp.finfo(inputs.dtype).min  # type: ignore[no-untyped-call]
                    bias = jnp.where(visible_keys, 0.0, minimum).astype(inputs.dtype)
                    visible_keys = None
        y = jax.nn.dot_product_attention(
            inputs.q,
            inputs.k,
            inputs.v,
            implementation=implementation,
            is_causal=native_causal,
            local_window_size=(window - 1, 0) if window is not None else None,
            mask=visible_keys,
            bias=bias,
        )
        if has_visible_key is not None:
            y = jnp.where(has_visible_key[..., None], y, 0)
        return y
