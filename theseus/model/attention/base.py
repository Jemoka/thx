"""Attention owns the KV cache. Projectors and cores see ordinary arrays."""

from collections.abc import Collection
from dataclasses import replace
from typing import Any, ClassVar, cast
import flax.linen as nn
from flax.core import unfreeze
import jax
import jax.numpy as jnp
from loguru import logger

from theseus.config import configure, field
from theseus.model.module import Module
from theseus.model.utils import can_log_cache_overflow
from .backend.base import attention_initializing
from .core import Core
from .mask import Mask
from .modifier import FetchWith, Modifier
from .projector import Projector, Projections


class Attention(Module):
    """Connect a projector, mask and core. Own the layer's cache.

    The projector splits tokens into heads. The core combines values.
    The projector merges the heads back into token vectors.

    Attributes:
        PROJECTOR: Builds the input and output projections.
        MASK: Chooses which keys each query can read.
        CORE: Computes one result per query head.
        MODIFIER: Optionally changes each score before softmax.
        SUPPORTS_KV_CACHE: Whether the layer can reuse state between calls.
    """

    PROJECTOR: ClassVar[type[Projector]]
    MASK: ClassVar[type[Mask]]
    MODIFIER: ClassVar[type[Modifier] | None] = None
    CORE: ClassVar[type[Core]]
    SUPPORTS_KV_CACHE: ClassVar[bool] = True

    backend: str = field("architecture/attention/backend", default="auto")
    attention_dtype: str = field("architecture/dtype/attention", default="auto")
    block_size: int = field("architecture/block_size", default=512)
    dropout: float = field("architecture/dropout", default=0.0)
    bidirectional: bool = field("architecture/bidirectional", default=False)

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Collect the settings for this layer.

        Returns:
            The projector, mask, core and optional modifier classes.
        """
        children: list[type[Any]] = [cls.PROJECTOR, cls.MASK, cls.CORE]
        if cls.MODIFIER is not None:
            children.append(cls.MODIFIER)
        return children

    def setup(self) -> None:
        """Share the projection scope to preserve existing weight and optimizer paths."""
        self.projector: Projector = configure(self.PROJECTOR)
        nn.share_scope(self, self.projector)
        self.core: Core = configure(self.CORE)
        if self.MODIFIER is not None:
            self.modifier = configure(self.MODIFIER)
        self.head_dtype = (
            self._activation_dtype
            if self.attention_dtype == "auto"
            else self._parse_dtype(self.attention_dtype)
        )
        self.drop = nn.Dropout(self.dropout)

    def flops(self, seq: int) -> float:
        """Count training operations for one sequence.

        Args:
            seq: Number of tokens in the sequence.

        Returns:
            Floating-point operations for projections and both attention products.
        """
        return float(
            self.projector.flops(seq)
            + 12 * seq**2 * self.projector.n_head * self.projector.head_dim
        )

    def update_kv_cache(
        self,
        keys: jax.Array | None = None,
        values: jax.Array | None = None,
        padding_mask: jax.Array | None = None,
        *,
        payload: dict[str, Any] | None = None,
        offset: jax.Array | None = None,
        cache_max_len: int | None = None,
    ) -> tuple[
        jax.Array | None, jax.Array | None, jax.Array | None, dict[str, Any] | None
    ]:
        """Read or update the layer's cache.

        Call `update_kv_cache()` to read without writing.
        Pass `mutable=["cache"]` to `apply` when writing.

        Pass keys, values or padding flags to store tokens.
        Pass only a payload to replace fixed-size state.
        This saves a recurrent matrix without allocating token slots.

        For example, append C at offset 3 after a left-padded prompt.

            slot                 0   1   2   3   4
            keys and values    PAD   A   B   C   -
            padding_mask         0   1   1   1   0
            modifications        0   7   2   5   0
            next free slot                       ^

        A chunk outside the cache leaves every entry unchanged.
        Discard its output. Prefill a larger cache.
        Request `mutable=["cache", "cache_overflow"]` to collect errors
        instead of logging them inside the decode loop.

        Args:
            keys: New keys shaped [batch, tokens, heads, key width].
            values: New values shaped [batch, tokens, heads, value width].
            padding_mask: Flags shaped [batch, tokens]. True marks a real
                token. Numeric zeros become False. Other numbers become True.
                Omit for unpadded tokens. Unused slots always read False.
            payload: Extra arrays to save. With tokens, each array starts
                with [batch, tokens]. For example, `{"modifications": bias}`
                stores each bias beside its key. Without tokens, replace
                the entire payload.
            offset: Zero-based slot for the first new token, counting padding.
                None starts a new prompt at slot zero.
            cache_max_len: Slots per sequence. Defaults to the block size.

        Returns:
            The stored (keys, values, padding_mask, payload).
            Missing entries are None. Token arrays include unused slots.

        Raises:
            ValueError: The prompt is too long, token counts differ,
                or an append changes the fields stored during prefill.
        """
        stored: dict[str, Any] = {
            name: self.get_variable("cache", name)
            for name in (
                "cached_key",
                "cached_value",
                "cached_padding_mask",
                "cached_payload",
            )
        }
        if keys is None and values is None and padding_mask is None:
            if payload is not None:
                if stored["cached_padding_mask"] is not None:
                    raise ValueError("Append the payload with the incoming tokens")
                self.put_variable("cache", "cached_payload", unfreeze(payload))
                stored["cached_payload"] = payload
            return (
                stored["cached_key"],
                stored["cached_value"],
                stored["cached_padding_mask"],
                stored["cached_payload"],
            )

        tokens = keys if keys is not None else values
        if tokens is None:
            tokens = padding_mask
        assert tokens is not None
        batch, length = tokens.shape[:2]
        if padding_mask is None:
            padding_mask = jnp.ones((batch, length), dtype=jnp.bool_)
        elif padding_mask.shape != (batch, length):
            raise ValueError("Expected one padding flag per incoming token [B,T]")
        if values is not None and values.shape[:2] != (batch, length):
            raise ValueError(
                "Keys and values must have the same batch and token counts"
            )
        if payload is not None:
            leaves = jax.tree.leaves(payload)
            if not leaves or any(jnp.shape(x)[:2] != (batch, length) for x in leaves):
                raise ValueError(
                    "Expected one payload entry per incoming key [B,T,...]"
                )
        cache: dict[str, Any] = {
            "cached_key": keys,
            "cached_value": values,
            "cached_padding_mask": padding_mask.astype(jnp.bool_),
            # Linen unfreezes dictionaries between calls.
            "cached_payload": None if payload is None else unfreeze(payload),
        }
        if offset is None:
            capacity = self.block_size if cache_max_len is None else cache_max_len
            if length > capacity:
                raise ValueError("The prompt exceeds the requested cache capacity")
            updated = jax.tree.map(
                lambda x: jnp.pad(
                    x, [(0, 0), (0, capacity - length)] + [(0, 0)] * (x.ndim - 2)
                ),
                cache,
            )
            end = jnp.asarray(length, jnp.int32)
        else:
            expected: object = jax.tree.structure(stored)
            if expected != jax.tree.structure(cache):
                raise ValueError("Cached inputs must match the prompt's tree structure")
            capacity = stored["cached_padding_mask"].shape[1]
            previous_end: jax.Array = self.get_variable("cache", "cache_index")
            overflow = (offset < 0) | (offset > capacity - length)
            # Only an explicit request defers the warning. Callers using
            # mutable=True still need to hear about a rejected write.
            report_later = (
                self.scope is not None
                and isinstance(self.scope.mutable, Collection)
                and self.sow("cache_overflow", "rejected", overflow)
            )

            def reject(start: jax.Array) -> tuple[dict[str, Any], jax.Array]:
                if not report_later and can_log_cache_overflow():
                    jax.debug.callback(
                        lambda slot: logger.warning(
                            "ATTENTION | KV cache overflow at slot {}. Cannot append {} tokens "
                            "to {} slots. Cache unchanged. Discard this output and prefill a larger cache.",
                            slot,
                            length,
                            capacity,
                        ),
                        start,
                    )
                return stored, previous_end

            def append(start: jax.Array) -> tuple[dict[str, Any], jax.Array]:
                def write_slots(old: jax.Array, new: jax.Array) -> jax.Array:
                    if report_later:
                        # Both slices clamp to the same slots. On overflow,
                        # write those slots back unchanged.
                        previous = jax.lax.dynamic_slice_in_dim(
                            old, start, length, axis=1
                        )
                        new = jnp.where(overflow, previous, new)
                    return jax.lax.dynamic_update_slice_in_dim(old, new, start, axis=1)

                updated = jax.tree.map(write_slots, stored, cache)
                end = start + length
                if report_later:
                    end = jnp.where(overflow, previous_end, end)
                return updated, end

            # Even an untaken slice must fit its operand at trace time.
            if length > capacity:
                updated, end = reject(offset)
            elif report_later:
                # The decode loop needs no host callback or full-cache branch.
                updated, end = append(offset)
            else:
                updated, end = jax.lax.cond(overflow, reject, append, offset)
        for name, entry in updated.items():
            if entry is not None:
                self.put_variable("cache", name, entry)
        self.put_variable("cache", "cache_index", end)
        if payload is not None:
            # Rebuild the caller's mapping types, including ordered and frozen dictionaries.
            by_path = dict(jax.tree.leaves_with_path(updated["cached_payload"]))
            payload = jax.tree.map_with_path(lambda path, _: by_path[path], payload)
        return (
            updated["cached_key"],
            updated["cached_value"],
            updated["cached_padding_mask"],
            payload,
        )

    def compute_inputs(
        self,
        x: jax.Array,
        padding_mask: jax.Array | None,
        *,
        positions: jax.Array | None,
        cache_max_len: int | None,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[Projections, jax.Array | None, jax.Array | None, dict[str, Any] | None]:
        """Project the incoming tokens and read any cached keys.

        Cache slots include padding. Default rotary positions skip it.

            tokens             PAD PAD A B | C D
            cache slot           0   1 2 3 | 4 5
            rotary position      -   - 0 1 | 2 3

        C starts at slot 4 and rotary position 2.

        Args:
            x: Incoming vectors shaped [batch, tokens, features].
            padding_mask: Flags shaped [batch, tokens]. True marks real tokens.
            positions: Explicit rotary positions for this call, or None.
            cache_max_len: Slots per sequence, including left padding.
            payload: Extra arrays stored alongside incoming keys.
            **kwargs: Extra inputs for the projector.

        Returns:
            Projected heads, key padding flags, query offset and payload.
            The prompt sees only its own keys. Later calls see all slots.

        Raises:
            ValueError: Bidirectional attention cannot append cached tokens.
        """
        use_cache = self.SUPPORTS_KV_CACHE and self.is_mutable_collection("cache")
        if use_cache and self.bidirectional:
            if not self.is_initializing():
                raise ValueError(
                    "Bidirectional attention requires a full pass without a KV cache"
                )
            use_cache = False
        offset = self.get_variable("cache", "cache_index") if use_cache else None
        if positions is None:
            positions = jnp.arange(x.shape[1])
            if padding_mask is not None:
                positions = jnp.cumsum(padding_mask, axis=1, dtype=jnp.int32) - 1
            if offset is not None:
                _, _, cached_padding_mask, _ = self.update_kv_cache()
                assert cached_padding_mask is not None
                positions = positions + cached_padding_mask.sum(axis=1, keepdims=True)
            positions = jnp.maximum(positions, 0)

        heads = self._cast_attention_heads(self.projector.input(x, positions, **kwargs))
        if use_cache:
            keys, values, key_padding_mask, cached_payload = self.update_kv_cache(
                heads.k,
                heads.v,
                padding_mask,
                payload=payload,
                offset=offset,
                cache_max_len=cache_max_len,
            )
            if offset is not None:
                assert keys is not None and values is not None
                return (
                    replace(heads, k=keys, v=values),
                    key_padding_mask,
                    offset,
                    cached_payload,
                )
        return heads, padding_mask, None, payload

    def build_mask(self, q: jax.Array, k: jax.Array, **kwargs: Any) -> Mask:
        """Choose which keys each query may read.

        Args:
            q: Query heads shaped [batch, queries, heads, features].
            k: Key heads shaped [batch, keys, heads, features].
            **kwargs: Layer options such as a sliding window.

        Returns:
            The layer's mask, or an unrestricted mask for bidirectional
            attention. Padding applies separately.
        """
        mask_type = Mask if self.bidirectional else self.MASK
        mask: Mask = configure(
            mask_type, q_max=q.shape[1], k_max=k.shape[1], h_max=q.shape[2], parent=None
        )
        return mask

    def compute_attn(
        self,
        heads: Projections,
        mask: Mask | jax.Array,
        padding_mask: jax.Array | None,
        offset: jax.Array | None,
        *,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Run the core and save any new recurrent state.

        Args:
            heads: Projected queries, keys, values and any extra projections.
            mask: A mask or boolean table. True allows a query-key pair.
            padding_mask: Flags shaped [batch, keys]. False hides a key.
            offset: Zero-based slot of the first query, including padding.
            payload: Cached token data or the previous recurrent state.
            **kwargs: Extra core inputs such as token scores.

        Returns:
            Values shaped [batch, queries, heads, value width].
        """
        if self.MODIFIER is not None:
            kwargs["modifier"] = self.modifier
        # The dummy batch used to create parameters can select a different
        # kernel from the batch used for training or inference.
        token = attention_initializing.set(self.is_initializing())
        try:
            y, core_payload = self.core(
                heads,
                backend=self.backend,
                mask=mask,
                padding_mask=padding_mask,
                offset=offset,
                payload=payload,
                **kwargs,
            )
        finally:
            attention_initializing.reset(token)
        if (
            self.SUPPORTS_KV_CACHE
            and self.is_mutable_collection("cache")
            and (heads.payload or core_payload)
        ):
            self.update_kv_cache(
                payload={**(heads.payload or {}), **(core_payload or {})}
            )
        return y

    def compute_outputs(
        self,
        y: jax.Array,
        padding_mask: jax.Array | None,
        *,
        deterministic: bool,
    ) -> jax.Array:
        """Project heads, zero padded queries and apply dropout once.

        Args:
            y: Attended values shaped [batch, queries, heads, value width].
            padding_mask: Flags shaped [batch, queries]. False zeros that row,
                including any bias added by the output projection.
            deterministic: Set True to disable dropout.

        Returns:
            Token vectors shaped [batch, queries, features].
        """
        y = self.projector.output(y)
        if padding_mask is not None:
            y = jnp.where(padding_mask[..., None], y, 0)
        return cast(jax.Array, self.drop(y, deterministic=deterministic))

    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = False,
        cache_max_len: int | None = None,
        *,
        positions: jax.Array | None = None,
        padding_mask: jax.Array | None = None,
        attention_mask: jax.Array | None = None,
        modifications: Any = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Return one vector per incoming token.

        Pass `mutable=["cache"]` to `apply` to save state.
        On later calls, supply only new tokens.

        Args:
            x: Token vectors shaped [batch, tokens, features].
            deterministic: Set True to disable dropout.
            cache_max_len: Token slots per sequence, including left padding.
                Defaults to the model's block size. Recurrent layers ignore it.
            positions: Rotary positions shaped [tokens] or [batch, tokens].
                By default, real tokens count from zero. Explicit positions
                leave cache slots unchanged.
            padding_mask: Flags shaped [batch, tokens]. True means a real token.
                False hides that key from every query. Numeric arrays are
                cast to bool. Zero means False. Nonzero means True.
                Omit this mask when every incoming token is real.
            attention_mask: Boolean table shaped [batch, heads, tokens, keys].
                True lets a query read a key. False hides it.
                A size-one dimension broadcasts. During cached decoding,
                keys includes unused slots. This table replaces the layer's
                mask, including causality. Padding still hides keys.
                Numeric tables raise ValueError.
            modifications: Token data for the score modifier. Each array has
                shape [batch, tokens]. The cache retains key data only.
            **kwargs: Layer-specific inputs such as `sliding` for grouped attention.

        Returns:
            An array with the same shape as x.

        Raises:
            TypeError: `deterministic` is not a scalar boolean.
            ValueError: A mask has the wrong shape, the attention table
                is nonboolean, or the prompt exceeds the cache capacity.
        """
        if not isinstance(deterministic, bool) and not (
            isinstance(deterministic, jax.Array)
            and deterministic.ndim == 0
            and deterministic.dtype == jnp.bool_
        ):
            raise TypeError(
                "deterministic must be a boolean. Pass the mask as padding_mask=mask."
            )
        if padding_mask is not None:
            if padding_mask.shape != x.shape[:2]:
                raise ValueError("Expected one padding flag per incoming token [B,T]")
            padding_mask = padding_mask.astype(jnp.bool_)
        payload = None
        if (
            modifications is not None
            and self.MODIFIER is not None
            and self.MODIFIER.FETCH_WITH is FetchWith.KEYVALUE
        ):
            payload = {"modifications": modifications}
        heads, key_padding_mask, offset, payload = self.compute_inputs(
            x,
            padding_mask,
            positions=positions,
            cache_max_len=cache_max_len,
            payload=payload,
            **kwargs,
        )
        mask = (
            self.build_mask(heads.q, heads.k, **kwargs)
            if attention_mask is None
            else attention_mask
        )
        if modifications is not None:
            kwargs["modifications"] = (
                payload["modifications"]
                if payload is not None and "modifications" in payload
                else modifications
            )
        y = self.compute_attn(
            heads, mask, key_padding_mask, offset, payload=payload, **kwargs
        )
        return self.compute_outputs(
            y.astype(self._activation_dtype),
            padding_mask,
            deterministic=deterministic,
        )

    # ---- Projection precision ------------------------------------------

    @nn.nowrap
    def _cast_attention_heads(self, heads: Projections) -> Projections:
        """Cast only Q, K and V. Keep gates and recurrent state at their own precision."""
        return replace(
            heads,
            q=heads.q.astype(self.head_dtype),
            k=heads.k.astype(self.head_dtype),
            v=heads.v.astype(self.head_dtype),
        )
