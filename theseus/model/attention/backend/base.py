"""Portable quadratic attention and the backend call contract."""

from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from typing import Any, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
from loguru import logger

from theseus.base.chip import Chip
from theseus.model.module import Module

from ..mask import Mask
from ..modifier import Modifier
from ..modifier.base import ModifierInputs as ModifierInputs


# Attention sets this while running its core. Standalone backends cannot
# ask Linen whether the layer is initializing.
attention_initializing = ContextVar("attention_initializing", default=False)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class QueryHeads:
    """Identify this device's heads in the original mask.

    Attributes:
        count: Total query heads across all devices.
        first: Global index of the first local head. None starts at zero.
    """

    count: int = jax.tree.static()
    first: jax.Array | None = None


class Inputs(NamedTuple):
    """Describe one attention call. Use Inputs.new to validate arrays.

    Attributes:
        q: Query heads for the incoming tokens.
        k: Key heads, including any cached keys.
        v: One value head for each key head.
        mask: Which query-key pairs may interact.
        padding_mask: Flags marking real keys.
        offset: First query's zero-based slot, including padding.
        query_heads: Global head count and the first local head.
        modification: Optional score modifier, weights and token data.
    """

    q: jax.Array
    k: jax.Array
    v: jax.Array
    mask: Mask | jax.Array
    padding_mask: jax.Array | None
    offset: jax.Array | None
    query_heads: QueryHeads | None = None
    modification: ModifierInputs | None = None

    @property
    def dtype(self) -> jnp.dtype[Any]:
        """The common storage dtype of these query, key and value arrays."""
        return self.q.dtype

    @classmethod
    def new(
        cls,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        *,
        mask: Mask | jax.Array | None = None,
        padding_mask: jax.Array | None = None,
        offset: jax.Array | None = None,
        modifier: Modifier | None = None,
        modifications: Any = None,
    ) -> "Inputs":
        """Check head shapes and convert padding flags to boolean.

        Query heads share key and value heads in equal groups.

        Args:
            q: Queries shaped [batch, queries, query heads, key width].
            k: Keys shaped [batch, keys, key heads, key width].
            v: Values shaped [batch, keys, key heads, value width].
            mask: A Mask or boolean [batch, query heads, queries, keys]
                table. True allows a pair. Size-one dimensions broadcast.
                Omit to allow all pairs. Numeric tables raise ValueError.
            padding_mask: Flags shaped [batch, keys]. True marks a real key.
                Numeric zeros become False. Nonzero values become True.
            offset: Zero-based slot for the first query, including padding.
                None starts at zero. After five cached slots, use 5.
            modifier: Optional score change applied before masking.
            modifications: Token data for the modifier. Each array starts
                with the batch and contains one value per query or key.

        Returns:
            Validated inputs with a mask and optional modifier data.

        Raises:
            TypeError: Query, key and value dtypes differ or are nonfloating.
            ValueError: Shapes, masks or modifier inputs are incompatible.
        """
        if any(x.ndim != 4 or min(x.shape) < 1 for x in (q, k, v)):
            raise ValueError("Expected nonempty [B,T,H,D] arrays")
        if k.shape[:3] != v.shape[:3] or q.shape[0] != k.shape[0]:
            raise ValueError("Batch and KV token/head counts must match")
        if q.shape[-1] != k.shape[-1] or q.shape[2] % k.shape[2]:
            raise ValueError(
                "Q/K widths must match and KV heads must divide query heads"
            )
        if not (
            q.dtype == k.dtype == v.dtype and jnp.issubdtype(q.dtype, jnp.floating)
        ):
            raise TypeError("Q/K/V require the same floating dtype")
        if mask is not None and not isinstance(mask, Mask):
            shape = (q.shape[0], q.shape[2], q.shape[1], k.shape[1])
            if (
                mask.ndim != 4
                or mask.dtype != jnp.bool_
                or jnp.broadcast_shapes(shape, mask.shape) != shape
            ):
                raise ValueError(
                    "Expected a boolean attention table [B,H,T_query,T_key]"
                )
        if padding_mask is not None and padding_mask.shape != k.shape[:2]:
            raise ValueError("Key padding must have shape [B,T_kv]")

        modification = None
        if modifier is not None:
            modification = modifier.build_modification(q, k, modifications)
        elif modifications is not None:
            raise ValueError("Token data requires a modifier with FETCH_WITH")

        return cls(
            q,
            k,
            v,
            mask if mask is not None else Mask(parent=None),
            None if padding_mask is None else padding_mask.astype(jnp.bool_),
            offset,
            modification=modification,
        )

    def visibility(self) -> jax.Array:
        """Build a boolean table showing which keys each query can read.

        Each row is a query and each column is a key. An entry is True
        when the mask allows the pair and the key contains a real token.

        For example, here is a 5x5 causal self-attention mask where the
        first token is padding. 1 means True and 0 means False.

                       keys
                    PAD A B C D
                  +------------
              PAD |  0  0 0 0 0
                A |  0  1 0 0 0
        queries B |  0  1 1 0 0
                C |  0  1 1 1 0
                D |  0  1 1 1 1

        Returns:
            A boolean table whose last two dimensions index queries and
            keys. Shared dimensions broadcast across examples and heads.
        """
        queries = jnp.arange(self.q.shape[1])[:, None]
        if self.offset is not None:
            queries = queries + self.offset
        keys = jnp.arange(self.k.shape[1])[None, :]
        heads = jnp.arange(self.q.shape[2])[:, None, None]
        if self.query_heads is not None and self.query_heads.first is not None:
            heads = heads + self.query_heads.first
        allowed = (
            jnp.asarray(self.mask(queries, keys, head=heads), dtype=jnp.bool_)
            if isinstance(self.mask, Mask)
            else self.mask
        )
        shape = jnp.broadcast_shapes(allowed.shape, (1, 1, queries.size, keys.size))
        keep = jnp.broadcast_to(allowed, shape)
        if self.padding_mask is not None:
            keep &= self.padding_mask[:, None, None, :]
        return keep


class BaseAttentionBackend(Module):
    """Explicit grouped attention. A wider value head is valid for cross-attention."""

    CHIPS: ClassVar[tuple[Chip, ...]] = ()
    DTYPES: ClassVar[tuple[type[Any], ...]] = (jnp.float32, jnp.bfloat16, jnp.float16)

    @staticmethod
    @cache
    def _log_once(write: Callable[..., None], message: str, *args: str) -> None:
        write(message, *args)

    @staticmethod
    def log_selection(backend: str) -> None:
        """Log each selected implementation once per process.

        Args:
            backend: Name of the implementation that will run.
        """
        if attention_initializing.get():
            return
        BaseAttentionBackend._log_once(
            logger.info, "ATTENTION | selected backend {}", backend
        )

    @staticmethod
    def log_fallback(
        requested: str, reason: str, fallback: str = "builtin", note: str | None = None
    ) -> None:
        """Explain each unsupported request once per process.

        Args:
            requested: Name of the requested backend.
            reason: Why the backend cannot run this call.
            fallback: Name of the replacement backend.
            note: Optional sentence explaining a consequence of the fallback.
        """
        if attention_initializing.get():
            return
        if note:
            reason = f"{reason}. {note}"
        BaseAttentionBackend._log_once(
            logger.warning,
            "ATTENTION | falling back from {} to {} because {}",
            requested,
            fallback,
            reason,
        )

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        if not all(isinstance(c, Chip) for c in cls.CHIPS):
            raise TypeError("Backend CHIPS must contain Theseus Chip objects")

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Collect this backend's dependencies.

        Returns:
            An empty list. The reference backend has no child modules.
        """
        return []

    def __call__(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        *,
        mask: Mask | jax.Array | None = None,
        padding_mask: jax.Array | None = None,
        offset: jax.Array | None = None,
        modifier: Modifier | None = None,
        modifications: Any = None,
    ) -> jax.Array:
        """Validate projected heads, divide the work and run this backend.

        Args:
            q: Queries shaped [batch, queries, query heads, key width].
            k: Keys shaped [batch, keys, key heads, key width].
            v: Values shaped [batch, keys, key heads, value width].
            mask: A Mask or boolean [batch, query heads, queries, keys]
                table. True allows a pair. Size-one dimensions broadcast.
                Omit to allow all pairs. Numeric tables raise ValueError.
            padding_mask: Flags shaped [batch, keys]. True marks a real key.
                Numeric zeros become False. Nonzero values become True.
            offset: Zero-based slot for the first query, including padding.
                None starts at zero. After five cached slots, use 5.
            modifier: Optional score change applied before masking.
            modifications: Token data for the modifier. Each array starts
                with the batch and contains one value per query or key.

        Returns:
            Values shaped [batch, queries, query heads, value width].

        Raises:
            TypeError: Query, key and value dtypes differ or are nonfloating.
            ValueError: Shapes, masks or modifier inputs are incompatible.
        """
        from ..core import Core
        from ..projector import Projections

        y, _ = Core(parent=None)(
            Projections(q, k, v),
            backend=self,
            mask=mask,
            padding_mask=padding_mask,
            offset=offset,
            modifier=modifier,
            modifications=modifications,
        )
        return y

    @classmethod
    def supports(cls, inputs: Inputs) -> bool:
        """Check local input metadata without reading array values.

        Args:
            inputs: Validated heads, mask and optional score changes.

        Returns:
            Whether the backend accepts these inputs on a compatible chip.
            The portable reference accepts every validated floating dtype.
        """
        return not cls.CHIPS or inputs.dtype in cls.DTYPES

    def compute(self, inputs: Inputs) -> jax.Array:
        """Run the local kernel on inputs already checked by dwim.

        Args:
            inputs: This device's validated queries, keys, values and masks.

        Returns:
            Values shaped [batch, queries, query heads, value width].
        """
        self.log_selection("reference")
        return self._dense_attention(inputs)

    @staticmethod
    def _dense_attention(inputs: Inputs) -> jax.Array:
        """Evaluate the full score table with ordinary differentiable JAX operations."""
        b, t, h, _ = inputs.q.shape
        k, v = inputs.k, inputs.v
        weights = BaseAttentionBackend.attention_weights(inputs).astype(v.dtype)
        weights = weights.reshape(b, k.shape[2], -1, t, k.shape[1])
        out = jnp.einsum("bgrts,bsgd->btgrd", weights, v)
        return out.reshape(b, t, h, v.shape[-1])

    @staticmethod
    def attention_weights(inputs: Inputs) -> jax.Array:
        """Compute the same probabilities for reference attention and inspection.

        Args:
            inputs: Projected heads, masks and optional score modification.

        Returns:
            Float32 probabilities shaped [batch, heads, queries, keys].
            Queries with no visible keys have zero weight everywhere.
        """
        q, k = inputs.q, inputs.k
        b, t, h, d = q.shape
        grouped = q.reshape(b, t, k.shape[2], -1, d)
        scores = jnp.einsum(
            "btgrd,bsgd->bgrts", grouped, k, preferred_element_type=jnp.float32
        )
        scores = scores.reshape(b, h, t, k.shape[1]) * (d**-0.5)
        modification = inputs.modification
        if modification is not None:
            first = inputs.query_heads.first if inputs.query_heads else None
            logits = modification.module.bind(modification.variables).apply_to_scores(
                scores, q, k, inputs.offset, first, modification.data
            )
            # A modifier can return one score per key, shared across queries and heads.
            scores = jnp.broadcast_to(logits, scores.shape).astype(jnp.float32)
        keep = inputs.visibility()
        scores = jnp.where(keep, scores, -3.4e38)
        return jnp.where(keep, jax.nn.softmax(scores, axis=-1), 0)
