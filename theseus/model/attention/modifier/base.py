"""Elementwise operations on scaled attention scores."""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, ClassVar

import jax
import jax.numpy as jnp

from theseus.model.module import Module


class FetchWith(Enum):
    """Choose which token supplies each value in modifications.

    Attributes:
        QUERY: Use the incoming query's data.
        KEYVALUE: Use the key's data. The layer caches it with that key.
    """

    QUERY = auto()
    KEYVALUE = auto()


class Modifier(Module):
    """Change one scaled QK score before masking and softmax.

    Set `FETCH_WITH` to tell the kernel whether to index each
    `[batch, tokens]` array in `modifications` by query or by key.
    The kernel can then load the data alongside the corresponding
    queries or keys and reuse it across scores.

    For example, suppose you pass `modifications=data` to attention
    and your modifier returns `scores * modifications`. For query i
    and key j in batch item b, `FetchWith.QUERY` scales the score by
    `data[b, i]` and `FetchWith.KEYVALUE` scales it by `data[b, j]`.
    Both use the same input array.

    Declare floating-point weights in `setup()`. The backward pass
    recomputes scores, so `__call__` must give the same result for
    the same inputs. It cannot draw random numbers from Flax or update
    Flax collections.

    Attributes:
        FETCH_WITH: Use `FetchWith.QUERY` for one value per query or
            `FetchWith.KEYVALUE` for one value per key. Leave this as
            None when the modifier needs no per-token data.
    """

    FETCH_WITH: ClassVar[FetchWith | None] = None

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Collect the modifier's dependencies.

        Returns:
            An empty list. The default modifier needs no other modules.
        """
        return []

    def __call__(
        self,
        scores: jax.Array,
        i: jax.Array,
        j: jax.Array,
        head: jax.Array,
        modifications: Any = None,
    ) -> jax.Array:
        """Change a score before masking and softmax.

        Use elementwise operations. The same method receives single
        scores, tiles or the entire score table.

        Args:
            scores: Scaled FP32 query-key products.
            i: Query indices, starting at zero and counting padding.
            j: Key indices, starting at zero and counting padding.
            head: Global query head indices, starting at zero.
            modifications: Token values for the current scores. A query's
                value is shared across its keys. A key's value is shared
                across the queries that attend to it.

        Returns:
            Scores that broadcast to the original shape. By default,
            each score passes through unchanged.
        """
        return scores

    def build_modification(
        self, q: jax.Array, k: jax.Array, modifications: Any
    ) -> "ModifierInputs":
        """Prepare the modifier for differentiation on each device.

        Declare floating-point weights in setup(). Every tile uses the
        same weights. Low-precision gradients accumulate in FP32.

        Args:
            q: Query heads. The first two axes index examples and queries.
            k: Key heads. The first two axes index examples and keys.
            modifications: Arrays shaped [batch, queries] for QUERY or
                [batch, keys] for KEYVALUE. Omit when FETCH_WITH is None.

        Returns:
            The unbound modifier, its weights and FP32 token data.

        Raises:
            TypeError: A variable is nonfloating or __call__ uses @nn.compact.
            ValueError: Token data does not match FETCH_WITH.
        """
        if getattr(type(self).__call__, "compact", False):
            raise TypeError(
                "A score modifier cannot use @nn.compact. Declare parameters in setup()."
            )
        fetch = self.FETCH_WITH
        if fetch is None:
            if modifications is not None:
                raise ValueError("Token data requires a modifier with FETCH_WITH")
        else:
            if not isinstance(fetch, FetchWith):
                raise ValueError("FETCH_WITH must be QUERY, KEYVALUE or None")
            token_shape = q.shape[:2] if fetch is FetchWith.QUERY else k.shape[:2]
            leaves = jax.tree.leaves(modifications)
            if not leaves or any(jnp.shape(x) != token_shape for x in leaves):
                raise ValueError(
                    f"Expected {fetch.name} modifications with shape {token_shape}"
                )
            # Use FP32 for token values in both the score calculation and its VJP.
            modifications = jax.tree.map(
                lambda x: jnp.asarray(x, jnp.float32), modifications
            )

        module, variables = self.unbind() if self.scope is not None else (self, {})
        for path, value in jax.tree.leaves_with_path(variables):
            dtype = jnp.result_type(value)
            if not jnp.issubdtype(dtype, jnp.floating):
                raise TypeError(
                    f"Modifier variable {jax.tree_util.keystr(path)} has dtype {dtype}. "
                    "Score modifiers require floating-point variables."
                )
        variables = jax.tree.map(
            lambda x: jnp.asarray(x, jnp.float32)
            if jnp.result_type(x).itemsize < 4
            else x,
            variables,
        )
        return ModifierInputs(module, variables, modifications)

    def apply_to_scores(
        self,
        scores: jax.Array,
        q: jax.Array,
        k: jax.Array,
        offset: jax.Array | None,
        first_head: jax.Array | None,
        modifications: Any = None,
    ) -> jax.Array:
        """Apply this modifier to all query-key pairs.

        Args:
            scores: [batch, heads, queries, keys] scores or a scalar zero
                when computing an additive bias.
            q: Query heads for this device.
            k: Key heads for this device.
            offset: First query's zero-based cache slot. None starts at zero.
            first_head: First local head's global index. None starts at zero.
            modifications: Optional token arrays supplied by the caller.

        Returns:
            Modified scores that broadcast to the full table.
        """
        i = jnp.arange(q.shape[1])[:, None]
        if offset is not None:
            i += offset
        j = jnp.arange(k.shape[1])[None, :]
        head = jnp.arange(q.shape[2])[:, None, None]
        if first_head is not None:
            head += first_head
        query = self.FETCH_WITH is FetchWith.QUERY
        data = jax.tree.map(
            lambda x: x[:, None, :, None] if query else x[:, None, None, :],
            modifications,
        )
        return self(scores, i, j, head=head, modifications=data)


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class ModifierInputs:
    """Keep the modifier fixed while JAX distributes its inputs.

    Attributes:
        module: The unbound modifier.
        variables: Floating-point variables shared across devices.
        data: Optional token data split along the batch dimension.
    """

    module: Modifier = field(metadata={"static": True})
    variables: Any
    data: Any
