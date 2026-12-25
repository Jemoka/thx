"""Apply the gated delta rule to projected heads and return the next state."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp

from flax.linen import nowrap

from theseus.config import configure, field
from theseus.model.layers.rmsnorm import RMSNormGated
from theseus.model.utils import using_chip
from ..mask import Causal, Mask
from ..modifier import Modifier
from ..projector import GatedDeltaProjections, Projections
from .base import Core


class GatedDeltaCore(Core):
    """Predict a value from each key, correct the prediction and read the new state.

    For a single token with log decay g and update weight beta,

        state = exp(g) * state
        error = value - key @ state
        state = state + beta * outer(key, error)
        y     = query @ state

    A chunk solves for all its corrections together. Only the state at
    the end of the chunk needs to pass to the next one.
    """

    chunk_size: int = field("architecture/attention/delta_chunk_size", default=64)
    value_dim: int = field("architecture/linear_value_head_dim", default=128)

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Collect settings for output normalization.

        Returns:
            The gated RMS normalization class.
        """
        return [RMSNormGated]

    def setup(self) -> None:
        """Normalize one value head at a time with Qwen's shared weight."""
        self.norm = configure(RMSNormGated, ndim=self.value_dim)

    def __call__(
        self,
        heads: Projections,
        *,
        mask: Mask | jax.Array | None = None,
        modifier: Modifier | None = None,
        modifications: Any = None,
        payload: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[jax.Array, dict[str, Any]]:
        """Update the recurrent matrix and read one value per query.

        Args:
            heads: Delta projections, including gate, log decay and update weight.
            mask: Full causal history. Omit or supply Causal.
            modifier: Must be None. The delta rule has no softmax scores.
            modifications: Must be None.
            payload: Previous matrix under "gd_state". None starts from zero.
            **kwargs: Shared layer arguments. The projector already handled padding.

        Returns:
            Gated values and a dictionary containing the new FP32 matrix.
            Its shape is [batch, heads, key width, value width].

        Raises:
            TypeError: The projector did not supply delta projections.
            ValueError: A mask restricts history or a modifier changes scores.
        """
        if not isinstance(heads, GatedDeltaProjections):
            raise TypeError("GatedDeltaCore requires GatedDeltaProjections")
        if mask is not None and type(mask) is not Causal:
            raise ValueError("Delta attention requires the full causal history")
        if modifier is not None or modifications is not None:
            raise ValueError("Delta attention has no softmax scores to modify")
        y, state = self.delta_rule(
            heads.q,
            heads.k,
            heads.v,
            heads.log_decay,
            heads.beta,
            state=None if payload is None else payload["gd_state"],
        )
        return self.norm(y, gate=heads.gate), {"gd_state": state}

    @nowrap
    def delta_rule(
        self,
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        log_decay: jax.Array,
        beta: jax.Array,
        *,
        state: jax.Array | None = None,
        use_qk_l2norm: bool = True,
    ) -> tuple[jax.Array, jax.Array]:
        """Apply the delta rule without the output gate or normalization.

        One token updates the matrix directly. Longer inputs solve for
        each chunk's corrections together, then carry the matrix forward.

        Args:
            q: Queries shaped [batch, tokens, heads, key width].
            k: Keys with the same shape as q.
            v: Values shaped [batch, tokens, heads, value width].
            log_decay: Log retention factors shaped [batch, tokens, heads].
            beta: Update weights with the same shape as log_decay.
            state: Previous [batch, heads, key width, value width] matrix.
                Omit to start from zero.
            use_qk_l2norm: Set False for already normalized inputs.

        Returns:
            FP32 values shaped like v and the final FP32 matrix.

        Raises:
            ValueError: The chunk size is nonpositive.
        """
        size = self.chunk_size
        if size < 1:
            raise ValueError("Delta attention needs at least one token per chunk")

        def normalize(x: jax.Array) -> jax.Array:
            # At a padded token the derivative of rsqrt(1e-6) exceeds FP16.
            if x.dtype == jnp.float16:
                x = x.astype(jnp.float32)
            return x * jax.lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + 1e-6)

        if use_qk_l2norm:
            q, k = normalize(q), normalize(k)
        q, k, v, beta, log_decay = (
            x.swapaxes(1, 2).astype(jnp.float32) for x in (q, k, v, beta, log_decay)
        )
        batch, count, length, width = k.shape
        q = q * (1.0 / jnp.sqrt(jnp.asarray(width, jnp.float32)))
        beta = beta[..., None]
        if state is None:
            state = jnp.zeros((batch, count, width, v.shape[-1]), jnp.float32)
        else:
            state = state.astype(jnp.float32)

        if length == 1:
            decay = jnp.exp(log_decay)[..., None]
            correction = v * beta - (beta * decay) * (k @ state)
            similarity = jnp.sum(q * k, axis=-1, keepdims=True)
            y = decay * (q @ state) + similarity * correction
            next_state = decay * state + k.swapaxes(-1, -2) @ correction
            return y.swapaxes(1, 2), next_state

        pad = -length % size

        def chunks(x: jax.Array) -> jax.Array:
            if pad:
                x = jnp.pad(x, [(0, 0), (0, 0), (0, pad)] + [(0, 0)] * (x.ndim - 3))
            return x.reshape(batch, count, -1, size, *x.shape[3:])

        stream_chunks = using_chip("gb10")
        if stream_chunks and pad:
            # GB10 rounds the products differently if the final chunk is
            # padded after applying beta. Match the full chunks' arithmetic.
            q, k, weights = chunks(q), chunks(k), chunks(beta)
            weighted_keys, weighted_values = k * weights, chunks(v) * weights
        else:
            weighted_keys, weighted_values = chunks(k * beta), chunks(v * beta)
            q, k = chunks(q), chunks(k)
        cumulative = jnp.cumsum(chunks(log_decay), axis=-1)
        difference = cumulative[..., :, None] - cumulative[..., None, :]
        lower = jnp.tri(size, dtype=jnp.bool_)
        # Mask before exp as well. Overflow above the diagonal poisons gradients.
        decay = jnp.where(lower, jnp.exp(jnp.where(lower, difference, 0.0)), 0.0)

        # Values and the incoming state share one triangular system.
        influence = jnp.einsum("...id,...jd->...ij", weighted_keys, k) * decay
        solve = partial(
            jax.lax.linalg.triangular_solve,
            influence,
            left_side=True,
            lower=True,
            unit_diagonal=True,
        )
        retained_keys = weighted_keys * jnp.exp(cumulative)[..., None]
        if stream_chunks:
            # On GB10 a wider solve slows prefill. Computing QK inside the
            # scan also preserves the original FP32 rounding on that chip.
            values, keys = solve(weighted_values), solve(retained_keys)
            blocks: tuple[jax.Array, ...] = (q, k, values, keys, cumulative, decay)

            def advance(
                state: jax.Array, chunk: tuple[jax.Array, ...]
            ) -> tuple[jax.Array, jax.Array]:
                return self._advance_chunk(state, self._chunk_products(chunk))

        else:
            solved = solve(jnp.concatenate((weighted_values, retained_keys), axis=-1))
            values, keys = solved[..., : v.shape[-1]], solved[..., v.shape[-1] :]
            blocks = self._chunk_products((q, k, values, keys, cumulative, decay))
            advance = self._advance_chunk

        next_state, y = jax.lax.scan(
            advance, state, tuple(jnp.moveaxis(x, 2, 0) for x in blocks)
        )
        y = jnp.moveaxis(y, 0, 2).reshape(batch, count, -1, v.shape[-1])
        return y[:, :, :length].swapaxes(1, 2), next_state

    @staticmethod
    def _chunk_products(chunk: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        """Compute the products that are independent of the incoming matrix."""
        q, k, values, keys, cumulative, decay = chunk
        within_chunk = jnp.einsum("...id,...jd->...ij", q, k) * decay
        queries = q * jnp.exp(cumulative)[..., None]
        last = cumulative[..., -1:]
        surviving_keys = k * jnp.exp(last - cumulative)[..., None]
        retention = jnp.exp(last)[..., None]
        return queries, surviving_keys, values, keys, retention, within_chunk

    @staticmethod
    def _advance_chunk(
        state: jax.Array, chunk: tuple[jax.Array, ...]
    ) -> tuple[jax.Array, jax.Array]:
        """Combine the incoming matrix with the corrections inside one chunk."""
        queries, surviving_keys, values, keys, retention, within_chunk = chunk
        correction = values - jnp.einsum("...ik,...kv->...iv", keys, state)
        y = jnp.einsum("...ik,...kv->...iv", queries, state) + jnp.einsum(
            "...ij,...jv->...iv", within_chunk, correction
        )
        state = state * retention + jnp.einsum(
            "...ik,...iv->...kv", surviving_keys, correction
        )
        return state, y
