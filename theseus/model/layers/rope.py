import jax.numpy as jnp
from typing import Any, Mapping, Tuple, Optional


class RotaryPosEncoding:
    """Encode token positions by rotating query and key features in pairs."""

    def __init__(
        self,
        d_model: int,
        base: float = 10000.0,
        seq_dim: int = 1,
        partial_rotary_factor: float = 1.0,
        rope_scaling: Mapping[str, Any] | None = None,
    ):
        """Prepare one rotation frequency per feature pair.

        Args:
            d_model: Width of one attention head.
            base: Frequency base, usually 10000 or 1000000.
            seq_dim: Axis containing the tokens.
            partial_rotary_factor: Fraction of each head to rotate.
            rope_scaling: Optional Llama 3 frequency settings from the checkpoint.

        Raises:
            TypeError: The scaling settings are not a mapping.
            ValueError: The scaling type or parameters are unsupported.
        """
        self.d_model = d_model
        self.base = base
        self.seq_dim = seq_dim
        self.partial_rotary_factor = partial_rotary_factor

        rotary_dim = int(d_model * partial_rotary_factor)
        rotary_dim = max(2, rotary_dim)  # at least one pair
        self.rotary_dim = rotary_dim

        inv_freq = 1.0 / (
            base ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / rotary_dim)
        )
        if rope_scaling is not None and not isinstance(rope_scaling, Mapping):
            raise TypeError("Expected the checkpoint's RoPE scaling dictionary")
        if rope_scaling and rope_scaling.get("rope_type") != "default":
            if rope_scaling.get("rope_type") != "llama3":
                raise ValueError("Only llama3 RoPE scaling is supported")
            factor = rope_scaling["factor"]
            low = rope_scaling["low_freq_factor"]
            high = rope_scaling["high_freq_factor"]
            context = rope_scaling["original_max_position_embeddings"]
            if not (factor >= 1 and 0 < low < high and context > 0):
                raise ValueError("Invalid llama3 RoPE scaling parameters")
            # Count rotations over the original context. Stretch slow rotations,
            # keep fast ones unchanged and interpolate between the two limits.
            cycles = context / (2 * jnp.pi / inv_freq)
            mix = jnp.clip((cycles - low) / (high - low), 0.0, 1.0)
            inv_freq = (1 - mix) * inv_freq / factor + mix * inv_freq
        self.inv_freq = inv_freq

    def apply_rotary(
        self, q: jnp.ndarray, k: jnp.ndarray, angles: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Rotate feature pairs in each query and key head.

        ``self.rotary_dim`` sets how many features rotate per head.
        Count from the start of each head.
        Features beyond that count keep their values.

        Picture the selected features in two equally long rows.
        Fill the top row first, then the bottom row.
        Pair each top value with the value directly below.

        Rotate each pair (a, b) by its angle θ.

            a' = a * cos(θ) - b * sin(θ)
            b' = b * cos(θ) + a * sin(θ)

        Args:
            q: Queries shaped [batch, tokens, query heads, features].
            k: Keys shaped [batch, tokens, key heads, features].
            angles: Angles in radians shaped [batch, tokens, self.rotary_dim // 2].
                All heads share each token's angles.

        Returns:
            Rotated queries and keys with their original shapes.

        Example:
            Start with four features [1, 2, 3, 4].
            Pair 1 with 3 and 2 with 4.
            Rotate the first pair 90 degrees counterclockwise.
            Leave the second pair unchanged.
            The result is [-3, 2, 1, 4].
        """
        cos = jnp.cos(angles)[:, :, None, :]
        sin = jnp.sin(angles)[:, :, None, :]

        def rotate(x: jnp.ndarray) -> jnp.ndarray:
            # The gradient of split concatenates the halves. Independent slices
            # would pad each gradient to full width and add them together.
            a, b, tail = jnp.split(x, (self.rotary_dim // 2, self.rotary_dim), axis=-1)
            return jnp.concatenate(
                (a * cos - b * sin, b * cos + a * sin, tail), axis=-1
            )

        return rotate(q), rotate(k)

    def __call__(
        self,
        q: jnp.ndarray,
        k: jnp.ndarray,
        pos_offset: int = 0,
        t: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Rotate the selected features at each token position.

        Args:
            q: Queries shaped [batch, tokens, query heads, features].
            k: Keys shaped [batch, tokens, key heads, features].
            pos_offset: Position added to every token. Defaults to zero.
            t: Positions shaped [tokens] or [batch, tokens].
                Omit to count consecutive tokens from zero.

        Returns:
            Rotated queries and keys with their original shapes.
        """
        # q: (B, T, H, D), k: (B, T, K, D)
        b, tlen = q.shape[0], q.shape[self.seq_dim]

        # Compute positions
        if t is None:
            positions = jnp.arange(tlen, dtype=jnp.int32)[None, :]
        else:
            positions = t
            if positions.ndim == 1:
                positions = positions[None, :]
        positions = positions + pos_offset
        positions = jnp.broadcast_to(positions, (b, tlen))

        # Evaluate each frequency once for both halves of the rotary features.
        freqs = (
            positions[..., None].astype(self.inv_freq.dtype)
            * self.inv_freq[None, None, :]
        )
        return self.apply_rotary(q, k, freqs)
