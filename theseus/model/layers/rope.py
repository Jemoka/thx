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

    def rotate_half(self, x: jnp.ndarray) -> jnp.ndarray:
        """Pair features from opposite halves of the last axis.

        Args:
            x: Features to rotate, with even width.

        Returns:
            Each pair rotated by 90 degrees.
        """
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return jnp.concatenate((-x2, x1), axis=-1)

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
        cos = jnp.cos(freqs)[:, :, None, :]
        sin = jnp.sin(freqs)[:, :, None, :]
        cos = jnp.concatenate((cos, cos), axis=-1)
        sin = jnp.concatenate((sin, sin), axis=-1)

        # Split rotary and pass-through
        q_rot = q[..., : self.rotary_dim]
        k_rot = k[..., : self.rotary_dim]

        # Apply rotation
        q_out_rot = (q_rot * cos) + (self.rotate_half(q_rot) * sin)
        k_out_rot = (k_rot * cos) + (self.rotate_half(k_rot) * sin)

        # Concatenate with pass-through if partial rotation
        if self.rotary_dim < self.d_model:
            q_out = jnp.concatenate([q_out_rot, q[..., self.rotary_dim :]], axis=-1)
            k_out = jnp.concatenate([k_out_rot, k[..., self.rotary_dim :]], axis=-1)
        else:
            q_out = q_out_rot
            k_out = k_out_rot

        return q_out, k_out
