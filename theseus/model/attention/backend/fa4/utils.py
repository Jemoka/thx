"""Describe the device, inputs and saved row statistics for FlashAttention 4."""

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from theseus.model.utils import current_chip
from ...mask import Causal, CausalWindow, Mask


#### public classes ####


class FlashLSE(NamedTuple):
    """Store the softmax denominator for each query in FlashAttention 4.

    The backward pass uses these values to recover the attention
    probabilities without storing a score for every query and key.

    Attributes:
        values: Float32 array shaped [batch, query heads, query tokens].
            Each entry is the natural logarithm of the sum of exponentiated
            scores over visible keys. An empty row has value negative infinity.
    """

    values: jax.Array

    #### public methods ####

    def log2(self) -> jax.Array:
        """Convert the saved row sums for a Mosaic or Triton backward pass.

        Returns:
            An array of the same shape containing base-two logarithms.
            Rows with no visible keys receive zero, the value used by
            both kernels for an empty row.
        """
        return jnp.where(
            jnp.isneginf(self.values), 0.0, self.values * math.log2(math.e)
        )


#### public functions ####


def canonical_mask(mask: Mask, length: int) -> Mask | None:
    """Simplify the structural mask for self-attention with unmodified scores.

    Args:
        mask: Rule that determines which keys each query may read.
        length: Number of query tokens, also the number of key tokens.

    Returns:
        A causal mask if a sliding window covers the whole sequence.
        A one-token window returns None because each query can read only
        its own value. The caller zeros the result for padded keys. Other
        masks pass through unchanged, including custom window subclasses.
    """
    if type(mask) is CausalWindow:
        if mask.window == 1:
            return None
        if mask.window >= length:
            return Causal(parent=None)
    return mask


def flash_arch() -> int | None:
    """Find the NVIDIA GPU architecture for the current attention call.

    The CuTe compiler targets the local GPU. JAX can trace a program for
    a different device, so the local GPU must match the target of the
    active device mesh.

    Returns:
        The CUDA compute capability with the decimal point removed.
        For example, an L40 returns 89 and an H100 returns 90. Returns
        None if the device is unknown, the target differs from the local
        GPU or no bundled kernel supports the architecture.
    """
    device = jax.default_device.value or jax.local_devices()[0]
    target = jax.sharding.get_abstract_mesh().abstract_device
    if target is not None and target.device_kind != device.device_kind:
        return None
    capability = getattr(device, "compute_capability", None)
    if capability is None or current_chip() is None:
        return None
    arch = int(str(capability).replace(".", ""))
    return arch if arch // 10 in (8, 9, 10, 12) else None


def heuristic_inputs(
    arch: int, q: jax.Array, k: jax.Array
) -> dict[str, int | str | bool]:
    """Describe one device's share of a self-attention call to FlashAttention.

    FlashAttention chooses tile sizes and other launch settings from the
    shapes and data type. Its forward and backward planners need the same
    description of the batch. This function reads no tensor values.

    Args:
        arch: CUDA compute capability as an integer, such as 90 for an H100.
        q: Queries shaped [batch, tokens, query heads, head width].
        k: Keys shaped [batch, tokens, key heads, head width]. Several
            query heads may share a key head. Values have the same shape
            as keys.

    Returns:
        Keyword arguments shared by FwdHeuristicInputs and BwdHeuristicInputs.
        For a batch of two sequences of 512 tokens, the token totals are
        1,024 and the maximum lengths are 512. The dtype is a string such
        as "torch.bfloat16", which does not require importing PyTorch.
        The disable_2cta flag tells the planner to avoid instructions that
        require two CUDA thread blocks to compute one tile together.
    """
    batch, length, heads, width = q.shape
    return dict(
        device_arch=arch,
        dtype=f"torch.{q.dtype}",
        head_dim=width,
        head_dim_v=width,
        num_heads=heads,
        num_heads_kv=k.shape[2],
        batch_size=batch,
        total_q=batch * length,
        total_k=batch * length,
        max_seqlen_q=length,
        max_seqlen_k=length,
        disable_2cta=True,
    )
