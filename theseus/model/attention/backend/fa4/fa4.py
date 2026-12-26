"""Direct FlashAttention 4 for ordinary self-attention on NVIDIA GPUs."""

from functools import partial

import jax
import jax.numpy as jnp

from ...mask import Causal, CausalWindow, Mask
from ..base import Inputs
from ..builtin import Builtin
from .backward import flash_backward
from .forward import flash_forward
from .utils import canonical_mask


#### public classes ####


class FA4(Builtin):
    """Run FlashAttention 4 for self-attention on NVIDIA GPUs.

    Each query can read every key, a causal prefix or a sliding window
    ending at that query. Both passes use Dao's CuTe kernels. Choose
    FlexAttention for custom masks, padding, score modifiers or a
    different gradient kernel.

    Example:
        Run causal attention on projected queries, keys and values.

        `y = FA4()(q, k, v, mask=Causal())`
    """

    # The CuTe kernels cover the same Ampere and newer devices as cuDNN.
    CHIPS = Builtin.CUDNN_CHIPS
    DTYPES = (jnp.bfloat16, jnp.float16)

    #### public methods ####

    @classmethod
    def supports(cls, inputs: Inputs) -> bool:
        """Check whether FlashAttention can represent this attention call.

        This check reads only shapes, types and options. The dispatcher
        checks the GPU separately.

        Args:
            inputs: Validated queries, keys, values and visibility rules
                for one device.

        Returns:
            True for unpadded FP16 or BF16 self-attention with a multiple
            of 128 tokens, equal head widths of 64 or 128, no offset and
            no score modifier. The mask must be exactly Mask, Causal or
            CausalWindow. A subclass may change which keys are visible.
        """
        return (
            inputs.padding_mask is None
            and inputs.modification is None
            and cls._supports_self_attention_layout(
                inputs, widths=(64, 128), masks=(Mask, Causal, CausalWindow)
            )
        )

    def compute(self, inputs: Inputs) -> jax.Array:
        """Compute attention on one device after the dispatcher checks support.

        A window covering the sequence is equivalent to causal attention.
        In a one-token window each query sees just its own value, so the
        result is that value repeated for every query head sharing it.

        Args:
            inputs: Local self-attention inputs accepted by FA4.supports().

        Returns:
            Attended values with the shape and dtype of the queries.

        Raises:
            RuntimeError: The call needs FlashAttention and the local GPU
                or CUTLASS installation cannot run it.
        """
        assert isinstance(inputs.mask, Mask)
        q, k, v = inputs.q, inputs.k, inputs.v
        mask = canonical_mask(inputs.mask, q.shape[1])
        if mask is None:
            return jnp.repeat(v, q.shape[2] // v.shape[2], axis=2)
        return fa4(mask, q, k, v)


#### public functions ####


@partial(jax.custom_vjp, nondiff_argnums=(0,))
def fa4(mask: Mask, q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
    """Apply FlashAttention to local arrays with a custom JAX gradient.

    Each query forms a weighted average of the visible values. The
    weights are computed as `softmax(Q Kᵀ / √d)`, where d is the head
    width. Use FA4() for validation and sharding.

    Args:
        mask: Full, causal or sliding-window visibility rule.
        q: Queries shaped [batch, tokens, query heads, head width].
        k: Keys shaped [batch, tokens, key heads, head width]. Each key
            head serves an equal number of consecutive query heads.
        v: Values with the same shape as k. All inputs share one dtype,
            either float16 or bfloat16.

    Returns:
        Attended values with the shape and dtype of q.

    Raises:
        RuntimeError: The local device or CUTLASS installation cannot
            run the forward kernel.
    """
    y, _ = fwd(mask, q, k, v)
    return y


def fwd(
    mask: Mask, q: jax.Array, k: jax.Array, v: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    """Run the forward pass and save the arrays needed to differentiate it.

    Keeping the log of the softmax denominator for each query lets the
    backward pass recover the weights without saving a square matrix.

    Args:
        mask: Full, causal or sliding-window visibility rule.
        q: Queries shaped [batch, tokens, query heads, head width].
        k: Keys shaped [batch, tokens, key heads, head width].
        v: Values with the same shape and dtype as k.

    Returns:
        The attended values and a tuple containing q, k, v, the attended
        values and the natural log of each query's softmax denominator.

    Raises:
        RuntimeError: The GPU or CUTLASS installation cannot run this call.
    """
    result = flash_forward(q, k, v, mask, force=True)
    if result is None:
        raise RuntimeError(
            "FA4 requires a matching CUDA device and the CUTLASS DSL wheel"
        )
    FA4.log_selection("fa4")
    y, lse = result
    return y, (q, k, v, y, lse.values)


def bwd(
    mask: Mask, saved: tuple[jax.Array, ...], dy: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Propagate an output gradient through FlashAttention.

    When several query heads use the same keys and values, their
    contributions add to the gradients of those shared keys and values.

    Args:
        mask: The visibility rule used in the forward pass.
        saved: Tuple returned by fwd() containing the queries, keys,
            values, output and log softmax denominators.
        dy: Gradient of the loss with respect to the attended values,
            with the shape and dtype of the queries.

    Returns:
        Gradients for the queries, keys and values in that order. Each
        matches the shape and dtype of its corresponding input.

    Raises:
        RuntimeError: The device or runtime cannot run the gradient kernel.
    """
    q, k, v, y, lse = saved
    result = flash_backward(q, k, v, y, dy, lse, mask, force=True)
    if result is None:
        raise RuntimeError("FA4 backward requires the CuTe gradient kernel")
    FA4.log_selection("fa4 backward")
    return result


fa4.defvjp(fwd, bwd)
