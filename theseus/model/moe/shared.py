"""Learn how much of a shared expert's answer to add to each token.

Each real token uses its selected experts and one extra expert that
everyone shares. A separate gate learns how much of the shared answer
to add. A gate logit of zero adds half the shared answer.

This follows the [Qwen 3.5 MoE layer](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py).
The layer keeps its checkpoint names and allows different hidden widths
for the routed experts and the shared expert.

    import jax
    import jax.numpy as jnp
    from theseus.config import build, configuration, configure
    from theseus.model.moe.shared import SharedGatedMoE

    config = build(*SharedGatedMoE.gather())
    config.architecture.n_embd = 8
    config.architecture.moe_intermediate_size = 16
    config.architecture.shared_expert_intermediate_size = 32
    with configuration(config):
        layer = configure(SharedGatedMoE)
        x = jnp.ones((1, 3, 8))
        variables = layer.init(jax.random.key(0), x)
        layer.apply(variables, x).shape  # (1, 3, 8)
"""

from typing import Any

import flax.linen as nn
import jax
import jax.numpy as jnp

from theseus.config import configure, field
from theseus.model.parameterization import ParameterGroup, parameterization
from theseus.model.axes import Axes
from theseus.model.layers.mlp import QwenMLP
from theseus.model.module import Module
from .top_k_softmax import TopKSoftmaxMoE


class SharedGatedMoE(TopKSoftmaxMoE):
    """Add a gated shared expert to the weighted sum of routed experts."""

    moe_intermediate_size: int = field("architecture/moe_intermediate_size", default=-1)
    shared_expert_intermediate_size: int = field(
        "architecture/shared_expert_intermediate_size", default=-1
    )

    #### setup ####

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Declare the configuration shared by both kinds of expert.

        Returns:
            The module class used for the routed and shared experts.
        """
        return [QwenMLP]

    def setup_experts(self) -> Module:
        """Set the hidden width of the routed experts independently.

        Returns:
            One SwiGLU network per expert with the routed hidden width.
        """
        return self.make_experts_with(
            QwenMLP, intermediate_size=self.moe_intermediate_size
        )

    def setup_router(self) -> nn.Dense:
        """Initialize the router with zero logits before loading a checkpoint.

        Returns:
            A linear layer with one column per expert.
        """
        router = super().setup_router()
        return router.copy(
            kernel_init=parameterization(
                nn.initializers.zeros,
                group=ParameterGroup.ROUTER,
                axes=(Axes.N_EMBD.value, Axes.N_EXPERT.value),
            )
        )

    def setup(self) -> None:
        """Add the shared expert and the gate that scales its output."""
        super().setup()
        self.shared_expert = configure(
            QwenMLP, intermediate_size=self.shared_expert_intermediate_size
        )
        self.shared_expert_gate = self.router.copy(
            features=1,
            kernel_init=parameterization(
                nn.initializers.zeros,
                group=ParameterGroup.SHARED_EXPERT_GATE,
                axes=(Axes.N_EMBD.value, None),
            ),
        )

    #### forward ####

    def __call__(
        self,
        x: jax.Array,
        deterministic: bool = False,
        padding_mask: jax.Array | None = None,
        **kwargs: Any,
    ) -> jax.Array:
        """Add the gated shared answer to each routed answer.

        Args:
            x: Token embeddings shaped `[batch, length, width]`.
            deterministic: True disables dropout in every expert.
            padding_mask: Boolean `[batch, length]` mask. True keeps a token.
            **kwargs: Additional block arguments passed to the routed layer.

        Returns:
            Embeddings shaped like `x`, with zero at padded positions.
        """
        routed = super().__call__(x, deterministic, padding_mask, **kwargs)
        # A NaN in a padded embedding can leak into both weight gradients.
        if padding_mask is not None:
            x = jnp.where(padding_mask[..., None], x, 0)
        shared = self.shared_expert(x, deterministic)
        gate = jax.nn.sigmoid(self.shared_expert_gate(x).astype(jnp.float32))
        answer: jax.Array = routed + gate.astype(shared.dtype) * shared
        if padding_mask is not None:
            answer = jnp.where(padding_mask[..., None], answer, 0)
        return answer
