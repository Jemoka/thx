"""Route tokens to SwiGLU experts and normalize the selected weights.

For example, if a token's two best probabilities are 0.6 and 0.2, the
two experts contribute 75% and 25% of its output. This is the routing
rule from [Mixtral of Experts](https://arxiv.org/abs/2401.04088).

    import jax
    import jax.numpy as jnp
    from theseus.config import build, configuration, configure
    from theseus.model.moe.top_k_softmax import TopKSoftmaxMoE

    config = build(*TopKSoftmaxMoE.gather())
    config.architecture.n_embd = 8
    config.architecture.intermediate_size = 16
    with configuration(config):
        layer = configure(TopKSoftmaxMoE)
        x = jnp.ones((1, 3, 8))
        variables = layer.init(jax.random.key(0), x)
        layer.apply(variables, x).shape  # (1, 3, 8)
"""

from typing import Any

import jax
import jax.numpy as jnp

from theseus.model.layers.mlp import LlamaMLP
from theseus.model.module import Module
from .base import MoE


class TopKSoftmaxMoE(MoE):
    """Combine the selected SwiGLU experts with weights that sum to one."""

    #### setup ####

    @classmethod
    def components(cls) -> list[type[Any]]:
        """Declare the configuration of the routed experts.

        Returns:
            The SwiGLU module used for each expert.
        """
        return [LlamaMLP]

    def setup_experts(self) -> Module:
        """Build the experts whose outputs the router will combine.

        Returns:
            A separate SwiGLU network for each expert, applied in packed order.
        """
        return self.make_experts_with(LlamaMLP)

    #### routing ####

    def route(self, x: jax.Array, **kwargs: Any) -> tuple[jax.Array, jax.Array]:
        """Normalize the router logits over the chosen experts for each token.

        Args:
            x: Token embeddings shaped `[batch, length, width]`.
            **kwargs: Layer arguments forwarded by `MoE`, unused here.

        Returns:
            A pair `(weights, expert_ids)`, both shaped
            `[batch, length, experts_per_token]`. Each weight applies to
            the expert at the same position. IDs are integers from 0 to
            `num_experts - 1`. Choosing a single expert gives it weight one.
        """
        logits = self.router(x).astype(jnp.float32)
        order = jnp.argsort(logits, descending=True, stable=True)
        ids = order[..., : self.experts_per_token]
        # Only selected logits enter the softmax. Every unselected expert
        # then gets exactly zero gradient from this token.
        selected = jnp.take_along_axis(logits, ids, axis=-1)
        return jax.nn.softmax(selected, axis=-1), ids
