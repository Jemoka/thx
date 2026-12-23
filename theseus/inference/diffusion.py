"""Masked diffusion sampling."""

from typing import Generic, Optional

import jax
import jax.numpy as jnp
from flax.training import train_state

from theseus.base import ExecutionSpec, Node
from theseus.config import patch
from theseus.evaluation.base import Evaluator
from theseus.training.base import M


class MaskedDiffusionEvaluator(Evaluator[M], Generic[M]):
    """Generate by unmasking the most confident masked position at each step.

    Next-token evaluations (perplexity, encoding) don't apply here since bidirectional
    attention sees the next token they score.
    """

    def __init__(self, spec: ExecutionSpec, base: Optional[Node] = None) -> None:
        # The sampler reads context on both sides of each masked token.
        with patch() as cfg:
            cfg.architecture.bidirectional = True
        super().__init__(spec, base=base)

    def _generate(
        self,
        state: train_state.TrainState,
        key: jax.Array,
        input: jax.Array,
        input_mask: jax.Array,
        num_tokens: int,
        temperature: float,
        top_p: float,
        eos_token: Optional[int] = None,
    ) -> jax.Array:
        if top_p != 1.0:
            raise ValueError("masked diffusion sampling does not support top_p")
        del eos_token

        batch_size, prompt_length = input.shape
        mask_token_id = self.model.vocab_size - 1
        tokens = jnp.full((batch_size, num_tokens), mask_token_id, dtype=jnp.int32)
        tokens = tokens.at[:, :prompt_length].set(input.astype(jnp.int32))
        visible = jnp.ones((batch_size, num_tokens), dtype=jnp.bool_)
        visible = visible.at[:, :prompt_length].set(input_mask)
        rows = jnp.arange(batch_size)
        forward = self.forward

        def unmask_step(
            current: jax.Array, step_key: jax.Array
        ) -> tuple[jax.Array, None]:
            logits, _, _ = forward(
                state, state.params, (current, None, visible), deterministic=True
            )
            logits = logits.astype(jnp.float32).at[..., mask_token_id].set(-jnp.inf)
            if temperature == 0.0:
                predicted = jnp.argmax(logits, axis=-1)
            else:
                predicted = jax.random.categorical(step_key, logits / temperature)
            log_probs = jax.nn.log_softmax(logits, axis=-1)
            confidence = jnp.take_along_axis(log_probs, predicted[..., None], -1)[
                ..., 0
            ]
            confidence = jnp.where(current == mask_token_id, confidence, -jnp.inf)
            position = jnp.argmax(confidence, axis=-1)
            current = current.at[rows, position].set(predicted[rows, position])
            return current, None

        step_keys = jax.random.split(key, num_tokens - prompt_length)
        tokens, _ = jax.lax.scan(unmask_step, tokens, step_keys)
        return tokens
