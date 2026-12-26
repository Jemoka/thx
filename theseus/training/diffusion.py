"""Masked diffusion language model trainer."""

from typing import Any, Dict, Generic, Optional
from typing import cast as type_cast

import jax
import jax.numpy as jnp
import jax.random as jax_random
from flax.training import train_state

from theseus.base import ExecutionSpec, Node, PyTree
from theseus.config import patch
from theseus.data.tokenizer import get_tokenizer
from theseus.evaluation.base import Evaluator
from theseus.inference.diffusion import MaskedDiffusionEvaluator
from theseus.model.flextape import slap
from theseus.model.models import Bert
from theseus.training.base import BaseTrainer, BaseTrainerConfig, M
from theseus.training.utils import scalar_metadata


class MaskedDiffusionTrainState(train_state.TrainState):  # type: ignore[no-untyped-call]
    """Train state carrying the mask token into the static forward pass."""

    mask_token_id: jax.Array


class MaskedDiffusionTrainer(BaseTrainer[BaseTrainerConfig, M], Generic[M]):
    """Trainer for a masked diffusion language model.

    The last vocabulary ID is the mask token, so architecture.vocab_size must
    exceed the tokenizer's.
    """

    CONFIG = BaseTrainerConfig

    def __init__(self, spec: ExecutionSpec, base: Optional[Node] = None) -> None:
        # Any other model would drop t and score with its own next-token loss.
        if not issubclass(self.MODEL, Bert):
            raise TypeError(
                f"MaskedDiffusionTrainer needs a Bert model, got {self.MODEL.__name__}"
            )
        # Masked diffusion reads context on both sides of each masked token.
        with patch() as cfg:
            cfg.architecture.bidirectional = True
        tokenizer_size = get_tokenizer().vocab_size
        if tokenizer_size is not None and tokenizer_size >= cfg.architecture.vocab_size:
            raise ValueError(
                f"architecture.vocab_size must exceed the tokenizer's {tokenizer_size} "
                "IDs so the last ID is free for the mask token"
            )
        super().__init__(spec, base=base)

    def evaluator(self) -> Optional[Evaluator[M]]:
        return MaskedDiffusionEvaluator.from_trainer(self)

    def _make_state(self, params: PyTree[jax.Array]) -> MaskedDiffusionTrainState:
        return MaskedDiffusionTrainState.create(  # type: ignore[no-any-return, no-untyped-call]
            apply_fn=self.model.apply,
            params=params,
            tx=self.optimizer,
            mask_token_id=jnp.asarray(self.model.vocab_size - 1, dtype=jnp.int32),
        )

    @staticmethod
    @slap
    def forward(
        state: train_state.TrainState,
        params: PyTree[jax.Array],
        batch: PyTree[jax.Array],
        key: Optional[jax.Array] = None,
        deterministic: bool = False,
        intermediates: bool = False,
    ) -> Any:
        md_state = type_cast(MaskedDiffusionTrainState, state)
        batch_dict = type_cast(Dict[str, jax.Array], batch)
        x = batch_dict["x"]
        padding_mask = batch_dict["padding_mask"]

        if hasattr(state, "merge_params"):
            params = state.merge_params(params)

        # val_step passes no key; deriving one from the tokens varies masks across
        # microbatches but repeats them at every validation.
        if key is None:
            key = jax_random.fold_in(jax_random.key(0), jnp.sum(x))
        noise_key, mask_key, dropout_key = jax_random.split(key, 3)

        # One noise level t per sequence, at least 1e-3 since the loss divides by t.
        t = jax_random.uniform(noise_key, (x.shape[0], 1), minval=1e-3)
        is_masked = jax_random.uniform(mask_key, x.shape) < t
        if padding_mask is not None:
            is_masked = is_masked & padding_mask
        x_noisy = jnp.where(is_masked, md_state.mask_token_id, x)
        # The model scores masked positions only; -1 is its ignore index.
        targets = jnp.where(is_masked, x, -1)

        rngs = {} if deterministic else {"dropout": dropout_key}
        mutable = ["scalars"]
        if intermediates:
            mutable.extend(("intermediates", "plots"))

        (logits, loss), mutated = md_state.apply_fn(
            {"params": params},
            x_noisy,
            targets,
            padding_mask=padding_mask,
            t=t,
            deterministic=deterministic,
            rngs=rngs,
            mutable=mutable,
        )

        n_tokens = jnp.maximum(
            x.size if padding_mask is None else padding_mask.sum(), 1
        )
        meta: Dict[str, Any] = scalar_metadata(mutated.get("scalars", {}))
        if intermediates:
            meta.update(
                {
                    "intermediates": mutated.get("intermediates", {}),
                    "plots": mutated.get("plots", {}),
                }
            )
        meta["masked_diffusion/mask_rate"] = is_masked.sum() / n_tokens
        meta["masked_diffusion/noise_mean"] = t.mean()
        return logits, loss, meta
