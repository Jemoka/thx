"""Check the model's vocabulary projection against the original implementation."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import pytest

from theseus.model.flextape import slap
from theseus.model.models.base import GPT
from theseus.model.models.contrib.gpt_neox import GPTNeoX
from theseus.model.models.contrib.llama import Llama
from theseus.model.models.contrib.marin import Marin
from theseus.model.models.contrib.qwen import Qwen
from theseus.model.models.contrib.qwen_3_5 import Qwen3_5
from theseus.model.models.thoughtbubbles import Thoughtbubbles
from theseus.model.unembed import unembed


@pytest.mark.parametrize("cls", [GPT, GPTNeoX, Llama, Marin, Qwen, Qwen3_5, Thoughtbubbles])
@pytest.mark.parametrize("mode", ["train", "evaluate", "predict", "both"])
def test_model_lowering(cls, mode):
    """Compare the full StableHLO text, including both gradients during training."""
    args = (
        jax.ShapeDtypeStruct((2, 4097, 32), jnp.bfloat16),
        jax.ShapeDtypeStruct((512, 32), jnp.bfloat16),
        jax.ShapeDtypeStruct((2, 4097), jnp.int32),
    )

    def project(x, w, targets):
        """Exercise each model with the final normalization already applied."""
        model = SimpleNamespace(
            wte=w, lm_head=w, ln_f=lambda x: x, _activation_dtype=x.dtype
        )
        return cls.unembed(model, x, targets)

    def lower(projection, rewrite):
        """Apply the decorator where the trainer wraps the whole forward pass."""
        def step(x, w, targets):
            """Return the values the caller needs in this mode."""
            logits, loss = projection(x, w, None if mode == "predict" else targets)
            if mode in ("evaluate", "predict"):
                return logits, loss
            if mode == "both":
                return logits.sum() + loss
            return loss

        fn = slap(step) if rewrite else step
        if mode in ("train", "both"):
            fn = jax.value_and_grad(fn, (0, 1))
        return jax.jit(fn).lower(*args).as_text()

    expected = lower(unembed, False)
    assert lower(project, True) == expected
    if mode != "predict":
        assert lower(project, False) != expected
