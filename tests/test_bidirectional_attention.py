"""Perturbing the last token reaches earlier positions only under bidirectional attention."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model.models import GPT
from theseus.model.models.contrib.llama import Llama

MODELS = [GPT, Llama]


def tiny_config(model, bidirectional):
    cfg = build(*model.gather())
    cfg.architecture.bidirectional = bidirectional
    cfg.architecture.n_layers = 2
    cfg.architecture.n_embd = 64
    cfg.architecture.n_head = 4
    cfg.architecture.block_size = 8
    cfg.architecture.vocab_size = 128
    cfg.architecture.dropout = 0.0
    if model is Llama:
        cfg.architecture.n_kv_head = 2
        cfg.architecture.intermediate_size = 128
        cfg.architecture.rope_theta = 10000.0
        cfg.architecture.bias = False
        cfg.architecture.attention_bias = False
    return cfg


@pytest.mark.parametrize('model', MODELS)
@pytest.mark.parametrize('padded', [False, True])
@pytest.mark.parametrize('bidirectional', [False, True])
def test_last_token_reaches_earlier_positions_only_when_bidirectional(model, bidirectional, padded):
    tokens = jax.random.randint(jax.random.key(0), (1, 8), 0, 128)
    perturbed = tokens.at[0, -1].set((tokens[0, -1] + 1) % 128)
    mask = jnp.ones_like(tokens, dtype=jnp.bool_) if padded else None
    with configuration(tiny_config(model, bidirectional)):
        net = configure(model)
        variables = net.init(jax.random.key(1), tokens, padding_mask=mask, deterministic=True)
        logits, _ = net.apply(variables, tokens, padding_mask=mask, deterministic=True)
        moved, _ = net.apply(variables, perturbed, padding_mask=mask, deterministic=True)
    if bidirectional:
        assert not np.allclose(logits[0, :-1], moved[0, :-1], atol=1e-4)
    else:
        np.testing.assert_allclose(logits[0, :-1], moved[0, :-1], atol=1e-5)


@pytest.mark.parametrize('model', MODELS)
def test_bidirectional_refuses_cached_decode(model):
    tokens = jax.random.randint(jax.random.key(0), (1, 5), 0, 128)
    with configuration(tiny_config(model, True)):
        net = configure(model)
        params = net.init(jax.random.key(1), tokens, deterministic=True)['params']
        _, cache = net.apply({'params': params}, tokens[:, :4], deterministic=True, mutable=['cache'])
        with pytest.raises(ValueError, match='(?i)bidirectional'):
            net.apply({'params': params, **cache}, tokens[:, 4:], deterministic=True, mutable=['cache'])
