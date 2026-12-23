import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model.block import Block, ThoughtBlock



@pytest.mark.parametrize("block_cls", [
    Block,
    ThoughtBlock,
])
def test_deterministic_block_needs_no_dropout_rng(block_cls):
    cfg = build(*block_cls.gather())
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 2
    cfg.architecture.dropout = 0.5
    x = jax.random.normal(jax.random.key(0), (1, 4, 16))
    kwargs = {"deterministic": True}
    if block_cls is ThoughtBlock:
        kwargs["cumulative_scores"] = jnp.zeros(x.shape[:2])
        kwargs["token_index"] = jnp.arange(x.shape[1])[None, :]

    with configuration(cfg):
        block = configure(block_cls)
        params = block.init(jax.random.key(1), x, **kwargs)["params"]
        output = block.apply({"params": params}, x, **kwargs)
        keyed_output = block.apply(
            {"params": params}, x, rngs={"dropout": jax.random.key(2)}, **kwargs
        )

    jax.tree.map(np.testing.assert_array_equal, output, keyed_output)
