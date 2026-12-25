"""Exercise expanded token order and score gradients with existing parameters."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model import attention
from theseus.model.models.thoughtbubbles import Thoughtbubbles


@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("channel", [True, False])
@pytest.mark.parametrize("padded", [True, False])
def test_forked_outputs_and_gradients(rope, channel, padded):
    """Reuse the live weights and check gradients through the log scores and tokens."""
    layer_type = attention.RotaryForkingAttention if rope else attention.ForkingAttention
    cfg = build(*layer_type.gather())
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 2
    cfg.architecture.block_size = 4
    cfg.architecture.use_fork_channel = channel
    x = jax.random.normal(jax.random.key(1), (2, 6, 16), jnp.bfloat16)
    scores = jnp.log(jnp.array([[.8, .2, .5, .5, .7, .3], [.6, .4, .9, .1, .2, .8]]))
    if not rope:
        scores = scores.astype(x.dtype)
    indices = jnp.array([[0, 0, 1, 2, 3, 3], [0, 1, 1, 1, 2, 3]])
    mask = jnp.array([[False, True, True, True], [True] * 4]) if padded else None
    inputs = dict(padding_mask=mask, token_index=indices, deterministic=True)
    with configuration(cfg):
        reference = configure(layer_type, backend="reference")
        model = configure(layer_type)
        params = reference.init(jax.random.key(0), x, cumulative_scores=scores, **inputs)
        _, updates = model.apply(params, x, cumulative_scores=scores, mutable=["cache"], **inputs)
        assert "cache" not in updates

        def run(layer):
            def forward(tokens, log_scores):
                return layer.apply(params, tokens, cumulative_scores=log_scores, **inputs)

            output, backward = jax.vjp(forward, x, scores)
            return output, *backward(jnp.ones_like(output))

        for actual, expected in zip(run(model), run(reference), strict=True):
            np.testing.assert_allclose(actual.astype(float), expected.astype(float),
                                       atol=2e-4, rtol=0.01)


@pytest.fixture
def thoughtbubbles_config():
    """Fork once, then attend to the resulting copies."""
    cfg = build(*Thoughtbubbles.gather())
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 4
    cfg.architecture.n_layers = 2
    cfg.architecture.vocab_size = 32
    cfg.architecture.block_size = 4
    cfg.architecture.max_block_size = 8
    cfg.architecture.fork = [0]
    return cfg


@pytest.mark.parametrize("mode", ["rope", "learned", "nope", "sinusoidal"])
def test_thoughtbubbles_with_forking_attention(thoughtbubbles_config, mode):
    """Compare logits and loss through a fork and the following ThoughtBlock."""
    layer_type = attention.RotaryForkingAttention if mode == "rope" else attention.ForkingAttention
    cfg = thoughtbubbles_config
    cfg.architecture.pos_embed.type = mode
    tokens = jnp.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    with configuration(cfg):
        cfg.architecture.attention.backend = "reference"
        reference = configure(Thoughtbubbles)
        variables = reference.init(jax.random.key(0), tokens, deterministic=True)
        assert ("wpe" in variables["params"]) == (mode == "learned")
        expected = reference.apply(variables, tokens, tokens, deterministic=True)
        cfg.architecture.attention.backend = "auto"
        model = configure(Thoughtbubbles)
        assert all(type(block.attn) is layer_type for block in model.bind(variables).blocks)
        actual = model.apply(variables, tokens, tokens, deterministic=True)
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(a.astype(float), b.astype(float), atol=1e-6)


def test_all_padding_fork_preserves_real_example_gradients(thoughtbubbles_config):
    """An empty example must contribute zero to every parameter gradient."""
    cfg = thoughtbubbles_config
    cfg.architecture.dtype.activation = "bfloat16"
    cfg.architecture.attention.backend = "xla"
    tokens = jnp.array([[1, 2, 3, 4], [0, 0, 0, 0]])
    with configuration(cfg):
        model = configure(Thoughtbubbles)
        params = model.init(jax.random.key(0), tokens[:1], deterministic=True)["params"]

        def loss(weights, ids):
            logits, _ = model.apply(
                {"params": weights}, ids, padding_mask=ids != 0, deterministic=True,
            )
            return jnp.square(logits[0].astype(jnp.float32)).sum()

        gradient = jax.jit(jax.grad(loss))
        alone = gradient(params, tokens[:1])
        together = gradient(params, tokens)
    for a, b in zip(jax.tree.leaves(alone), jax.tree.leaves(together), strict=True):
        assert jnp.isfinite(b).all()
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("channel", [False, True])
def test_discarded_copies_are_excluded(channel):
    """Discarded copies neither receive attention nor dilute the surviving copy."""
    cfg = build(*attention.ForkingAttention.gather())
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 2
    cfg.architecture.use_fork_channel = channel
    scores = jnp.array([[-jnp.inf, jnp.inf, jnp.nan, 0.]])
    x = jax.random.normal(jax.random.key(1), (1, 4, 16))
    indices = jnp.zeros_like(scores, dtype=jnp.int32)
    with configuration(cfg):
        model = configure(attention.ForkingAttention)
        actual, params = model.init_with_output(
            jax.random.key(0), x, token_index=indices, cumulative_scores=scores,
        )
        expected = model.apply(
            params, x[:, -1:], token_index=indices[:, -1:], cumulative_scores=scores[:, -1:],
        )
    np.testing.assert_array_equal(actual[:, :-1], 0)
    np.testing.assert_array_equal(actual[:, -1:], expected)


@pytest.mark.parametrize("channel", [False, True])
def test_forking_core_weights_scores_and_values(channel):
    """A four-feature head gives each key a sqrt(p) score factor and a p value factor."""
    from theseus.model.attention.core import ForkingCore
    from theseus.model.attention.mask import Mask
    from theseus.model.attention.projector import Projections

    q = jnp.array([[[[2., 0., 0., 3.]]]])
    k = jnp.array([[[[1., 0., 0., 2.]], [[0., 0., 0., 4.]]]])
    v = jnp.array([[[[1., 0., 0., 0.]], [[0., 1., 0., 0.]]]])
    p = jnp.array([.25, .75])
    actual, payload = ForkingCore(use_fork_channel=channel)(
        Projections(q, k, v), cumulative_scores=jnp.log(p[None]),
        backend="reference", mask=Mask(), padding_mask=None, offset=None,
    )
    assert payload is None
    if channel:
        weights = jnp.exp(jnp.array([1., 0.])) * jnp.sqrt(p)
    else:
        weights = jnp.exp(jnp.array([4., 6.]))
    expected = weights / weights.sum() * p
    np.testing.assert_allclose(actual[0, 0, 0, :2], expected, rtol=1e-6)
