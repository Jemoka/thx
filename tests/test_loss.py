"""Check the loss and gradients for ignored targets."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from theseus.model.loss import cross_entropy


@pytest.mark.parametrize("labels", [[1, -1, 0], [-1, -1, -1]])
def test_cross_entropy(labels):
    """Compare against the original one-hot loss, including all-padding batches."""
    logits = jnp.array([[[1., 2.], [3., 4.], [5., 6.]]])
    targets = jnp.array([labels])

    def original(scores):
        """Average the cross-entropy over tokens with a target."""
        valid = targets != -1
        one_hot = jax.nn.one_hot(jnp.where(valid, targets, 0), scores.shape[-1])
        return -(jax.nn.log_softmax(scores) * one_hot * valid[..., None]).sum() / valid.sum().clip(min=1)

    expected = jax.value_and_grad(original)(logits)
    actual = jax.value_and_grad(cross_entropy)(logits, targets)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_allclose(result, reference, rtol=1e-6, atol=1e-7)
