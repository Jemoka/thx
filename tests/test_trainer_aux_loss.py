"""Check how a trainer combines the model's main loss with Linen loss reports."""

from functools import partial

from flax import linen as nn
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from theseus.base.axis import ParameterShardingContext
from theseus.training.base import BaseTrainer


class ActivationPenalty(nn.Module):
    """Charge one eighth of the sum of squared activations on every call."""

    def __call__(self, x):
        """Report an already weighted scalar under a shared loss name.

        Args:
            x: Activations shaped `[batch, length]`, with zero at padding positions.
        """
        self.sow("aux", "loss", {"router": jnp.square(x).sum() / 8})


class Regression(nn.Module):
    """Fit a single scale with optional penalties reported by three layer calls."""

    penalized: bool = True

    @nn.compact
    def __call__(self, x, y, *, padding_mask, deterministic):
        """Return predictions and the mean squared error on real tokens.

        Args:
            x: Inputs shaped `[batch, length]`.
            y: Targets shaped like `x`.
            padding_mask: Boolean mask shaped like `x`. True keeps a token.
            deterministic: Both modes emit reports so validation must ignore
                the penalties when computing its loss.

        Returns:
            Scaled inputs and the main loss before adding any penalties.
        """
        scale = self.param("scale", nn.initializers.ones, ())
        predictions = scale * x
        residuals = jnp.where(padding_mask, predictions - y, 0)
        live = padding_mask.sum()
        self.sow("scalars", "live", live)
        # An ordinary diagnostic can itself have a field named "loss".
        self.sow("aux", "details", {"loss": x})
        if self.penalized:
            active = jnp.where(padding_mask, predictions, 0)
            reused = ActivationPenalty(name="reused")
            reused(active)
            reused(2 * active)
            ActivationPenalty(name="sibling")(3 * active)
            self.sow("aux", "loss", {"regularizer": scale**2 / 2, "constant": 0})
        return predictions, jnp.square(residuals).sum() / live


@pytest.fixture(scope="module")
def training():
    """Use two microbatches with different errors and different token counts."""
    batch = {
        "x": jnp.array([[[1.0, 2.0]], [[3.0, 99.0]]]),
        "y": jnp.array([[[0.0, 0.0]], [[1.0, 0.0]]]),
        "padding_mask": jnp.array([[[True, True]], [[True, False]]]),
    }
    model = Regression()
    first = jax.tree.map(lambda a: a[0], batch)
    params = model.init(jax.random.key(0), **first, deterministic=False)["params"]
    state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.sgd(1 / 64))
    mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    tree = jax.tree.structure(params)
    layouts = (replicated,) * tree.num_leaves
    sharding = ParameterShardingContext(mesh, tree, (), layouts, (), layouts)
    step = jax.jit(
        partial(
            BaseTrainer.train_step, sharding=sharding, activation_checkpointing=True
        )
    )
    return state, batch, sharding, step


def test_add_penalties_once_inside_the_gradient(training):
    """Forward returns the main loss. Backprop includes each weighted report."""
    state, batch, sharding, _ = training
    first = jax.tree.map(lambda a: a[0], batch)
    key = jax.random.key(1)
    forward = jax.jit(BaseTrainer.forward)
    predictions, main, _ = forward(state, state.params, first, key)
    np.testing.assert_array_equal(predictions, first["x"])
    assert main == 2.5

    backward = jax.jit(partial(BaseTrainer.compute_gradients, sharding=sharding))
    loss, grads, _ = backward(state, state.params, first, key, 2)
    # The squared activations sum to 5. The three calls multiply it by 1, 4 and 9.
    penalty = 5 * (1 + 4 + 9) / 8 + 0.5
    assert loss == (2.5 + penalty) / 2
    assert grads["scale"] == (5 + 2 * penalty) / 2


def test_accumulate_by_loss_name_and_preserve_reports(training):
    """Only loss metrics are averaged. Ordinary scalars use the last microbatch."""
    state, batch, _, step = training
    updated, total, scalars, norm, aux = step(state, batch, jax.random.key(2), 2)
    # Main losses are 2.5 and 4. The summed router penalties are 8.75 and 15.75.
    assert scalars == {
        "train/loss/main": 3.25,
        "train/loss/router": 12.25,
        "train/loss/regularizer": 0.5,
        "train/loss/constant": 0,
        "live": 1,
    }
    assert total == 16
    # At scale 1 the main gradient is (5 + 12) / 2. The penalties are quadratic.
    expected_gradient = 8.5 + 2 * (12.25 + 0.5)
    assert norm == expected_gradient
    assert updated.params["scale"] == 1 - expected_gradient / 64
    np.testing.assert_array_equal(aux["details"][0]["loss"], batch["x"])
    (root,) = aux["loss"]
    np.testing.assert_array_equal(root["regularizer"], [0.5, 0.5])
    np.testing.assert_array_equal(root["constant"], [0, 0])
    first, second = aux["reused"]["loss"]
    np.testing.assert_array_equal(first["router"], [0.625, 1.125])
    np.testing.assert_array_equal(second["router"], [2.5, 4.5])
    np.testing.assert_array_equal(aux["sibling"]["loss"][0]["router"], [5.625, 10.125])


def test_without_penalties_the_step_uses_the_main_loss(training):
    """A normal diagnostic nested under aux must never become a penalty."""
    state, batch, _, step = training
    plain = state.replace(apply_fn=Regression(penalized=False).apply)
    updated, total, scalars, norm, aux = step(plain, batch, jax.random.key(2), 2)
    assert scalars == {"train/loss/main": 3.25, "live": 1}
    assert total == 3.25
    assert norm == 8.5
    assert updated.params["scale"] == 1 - 8.5 / 64
    np.testing.assert_array_equal(aux["details"][0]["loss"], batch["x"])


def test_validation_counts_tokens_without_adding_training_penalties(training):
    """Validation uses the main loss even when the model emits the same penalties."""
    state, batch, sharding, _ = training
    validate = jax.jit(partial(BaseTrainer.val_step, sharding=sharding))
    total, count, scalars, meta = validate(state, batch)
    assert count == 3
    assert total == 2 * 2.5 + 4
    assert scalars == {"live": 1}
    np.testing.assert_array_equal(meta["aux"]["details"][0]["loss"], batch["x"])
    np.testing.assert_array_equal(meta["aux"]["loss"][0]["regularizer"], [0.5, 0.5])


@pytest.mark.parametrize(
    "collection, name, report",
    [
        ("aux", "loss", {"router": np.ones(1, dtype=np.float32)}),
        ("aux", "loss", {"router": 1j}),
        ("aux", "loss", {"": 0.5}),
        ("aux", "loss", {1: 0.5}),
        ("aux", "loss", {"main": 0.5}),
        ("aux", "loss", 0.5),
        ("scalars", "train/loss", 0.5),
        ("scalars", "train/loss/router", 0.5),
    ],
)
def test_invalid_loss_reports_raise(training, collection, name, report):
    """Reject malformed contributions and metrics that could hide a real loss."""
    state, batch, _, step = training

    class InvalidReport(Regression):
        def __call__(self, *args, **kwargs):
            self.sow(collection, name, jax.tree.map(jnp.asarray, report))
            return super().__call__(*args, **kwargs)

    broken = state.replace(apply_fn=InvalidReport().apply)
    with pytest.raises(ValueError, match="loss"):
        step(broken, batch, jax.random.key(2), 2)
