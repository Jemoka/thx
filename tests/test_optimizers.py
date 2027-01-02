from dataclasses import dataclass

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from theseus.config import build, configuration, field, configure
from theseus.model.module import Module
from theseus.training.base import BaseTrainer, BaseTrainerConfig
from theseus.training.optimizers import AdamW, Muon, Optimizer, SGD, SGDConfig, MuonTransform


class OptimizerModel(Module):
    @nn.compact
    def __call__(self, tokens):
        """Expose the same ungrouped weight tree used by the reference optimizers."""
        return {
            "dense": self.param("dense", nn.initializers.ones, (2, 2)),
            "embed": self.param("embed", nn.initializers.ones, (3, 2)),
            "lm_head": self.param("lm_head", nn.initializers.ones, (2, 3)),
            "bias": self.param("bias", nn.initializers.zeros, (2,)),
        }

    @classmethod
    def components(cls):
        return []


class OptimizerTrainer(BaseTrainer):
    MODEL = OptimizerModel
    CONFIG = BaseTrainerConfig
    DATASET = []


@pytest.mark.parametrize("name, optimizer", [("adamw", AdamW), ("muon", Muon)])
def test_declared_optimizer_matches_legacy_updates(name, optimizer):
    class Trainer(OptimizerTrainer):
        OPTIMIZER = optimizer

    assert optimizer.config in Trainer.config()
    cfg = build(*Trainer.config())
    cfg.optimization.weight_decay = 0.03
    trainer = object.__new__(Trainer)
    trainer.schedule = optax.linear_schedule(0.01, 0.001, 3)
    with configuration(cfg):
        trainer.args = configure(Trainer.CONFIG)
        actual = trainer.optimizer
        assert trainer.optimizer is actual
        factory, schema = optimizer.optimizer, optimizer.config
        expected = factory(trainer.schedule, configure(schema))

    params = {
        "dense": jnp.array([[1.0, 0.5], [-0.2, 0.3]]),
        "embed": jnp.ones((3, 2)),
        "lm_head": jnp.ones((2, 3)),
        "bias": jnp.ones(2),
    }
    grads = jax.tree.map(lambda p: p * 0.1, params)
    state, expected_state = actual.init(params), expected.init(params)
    update = jax.jit(actual.update)
    for _ in range(3):
        updates, state = update(grads, state, params)
        expected_updates, expected_state = expected.update(
            grads, expected_state, params
        )
        for value, reference in zip(
            jax.tree.leaves(updates), jax.tree.leaves(expected_updates)
        ):
            np.testing.assert_allclose(value, reference, rtol=1e-5, atol=1e-7)
            assert np.isfinite(value).all()
        params = optax.apply_updates(params, updates)


def test_muon_logical_axes_preserve_mixed_optimizer_updates():
    params = {"wte": jnp.ones((3, 2)), "kernel": jnp.eye(2), "bias": jnp.ones(2)}
    annotated = {
        "wte": nn.LogicallyPartitioned(params["wte"], ("vocab", "embed")),
        "kernel": nn.LogicallyPartitioned(params["kernel"], ("in", "out")),
        "bias": params["bias"],
    }
    tx = Muon.optimizer(0.01, Muon.config())
    expected, _ = tx.update(params, tx.init(params), params)
    actual, _ = tx.update(annotated, tx.init(annotated), annotated)
    assert jax.tree.structure(actual) == jax.tree.structure(annotated)
    for update, reference in zip(jax.tree.leaves(actual), jax.tree.leaves(expected)):
        np.testing.assert_allclose(update, reference)


def test_default_optimizer_and_custom_config_override():
    assert OptimizerTrainer.OPTIMIZER is AdamW

    @dataclass
    class SGDConfig:
        multiplier: float = field("optimization/sgd/multiplier", default=1.0)

    def sgd(lr, cfg):
        return optax.chain(optax.scale(cfg.multiplier), optax.sgd(lr))

    class SGDTrainer(OptimizerTrainer):
        OPTIMIZER = Optimizer(SGDConfig, sgd)

    assert SGDConfig in SGDTrainer.config()
    assert AdamW.config not in SGDTrainer.config()
    cfg = build(*SGDTrainer.config())
    cfg.optimization.sgd.multiplier = 2.0
    trainer = object.__new__(SGDTrainer)
    trainer.schedule = optax.linear_schedule(0.1, 0.0, 2)
    with configuration(cfg):
        trainer.args = configure(SGDTrainer.CONFIG)
        optimizer = trainer.optimizer
        assert trainer.optimizer is optimizer
    params = trainer.model.init(jax.random.key(0), jnp.ones((1, 4)))["params"]
    state = optimizer.init(params)
    for expected in (-0.2, -0.1, 0.0):
        updates, state = optimizer.update(jax.tree.map(jnp.ones_like, params), state, params)
        for update in jax.tree.leaves(updates):
            np.testing.assert_allclose(update, expected, atol=1e-7)
        params = optax.apply_updates(params, updates)


@pytest.mark.parametrize("shape", [(8, 4), (4, 8), (4, 4), (2, 8, 4)])
@pytest.mark.parametrize("annotated", [False, True])
def test_muon_factored_state_preserves_only_unreduced_axes(shape, annotated):
    import flax.linen as nn

    names = ("row", "column") if len(shape) == 2 else ("group", "row", "column")
    values = jax.random.normal(jax.random.PRNGKey(7), shape)
    params = {"kernel": nn.LogicallyPartitioned(values, names) if annotated else values}
    optimizer = MuonTransform()
    state = optimizer.init(params)
    reference = optimizer.init({"kernel": values})
    reduced = -1 if shape[-2] >= shape[-1] else -2
    expected_shape = list(shape)
    expected_shape[reduced] = 1
    expected_names = list(names)
    expected_names[reduced] = None
    for _ in range(3):
        moment = state.second_moment["kernel"]
        if annotated:
            assert moment.names == tuple(expected_names)
            assert state.momentum["kernel"].names == names
            moment = moment.value
        else:
            assert not isinstance(moment, nn.LogicallyPartitioned)
        assert moment.shape == tuple(expected_shape)
        updates, state = optimizer.update(params, state)
        expected, reference = optimizer.update({"kernel": values}, reference)
        for actual, target in zip(
            jax.tree.leaves((updates, state)),
            jax.tree.leaves((expected, reference)),
            strict=True,
        ):
            np.testing.assert_allclose(actual, target, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize(
    "shape, names, variance_names",
    [
        ((8, 4), ("row",), ("row",)),
        ((4, 8), ("row",), (None,)),
        ((2, 8, 4), ("expert", "row"), ("expert", "row")),
        ((2, 3, 4, 8), ("layer", "expert", "row"), ("layer", "expert", None)),
    ],
)
def test_muon_short_axis_annotations(shape, names, variance_names):
    """Omitted trailing axes stay replicated when the variance is factored."""
    import flax.linen as nn

    values = jax.random.normal(jax.random.PRNGKey(7), shape)
    boxed = nn.LogicallyPartitioned(values, names)
    tx = MuonTransform()
    update, state = tx.update(boxed, tx.init(boxed))
    reference, _ = tx.update(values, tx.init(values))
    assert update.names == state.momentum.names == names
    assert state.second_moment.names == variance_names
    np.testing.assert_allclose(update.value, reference)


def test_sgd_applies_heavy_ball_momentum():
    optimizer = SGD.optimizer(0.1, SGDConfig(momentum=0.5))
    params = jnp.zeros(2)
    state = optimizer.init(params)
    # trace = g + 0.5 * trace, update = -lr * trace
    for expected in (-0.1, -0.15, -0.175):
        updates, state = optimizer.update(jnp.ones(2), state, params)
        np.testing.assert_allclose(updates, [expected] * 2, rtol=1e-6)


def test_muon_cautious_decay_includes_zero_and_respects_small_signs():
    """A tiny sign change can switch the entire decay term on or off."""
    params = jnp.array([[2., 2., -2., -2., 2., -2., 1.]])
    grads = jnp.array([[1e-7, -1e-7, 1e-7, -1e-7, 0., 0., 1.]])
    plain = Muon.optimizer(0.001, Muon.config(weight_decay=0.0))
    decay = Muon.optimizer(0.001, Muon.config(weight_decay=0.1))
    baseline, _ = jax.jit(plain.update)(grads, plain.init(params), params)
    actual, _ = jax.jit(decay.update)(grads, decay.init(params), params)
    # The reference mask uses update * param >= 0 before applying the negative LR.
    expected = -0.001 * 0.1 * jnp.array([[2., 0., 0., -2., 2., -2., 1.]])
    np.testing.assert_allclose(actual - baseline, expected, atol=1e-9, rtol=1e-5)


def test_muon_stacked_bias_preserves_checkpoint_group():
    """Master routes a stacked expert bias by rank, like any other matrix."""
    params = {"experts": {"bias": jnp.ones((4, 8))}, "bias": jnp.ones(8)}
    tx = Muon.optimizer(0.001, Muon.config())
    state = tx.init(params)
    moments = state.inner_states["matrix"].inner_state[0]
    assert moments.momentum["experts"]["bias"].shape == (4, 8)
    assert moments.second_moment["experts"]["bias"].shape == (1, 8)
    assert isinstance(moments.momentum["bias"], optax.MaskedNode)


@pytest.mark.parametrize("shape", [(4, 8), (8, 4), (4, 4)])
def test_polar_express_matches_singular_value_polynomial(shape):
    """Evaluate the scalar polynomial in float64, independently of Gram products."""
    from theseus.training.optimizers.muon import _POLAR_COEFFS

    matrices = np.random.default_rng(7).standard_normal((3, *shape)).astype(np.float32)
    matrices[1] *= 0.01
    matrices[2] = 0  # Padding must stay finite and leave real matrices unchanged.
    u, s, vh = np.linalg.svd(matrices.astype(np.float64), full_matrices=False)
    s /= 1.02 * np.linalg.norm(s, axis=-1, keepdims=True) + 1e-6
    for a, b, c in _POLAR_COEFFS:
        s = a * s + b * s**3 + c * s**5
    expected = (u * s[:, None, :]) @ vh

    with jax.default_matmul_precision("highest"):
        actual = MuonTransform.polar_express(jnp.asarray(matrices), len(_POLAR_COEFFS))
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


def test_muon_step_uses_updated_momentum_and_rectangular_scale():
    grad = jnp.array([[1., -2., 3., -4.]])
    previous = jnp.array([[3., 2., -1., 4.]])
    tx = MuonTransform(momentum=0.5, ns_steps=2, beta2=0.75)
    state = tx.init(grad)._replace(momentum=previous, second_moment=jnp.ones_like(grad))
    direction, state = tx.update(grad, state)
    momentum, variance, _ = state

    expected_momentum = (previous + grad) / 2
    nesterov = (grad + expected_momentum) / 2
    scaled = 2 * MuonTransform.polar_express(nesterov, 2)  # sqrt(4 / 1)
    expected_variance = 0.75 + 0.25 * scaled**2
    normalized = scaled / jnp.sqrt(expected_variance)
    expected = normalized * (jnp.linalg.norm(scaled) / jnp.linalg.norm(normalized))
    np.testing.assert_allclose(momentum, expected_momentum)
    np.testing.assert_allclose(variance, expected_variance, rtol=1e-6)
    np.testing.assert_allclose(direction, expected, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("shape", [(3, 8, 4), (3, 4, 8)])
def test_muon_keeps_expert_matrices_independent(shape):
    grads = jax.random.normal(jax.random.PRNGKey(12), shape) * 0.1
    tx = MuonTransform()
    stacked = tx.init(grads)
    individual = [tx.init(g) for g in grads]
    for _ in range(3):
        actual, stacked = tx.update(grads, stacked)
        for i, grad in enumerate(grads):
            expected, individual[i] = tx.update(grad, individual[i])
            np.testing.assert_allclose(actual[i], expected, rtol=1e-5, atol=1e-6)
