import flax.linen as nn
import jax
import jax.numpy as jnp
from loguru import logger
import numpy as np
import pytest

from theseus.config import build, configuration, configure
from theseus.model.axes import Axes
from theseus.model.layers.mlp import MLP, QwenMLP
from theseus.model.moe.base import MoE
from theseus.model.moe.utils import ExpertExchange
from theseus.model.utils import mean_nonpadding


@pytest.mark.parametrize("selected", [1, 2])
def test_route_preserves_full_softmax_probabilities_and_gradients(selected):
    config = build(MoE, MLP)
    assert config.architecture.moe.n_experts == 8
    assert config.architecture.moe.n_experts_per_token == 2
    config.architecture.moe.n_experts_per_token = selected
    with configuration(config):
        moe = configure(MoE)
        x = jnp.eye(2)[None]
        kernel = jnp.arange(8, dtype=jnp.float32)
        kernel = jnp.stack((kernel, -kernel))

        def loss(weights):
            probabilities, indices = moe.apply(
                {"params": {"router": {"kernel": weights}}}, x, method=moe.route
            )
            return probabilities.sum(), (probabilities, indices)

        (_, (probabilities, indices)), gradient = jax.value_and_grad(loss, has_aux=True)(kernel)
        expected = jnp.array([[[7, 6], [0, 1]]])[..., :selected]
        np.testing.assert_array_equal(indices, expected)
        full = jax.nn.softmax(kernel, axis=-1)[None]
        np.testing.assert_allclose(probabilities, jnp.take_along_axis(full, expected, axis=-1))
        assert jnp.linalg.norm(gradient) > 0

        # Every score ties. Lower expert IDs win and the score stays 1/8.
        _, (probabilities, indices) = loss(jnp.zeros_like(kernel))
        np.testing.assert_array_equal(indices, jnp.broadcast_to(jnp.arange(selected), indices.shape))
        np.testing.assert_array_equal(probabilities, 1 / 8)


def test_router_loss_uses_layer_arguments():
    """A router can scale a training loss and exclude padding from its gradient."""
    class RegularizedMoE(MoE):
        def route(self, x, **kwargs):
            """Report the weighted z-loss on real tokens during training."""
            if not kwargs["deterministic"] and not self.is_initializing():
                z = jax.nn.logsumexp(self.router(x), axis=-1)
                penalty = kwargs["z_weight"] * mean_nonpadding(z**2, kwargs["padding_mask"])
                self.sow("aux", "loss", {"router_z": penalty})
            return super().route(x, **kwargs)

    config = build(*RegularizedMoE.gather())
    config.architecture.n_embd = 4
    config.architecture.dtype.activation = "float32"
    with configuration(config):
        layer = configure(RegularizedMoE)
        x = jnp.eye(4)[None]
        variables = layer.init(jax.random.key(0), x)

        def loss(params, mask):
            _, reports = layer.apply(
                params, x, padding_mask=mask, z_weight=0.25, mutable=["aux"]
            )
            return reports["aux"]["loss"][0]["router_z"]

        # Each one-hot token selects one row of the router kernel.
        kernel = variables["params"]["router"]["kernel"]
        z = jax.nn.logsumexp(kernel, axis=-1)
        keep = jnp.array([[True, False, True, False]])
        penalty, grads = jax.value_and_grad(loss)(variables, keep)
        np.testing.assert_allclose(penalty, 0.25 * jnp.mean(z[::2] ** 2))
        expected = jnp.where(keep.T, 0.25 * z[:, None] * jax.nn.softmax(kernel), 0)
        np.testing.assert_allclose(grads["params"]["router"]["kernel"], expected, rtol=1e-6)
        np.testing.assert_allclose(loss(variables, None), 0.25 * jnp.mean(z**2))
        assert loss(variables, jnp.zeros_like(keep)) == 0
        _, reports = layer.apply(variables, x, deterministic=True, mutable=["aux"])
        assert "loss" not in reports.get("aux", {})


class SwiGLUExperts(MoE):
    """Use a gate, an up projection and a down projection in each expert."""

    @classmethod
    def components(cls):
        return [QwenMLP]

    def setup_experts(self):
        return self.make_experts_with(QwenMLP)


@pytest.fixture
def routing_warnings():
    """Collect MoE warnings emitted while Linen runs a method in Python."""
    messages = []
    sink = logger.add(
        messages.append,
        level="WARNING",
        filter=lambda record: record["message"].startswith("MOE |"),
    )
    try:
        yield messages
    finally:
        logger.remove(sink)


def test_each_skipped_routing_method_warns_once(routing_warnings):
    """An override can bypass the routing core in setup or during a forward pass."""
    class DirectExpert(MoE):
        def make_experts_with(self, expert, **overrides):
            return configure(expert, **overrides)

        def __call__(self, x):
            return self.experts(x)

    class AlreadySorted(MoE):
        def pack_and_sort(self, x, weights, expert_ids, padding_mask=None):
            return x, jnp.arange(len(x)), weights[:, 0], jnp.array([len(x)])

        def combine(self, outputs, token_ids, weights):
            return outputs

    # With one expert, every token visits the same network with weight one.
    config = build(*MoE.gather())
    config.architecture.n_embd = 4
    config.architecture.moe.n_experts = 1
    config.architecture.moe.n_experts_per_token = 1
    with configuration(config):
        x = jnp.ones((1, 2, 4))
        for layer in (DirectExpert, AlreadySorted):
            moe = configure(layer)
            params = jax.eval_shape(moe.init, jax.random.key(0), x)
            assert jax.eval_shape(moe.apply, params, x).shape == x.shape

    assert len(routing_warnings) == 4
    for name in ("make_experts_with", "pack_and_sort", "combine", "__call__"):
        assert any(f"super().{name}()" in message for message in routing_warnings)


def test_delegating_to_super_keeps_routing_quiet(routing_warnings):
    """Both the layer and its rematerialized copy can adjust the inputs."""
    class Scaled(MoE):
        def make_experts_with(self, expert, **overrides):
            return super().make_experts_with(expert, intermediate_size=8, **overrides)

        def pack_and_sort(self, x, *args):
            return super().pack_and_sort(x * 2, *args)

        def combine(self, outputs, positions, weights):
            return super().combine(outputs, positions, weights * 0.5)

        def __call__(self, x):
            return super().__call__(x) + x

    class Residual(Scaled):
        def __call__(self, x):
            return super().__call__(x) + x

    config = build(*MoE.gather())
    config.architecture.n_embd = 4
    with configuration(config):
        x = jnp.ones((1, 2, 4))
        for layer in (MoE, SwiGLUExperts, Residual, nn.remat(Residual)):
            moe = configure(layer)
            params = jax.eval_shape(moe.init, jax.random.key(0), x)
            assert jax.eval_shape(moe.apply, params, x).shape == x.shape
    assert not routing_warnings


@pytest.mark.parametrize("selected", [0, 9])
def test_invalid_number_of_choices(selected):
    """Reject an empty selection or more choices than the eight experts."""
    config = build(*MoE.gather())
    config.architecture.moe.n_experts_per_token = selected
    with configuration(config), pytest.raises(ValueError, match="experts_per_token"):
        configure(MoE).init(jax.random.key(0), jnp.ones((1, 1, 8)))


@pytest.mark.parametrize("layer, expert, selected, input_widths", [
    (MoE, MLP, 1, [8, 32]),
    (MoE, MLP, 2, [8, 32]),
    (SwiGLUExperts, QwenMLP, 2, [8, 8, 32]),
])
def test_moe_matches_running_every_expert_on_every_token(
    layer, expert, selected, input_widths
):
    """Compare the outputs and all parameter and token gradients with a dense model."""
    config = build(*layer.gather())
    config.architecture.n_embd = 8
    config.architecture.intermediate_size = 32
    config.architecture.dtype.activation = "float32"
    config.architecture.moe.n_experts_per_token = selected
    with configuration(config):
        moe = configure(layer)
        x = jax.random.normal(jax.random.key(1), (3, 5, 8))
        mask = jnp.arange(5) < jnp.array([[5], [3], [0]])
        variables = moe.init(jax.random.key(2), x)

        # Every projection uses the same packed order across all three sequences.
        graph = jax.make_jaxpr(moe.apply)(variables, x, padding_mask=mask)
        dots = [eq for eq in graph.jaxpr.eqns if eq.primitive.name == "ragged_dot_general"]
        assert [eq.invars[0].aval.shape for eq in dots] == [
            (15 * selected, width) for width in input_widths
        ]

        mlp = configure(expert)

        def dense(params, x):
            weights, ids = moe.apply(params, x, method=moe.route)
            scores = jax.nn.one_hot(ids, moe.num_experts) * weights[..., None]
            outputs = jax.vmap(lambda p: mlp.apply({"params": p}, x, True))(
                params["params"]["experts"]
            )
            result = jnp.einsum("bte,ebtd->btd", scores.sum(axis=2), outputs)
            return jnp.where(mask[..., None], result, 0)

        def loss(params, x, reference):
            if reference:
                y = dense(params, x)
            else:
                y = moe.apply(params, x, padding_mask=mask)
            return jnp.square(y).sum(), y

        evaluate = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
        # Masked values must not contaminate the gradient of the shared router.
        padded = jnp.where(mask[..., None], x, jnp.nan)
        actual = evaluate(variables, padded, False)
        expected = evaluate(variables, x, True)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-5)


def test_two_choices_per_token():
    """Check the token positions, weights and group sizes from the module example."""
    layer = MoE(num_experts=3, experts_per_token=2)
    tokens = jnp.array([[1., 2.], [3., 4.]])
    choices = jnp.array([[2, 0], [1, 2]])
    weights = jnp.array([[0.6, 0.3], [0.7, 0.2]])

    packed, positions, scores, counts = layer.pack_and_sort(tokens, weights, choices)
    np.testing.assert_array_equal(counts, [1, 1, 2])
    np.testing.assert_array_equal(positions, [0, 1, 0, 1])
    np.testing.assert_array_equal(packed, tokens[positions])
    np.testing.assert_allclose(scores, [0.3, 0.7, 0.6, 0.2])


@pytest.mark.parametrize("dtype, experts", [(jnp.int8, 128), (jnp.uint8, 256)])
def test_padding_needs_one_more_id_than_the_last_expert(dtype, experts):
    """Every value of a compact integer type can be a valid expert ID."""
    layer = MoE(num_experts=experts, experts_per_token=1)
    tokens = jnp.array([[1.], [2.], [3.]])
    choices = jnp.array([[experts - 1], [0], [0]], dtype=dtype)
    keep = jnp.array([True, False, True])
    packed, _, scores, counts = jax.jit(layer.pack_and_sort)(
        tokens, jnp.ones_like(tokens), choices, keep
    )
    np.testing.assert_array_equal(counts, [1] + [0] * (experts - 2) + [1])
    np.testing.assert_array_equal(packed[:, 0], [3., 1., 0.])
    np.testing.assert_array_equal(scores, [1., 1., 0.])


def test_transposed_padding_mask_is_rejected():
    """Reshaping a transposed mask would silently route the wrong tokens."""
    with configuration(build(*MoE.gather())):
        moe = configure(MoE)
        x = jnp.ones((2, 3, 8))
        with pytest.raises(ValueError, match="padding_mask"):
            moe.init(jax.random.key(0), x, padding_mask=jnp.ones((3, 2), bool))


def test_padding_takes_no_slots_and_contributes_no_output():
    config = build(*MoE.gather())
    config.architecture.moe.n_experts = 2
    config.architecture.moe.n_experts_per_token = 1
    with configuration(config):
        moe = configure(MoE)
        x = jnp.arange(4, dtype=jnp.float32)[:, None]
        mask = jnp.array([False, True, True, True])
        ids = jnp.zeros((4, 1), dtype=jnp.int32)
        inputs, positions, weights, counts = moe.apply(
            {}, x, jnp.ones_like(x), ids, mask, method=moe.pack_and_sort
        )
        np.testing.assert_array_equal(counts, [3, 0])
        np.testing.assert_array_equal(inputs[..., 0], [1, 2, 3, 0])
        # Even an expert with a nonzero bias cannot fill unused slots.
        output = moe.apply({}, inputs + 1, positions, weights, method=moe.combine)
        np.testing.assert_array_equal(output[:, 0], [0, 2, 3, 4])


def test_every_token_can_select_the_same_experts():
    config = build(*MoE.gather())
    config.architecture.n_embd = 8
    config.architecture.dtype.activation = "float32"
    with configuration(config):
        moe = configure(MoE)
        # Identical tokens all select the same two experts.
        x = jnp.ones((1, 129, 8))
        variables = moe.init(jax.random.key(3), x)
        single = moe.apply(variables, x[:, :1], deterministic=True)
        assert jnp.linalg.norm(single) > 0
        expected = jnp.broadcast_to(single, x.shape)
        # The old limit dropped token 129 until padding raised the length to 513.
        for padding in (0, 384):
            padded = jnp.pad(x, ((0, 0), (padding, 0), (0, 0)))
            mask = jnp.arange(padded.shape[1])[None, :] >= padding
            output = moe.apply(variables, padded, deterministic=True, padding_mask=mask)
            np.testing.assert_allclose(output[:, padding:], expected, atol=1e-9, rtol=1e-5)


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert owners")
def test_dropout_preserves_sender_keys_and_group_positions():
    """A renamed, fully manual expert axis must preserve every sender's draws."""
    cfg = build(*MoE.gather())
    cfg.architecture.n_embd = 8
    cfg.architecture.dtype.activation = "float32"
    cfg.architecture.dropout = 0.4
    cfg.architecture.moe.n_experts = 4
    mesh = jax.make_mesh((2,), ("owners",), axis_types=(jax.sharding.AxisType.Auto,))
    rules = ((Axes.BATCH.value, "owners"), (Axes.N_EXPERT.value, "owners"))
    with configuration(cfg):
        moe = configure(MoE)
        x = jax.random.normal(jax.random.key(1), (2, 7, 8))
        mask = jnp.arange(7) < jnp.array([[7], [4]])
        params = moe.init(jax.random.key(2), x, True)

        def run(params, x, key, packed):
            # Supplying a parameter key must not change the dropout stream.
            keys = {"dropout": key}
            if packed:
                keys["params"] = jax.random.key(9)
            return moe.apply(params, x, padding_mask=mask, rngs=keys)

        with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
            evaluate = jax.jit(run, static_argnums=3)
            expected = evaluate(params, x, jax.random.key(3), True)
            actual = evaluate(params, x, jax.random.key(3), False)
            np.testing.assert_allclose(actual, expected, atol=1e-8, rtol=1e-5)
            assert not np.array_equal(actual, evaluate(params, x, jax.random.key(4), False))


@pytest.mark.skipif(jax.device_count() < 2, reason="Requires two expert owners")
def test_exchange_example():
    """Check the documented four-expert routing table in both directions."""
    axis = "owners"
    mesh = jax.make_mesh((2,), (axis,), axis_types=(jax.sharding.AxisType.Auto,))
    split = jax.sharding.PartitionSpec(axis)

    @jax.shard_map(mesh=mesh, in_specs=(split, split, split), out_specs=(split, split))
    def run(tokens, expert_ids, local_answers):
        on_device_0 = jnp.isin(expert_ids, jnp.array([0, 1]))
        on_device_1 = jnp.isin(expert_ids, jnp.array([2, 3]))
        choices = jnp.stack([on_device_0, on_device_1])
        send = choices.any(axis=2)
        local_choices = jax.lax.all_to_all(choices, axis, split_axis=0, concat_axis=0)
        exchange = ExpertExchange((axis,), send, local_choices)
        rows = exchange.dispatch(tokens)
        answers = jnp.squeeze(local_answers, axis=0)
        return jnp.expand_dims(rows, axis=0), exchange.combine(answers)

    # A and C each need two experts on the same remote device.
    # B and D each need one expert on each device.
    tokens = jnp.array([[1.], [2.], [3.], [4.]])
    expert_ids = jnp.array([[2, 3], [1, 2], [0, 1], [0, 3]])
    # Each device has already added the weighted answers of its local experts.
    answers = jnp.array([
        [[[0.], [20.]], [[30.], [40.]]],  # Device 0 answers B, C and D.
        [[[10.], [2.]], [[0.], [4.]]],   # Device 1 answers A, B and D.
    ])

    (rows, output), backward = jax.vjp(run, tokens, expert_ids, answers)
    np.testing.assert_array_equal(rows[..., 0], [[[0, 2], [3, 4]], [[1, 2], [0, 4]]])
    np.testing.assert_array_equal(output[:, 0], [10, 22, 30, 44])

    # The gradient counts devices that received a copy, even when two
    # selected experts shared that copy.
    dx, _, danswers = backward((jnp.ones_like(rows), jnp.ones_like(output)))
    np.testing.assert_array_equal(dx[:, 0], [1, 2, 1, 2])
    np.testing.assert_array_equal(danswers, rows != 0)
