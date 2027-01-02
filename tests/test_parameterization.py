"""Exercise grouped updates and shape transfer through the training interfaces."""

import math

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf
import pytest
from typer.testing import CliRunner

from theseus.cli.app import app
from theseus.cli.configure import load_configuration
from theseus.execute import Combobulation
from theseus.config import build, configuration, configure
from theseus.experiments.models.gpt import PretrainGPT
from theseus.model.models import GPT
from theseus.model.parameterization import (
    ActivationGroup,
    Parameter,
    ParameterGroup,
    ParametrizationConfig,
    parameterization,
)
from theseus.training.optimizers import AdamW, Muon
from theseus.training.parameterization import Parameterizer
from theseus.cli.mup import transfer
from theseus.training.parameterization.mup import MuP


class MuonTrainer(PretrainGPT):
    OPTIMIZER = Muon


def config(trainer=PretrainGPT, **shape):
    cfg = build(*trainer.config())
    cfg.architecture.update(
        n_embd=8,
        n_layers=1,
        intermediate_size=32,
        n_head=2,
        block_size=4,
        vocab_size=32,
    )
    cfg.architecture.update(shape)
    cfg.architecture.dtype.activation = "float32"
    return cfg


def init(trainer, cfg):
    job = object.__new__(trainer)
    with configuration(cfg):
        job.args = configure(trainer.CONFIG)
        job.total_steps = 100
        return job._new_state(jax.random.key(7))


def kernel(state, name):
    return state.params["blocks_0"]["mlp"][name]["kernel"].value


@pytest.mark.parametrize("trainer", [PretrainGPT, MuonTrainer])
def test_multipliers_scale_final_updates_and_preserve_checkpoint_moments(trainer):
    cfg = config(trainer)
    native = init(trainer, cfg)
    cfg.optimization.parameterization.lr_multipliers = {"mlp_up": 0.25, "norm": 0.0}
    scaled = init(trainer, cfg)
    grads = jax.tree.map(jnp.ones_like, native.params)
    expected = native.apply_gradients(grads=grads)
    frozen = scaled.apply_gradients(grads=grads)
    restored = serialization.from_bytes(native, serialization.to_bytes(frozen))
    jax.tree.map(np.testing.assert_array_equal, restored.opt_state, expected.opt_state)
    up = kernel(native, "c_fc")
    np.testing.assert_allclose(
        kernel(restored, "c_fc"), up + 0.25 * (kernel(expected, "c_fc") - up), atol=1e-8
    )
    np.testing.assert_array_equal(
        kernel(restored, "c_proj"), kernel(expected, "c_proj")
    )
    norm = restored.params["ln_f"]["weight"]
    np.testing.assert_array_equal(norm, native.params["ln_f"]["weight"])
    resumed = restored.apply_gradients(grads=grads)
    assert np.any(resumed.params["ln_f"]["weight"] != norm)


def test_parameterization_requires_an_initializer_and_a_group():
    with pytest.raises(TypeError, match="initializer"):
        parameterization(0.2, group=ParameterGroup.MLP_UP)
    with pytest.raises(TypeError, match="parameter group"):
        parameterization(jax.nn.initializers.ones, group=None)


def test_multiplier_scales_each_layers_own_initializer():
    from flax import linen as nn

    class Projections(nn.Module):
        @nn.compact
        def __call__(self):
            for name, std in (("gate", 0.2), ("up", 0.3)):
                init = parameterization(nn.initializers.normal(std), group=ParameterGroup.MLP_UP)
                self.param(name, init, (8, 16))

    cfg = build(ParametrizationConfig)
    with configuration(cfg):
        layer = Projections()
        key = jax.random.key(1)
        original = layer.init(key)["params"]
        cfg.optimization.parameterization.initialization_multipliers.mlp_up = 0.5
        plan = configure(Parameterizer).bind(layer)
        scaled = layer.init(key)["params"]
    assert len(Parameter.groups(plan)["mlp_up"]) == 2
    for name in ("gate", "up"):
        np.testing.assert_array_equal(scaled[name], original[name] * 0.5)


def test_constant_groups_keep_their_initializers_and_scale_updates():
    import optax
    from theseus.model.layers.layernorm import LayerNorm

    layer = LayerNorm(ndim=4, bias=True)
    x = jnp.ones((1, 4))
    params = layer.init(jax.random.key(0), x)["params"]
    np.testing.assert_array_equal(params["bias"], jnp.zeros(4))
    np.testing.assert_array_equal(params["weight"], jnp.ones(4))

    rule = Parameterizer(lr_multipliers={"bias": 0.5, "norm": 0.25})
    plan = rule.bind(layer, x)
    groups = Parameter.groups(plan)
    assert groups["bias"][0].initialization_multiplier == 1.0
    assert groups["norm"][0].initialization_multiplier == 1.0
    tx = rule.scale(optax.sgd(1.0), plan)
    updates, _ = tx.update(jax.tree.map(jnp.ones_like, params), tx.init(params))
    np.testing.assert_array_equal(updates["bias"], jnp.full(4, -0.5))
    np.testing.assert_array_equal(updates["weight"], jnp.full(4, -0.25))


def test_centered_and_plain_rmsnorm_scale_the_stored_weight_in_the_same_group():
    from theseus.model.layers import RMSNorm

    cfg = build(ParametrizationConfig)
    cfg.optimization.parameterization.initialization_multipliers.norm = 0.5
    with configuration(cfg):
        for centered, expected in [(False, 0.5), (True, 0.0)]:
            layer = RMSNorm(ndim=4, centered=centered)
            x = jnp.ones((1, 4))
            params = layer.init(jax.random.key(0), x)["params"]
            np.testing.assert_array_equal(params["weight"], jnp.full((4,), expected))
            plan = configure(Parameterizer).bind(layer, x)
            assert list(Parameter.groups(plan)) == ["norm"]


@pytest.mark.parametrize("field", ["lr_multipliers", "initialization_multipliers"])
def test_unannotated_group_rejects_only_overrides(field):
    from flax import linen as nn

    layer, x = nn.Dense(3), jnp.ones((1, 4))
    assert not Parameter.groups(Parameterizer().bind(layer, x))
    rule = Parameterizer(**{field: {"mlp_up": 0.0}})
    with pytest.raises(ValueError, match="Dense.*mlp_up") as error:
        rule.bind(layer, x)
    assert f"{field}.mlp_up=0.0" in str(error.value)
    assert "theseus.model.parameterization.parameterization" in str(error.value)


@pytest.mark.parametrize("kind", ["QwenMLP", "LlamaMLP", "NeoXMLP"])
def test_manual_mlp_scales_preserve_axes_and_apply_to_every_up_projection(kind):
    import optax
    from theseus.model.layers import mlp

    cls = getattr(mlp, kind)
    cfg = build(cls, ParametrizationConfig)
    cfg.architecture.update(n_embd=8, intermediate_size=16, n_layers=2)
    settings = cfg.optimization.parameterization
    settings.initialization_multipliers.mlp_up = 0.0
    settings.lr_multipliers.mlp_up = 0.25
    with configuration(cfg):
        layer, x = configure(cls), jnp.ones((1, 8))
        rule = configure(Parameterizer)
        plan = rule.bind(layer, x, deterministic=True)
        params = layer.init(jax.random.key(0), x, deterministic=True)["params"]
    tx = rule.scale(optax.sgd(1.0), plan)
    updates, _ = tx.update(jax.tree.map(jnp.ones_like, params), tx.init(params))
    up = ("dense_h_to_4h",) if kind == "NeoXMLP" else ("gate", "up")
    down = "dense_4h_to_h" if kind == "NeoXMLP" else "down"
    for name in up:
        kernel = params[name]["kernel"]
        assert kernel.names == ("n_embd", "n_embd_ff")
        np.testing.assert_array_equal(kernel.value, 0.0)
        np.testing.assert_array_equal(updates[name]["kernel"].value, -0.25)
    assert params[down]["kernel"].names == ("n_embd_ff", "n_embd")
    np.testing.assert_array_equal(updates[down]["kernel"].value, -1.0)


def test_qwen_manual_scaling_respects_tied_weights_and_rejects_automatic_transfer():
    from theseus.execute.combobulator import Combobulator
    from theseus.experiments.models.qwen import PretrainQwen
    from theseus.model.models.contrib.qwen import Qwen

    cfg = build(*Qwen.gather(), ParametrizationConfig)
    cfg.architecture.update(n_embd=8, intermediate_size=16, n_head=2, n_layers=1,
                            block_size=4, vocab_size=32, tie_word_embeddings=True)
    settings = cfg.optimization.parameterization
    settings.lr_multipliers.mlp_up = 0.25
    settings.lr_multipliers.readout = 0.5
    with pytest.raises(ValueError, match="Qwen.*readout"):
        MuP.inspect(Qwen, cfg)
    cfg.architecture.tie_word_embeddings = False
    groups = Parameter.groups(MuP.inspect(Qwen, cfg))
    assert len(groups["readout"]) == len(groups["token_embedding"]) == 1
    assert len(groups["mlp_up"]) == 2
    assert len(groups["attn_qkv"]) == 3
    source = Combobulator().run(PretrainQwen)
    with pytest.raises(ValueError, match="No transfer rule for Qwen"):
        transfer(source, source)


def test_inspection_survives_lifted_linen_without_changing_normal_init():
    from flax import linen as nn
    from theseus.model.module import Module

    class Offset(Module):
        @nn.compact
        def __call__(self, x):
            init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
            return x + self.param("offset", init, (x.shape[-1],))

    class Layer(nn.Module):
        @nn.compact
        def __call__(self, x):
            return Offset()(x)

    # Reuse the same lifted layer so inspection must distinguish its cached
    # initialization from the trace that records parameter groups.
    Stack = nn.vmap(
        nn.jit(Layer), variable_axes={"params": 0}, split_rngs={"params": True}
    )
    model = Stack()
    key, inputs = jax.random.key(0), jnp.ones((3, 2, 4))
    ordinary = model.init(key, inputs)
    groups = Parameter.groups(Parameterizer().bind(model, inputs))
    assert groups["bias"][0].shape == (3, 4)
    assert not Parameter.groups(ordinary)
    assert not Parameter.groups(model.init(key, inputs))
    np.testing.assert_array_equal(model.apply(ordinary, inputs), inputs)


def test_initializer_created_before_inspection_works_with_plain_linen():
    from flax import linen as nn

    bias_init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
    layer = nn.Dense(3, bias_init=bias_init)
    inputs = jnp.ones((1, 2))
    groups = Parameter.groups(Parameter.trace(layer, inputs))
    assert groups["bias"][0].shape == (3,)
    assert not Parameter.groups(layer.init(jax.random.key(0), inputs))


def test_failed_inspection_restores_normal_initialization():
    from flax import linen as nn

    class Layer(nn.Module):
        @nn.compact
        def __call__(self, *, fail=False):
            init = parameterization(nn.initializers.zeros, group=ParameterGroup.BIAS)
            bias = self.param("bias", init, (4,))
            if fail:
                raise ValueError("failed during initialization")
            return bias

    model = Layer()
    with pytest.raises(ValueError, match="failed during initialization"):
        Parameter.trace(model, fail=True)
    assert not Parameter.groups(model.init(jax.random.key(0)))


def test_transfer_follows_the_training_components():
    from theseus.analysis import AnalysisBase
    from theseus.execute.combobulator import Combobulator
    from theseus.registry import job

    @job("tests/mup/new_dataset")
    class OtherData(PretrainGPT):
        DATASET = []

    @job("tests/mup/new_objective")
    class OtherObjective(OtherData):
        @staticmethod
        def forward(*args, **kwargs):
            raise AssertionError("Transfer should not run the trainer")

    @job("tests/mup/analysis")
    class Inspect(AnalysisBase, OtherData):
        pass

    source = Combobulator().run(PretrainGPT)
    source.config.architecture = config().architecture
    target = Combobulator().run(OtherData)
    target.config.architecture = config(n_embd=16, intermediate_size=48).architecture
    result = transfer(source, target)
    assert result.jobs == (OtherData,)
    assert result.config.optimization.parameterization.lr_multipliers.mlp_up == 0.5
    with pytest.raises(ValueError, match="objective"):
        transfer(source, Combobulator().run(OtherObjective))
    with pytest.raises(ValueError, match="training step"):
        transfer(source, Combobulator().run(Inspect))
    assert transfer(source, target.branch(Inspect)).jobs == (OtherData, Inspect)
    with pytest.raises(ValueError, match="fresh training target"):
        transfer(source, Combobulator().run(Inspect).resume(OtherData))


def test_extra_args_reach_a_custom_optimizer():
    import optax
    from theseus.model.module import Module
    from flax import linen as nn

    from enum import StrEnum

    class Group(StrEnum):
        FEATURE = "feature"

    class Custom(Module):
        @nn.compact
        def __call__(self):
            return self.param(
                "feature",
                parameterization(nn.initializers.ones, group=Group.FEATURE),
                (2,),
            )

    model = Custom()

    def update(updates, state, params=None, *, loss):
        return jax.tree.map(lambda g: g * loss, updates), state

    cfg = build(ParametrizationConfig)
    cfg.optimization.parameterization.initialization_multipliers.feature = 0.02
    cfg.optimization.parameterization.lr_multipliers.feature = 0.25
    with configuration(cfg):
        parameterizer = configure(Parameterizer)
        tx = parameterizer.scale(
            optax.GradientTransformationExtraArgs(optax.init_empty_state, update),
            parameterizer.bind(model),
        )
        params = model.init(jax.random.key(0))["params"]
    grads = jax.tree.map(jnp.ones_like, params)
    updates, _ = tx.update(grads, tx.init(params), loss=3.0)
    np.testing.assert_array_equal(updates["feature"], jnp.array([0.75, 0.75]))


def test_trainer_owns_filled_parameterization_defaults():
    """Expose the same editable defaults to every trainer independently."""
    assert ParametrizationConfig in PretrainGPT.config()
    assert "optimization" not in build(*GPT.gather())
    cfg = load_configuration("gpt/train/pretrain").config
    settings = cfg.optimization.parameterization
    assert settings.initialization_multipliers == {group.value: 1.0 for group in ParameterGroup}
    assert settings.lr_multipliers == {group.value: 1.0 for group in ParameterGroup}
    assert settings.activation_scale == {group.value: 1.0 for group in ActivationGroup}

    # Independently built jobs must never share the editable group dictionaries.
    settings.initialization_multipliers.mlp_up = 0.04
    settings.lr_multipliers.norm = 0.0
    qwen = load_configuration(
        "qwen_3_5/train/finetune", ["optimization.parameterization.activation_scale.query=0.5"]
    ).config
    assert "n_layers" not in qwen.architecture.keys()
    with configuration(qwen):
        settings = configure(ParametrizationConfig)
        assert settings.initialization_multipliers["mlp_up"] == 1.0
        assert settings.lr_multipliers["norm"] == 1.0
        assert settings.query_scale == 0.5


def test_legacy_trainer_config_uses_the_same_defaults_during_inspection_and_init():
    """Older checkpoints omit the parameterization section entirely."""
    cfg = config(n_layers=2)
    legacy = OmegaConf.create(OmegaConf.to_container(cfg))
    del legacy.optimization.parameterization
    restored = init(PretrainGPT, legacy)
    expected = init(PretrainGPT, cfg)
    jax.tree.map(np.testing.assert_array_equal, restored.params, expected.params)


def test_residual_and_readout_scales_preserve_the_tied_input_embedding():
    cfg = config(n_layers=2)
    cfg.optimization.parameterization.activation_scale.residual = 0.0
    cfg.optimization.parameterization.activation_scale.readout = 0.25
    with configuration(cfg):
        model = configure(GPT)
        tokens = jnp.arange(4)[None]
        variables = model.init(jax.random.key(2), tokens)
        bound = model.bind(variables)
        logits, _ = bound(tokens, deterministic=True)
        x = bound.wte[tokens]
        np.testing.assert_array_equal(bound.embed(tokens, deterministic=True), x)
        np.testing.assert_allclose(
            logits, 0.25 * (bound.ln_f(x) @ bound.wte.T), atol=1e-7
        )


@pytest.mark.parametrize(
    "field,group",
    [
        ("optimization.parameterization.lr_multipliers", "mlp_typo"),
        ("optimization.parameterization.initialization_multipliers", "norm_typo"),
    ],
)
def test_invalid_groups_fail_before_training(field, group):
    cfg = config()
    OmegaConf.update(cfg, field, {group: 0.1}, merge=False)
    with pytest.raises(ValueError, match=group):
        init(PretrainGPT, cfg)


@pytest.mark.parametrize("field", ["initialization_multipliers", "lr_multipliers"])
@pytest.mark.parametrize("value", [-1.0, math.inf, math.nan])
def test_invalid_multipliers_are_rejected(field, value):
    from theseus.model.layers.layernorm import LayerNorm

    cfg = build(ParametrizationConfig)
    cfg.optimization.parameterization[field].norm = value
    with configuration(cfg), pytest.raises(ValueError, match="norm"):
        configure(Parameterizer).bind(LayerNorm(ndim=4), jnp.ones((1, 4)))


def test_transfer_composes_tuned_multipliers_with_width_and_preserves_depth_rule():
    proxy = config()
    settings = proxy.optimization.parameterization
    settings.initialization_multipliers.update(mlp_down=0.5, norm=0.75)
    target = config(n_layers=4, intermediate_size=128)
    result = MuP(AdamW, GPT).transfer(proxy, target)
    scales = result.optimization.parameterization.initialization_multipliers
    assert scales.mlp_down == 0.25
    assert scales.norm == 0.75
    assert scales.attn_out == 1.0
    baseline = init(PretrainGPT, proxy)
    transferred = init(PretrainGPT, result)
    np.testing.assert_array_equal(transferred.params["ln_f"]["weight"], jnp.full((8,), 0.75))
    for state in (baseline, transferred):
        assert state.params["blocks_0"]["attn"]["c_proj"]["kernel"].value.shape == (8, 8)
    np.testing.assert_array_equal(
        transferred.params["blocks_0"]["attn"]["c_proj"]["kernel"].value,
        baseline.params["blocks_0"]["attn"]["c_proj"]["kernel"].value * 0.5,
    )


def test_independent_depth_width_and_mlp_transfer():
    proxy = config()
    proxy.optimization.parameterization.lr_multipliers = {"mlp_up": "0.6", "bias": 0.7}
    target = config(n_embd=16, n_layers=3, n_head=4, intermediate_size=48)
    target.optimization.parameterization.lr_multipliers = {"mlp_down": 9.0}
    result = MuP(AdamW, GPT).transfer(proxy, target)
    assert target.optimization.parameterization.lr_multipliers == {"mlp_down": 9.0}
    rates = result.optimization.parameterization.lr_multipliers
    assert rates.mlp_up == pytest.approx(0.3)
    assert rates.mlp_down == pytest.approx(2 / 3)
    assert rates.bias == 0.7
    scales = result.optimization.parameterization.activation_scale
    assert scales.residual == pytest.approx(1 / 3)
    assert scales.readout == 0.5
    assert scales.query == 1.0

    # The target layer handles depth. The transferred multiplier handles width.
    assert result.optimization.parameterization.initialization_multipliers.mlp_down == pytest.approx(math.sqrt(2 / 3))
    state, default = init(PretrainGPT, result), init(PretrainGPT, target)
    np.testing.assert_array_equal(
        state.params["wte"].value, default.params["wte"].value
    )
    np.testing.assert_allclose(
        kernel(state, "c_fc"), kernel(default, "c_fc") / math.sqrt(2), rtol=2e-6
    )
    np.testing.assert_allclose(
        kernel(state, "c_proj"), kernel(default, "c_proj") * math.sqrt(2 / 3), rtol=2e-6
    )


def test_retune_groups_after_transfer():
    rule = MuP(AdamW, GPT)
    target = rule.transfer(config(), config(n_embd=16))
    settings = target.optimization.parameterization
    settings.lr_multipliers.norm = 0.0
    settings.initialization_multipliers.token_embedding = 0.01

    larger = rule.transfer(target, config(n_embd=32))
    assert larger.optimization.parameterization.lr_multipliers.norm == 0.0
    assert larger.optimization.parameterization.initialization_multipliers.token_embedding == 0.01


def test_muon_transfer_accounts_for_rectangular_correction_once():
    proxy = config(MuonTrainer)
    proxy.optimization.parameterization.lr_multipliers = {"mlp_up": 0.6}
    target = config(MuonTrainer, n_embd=16, intermediate_size=48)
    target.optimization.muon.matrix_lr_multiplier = 3.0
    result = MuP(Muon, GPT).transfer(proxy, target)
    assert result.optimization.muon == target.optimization.muon
    assert result.optimization.parameterization.lr_multipliers.mlp_up == 0.6
    assert result.optimization.parameterization.lr_multipliers.mlp_down == pytest.approx(
        math.sqrt(4 / 3)
    )


def test_inference_reproduces_training_logits_from_saved_model_settings(tmp_path):
    from theseus.inference.base import InferenceJob
    from theseus.quick import quick

    class Predict(InferenceJob):
        MODEL = GPT

    cfg = config()
    cfg.optimization.parameterization.activation_scale.update(
        readout=0.5, residual=0.25, query=1.5
    )
    state = init(PretrainGPT, cfg)
    tokens = jnp.arange(4)[None]
    variables = {"params": state.params}
    with configuration(cfg):
        expected, _ = state.apply_fn(variables, tokens, deterministic=True)

    path = tmp_path / "config.yaml"
    OmegaConf.save(cfg, path)
    with quick(tmp_path) as q:
        q.build(Predict, "predict", config=OmegaConf.load(path))
        job = q.create()
        job.apply(variables, {})
        batch = (tokens, None, jnp.ones_like(tokens, dtype=bool))
        actual, _, _ = job.forward(job.state, job.state.params, batch, deterministic=True)
        q.config.optimization.parameterization.activation_scale.update(
            readout=1.0, residual=1.0, query=1.0
        )
        default, _ = configure(GPT).apply(variables, tokens, deterministic=True)
    np.testing.assert_array_equal(actual, expected)
    assert not np.allclose(default, expected)


def test_decoder_transfer_requires_compatible_causal_heads():
    target = config(n_head=8)
    with pytest.raises(ValueError, match="even head width"):
        MuP(AdamW, GPT).transfer(config(), target)

    causal, unrestricted = config(), config(bidirectional=True)
    for proxy, target in [(causal, unrestricted), (unrestricted, causal)]:
        with pytest.raises(ValueError, match="causal"):
            MuP(AdamW, GPT).transfer(proxy, target)




def test_generated_yaml_trains_without_the_proxy(tmp_path):
    source, target, output = (
        tmp_path / f"{name}.yaml" for name in ("source", "target", "out")
    )
    doc = load_configuration("gpt/train/pretrain")
    doc.config = config()
    doc.config.optimization.final_lr_frac = 0.015
    doc.config.optimization.lr = "${optimization.final_lr_frac}"
    OmegaConf.save(doc, source)
    requested = load_configuration(
        source,
        [
            "architecture.n_embd=16",
            "optimization.parameterization.initialization_multipliers.mlp_down=0.02",
            "optimization.parameterization.initialization_multipliers.token_embedding=${optimization.parameterization.initialization_multipliers.mlp_down}",
            "optimization.lr=0.02",
            "optimization.weight_decay=${optimization.lr}",
            "training.tokens=1000",
            "optimization.parameterization.lr_multipliers.mlp_up=9.0",
            "optimization.parameterization.lr_multipliers.norm=0.125",
            "optimization.final_lr_frac=${optimization.parameterization.lr_multipliers.norm}",
        ],
    )
    requested.execution.cpus = "${config.optimization.parameterization.lr_multipliers.mlp_up}"
    OmegaConf.save(requested, target)

    runner = CliRunner()
    args = ["mup", str(source), str(target), str(output)]
    groups = runner.invoke(app, ["mup", str(source), "--groups"])
    assert groups.exit_code == 0, groups.output
    assert "initialization_multipliers" in groups.output
    assert "lr_multipliers" in groups.output
    dry = runner.invoke(app, [*args, "--dry-run"])
    assert dry.exit_code == 0 and not output.exists(), dry.output
    run = runner.invoke(app, args)
    assert run.exit_code == 0, (run.output, run.exception)
    source.unlink()
    document = OmegaConf.load(output)
    execution = Combobulation.deserialize(document)
    assert document.execution.nonce != requested.execution.nonce
    assert execution.cpus == 9
    cfg = execution.config
    assert OmegaConf.create(dry.stdout) == cfg
    assert cfg.training.tokens == 1000
    settings = cfg.optimization.parameterization
    assert settings.activation_scale.query == pytest.approx(1 / math.sqrt(2))
    assert cfg.optimization.lr == 0.015
    assert cfg.optimization.weight_decay == 0.015
    assert cfg.optimization.final_lr_frac == 1.0
    assert OmegaConf.is_interpolation(cfg.optimization, "weight_decay")
    assert settings.initialization_multipliers.mlp_down == 1.0
    assert settings.initialization_multipliers.token_embedding == 1.0
    assert settings.lr_multipliers.mlp_up == pytest.approx(0.5)
    state = init(execution.jobs[0], cfg)
    tokens = jnp.arange(4)[None]

    def loss(params):
        return state.apply_fn({"params": params}, tokens, tokens, deterministic=True)[1]

    with configuration(cfg):
        updated = state.apply_gradients(grads=jax.grad(loss)(state.params))
    delta = kernel(updated, "c_fc") - kernel(state, "c_fc")
    assert np.isfinite(delta).all() and np.any(delta)
