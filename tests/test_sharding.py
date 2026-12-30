"""Small multi-device correctness tests; run with JAX_NUM_CPU_DEVICES=4."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import flax.linen as nn
from flax.core import meta
import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
import optax
import pytest

from tests.test_moe_kernels import assert_moe_close, simulated_device
from tests.test_moe_parallel import assert_expert_exchange
from theseus.analysis.trace import AnalysisTrace
from theseus.base.axis import BATCH_AXES
from theseus.base import Axis, ShardingPlan, ShardingPolicy, SUPPORTED_CHIPS, Topology
from theseus.checkpoint import CheckpointManager
from theseus.inference.base import InferenceJob
from theseus.model.module import Module
from theseus.model import models
from theseus.model.block import Block
from theseus.model.moe import MoE
from theseus.model.axes import Axes, get_local_size_for, model_axis_rules
from theseus.config import build, configuration, configure
from theseus.training.base import BaseTrainer
from theseus.training.optimizers import AdamW, Muon
from theseus.training.optimizers.adamw import AdamWConfig
from theseus.training.optimizers.muon import MuonConfig

pytestmark = pytest.mark.skipif(
    jax.device_count() != 4, reason="Run with JAX_NUM_CPU_DEVICES=4"
)


def test_get_local_size_for():
    """Only divide by axes that an outer shard_map hasn't already split."""
    mesh = jax.sharding.AbstractMesh(
        (2, 2), ("host", "device"),
        axis_types=(jax.sharding.AxisType.Manual, jax.sharding.AxisType.Auto),
    )
    rules = ((Axes.N_ATTN.value, ("host", "device")),)
    with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(rules):
        assert get_local_size_for(Axes.N_ATTN, 8) == 4
        assert get_local_size_for(Axes.N_ATTN, 5) == 5
        assert get_local_size_for(Axes.BATCH, 8) == 8


class TinyModel(Module):
    rows: int = 8
    columns: int = 8
    annotated: bool = True

    @property
    def sharding(self):
        return ShardingPlan(tp=(("in", None), ("out", Axis.SHARD)))

    @classmethod
    def components(cls):
        return []

    @nn.compact
    def __call__(self, x, y=None, padding_mask=None, deterministic=False):
        init = nn.initializers.normal(0.05)
        if self.annotated:
            init = nn.with_logical_partitioning(init, ("in", "out"))
        kernel = self.param("kernel", init, (self.rows, self.columns))
        bias = self.param("bias", nn.initializers.zeros, (self.columns,))
        logits = x.astype(jnp.float32) @ kernel + bias
        loss = jnp.mean(jnp.square(logits - y)) if y is not None else jnp.array(0.0)
        return logits, loss


@pytest.fixture
def trainer_factory():
    def create(
        policy,
        optimizer="adamw",
        rows=8,
        columns=8,
        annotated=True,
        model=None,
        kind=BaseTrainer,
    ):
        trainer = object.__new__(kind)
        trainer.model = (
            model
            if model is not None
            else TinyModel(rows=rows, columns=columns, annotated=annotated)
        )
        trainer.args = SimpleNamespace(block_size=rows, activation_dtype="float32")
        trainer.mesh = Topology.new(SUPPORTED_CHIPS["cpu"], shard=policy).mesh
        trainer.spec = SimpleNamespace(topology=SimpleNamespace(shard=policy))
        trainer.init_key = jax.random.PRNGKey(7)
        trainer.optimizer = (
            AdamW.optimizer(0.001, AdamWConfig())
            if optimizer == "adamw"
            else Muon.optimizer(0.001, MuonConfig())
            if optimizer == "muon"
            else optax.sgd(0.001)
        )
        trainer._init_counters_and_eval = lambda: None
        trainer.initialize()
        return trainer

    return create


def assert_values(actual, expected, tolerance=2e-5):
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(a, b, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("optimizer", ["adamw", "muon", "sgd"])
@pytest.mark.parametrize(
    "tp,zero,fsdp",
    [
        (1, False, False),
        (1, True, False),
        (2, False, False),
        (2, True, False),
        (1, True, True),
        (2, True, True),
        (4, True, False),
    ],
)
def test_updates_match_replicated_ddp(trainer_factory, optimizer, tp, zero, fsdp):
    baseline = trainer_factory(ShardingPolicy(zero=False), optimizer)
    trainer = trainer_factory(ShardingPolicy(tp=tp, zero=zero, fsdp=fsdp), optimizer)
    host = {
        "x": np.arange(64, dtype=np.float32).reshape(2, 4, 8) / 64,
        "y": np.ones((2, 4, 8), dtype=np.float32) * 0.2,
        "padding_mask": np.ones((2, 4, 8), dtype=np.int32),
    }
    runs = []
    for t in (baseline, trainer):
        batch = jax.device_put(host, NamedSharding(t.mesh, P(None, BATCH_AXES, None)))
        t.dropout_key = jax.random.PRNGKey(9)
        t.accumulate_steps = 2
        step = t._make_train_step(batch if t is trainer else None)
        runs.append((t, step, batch))
    for current, step, batch in runs:
        # Forward is rematerialized independently of the model architecture.
        assert "remat2" in str(
            jax.make_jaxpr(step)(current.state, batch, jax.random.PRNGKey(9), 2)
        )
    for _ in range(3):
        outputs = []
        for t, step, batch in runs:
            t.state, loss, metadata, norm = step(
                t.state, batch, jax.random.PRNGKey(9), 2
            )
            outputs.append((loss, norm))
        assert_values(outputs[0], outputs[1])
        assert_values(trainer.state.params, baseline.state.params)
        assert_values(trainer.state.opt_state, baseline.state.opt_state)
    expected = P(None, (Axis.SHARD, *BATCH_AXES)) if fsdp else P(None, Axis.SHARD)
    assert trainer.state.params["kernel"].value.sharding.spec == expected
    assert trainer.state.params["bias"].sharding.is_fully_replicated
    for path, leaf in jax.tree_util.tree_flatten_with_path(trainer.state.opt_state)[0]:
        if "kernel" in jax.tree_util.keystr(path) and leaf.shape == (8, 8):
            assert leaf.sharding.spec == (
                P(None, (Axis.SHARD, *BATCH_AXES)) if zero else P(None, Axis.SHARD)
            )


@pytest.mark.parametrize("fsdp", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("accumulation", [1, 4])
def test_checkpointing_preserves_updates(trainer_factory, fsdp, dtype, accumulation):
    policy = ShardingPolicy(tp=2, fsdp=fsdp)
    baseline = trainer_factory(policy)
    bounded = trainer_factory(policy.model_copy(update={"activation_checkpointing": True}))
    host = {
        "x": np.arange(accumulation * 32, dtype=np.float32).reshape(accumulation, 4, 8) / 64,
        "y": np.ones((accumulation, 4, 8), dtype=np.float32) * 0.2,
        "padding_mask": np.ones((accumulation, 4, 8), dtype=np.int32),
    }
    runs = []
    for trainer in (baseline, bounded):
        trainer.args.activation_dtype = dtype
        batch = jax.device_put(host, NamedSharding(trainer.mesh, P(None, BATCH_AXES, None)))
        runs.append((trainer, trainer._make_train_step(), batch))
    for trainer, step, batch in runs:
        graph = str(jax.make_jaxpr(step)(
            trainer.state, batch, jax.random.PRNGKey(9), accumulation
        ))
        assert ("optimization_barrier" in graph) == fsdp
        assert ("policy=None" in graph) == trainer.spec.topology.shard.activation_checkpointing
    for _ in range(3):
        outputs = []
        for trainer, step, batch in runs:
            trainer.state, *measurements = step(
                trainer.state, batch, jax.random.PRNGKey(9), accumulation
            )
            outputs.append(measurements)
        assert_values(outputs[0], outputs[1])
        assert_values(bounded.state.params, baseline.state.params)
        assert_values(bounded.state.opt_state, baseline.state.opt_state)
        for actual, expected in zip(jax.tree.leaves(bounded.state), jax.tree.leaves(baseline.state), strict=True):
            assert actual.sharding == expected.sharding


@pytest.mark.parametrize("fsdp", [False, True])
def test_unannotated_parameters_remain_replicated(trainer_factory, fsdp):
    trainer = trainer_factory(ShardingPolicy(tp=2, fsdp=fsdp), annotated=False)
    assert all(x.sharding.is_fully_replicated for x in jax.tree.leaves(trainer.state))


@pytest.mark.parametrize(
    "policy",
    [
        ShardingPolicy(tp=4, zero=False),
        ShardingPolicy(),
        ShardingPolicy(tp=2, fsdp=True),
    ],
)
def test_nondivisible_parameter_partition_fails_before_allocation(
    trainer_factory, policy
):
    with pytest.raises(ValueError, match="kernel.*partitioned 4 times"):
        trainer_factory(policy, columns=6)


@pytest.mark.parametrize("rows,columns", [(8, 4), (4, 8)])
def test_muon_factored_moments_drop_reduced_axis(trainer_factory, rows, columns):
    baseline = trainer_factory(
        ShardingPolicy(zero=False), "muon", rows=rows, columns=columns
    )
    trainer = trainer_factory(
        ShardingPolicy(tp=2, zero=True, fsdp=True), "muon", rows=rows, columns=columns
    )
    host = {
        "x": np.arange(4 * rows, dtype=np.float32).reshape(1, 4, rows) / 16,
        "y": np.zeros((1, 4, columns), np.float32),
        "padding_mask": np.ones((1, 4, columns), np.int32),
    }
    b_batch = jax.device_put(host, NamedSharding(baseline.mesh, P(None, BATCH_AXES, None)))
    t_batch = jax.device_put(host, NamedSharding(trainer.mesh, P(None, BATCH_AXES, None)))
    b_step = baseline._make_train_step()
    t_step = trainer._make_train_step()
    baseline.state, *_ = b_step(baseline.state, b_batch, jax.random.PRNGKey(0), 1)
    trainer.state, *_ = t_step(trainer.state, t_batch, jax.random.PRNGKey(0), 1)
    assert_values(trainer.state.params, baseline.state.params)
    moments = trainer.state.opt_state.inner_states["matrix"].inner_state[0]
    reference = baseline.state.opt_state.inner_states["matrix"].inner_state[0]
    variance = moments.second_moment["kernel"]
    assert variance.value.shape == ((rows, 1) if rows >= columns else (1, columns))
    assert variance.value.sharding.spec == (
        P(None, None) if rows >= columns else P(None, (Axis.SHARD, *BATCH_AXES))
    )
    assert_values(variance.value, reference.second_moment["kernel"].value)


def muon_batch(trainer):
    """Place the same four sequences on each trainer's mesh."""
    tokens = np.arange(32, dtype=np.int32).reshape(1, 4, 8) % 32
    host = {"x": tokens, "y": (tokens + 1) % 32, "padding_mask": np.ones_like(tokens)}
    return jax.device_put(host, NamedSharding(trainer.mesh, P(None, BATCH_AXES, None)))


@pytest.mark.parametrize(
    "model, tolerance",
    [
        (models.GPT, 2e-5),
    ],
)
def test_muon_resume_with_sharded_updates(tmp_path, trainer_factory, model, tolerance):
    """Resume a replicated checkpoint with TP and FSDP, including uneven groups."""
    cfg = build(*model.gather())
    cfg.architecture.n_layers = 3
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 4
    cfg.architecture.vocab_size = 32
    cfg.architecture.block_size = 8
    cfg.architecture.pos_embed.type = "rope"
    if model is models.GPT:
        cfg.architecture.bias = False
    cfg.architecture.dropout = 0.0
    cfg.architecture.dtype.activation = "float32"
    cfg.architecture.dtype.param = "float32"

    with configuration(cfg):
        instance = configure(model)
        kind = instance.affinity or BaseTrainer
        source = trainer_factory(
            ShardingPolicy(zero=False), "muon", model=instance, kind=kind
        )
        target = trainer_factory(
            ShardingPolicy(tp=2, zero=True, fsdp=True), "muon", model=instance, kind=kind
        )
        step = source._make_train_step()
        batch = muon_batch(source)
        key = jax.random.PRNGKey(4)
        source.state, *_ = step(source.state, batch, key, 1)
        manager = CheckpointManager()
        try:
            path = tmp_path / "muon"
            manager.save(source.state, path)
            manager.checkpointer.wait_until_finished()
            restored, missing = manager.restore(
                path, target.template, allow_partial=False
            )
        finally:
            manager.close()
        assert missing is None
        assert_values(restored, source.state, tolerance=0)

        expected, loss, _, norm = step(source.state, batch, key, 1)
        actual, new_loss, _, new_norm = target._make_train_step()(
            restored, muon_batch(target), key, 1
        )
        assert_values(
            (actual, new_loss, new_norm),
            (expected, loss, norm),
            tolerance=tolerance,
        )


class TokenModel(TinyModel):
    @nn.compact
    def __call__(self, x, y=None, **kwargs):
        kernel = self.param(
            "kernel",
            nn.with_logical_partitioning(nn.initializers.normal(0.05), ("in", "out")),
            (8, 8),
        )
        return jax.nn.one_hot(x, 8) @ kernel, jnp.array(0.0)


@pytest.mark.parametrize("tp", [1, 2])
def test_fsdp_gathers_weights_for_inference(trainer_factory, tp):
    policy = ShardingPolicy(tp=tp, fsdp=True)
    inference = object.__new__(InferenceJob)
    inference.model = TokenModel()
    inference.mesh = Topology.new(SUPPORTED_CHIPS["cpu"], shard=policy).mesh
    inference.spec = SimpleNamespace(topology=SimpleNamespace(shard=policy))
    inference.tx = optax.identity()
    inference._trainer = None
    inference.key = jax.random.PRNGKey(7)
    inference.block_size = 8
    inference.initialize()
    x = jax.device_put(
        np.ones((4, 2), np.int32), NamedSharding(inference.mesh, P(BATCH_AXES, None))
    )
    masks = jax.device_put(np.ones((4, 2), bool), x.sharding)
    generate = jax.jit(
        lambda state, x, mask: inference._generate(
            state, jax.random.PRNGKey(0), x, mask, 4, 0.0, 1.0
        ),
        in_shardings=(inference.state_sharding, x.sharding, x.sharding),
    )
    compiled = generate.lower(inference.state, x, masks).compile()
    assert "all-gather" in compiled.as_text().lower()
    assert generate(inference.state, x, masks).shape == (4, 4)


@pytest.mark.parametrize(
    "source_policy,target_policy",
    [
        (ShardingPolicy(zero=False), ShardingPolicy(tp=2, fsdp=True)),
        (ShardingPolicy(tp=2, fsdp=True), ShardingPolicy()),
    ],
)
def test_restore_changes_layout_and_upgrades_metadata(
    tmp_path, trainer_factory, source_policy, target_policy
):
    source = trainer_factory(source_policy)
    target = trainer_factory(target_policy)
    # Simulate checkpoints written with the old physical metadata wrapper.
    old_state = jax.tree.map(
        lambda leaf: (
            nn.Partitioned(leaf.value, leaf.names)
            if isinstance(leaf, nn.LogicallyPartitioned)
            else leaf
        ),
        source.state,
        is_leaf=meta.is_axis_metadata,
    )
    manager = CheckpointManager()
    try:
        manager.save(old_state, tmp_path / "checkpoint")
        manager.checkpointer.wait_until_finished()
        restored, missing = manager.restore(tmp_path / "checkpoint", target.template)
        assert missing is None
        assert_values(restored.params, source.state.params)
        assert_values(restored.opt_state, source.state.opt_state)
        assert isinstance(restored.params["kernel"], nn.LogicallyPartitioned)
        assert (
            restored.params["kernel"].value.sharding
            == target.state.params["kernel"].value.sharding
        )
    finally:
        manager.close()


@pytest.mark.parametrize(
    "policy",
    [
        ShardingPolicy(tp=2, zero=False),
        ShardingPolicy(),
        ShardingPolicy(fsdp=True),
        ShardingPolicy(tp=2, fsdp=True),
    ],
)
def test_validation_uses_trainer_sharding_context(trainer_factory, policy):
    baseline = trainer_factory(ShardingPolicy(zero=False))
    trainer = trainer_factory(policy)
    host = {
        "x": np.arange(64, dtype=np.float32).reshape(2, 4, 8) / 64,
        "y": np.ones((2, 4, 8), np.float32) * 0.2,
        "padding_mask": np.ones((2, 4, 8), np.int32),
    }
    results = []
    for current in (baseline, trainer):
        data_sharding = NamedSharding(current.mesh, P(None, BATCH_AXES, None))
        batch = jax.device_put(host, data_sharding)
        validate = jax.jit(
            partial(current.val_step, sharding=current.sharding_context, fsdp=current.spec.topology.shard.fsdp),
            in_shardings=(current.state_sharding, data_sharding),
        )
        compiled = validate.lower(current.state, batch).compile()
        if current is trainer and policy.fsdp:
            assert "all-gather" in compiled.as_text().lower()
        results.append(compiled(current.state, batch))
    assert_values(results[1], results[0])


def test_train_step_keeps_each_aux_emission_until_the_trainer_consumes_it(trainer_factory):
    class AuxiliaryModel(TinyModel):
        @nn.compact
        def __call__(self, x, y=None, padding_mask=None, deterministic=False):
            self.sow("aux", "tokens", x)
            self.sow("aux", "tokens", x + 1)
            self.sow("scalars", "first", x[0, 0])
            return super().__call__(x, y, padding_mask, deterministic)

    class AuxiliaryTrainer(BaseTrainer):
        @classmethod
        def train_step(cls, *args, **kwargs):
            state, loss, scalars, norm, aux = super().train_step(*args, **kwargs)
            first, second = aux["tokens"]
            scalars["total"] = first.sum() + second.sum()
            scalars["first_emission"] = first[0, 0, 0]
            return state, loss, scalars, norm, aux

    trainer = trainer_factory(
        ShardingPolicy(tp=2, fsdp=True), model=AuxiliaryModel(), kind=AuxiliaryTrainer
    )
    x = np.arange(96, dtype=np.float32).reshape(3, 4, 8)
    batch = {"x": x, "y": x, "padding_mask": np.ones_like(x, dtype=np.int32)}
    _, loss, scalars, _ = trainer._make_train_step()(
        trainer.state, batch, jax.random.PRNGKey(9), 3
    )
    np.testing.assert_allclose(scalars.pop("train/loss/main"), loss, rtol=1e-6)
    assert scalars == {
        "first": x[-1, 0, 0],
        "first_emission": x[0, 0, 0],
        "total": x.sum() + (x + 1).sum(),
    }


@pytest.mark.parametrize("microbatches", [1, 5, 512])
def test_validation_stacks_aux_and_saves_final_diagnostics(trainer_factory, microbatches):
    class DiagnosticModel(TinyModel):
        @nn.compact
        def __call__(self, x, y=None, padding_mask=None, deterministic=False):
            self.sow("scalars", "first", x[0, 0])
            self.sow("aux", "tokens", x)
            self.sow("intermediates", "tokens", x)
            self.sow("plots", "pairwise", x[0][:, None] * x[0][None, :])
            return super().__call__(x, y, padding_mask, deterministic)

    trainer = trainer_factory(ShardingPolicy(zero=False), model=DiagnosticModel())
    x = np.arange(microbatches * 32, dtype=np.float32).reshape(microbatches, 4, 8) / 64
    mask = np.ones_like(x, dtype=np.int32)
    mask[::2, :, 4:] = 0
    host = {"x": x, "y": np.full_like(x, 0.2), "padding_mask": mask}
    batch = jax.device_put(host, NamedSharding(trainer.mesh, P(None, BATCH_AXES, None)))
    validate = partial(trainer.val_step, sharding=trainer.sharding_context)
    loss_sum, count, scalars, meta = jax.jit(validate)(trainer.state, batch)
    assert scalars == {"first": x[-1, 0, 0]}
    assert set(meta) == {"intermediates", "plots", "aux"}
    np.testing.assert_array_equal(meta["intermediates"]["tokens"][0], x[-1])
    np.testing.assert_array_equal(meta["aux"]["tokens"][0], x)
    kernel = np.asarray(trainer.state.params["kernel"].value)
    bias = np.asarray(trainer.state.params["bias"])
    losses = np.square(x @ kernel + bias - host["y"]).mean(axis=(1, 2))
    counts = mask.sum(axis=(1, 2))
    np.testing.assert_allclose(loss_sum, (losses * counts).sum(), rtol=2e-5)
    assert int(count) == int(counts.sum())
    np.testing.assert_array_equal(meta["plots"]["pairwise"][0], x[-1, 0, :, None] * x[-1, 0, None, :])

    trainer.per_device_batch_size = 1
    trainer.local_replicas = jax.local_device_count()
    trainer.batch = Mock(return_value={k: v.reshape(-1, 8) for k, v in host.items()})
    trainer.log = Mock()
    trainer.artifact = Mock()
    trainer._make_valid_step()(trainer.state, step=7)
    trainer.log.assert_called_once_with(scalars)
    name, description, saved = trainer.artifact.call_args.args
    assert name == "validation" and description == {"step": 7}
    np.testing.assert_array_equal(saved["aux"]["tokens"][0], x)
    np.testing.assert_array_equal(saved["intermediates"]["tokens"][0], x[-1])

    graph = jax.make_jaxpr(validate)(trainer.state, batch).jaxpr
    scans = [eqn for eqn in graph.eqns if eqn.primitive.name == "scan"]
    assert scans
    assert all(
        variable.aval.shape != (microbatches, 8, 8)
        for scan in scans for variable in scan.outvars
    )


def test_compiled_steps_do_not_retain_trainer_and_donate_state(trainer_factory):
    import gc
    import weakref

    trainer = trainer_factory(ShardingPolicy(tp=2, fsdp=True))
    state = trainer.state
    context = trainer.sharding_context
    data_sharding = NamedSharding(trainer.mesh, P(None, BATCH_AXES, None))
    batch = jax.device_put(
        {
            "x": np.ones((1, 4, 8), np.float32),
            "y": np.zeros((1, 4, 8), np.float32),
            "padding_mask": np.ones((1, 4, 8), np.int32),
        },
        data_sharding,
    )
    key = jax.random.PRNGKey(9)
    assert trainer.train_step.__self__ is type(trainer)
    assert trainer.val_step.__self__ is type(trainer)
    train = trainer._make_train_step()
    validate = jax.jit(
        partial(trainer.val_step, sharding=context),
        in_shardings=(trainer.state_sharding, data_sharding),
    )
    train.lower(state, batch, key, 1).compile()
    expected = validate(state, batch)
    reference = weakref.ref(trainer)
    del trainer
    gc.collect()
    assert reference() is None
    assert_values(validate(state, batch), expected)
    parameter = state.params["kernel"].value
    updated, *_ = train(state, batch, key, 1)
    jax.block_until_ready(updated)
    assert parameter.is_deleted()
    assert not batch["x"].is_deleted()
    assert int(updated.step) == 1


def test_new_context_retraces_without_mutating_existing_step(trainer_factory):
    from dataclasses import FrozenInstanceError, replace

    trainer = trainer_factory(ShardingPolicy(tp=2))
    context = trainer.sharding_context
    with pytest.raises(FrozenInstanceError):
        context.parameter_fwdbwd_mapping = ()
    assert isinstance(context.parameter_storage_sharding, tuple)
    assert isinstance(context.parameter_update_sharding, tuple)
    assert all(
        isinstance(leaf, NamedSharding) for leaf in context.parameter_storage_sharding
    )
    assert hash(context)
    batch = jax.device_put(
        {
            "x": np.ones((1, 4, 8), np.float32),
            "y": np.zeros((1, 4, 8), np.float32),
            "padding_mask": np.ones((1, 4, 8), np.int32),
        },
        NamedSharding(trainer.mesh, P(None, BATCH_AXES, None)),
    )
    key = jax.random.PRNGKey(9)
    original = trainer._make_train_step()
    original_graph = str(jax.make_jaxpr(original)(trainer.state, batch, key, 1))
    assert "remat2" in original_graph
    trainer.sharding_context = replace(
        context,
        parameter_fwdbwd_mapping=tuple(
            (axis, None) for axis, _ in context.parameter_fwdbwd_mapping
        ),
    )
    replacement = trainer._make_train_step()
    replacement_graph = str(jax.make_jaxpr(replacement)(trainer.state, batch, key, 1))
    assert "remat2" in replacement_graph
    assert replacement_graph != original_graph
    assert str(jax.make_jaxpr(original)(trainer.state, batch, key, 1)) == original_graph


@pytest.mark.parametrize(
    "model_class",
    [
        getattr(models, name)
        for name in models.__all__
        if issubclass(getattr(models, name), models.GPT)
    ],
    ids=lambda cls: cls.__name__,
)
def test_gpt_subclasses_preserve_embedding_zero_rules(model_class):
    plan = model_class().sharding
    assert dict(plan.parameter_rules)[Axes.VOCAB.value] is None
    for name in (Axes.VOCAB.value, Axes.BLOCK_SIZE.value):
        assert nn.logical_to_mesh_axes((name,), rules=plan.update_rules) == P(BATCH_AXES)
    # Every TP dimension must also keep its optimizer-state partition.
    for axis, physical in plan.tp:
        if physical == Axis.SHARD:
            assert nn.logical_to_mesh_axes((axis,), rules=plan.update_rules) == P((Axis.SHARD, *BATCH_AXES))


@pytest.mark.parametrize(
    "policy",
    [
        ShardingPolicy(tp=2, zero=False),
        ShardingPolicy(),
        ShardingPolicy(fsdp=True),
        ShardingPolicy(tp=2, fsdp=True),
    ],
)
@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_gpt_embedding_storage_and_updates(trainer_factory, policy, activation_checkpointing):
    policy = policy.model_copy(update={"activation_checkpointing": activation_checkpointing})
    cfg = build(*models.GPT.gather())
    cfg.architecture.n_layers = 1
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 4
    cfg.architecture.vocab_size = 32
    cfg.architecture.block_size = 8
    cfg.architecture.pos_embed.type = "learned"
    cfg.architecture.dropout = 0.0
    cfg.architecture.dtype.activation = "float32"
    cfg.architecture.dtype.param = "float32"
    tokens = np.arange(32, dtype=np.int32).reshape(1, 4, 8)
    host = {"x": tokens, "y": (tokens + 1) % 32, "padding_mask": np.ones_like(tokens)}
    with configuration(cfg):
        baseline = trainer_factory(
            ShardingPolicy(zero=False), model=configure(models.GPT)
        )
        trainer = trainer_factory(policy, model=configure(models.GPT))
        for current in (baseline, trainer):
            step = current._make_train_step()
            batch = jax.device_put(
                host, NamedSharding(current.mesh, P(None, BATCH_AXES, None))
            )
            for _ in range(2):
                current.state, *_ = step(current.state, batch, jax.random.PRNGKey(4), 1)
        assert_values(trainer.state.params, baseline.state.params)
        assert_values(trainer.state.opt_state, baseline.state.opt_state)
        for name in ("wte", "wpe"):
            parameter = trainer.state.params[name].value
            assert parameter.sharding.spec == P(
                BATCH_AXES if policy.fsdp else None, None
            )
            moments = [
                leaf
                for path, leaf in jax.tree_util.tree_flatten_with_path(
                    trainer.state.opt_state
                )[0]
                if name in jax.tree_util.keystr(path)
            ]
            assert moments
            for moment in moments:
                assert moment.sharding.spec == P(
                    BATCH_AXES if policy.zero else None, None
                )


class UnitGradients(BaseTrainer):
    @classmethod
    def compute_gradients(cls, state, params, batch, key, accumulate_steps, **kwargs):
        grads = jax.tree.map(lambda p: jnp.ones_like(p) / accumulate_steps, params)
        return jnp.zeros([]), grads, {}


def test_compute_gradients_override_replaces_backprop(trainer_factory):
    trainer = trainer_factory(ShardingPolicy(zero=False), "sgd", kind=UnitGradients)
    before = jax.tree.map(np.asarray, trainer.state.params)
    host = {
        "x": np.arange(64, dtype=np.float32).reshape(2, 4, 8) / 64,
        "y": np.ones((2, 4, 8), dtype=np.float32) * 0.2,
        "padding_mask": np.ones((2, 4, 8), dtype=np.int32),
    }
    batch = jax.device_put(host, NamedSharding(trainer.mesh, P(None, BATCH_AXES, None)))
    step = trainer._make_train_step()
    trainer.state, *_ = step(trainer.state, batch, jax.random.PRNGKey(9), 2)
    # 2 micro-batches of 1/S unit grads sum to 1, so SGD moves each weight by -lr.
    assert_values(trainer.state.params, jax.tree.map(lambda p: p - 0.001, before))


def test_trainer_replicates_random_keys(tmp_path):
    """Initialize and sample dropout from identical keys on every replica."""
    from theseus.base import ExecutionSpec
    from tests.test_stack_e2e import TinyTrainer

    cfg = build(*TinyTrainer.config())
    cfg.training.batch_size = 4
    spec = ExecutionSpec.local(str(tmp_path), shard=ShardingPolicy(tp=2))
    with configuration(cfg):
        trainer = TinyTrainer(spec)
        try:
            keys = (trainer.key, trainer.init_key, trainer.dropout_key)
            expected = jax.random.split(jax.random.PRNGKey(0), 3)
            for key, reference in zip(keys, expected, strict=True):
                assert key.sharding.is_equivalent_to(NamedSharding(trainer.mesh, P()), 1)
                assert len(key.addressable_shards) == 4
                for shard in key.addressable_shards:
                    np.testing.assert_array_equal(shard.data, reference)
        finally:
            trainer.finish()


@pytest.mark.parametrize("ep", [1, 2, 4])
def test_expert_mesh_and_batch_rules(ep):
    mesh = Topology.new(SUPPORTED_CHIPS["cpu"], ShardingPolicy(ep=ep)).mesh
    assert mesh.axis_names == (Axis.DATA, Axis.EXPERT, Axis.SHARD)
    assert mesh.shape[Axis.EXPERT] == ep
    rules = model_axis_rules(models.GPT().sharding)
    assert nn.logical_to_mesh_axes((Axes.BATCH.value,), rules) == P((Axis.DATA, Axis.EXPERT))
    assert nn.logical_to_mesh_axes(
        (Axes.N_EXPERT.value, Axes.BATCH.value), rules
    ) == P(Axis.EXPERT, Axis.DATA)


def test_model_can_choose_different_expert_dimensions():
    plan = ShardingPlan(ep=[("local", Axis.EXPERT), ("shared", Axis.EXPERT)])
    for rules in (plan.parameter_rules, plan.update_rules):
        assert nn.logical_to_mesh_axes(("local",), rules) == P(Axis.EXPERT)
        assert nn.logical_to_mesh_axes(("shared",), rules) == P(Axis.EXPERT)
        assert nn.logical_to_mesh_axes(("local", "shared"), rules) == P(Axis.EXPERT, None)


def test_expert_group_must_divide_replicas():
    with pytest.raises(ValueError, match="ep=3 must divide replicas=2"):
        Topology.new(SUPPORTED_CHIPS["cpu"], ShardingPolicy(tp=2, ep=3))


@pytest.fixture
def expert_gpt():
    """Use the same single-block GPT and padded batch for both precision checks."""

    class ExpertBlock(Block):
        def setup_mlp(self):
            return configure(MoE)

    class ExpertGPT(models.GPT):
        def setup_blocks(self):
            return [configure(ExpertBlock)]

    cfg = build(*models.GPT.gather(), MoE)
    cfg.architecture.n_layers = 1
    cfg.architecture.n_embd = 16
    cfg.architecture.n_head = 4
    cfg.architecture.vocab_size = 32
    cfg.architecture.block_size = 8
    cfg.architecture.pos_embed.type = "learned"
    tokens = np.arange(32, dtype=np.int32).reshape(1, 4, 8)
    host = {"x": tokens, "y": (tokens + 1) % 32, "padding_mask": tokens > 1}
    return ExpertGPT, cfg, host


def test_expert_parallel_gpt_inspection(trainer_factory, expert_gpt):
    """Read a router's scores twice without leaking values from the training trace."""
    model, cfg, host = expert_gpt
    cfg.architecture.dtype.activation = "float32"

    def read_scores(layer, inputs):
        scores, _ = layer.route(inputs.x)
        return inputs.x, scores

    with configuration(cfg):
        trainer = trainer_factory(
            ShardingPolicy(ep=2, fsdp=True), model=configure(model)
        )
        inspect_router = AnalysisTrace(
            partial(trainer.trace, sharding=trainer.sharding_context),
            MoE,
            lambda paths: paths[0],
            read_scores,
        )
        batch = jax.tree.map(lambda x: x[0], trainer._to_global(host))
        kernel = trainer.state.params["blocks_0"]["mlp"]["router"]["kernel"]
        observed = []
        for tokens in (batch["x"], batch["y"]):
            x, scores = inspect_router(
                trainer.state, dict(batch, x=tokens), jax.random.key(4)
            )
            probabilities = jax.nn.softmax(x @ kernel.astype(x.dtype))
            expected, _ = jax.lax.top_k(probabilities, scores.shape[-1])
            np.testing.assert_allclose(scores, expected, rtol=1e-5)
            observed.append(scores)
        assert not np.array_equal(*observed)


@pytest.mark.parametrize("tp,fsdp", [(1, False), (1, True), (2, True)])
def test_expert_parallel_gpt_update(trainer_factory, expert_gpt, tp, fsdp):
    """Compare FP32 optimizer updates regardless of how XLA moves the rows."""
    model, cfg, host = expert_gpt
    cfg.architecture.dtype.activation = "float32"
    with configuration(cfg):
        reference = trainer_factory(ShardingPolicy(zero=False), model=configure(model))
        parallel = trainer_factory(
            ShardingPolicy(ep=2, tp=tp, fsdp=fsdp), model=configure(model)
        )
        results = []
        for trainer in (reference, parallel):
            batch = trainer._to_global(host)
            assert batch["x"].sharding.spec == P(None, BATCH_AXES, None)
            step = trainer._make_train_step()
            args = (trainer.state, batch, jax.random.key(4), 1)
            compiled = step.lower(*args).compile()
            trainer.state, loss, _, norm = compiled(*args)
            results.append((loss, norm, trainer.state.params, trainer.state.opt_state))
        assert_values(*results)
        params = parallel.state.params
        kernel = params["blocks_0"]["mlp"]["experts"]["c_fc"]["kernel"].value
        assert kernel.sharding.spec == P(
            Axis.EXPERT, None, (Axis.SHARD, Axis.DATA) if fsdp else Axis.SHARD
        )
        if fsdp:
            assert params["wte"].value.sharding.spec == P((Axis.DATA, Axis.EXPERT), None)


@pytest.mark.skipif(jax.default_backend() != "cpu", reason="Inspect CPU token transfers")
@pytest.mark.parametrize("tp,fsdp", [(1, False), (1, True), (2, True)])
@pytest.mark.parametrize("simulated_device", ["h100"], indirect=True)
def test_expert_parallel_gpt_dispatch(
    trainer_factory, expert_gpt, tp, fsdp, simulated_device
):
    """Check both fused BF16 projections inside GPT and compare every gradient."""
    model, cfg, host = expert_gpt
    # Fit a local projection tile even when two ranks split the hidden features.
    # Keep four features per attention head, as in the FP32 test.
    cfg.architecture.n_embd = 64
    cfg.architecture.intermediate_size = 128
    cfg.architecture.n_head = 16
    cfg.architecture.dtype.activation = "bfloat16"
    with configuration(cfg):
        results = []
        for ep in (1, 2):
            policy = ShardingPolicy(ep=ep, tp=tp, fsdp=fsdp)
            trainer = trainer_factory(policy, model=configure(model))
            # compute_gradients consumes a single microbatch. Compare before
            # Adam can amplify small differences in nearly zero gradients.
            batch = jax.tree.map(lambda x: x[0], trainer._to_global(host))
            compute = jax.jit(
                partial(
                    trainer.compute_gradients,
                    accumulate_steps=1,
                    sharding=trainer.sharding_context,
                )
            )
            args = (trainer.state, trainer.state.params, batch, jax.random.key(4))
            traced = compute.trace(*args)
            assert_expert_exchange(traced.jaxpr.jaxpr, cfg.architecture, ep, tp)
            loss, gradients, _ = traced.lower().compile()(*args)
            results.append((loss, gradients))
        assert_moe_close(*results)
