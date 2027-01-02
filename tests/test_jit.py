"""Check which configuration an already compiled Theseus function sees."""

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from theseus.config import build, configuration, current_config, patch
from theseus.jit import jit
from theseus.model.parameterization import (
    ActivationGroup,
    ParametrizationConfig,
    scale_activation,
)


def test_readout_follows_in_place_edits_and_reuses_previous_traces():
    traces = []

    @jit
    def readout(x):
        traces.append(x.shape)
        return scale_activation(x, ActivationGroup.READOUT)

    cfg = build(ParametrizationConfig)
    with configuration(cfg):
        scales = cfg.optimization.parameterization.activation_scale
        assert readout(8.0) == 8.0
        scales.readout = 0.25
        assert readout(8.0) == 2.0
        scales.readout = 1.0
        assert readout(8.0) == 8.0
    assert len(traces) == 2


def test_backbone_patch_and_stage_changes_retrace_the_same_function():
    traces = []

    @jit(static_argnames="offset")
    def depth(x, *, offset):
        cfg = current_config()
        n_layers = cfg.architecture.get("n_layers", 0) if cfg is not None else 0
        traces.append(n_layers)
        return x + n_layers + offset

    assert depth(1, offset=2) == 3
    cfg = OmegaConf.create({"architecture": {}, "training": {"tokens": 100}})
    with configuration(cfg):
        assert depth(1, offset=2) == 3
        with patch() as live:
            live.architecture.n_layers = 4
        assert depth(1, offset=2) == 7

    # Another stage changes only a field that the function never reads.
    other = cfg.copy()
    other.training.tokens = 200
    with configuration(other):
        assert depth(1, offset=2) == 7
    with configuration(cfg.copy()):
        assert depth(2, offset=2) == 8
    assert depth(2, offset=2) == 4
    assert traces == [0, 0, 4, 4]


def test_explicit_tracing_and_lowering_keep_output_sharding():
    sharding = jax.sharding.SingleDeviceSharding(jax.devices()[0])

    def repeat(x):
        return jnp.full((current_config().size,), x)

    compiled = jit(repeat, out_shardings=sharding)
    with configuration(OmegaConf.create({"size": 2})):
        assert compiled.eval_shape(1).sharding == sharding
        for size in (2, 4):
            current_config().size = size
            assert compiled.eval_shape(1).shape == (size,)
            assert compiled.trace(1).out_info.shape == (size,)
            assert compiled.lower(1).compile()(1).shape == (size,)


def test_gpt_training_only_traces_on_the_first_batch(tmp_path, monkeypatch):
    """Validation, logging and checkpointing must not retrace the training step."""
    from unittest.mock import MagicMock

    import numpy as np

    from theseus.base import ExecutionSpec
    from theseus.experiments.models.gpt import PretrainGPT

    monkeypatch.setattr("theseus.training.base.Strategy", MagicMock())
    monkeypatch.setattr("theseus.training.base.Profiler", MagicMock())
    cfg = build(*PretrainGPT.config())
    cfg.architecture.update(
        n_embd=8, n_head=2, n_layers=1, block_size=4, vocab_size=32,
    )
    cfg.training.update(
        batch_size=4, per_device_batch_size=1, tokens=96,
        validation_steps=4, analyze=False, evaluate=False,
    )
    cfg.logging.update(remote=False, report_interval=1, validation_interval=3)
    batches = 0
    traced_batches = []

    class Trainer(PretrainGPT):
        def batch(self, slice="train"):
            nonlocal batches
            if slice == "train":
                batches += 1
            x = np.full((4, 4), batches, dtype=np.int32)
            return {"x": x, "y": x + 1, "padding_mask": np.ones_like(x, dtype=bool)}

        @classmethod
        def train_step(cls, *args, **kwargs):
            traced_batches.append(batches)
            return super().train_step(*args, **kwargs)

    with configuration(cfg):
        trainer = Trainer(ExecutionSpec.local(str(tmp_path), name="jit"))
        try:
            trainer.setup()
            trainer.run()
            assert int(trainer.state.step) == batches == 6
            # The first batch can trace twice to select layouts and then execute.
            assert set(traced_batches) == {1}
        finally:
            trainer.finish()
