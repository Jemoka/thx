"""Masked diffusion training masks at rate t and is always bidirectional; sampling unmasks by confidence."""

import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from omegaconf import OmegaConf

from theseus.base import ExecutionSpec
from theseus.config import build, configuration, configure, current_config
from theseus.data.datasets import DatasetComponent
from theseus.experiments.benchmark import EvaluateMaskedDiffusion
from theseus.inference.diffusion import MaskedDiffusionEvaluator
from theseus.model.loss import cross_entropy
from theseus.model.models import GPT, Bert
from theseus.training.diffusion import MaskedDiffusionTrainer, MaskedDiffusionTrainState
from theseus.training.flywheel.strategy import Sampling
from tests.test_bidirectional_attention import tiny_config


TOKENS = jax.random.randint(jax.random.key(0), (16, 8), 0, 127)


def run_forward():
    """Return forward(tokens, key, deterministic) over a tiny bidirectional Bert."""
    cfg = tiny_config(Bert, True)
    with configuration(cfg):
        net = configure(Bert)
        params = net.init(jax.random.key(1), TOKENS, deterministic=True)['params']
    state = MaskedDiffusionTrainState.create(
        apply_fn=net.apply, params=params, tx=optax.sgd(0.0), mask_token_id=jnp.asarray(127, jnp.int32)
    )

    def forward(tokens, key=None, deterministic=False):
        batch = {'x': tokens, 'y': tokens, 'padding_mask': jnp.ones_like(tokens, dtype=jnp.bool_)}
        with configuration(cfg):
            _, loss, meta = MaskedDiffusionTrainer.forward(state, params, batch, key=key, deterministic=deterministic)
        return float(loss), meta

    return forward


def test_masks_follow_noise_level():
    loss, meta = run_forward()(TOKENS, jax.random.key(2))
    assert np.isfinite(loss)
    # Each token is masked with probability t, so the mask rate tracks mean t.
    assert abs(float(meta['masked_diffusion/mask_rate']) - float(meta['masked_diffusion/noise_mean'])) < 0.15


def test_validation_masks_repeat_per_batch():
    forward = run_forward()
    loss, meta = forward(TOKENS, deterministic=True)
    assert forward(TOKENS, deterministic=True)[0] == loss
    _, other = forward((TOKENS + 1) % 127, deterministic=True)
    assert float(other['masked_diffusion/noise_mean']) != float(meta['masked_diffusion/noise_mean'])


def _bert_loss(*args):
    """Evaluate the masked diffusion objective with a small BERT model."""
    cfg = tiny_config(Bert, True)
    with configuration(cfg):
        net = configure(Bert)
        variables = net.init(jax.random.key(1), TOKENS, deterministic=True)
        return float(net.apply(variables, *args, method='loss'))


def test_loss_weights_masked_positions_by_inverse_noise_over_real_tokens():
    # Uniform logits over 128 IDs put log(128) on every position.
    logits = jnp.zeros((2, 4, 128))
    targets = jnp.asarray([[5, -1, -1, -1], [6, 7, -1, -1]])  # -1 is unmasked or padding.
    t = jnp.asarray([[0.25], [0.5]])
    real = jnp.asarray([[True] * 4, [True, True, True, False]])
    # (1 / 0.25 + 2 / 0.5) masked-position weights over 7 real tokens.
    assert _bert_loss(logits, targets, t, real) == pytest.approx(np.log(128) * 8 / 7, rel=1e-6)


def test_loss_without_noise_is_the_next_token_loss():
    logits = jax.random.normal(jax.random.key(3), (2, 4, 128))
    targets = jax.random.randint(jax.random.key(4), (2, 4), 0, 128)
    assert _bert_loss(logits, targets) == pytest.approx(float(cross_entropy(logits, targets)), rel=1e-6)


def stub_evaluator():
    """Evaluator over a stub model: mask ID 7, more confident at later positions,
    and predicting how many tokens are already unmasked, so outputs reveal order."""
    evaluator = object.__new__(MaskedDiffusionEvaluator)
    evaluator.model = SimpleNamespace(vocab_size=8)

    def forward(state, params, batch, **kwargs):
        tokens, _, _ = batch
        unmasked = jnp.sum(tokens != 7, axis=-1)
        confidence = jnp.arange(1, tokens.shape[1] + 1, dtype=jnp.float32)
        logits = jax.nn.one_hot(unmasked % 7, 8)[:, None, :] * confidence[None, :, None]
        return logits.at[..., 7].set(100.0), None, {}  # The mask logit would win unblocked.

    evaluator.forward = forward
    return evaluator


def test_sampling_unmasks_most_confident_first_and_never_emits_mask():
    generated = stub_evaluator()._generate(
        SimpleNamespace(params={}), jax.random.key(0),
        jnp.asarray([[1, 2]]), jnp.asarray([[True, True]]),
        num_tokens=5, temperature=0.0, top_p=1.0,
    )
    # Later positions are more confident, so they fill right to left with counts 2, 3, 4.
    assert generated.tolist() == [[1, 2, 4, 3, 2]]


def test_sampling_refuses_top_p():
    with pytest.raises(ValueError, match='top_p'):
        stub_evaluator()._generate(
            SimpleNamespace(params={}), jax.random.key(0),
            jnp.asarray([[1]]), jnp.asarray([[True]]),
            num_tokens=3, temperature=1.0, top_p=0.9,
        )


@pytest.fixture(scope='module')
def root(tmp_path_factory):
    """One store root per module: the embedded store opens a single path per process."""
    return tmp_path_factory.mktemp('root')


def test_evaluate_job_is_bidirectional(root):
    cfg = build(*EvaluateMaskedDiffusion.config())
    with configuration(cfg):
        evaluator = EvaluateMaskedDiffusion(ExecutionSpec.local(str(root)))
        assert current_config().architecture.bidirectional
    evaluator.finish()  # Release the store for the trainer tests.


class LocalData(DatasetComponent):
    DATASET_KEY = 'fixture'


def test_trainer_refuses_models_without_the_diffusion_loss(root):
    class Trainer(MaskedDiffusionTrainer):
        MODEL = GPT

    with pytest.raises(TypeError, match='Bert'):
        Trainer(ExecutionSpec.local(str(root)))


@pytest.mark.parametrize('vocab_size,refusal', [
    (127, 'vocab_size'),  # The character tokenizer already uses IDs up to 126.
    (128, None),
])
def test_trainer_is_bidirectional_and_refuses_vocab_collisions(root, vocab_size, refusal):
    class Trainer(MaskedDiffusionTrainer):
        MODEL = Bert
        DATASET = [Sampling(LocalData, 1, 'padded')]
        EVALUATION = []

    data = root / 'data' / 'fixture'
    data.mkdir(parents=True, exist_ok=True)
    tokens = np.tile(np.arange(8, dtype=np.uint32), (8, 1))
    for split in ('train', 'val'):
        tokens.tofile(data / f'{split}.bin')
        np.ones_like(tokens, dtype=np.bool_).tofile(data / f'{split}.bin.mask')
    (data / 'shape.json').write_text(json.dumps({'train': [8, 8], 'val': [8, 8]}))
    tiny = tiny_config(Bert, False).architecture  # The trainer turns it on.
    cfg = OmegaConf.merge(build(*Trainer.config()), {
        'architecture': {
            **OmegaConf.to_container(tiny),
            'vocab_size': vocab_size,
            'dtype': {'param': 'float32', 'activation': 'float32'},
        },
        'training': {'batch_size': 1, 'per_device_batch_size': 1, 'validation_steps': 1},
        'data': {'suffix': ''},
        'tokenizer': {'backend': 'trivial_character'},
    })
    with configuration(cfg):
        if refusal is not None:
            with pytest.raises(ValueError, match=refusal):
                Trainer(ExecutionSpec.local(str(root)))
            return
        trainer = Trainer(ExecutionSpec.local(str(root)))
        trainer.setup()
        assert current_config().architecture.bidirectional
    assert isinstance(trainer.state, MaskedDiffusionTrainState)
    assert int(trainer.state.mask_token_id) == 127
    assert isinstance(trainer.inference, MaskedDiffusionEvaluator)
