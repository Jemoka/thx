from types import SimpleNamespace

import flax
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from theseus.base import Axis, ShardingPlan, ShardingPolicy
from theseus.inference.base import InferenceJob


@flax.struct.dataclass
class DummyState:
    params: jax.Array


class EOSRegressionInference(InferenceJob[object, object]):
    MODEL = object

    @staticmethod
    def forward(
        state,
        params,
        batch,
        key=None,
        deterministic=False,
        mutable=None,
        extra_variables=None,
        cache_max_len=None,
    ):
        del state, params, key, deterministic, extra_variables, cache_max_len
        x_batch, _, _ = batch
        vocab_size = 16

        if x_batch.shape[1] > 1:
            next_token = jnp.full((x_batch.shape[0],), 9, dtype=jnp.int32)
        else:
            last_token = x_batch[:, 0]
            next_token = jnp.where(
                last_token == 9,
                7,
                jnp.where(last_token == 7, 8, 6),
            ).astype(jnp.int32)

        logits = jax.nn.one_hot(next_token, vocab_size, dtype=jnp.float32)[:, None, :]
        logits = jnp.broadcast_to(
            logits, (x_batch.shape[0], x_batch.shape[1], vocab_size)
        )

        if mutable is not None:
            return (logits, None, {}), {}
        return logits, None, {}


def build_inference(batch_size: int = 1) -> EOSRegressionInference:
    inference = object.__new__(EOSRegressionInference)
    inference._trainer = None
    inference.replicas = 1
    inference.local_replicas = 1
    inference.per_device_batch_size = batch_size
    inference.block_size = 8
    inference.model = SimpleNamespace(sharding=ShardingPlan())
    inference.spec = SimpleNamespace(topology=SimpleNamespace(shard=ShardingPolicy()))
    inference.mesh = Mesh(
        np.array(jax.devices()[:1]).reshape((1, 1)), (Axis.BATCH, Axis.SHARD)
    )
    scalar_sharding = NamedSharding(inference.mesh, P())
    inference.state_sharding = DummyState(params=scalar_sharding)
    inference.state = DummyState(
        params=jax.device_put(jnp.array(0, dtype=jnp.int32), scalar_sharding)
    )
    inference.key = jax.random.PRNGKey(0)
    return inference


def test_autoregress_does_not_force_eos_after_first_eos():
    inference = build_inference()
    input_ids = jnp.array([[1, 2, 3]], dtype=jnp.int32)
    input_mask = jnp.array([[True, True, True]], dtype=jnp.bool_)

    result = inference._generate(
        inference.state,
        jax.random.PRNGKey(0),
        input_ids,
        input_mask,
        num_tokens=6,
        temperature=0.0,
        top_p=1.0,
        eos_token=9,
    )

    assert result.tolist()[0] == [1, 2, 3, 9, 7, 8]


def test_sampled_rollout_is_independent_of_chunk_size():
    kwargs = dict(
        inputs=[[1, 2]] * 7, max_prompt_length=2, max_new_tokens=3,
        temperature=1.0, return_type="output_indices",
    )
    full = build_inference().rollout(chunk_size=7, **kwargs)
    chunked = build_inference().rollout(chunk_size=3, **kwargs)
    assert len({tuple(row) for row in full}) > 1
    assert chunked == full
