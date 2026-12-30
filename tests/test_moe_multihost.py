"""Run a 128-expert layer across two processes connected over loopback.

Each process acts as one host with four CPU devices. Each device owns 16
experts. Both hosts participate in routing and in the backward pass.
"""

from copy import deepcopy
from functools import partial
import multiprocessing
import socket
import time

import flax.linen as nn
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jaxlib import _jax
import numpy as np

HOSTS = 2
DEVICES_PER_HOST = 4


def test_multihost_experts(monkeypatch):
    """Compare outputs, token gradients and parameter gradients on both hosts."""
    # Give each host its own JAX runtime and its own local devices.
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")
    monkeypatch.setenv("JAX_NUM_CPU_DEVICES", str(DEVICES_PER_HOST))
    monkeypatch.delenv("THESEUS_PURE_JAX", raising=False)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{listener.getsockname()[1]}"

    context = multiprocessing.get_context("spawn")
    workers = []
    try:
        for rank in range(HOSTS):
            worker = context.Process(target=_check_host, args=(address, rank))
            worker.start()
            workers.append(worker)
        deadline = time.monotonic() + 90
        for worker in workers:
            worker.join(timeout=max(0, deadline - time.monotonic()))
            assert worker.exitcode == 0, (worker.name, worker.exitcode)
    finally:
        # A failed collective on one host must not leave its peer waiting.
        for worker in workers:
            if worker.is_alive():
                worker.kill()
            worker.join()


def _check_host(address, rank):
    # Bind the data connection to loopback too. A laptop's hostname may
    # resolve to an interface that isn't available to the other process.
    _jax.make_gloo_tcp_collectives = partial(
        _jax.make_gloo_tcp_collectives, hostname="127.0.0.1"
    )
    jax.distributed.initialize(
        coordinator_address=address,
        coordinator_bind_address=address,
        num_processes=HOSTS,
        process_id=rank,
        local_device_ids=range(DEVICES_PER_HOST),
        initialization_timeout=30,
        shutdown_timeout_seconds=15,
    )
    try:
        # Import the test utilities after initialization. Their pytest markers
        # query the number of devices, which starts the JAX backend.
        from tests.test_moe_kernels import (
            assert_local_projections, assert_moe_close, evaluate_moe, inputs,
        )
        from theseus.base.chip import SUPPORTED_CHIPS
        from theseus.config import build, configuration, configure
        from theseus.model.axes import Axes
        from theseus.model.flextape import slap, trace
        from theseus.model.moe import MoE
        from theseus.model.moe.kernels import PermuteProject, ProjectCombine, RaggedDot
        from theseus.model.moe.ragged_vmap import ragged_vmap
        from theseus.model.utils import base

        # Interpret the projection kernels and exchange real arrays between hosts.
        assert jax.process_count() == HOSTS
        assert jax.process_index() == rank
        assert jax.local_device_count() == DEVICES_PER_HOST
        base.current_chip = lambda: SUPPORTED_CHIPS["h100"]
        for kernel in (RaggedDot, PermuteProject, ProjectCombine):
            kernel.__call__ = partial(kernel.__call__, kernel(interpret=True))

        #### routing ####

        config = build(*MoE.gather())
        config.architecture.n_embd = config.architecture.intermediate_size = 128
        config.architecture.dtype.activation = "bfloat16"
        config.architecture.dtype.param = "bfloat16"
        config.architecture.moe.n_experts = 128
        config.architecture.moe.n_experts_per_token = 2
        with configuration(config):
            x, dy = inputs((8, 64, 128), (8, 64, 128))
            params = configure(MoE).init(jax.random.key(11), x, True)

            # An identity router reads one logit per feature. Each token picks
            # one expert on each host, except the first device's tokens, which
            # pick two neighboring experts on the remote host.
            router = jnp.eye(128, dtype=x.dtype)
            params["params"]["router"]["kernel"] = router
            first_host, second_host = jnp.split(router, HOSTS)
            choices = jnp.broadcast_to(first_host + second_host, x.shape)
            remote_pair = second_host + jnp.roll(second_host, 1, axis=0)
            choices = choices.at[0].set(remote_pair)
            # Inputs lie in [-2, 2]. Adding 8 guarantees both choices win.
            spread = x + 8 * choices
            # Experts 126 and 127 both live on the last device of host 1.
            concentrated = x + 8 * (router[-2] + router[-1])

            def call(p, x, keep):
                return configure(MoE).apply(p, x, deterministic=True, padding_mask=keep)

            #### shard placement ####

            def place(array, layout):
                return jax.make_array_from_callback(
                    array.shape, layout, lambda index: np.asarray(array)[index]
                )

            mesh = Mesh(np.array(jax.devices()), ("ep",))
            rules = ((Axes.BATCH.value, "ep"), (Axes.N_EXPERT.value, "ep"))
            rows = NamedSharding(mesh, P("ep"))

            #### counts split across hosts outside jit ####

            # One group per example keeps a prefix of ones. Its derivative
            # keeps the same prefix. Neither host can read all the lengths.
            lengths = np.arange(mesh.size, dtype=np.int32)[:, None]
            counts = place(lengths, rows)
            assert not counts.is_fully_addressable
            ones = place(np.ones((mesh.size, mesh.size), np.float32), rows)
            with jax.set_mesh(mesh):
                keep_prefix = ragged_vmap(lambda token: token, counts)
                kept, backward = jax.vjp(keep_prefix, ones)
                dx, = backward(ones)
            expected = np.arange(mesh.size) < lengths
            for result in (kept, dx):
                for shard in result.addressable_shards:
                    np.testing.assert_array_equal(shard.data, expected[shard.index])

            #### expert placement ####

            weights = nn.logical_to_mesh_sharding(
                nn.get_partition_spec(params), mesh, rules=rules
            )
            param_layouts = jax.tree.broadcast(weights, params)
            sharded_params = jax.tree.map(place, params, param_layouts)
            sharded_dy = place(dy, rows)
            experts_per_device = config.architecture.moe.n_experts // mesh.size
            for layer in sharded_params["params"]["experts"].values():
                kernel, = jax.tree.leaves(layer["kernel"])
                assert kernel.addressable_data(0).shape[0] == experts_per_device

            #### forward and backward ####

            # The sum of 256 bias gradients in BF16 depends on the order
            # of addition. Run the unsharded layer in FP32 with the same
            # initial weights as the distributed BF16 layer.
            reference_config = deepcopy(config)
            reference_config.architecture.dtype.activation = "float32"
            reference_config.architecture.dtype.param = "float32"
            reference_params = jax.tree.map(jnp.float32, params)
            reference_dy = dy.astype(jnp.float32)
            reference = jax.jit(partial(evaluate_moe, call))
            distributed = jax.jit(
                partial(evaluate_moe, slap(call)),
                out_shardings=(rows, (weights, rows)),
            )

            # Even with no input of its own, host 1 must serve host 0.
            # In the concentrated batch one device handles all 512 choices.
            host_zero_only = [64, 64, 64, 64, 0, 0, 0, 0]
            for tokens, lengths in (
                (spread, [64, 37, 5, 1, 0, 64, 52, 3]),
                (spread, host_zero_only),
                (concentrated, host_zero_only),
                (spread, [0] * 8),
            ):
                keep = jnp.arange(64) < jnp.array(lengths).reshape(8, 1)
                with configuration(reference_config):
                    expected = reference(
                        reference_params, tokens.astype(jnp.float32), reference_dy, keep
                    )
                with jax.set_mesh(mesh), nn.logical_axis_rules(rules):
                    sharded_x = place(tokens, rows)
                    mask = place(keep, rows)
                    graph, _ = trace(call, sharded_params, sharded_x, mask)
                    assert_local_projections(graph)
                    actual = distributed(sharded_params, sharded_x, sharded_dy, mask)

                # Compare the four shards that this host can read.
                for full, result in zip(
                    jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True
                ):
                    assert len(result.addressable_shards) == DEVICES_PER_HOST
                    for shard in result.addressable_shards:
                        assert_moe_close(np.asarray(full)[shard.index], shard.data)
    finally:
        jax.distributed.shutdown()
