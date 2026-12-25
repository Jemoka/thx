from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from typing import Optional

import jax
import jax.numpy as jnp
from loguru import logger

from theseus.base.chip import Chip, SUPPORTED_CHIPS
from theseus.base.hardware import match


####### chip #######


@cache
def _local_device() -> jax.Device:
    return jax.devices()[0]


@cache
def _device_chip(platform: str, kind: str) -> Chip | None:
    if platform == "cpu":
        return SUPPORTED_CHIPS["cpu"]
    if platform == "gpu":
        return match(kind)
    if platform == "tpu":
        for key, candidate in SUPPORTED_CHIPS.items():
            if key.startswith("tpu-") and kind.lower() in (
                key,
                key.replace("-", " "),
                candidate.display_name.lower(),
            ):
                return candidate
    return None


def current_chip() -> Chip | None:
    """Identify the target device, including during compilation.

    Returns:
        The chip for the active mesh or default device.
        Unknown devices return None.
    """
    device = jax.sharding.get_abstract_mesh().abstract_device
    if device is None:
        device = jax.default_device.value or _local_device()
    return _device_chip(device.platform, device.device_kind)


def using_chip(*chips: Chip | str) -> bool:
    """Check whether a kernel can target the current chip.

    Args:
        *chips: Theseus chip objects or names such as "h100".

    Returns:
        True if any listed chip matches the current target.
    """
    target = current_chip()
    return target is not None and any(
        target == (SUPPORTED_CHIPS.get(c) if isinstance(c, str) else c) for c in chips
    )


@contextmanager
def chip(*chips: Chip | str) -> Iterator[None]:
    """Require a supported chip before running an operation.

    Args:
        *chips: Theseus chip objects or names such as "h100".

    Yields:
        Control to the guarded code on a matching chip.

    Raises:
        RuntimeError: The current chip is absent from the list.
    """
    if not using_chip(*chips):
        names = ", ".join(c if isinstance(c, str) else c.name for c in chips)
        raise RuntimeError(f"Requires one of {names}")
    yield


####### diagnostic utilities #######


@cache
def can_log_cache_overflow() -> bool:
    """Check whether JAX can deliver a cache warning from compiled code.

    Returns:
        False when the process explicitly disabled the CPU backend.
        JAX needs that backend even for callbacks without arguments.
    """
    platforms = jax.config.values["jax_platforms"]
    if not platforms or "cpu" in platforms.split(","):
        return True
    logger.warning(
        "ATTENTION | JAX_PLATFORMS={} disables KV cache overflow warnings. "
        "Invalid writes still leave the cache unchanged. Include cpu in "
        "JAX_PLATFORMS for warnings or request the cache_overflow collection.",
        platforms,
    )
    return False


def mean_nonpadding(values: jax.Array, padding_mask: Optional[jax.Array]) -> jax.Array:
    """Average one scalar per token, excluding padded positions."""
    if padding_mask is None:
        return jnp.mean(values)
    mask = padding_mask.astype(values.dtype)
    return jnp.sum(values * mask) / jnp.maximum(jnp.sum(mask), 1)


def state_cosine(left: jax.Array, right: jax.Array) -> jax.Array:
    """Compute per-token cosine similarity between two residual states."""
    left_f32 = left.astype(jnp.float32)
    right_f32 = right.astype(jnp.float32)
    left_rms = jnp.sqrt(jnp.mean(left_f32**2, axis=-1))
    right_rms = jnp.sqrt(jnp.mean(right_f32**2, axis=-1))
    return jnp.mean(left_f32 * right_f32, axis=-1) / jnp.maximum(
        left_rms * right_rms, 1e-8
    )


####### end diagnostic utilities #######
