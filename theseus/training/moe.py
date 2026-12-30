"""Balance experts once per optimizer step.

Suppose two experts start with zero selection bias. The first microbatch
sends four tokens to expert 0 and none to expert 1. The second sends two
tokens to expert 1 and none to expert 0. The full step has counts [4, 2].
To encourage a more even split next time, the trainer lowers expert 0's
bias and raises expert 1's bias.

The training loop supplies the configured rate. To run one step directly,
pass it with the other settings. With the default rate, a layer named
`mlp` gets these new biases.

    state, loss, scalars, norm, aux = trainer.train_step(
        state, batch, key, accumulate_steps=2, sharding=sharding,
        selection_bias_update_rate=trainer.args.selection_bias_update_rate,
    )
    state.params["mlp"]["selection_bias"]  # [-0.001, 0.001]
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import math
from typing import Any, TypeVar, cast

from flax import core
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp

from theseus.base import PyTree
from theseus.base.axis import ParameterShardingContext
from theseus.config import field
from theseus.training.base import BaseTrainer, BaseTrainerConfig, M


@dataclass
class LoadBalancingTrainerConfig(BaseTrainerConfig):
    """Set how much to adjust each expert's selection bias after a step.

    Attributes:
        selection_bias_update_rate: Amount to add to an underused expert's
            bias or subtract from an overused expert's bias. Zero freezes it.
    """

    selection_bias_update_rate: float = field(
        "architecture/moe/selection_bias_update_rate", default=1e-3
    )

    def __post_init__(self) -> None:
        """Reject a step size that would move a bias in the wrong direction."""
        if not 0 <= self.selection_bias_update_rate < math.inf:
            raise ValueError(
                "selection_bias_update_rate must be finite and nonnegative"
            )


C = TypeVar("C", bound=LoadBalancingTrainerConfig)


class LoadBalancingTrainer(BaseTrainer[C, M]):
    """Update each router's selection bias using the load over the whole step.

    Give the layer a `selection_bias` parameter with one value per expert.
    Stop its gradient before using it to choose experts. The dropless MoE
    already reports `expert_counts` in `aux` for each training call. The
    trainer updates a bias only when the same layer reports those counts.

    Every call to a shared layer contributes to its total. An expert with
    exactly the average load keeps its previous bias. With 22 assignments
    across seven experts the average lies between three and four, so three
    assignments raise an expert's bias and four lower it. The trainer uses
    the same `architecture.moe.selection_bias_update_rate` for every layer.

    If your trainer needs more settings, extend `LoadBalancingTrainerConfig`
    and set `CONFIG` to your subclass.

    The total number of assignments to a layer in one step must fit in
    a signed 32-bit integer. Larger totals can overflow the count and
    leave the update undefined.

    Bias arithmetic uses float32. The configured parameter dtype determines
    the stored precision, so a small correction can round away. During the
    forward pass the activation dtype can also affect which experts win.
    """

    CONFIG = cast(type[C], LoadBalancingTrainerConfig)

    def _make_train_step(
        self,
        batch: PyTree[jax.Array] | None = None,
        **kwargs: Any,
    ) -> Callable[..., tuple[TrainState, jax.Array, dict[str, jax.Array], jax.Array]]:
        """Bind the rate before tracing so the compiled step can release the trainer."""
        return super()._make_train_step(
            batch,
            selection_bias_update_rate=self.args.selection_bias_update_rate,
            **kwargs,
        )

    # _make_train_step supplies this trainer's extra required keyword.
    @classmethod
    def train_step(  # type: ignore[override]
        cls,
        state: TrainState,
        batch: PyTree[jax.Array],
        key: jax.Array,
        accumulate_steps: int,
        *,
        sharding: ParameterShardingContext,
        selection_bias_update_rate: float,
        dtype: str = "float32",
        fsdp: bool = False,
        activation_checkpointing: bool = False,
    ) -> tuple[TrainState, jax.Array, dict[str, jax.Array], jax.Array, dict[str, Any]]:
        """Train on all microbatches, then set the biases for the next step.

        Args:
            state: Parameters and optimizer state before this step.
            batch: Training arrays with a leading microbatch axis.
            key: Random key for the forward passes.
            accumulate_steps: Number of microbatches in the step.
            sharding: Mesh and parameter placement rules.
            selection_bias_update_rate: Amount to raise or lower a bias.
            dtype: Precision used to read parameters during training.
            fsdp: True limits how long gathered parameters stay in memory.
            activation_checkpointing: True allows recomputing activations.

        Returns:
            Updated state, loss, scalar metrics, gradient norm and the original
            auxiliary data. Each expert count array has shape
            `[microbatches, experts]`, with a separate array for each call.

        Raises:
            ValueError: A layer's expert counts and bias have different shapes.
        """
        updated, loss, scalars, norm, aux = super().train_step(
            state,
            batch,
            key,
            accumulate_steps,
            sharding=sharding,
            dtype=dtype,
            fsdp=fsdp,
            activation_checkpointing=activation_checkpointing,
        )
        params = cls._update_selection_bias(
            state.params, updated.params, aux, selection_bias_update_rate
        )
        return updated.replace(params=params), loss, scalars, norm, aux

    @classmethod
    def _update_selection_bias(
        cls, before: Any, after: Any, reports: Mapping[str, Any], rate: float
    ) -> Any:
        """Follow the same layer names through the parameters and the reports."""
        changes = {}
        for name, child in reports.items():
            if isinstance(child, Mapping) and isinstance(before.get(name), Mapping):
                changes[name] = cls._update_selection_bias(
                    before[name], after[name], child, rate
                )

        if "selection_bias" in before and "expert_counts" in reports:
            bias = before["selection_bias"]
            calls = reports["expert_counts"]
            if (
                bias.ndim != 1
                or not calls
                or any(call.ndim != 2 or call.shape[1:] != bias.shape for call in calls)
            ):
                raise ValueError(
                    "Expected one expert_counts entry per selection_bias value"
                )

            # Compare with the exact average. A floating-point mean can
            # round up and change a bias even on a perfectly balanced step.
            counts = sum(call.sum(axis=0) for call in calls)
            per_expert, remainder = jnp.divmod(counts.sum(), counts.size)
            below = counts < per_expert + (remainder > 0)
            above = counts > per_expert
            direction = below.astype(jnp.float32) - above

            # Start from the previous bias so weight decay cannot change it.
            new_bias = bias.astype(jnp.float32) + jnp.float32(rate) * direction
            changes["selection_bias"] = new_bias.astype(bias.dtype)

        return core.copy(after, changes) if changes else after
