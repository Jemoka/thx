from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import pytest

from theseus.training.base import BaseTrainer
from theseus.training.contrastive import ContrastiveTrainer
from theseus.training.utils import scalar_metadata


class RecordingApply:
    def __init__(self) -> None:
        self.mutable_calls: list[Any] = []

    def __call__(
        self,
        variables: dict[str, Any],
        x: jnp.ndarray,
        targets: jnp.ndarray,
        *,
        mutable: Any = None,
        **kwargs: Any,
    ) -> Any:
        del variables, targets, kwargs
        self.mutable_calls.append(mutable)
        logits = jnp.zeros((*x.shape, 4), dtype=jnp.float32)
        output = (logits, jnp.array(0.5))
        if mutable is None:
            return output
        return output, {
            "scalars": {"model/value": (jnp.array(1.0), jnp.array(2.0))},
            "aux": {"features": (jnp.array(3.0),)},
            "intermediates": {"hidden": (jnp.array(5.0),)},
            "plots": {"weights": (jnp.array(4.0),)},
        }


def test_scalar_metadata_flattens_scopes_and_keeps_last_emission() -> None:
    metadata = scalar_metadata(
        {
            "loss/root": (jnp.array(1.0),),
            "block": {"loss/aux": (jnp.array(2.0), jnp.array(3.0))},
        }
    )

    assert metadata == {
        "loss/root": jnp.array(1.0),
        "block/loss/aux": jnp.array(3.0),
    }


def test_scalar_metadata_rejects_non_scalar_values() -> None:
    with pytest.raises(ValueError, match="must be rank zero"):
        scalar_metadata({"bad": (jnp.ones((2,)),)})


def test_scalar_metadata_rejects_reserved_and_ambiguous_names() -> None:
    for name in ("aux", "intermediates", "plots"):
        with pytest.raises(ValueError, match="is reserved"):
            scalar_metadata({name: (jnp.array(1.0),)})

    with pytest.raises(ValueError, match="is ambiguous"):
        scalar_metadata(
            {
                "block/loss": (jnp.array(1.0),),
                "block": {"loss": (jnp.array(2.0),)},
            }
        )


def test_base_forward_returns_flat_scalar_metadata() -> None:
    apply = RecordingApply()
    state: Any = SimpleNamespace(apply_fn=apply)
    batch: Any = {
        "x": jnp.ones((1, 2), dtype=jnp.int32),
        "y": jnp.ones((1, 2), dtype=jnp.int32),
        "padding_mask": jnp.ones((1, 2), dtype=jnp.bool_),
    }

    _, _, meta = BaseTrainer.forward(state, {}, batch)

    assert apply.mutable_calls == [["scalars", "aux"]]
    assert meta == {
        "model/value": jnp.array(2.0),
        "aux": {"features": (jnp.array(3.0),)},
    }

    _, _, meta = BaseTrainer.forward(state, {}, batch, intermediates=True)
    assert apply.mutable_calls[-1] == ["scalars", "aux", "intermediates", "plots"]
    assert meta["intermediates"] == {"hidden": (jnp.array(5.0),)}
    assert meta["plots"] == {"weights": (jnp.array(4.0),)}


def test_contrastive_keeps_both_policy_outputs_separate_from_reference() -> None:
    apply = RecordingApply()
    state = SimpleNamespace(apply_fn=apply, base={}, beta=0.1, label_smooth=0.0)
    tokens = jnp.ones((1, 3), dtype=jnp.int32)
    mask = jnp.ones_like(tokens, dtype=jnp.bool_)
    batch = {"pos": tokens, "neg": tokens, "padding_mask_pos": mask, "padding_mask_neg": mask}

    _, _, meta = ContrastiveTrainer.forward(state, {}, batch, intermediates=True)

    assert apply.mutable_calls == [["scalars", "aux", "intermediates", "plots"]] * 2 + [None, None]
    for side in ("pos", "neg"):
        assert meta["aux"][side] == {"features": (jnp.array(3.0),)}
        assert meta["intermediates"][side] == {"hidden": (jnp.array(5.0),)}
        assert meta["plots"][side] == {"weights": (jnp.array(4.0),)}


