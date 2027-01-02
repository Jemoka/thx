"""Transfer tuned settings to a GPT with a different shape.

    from theseus.model.models import GPT
    from theseus.training.optimizers import AdamW
    from theseus.training.parameterization.mup import MuP

    config = MuP(AdamW, GPT).transfer(proxy.config, target.config)

Multiply each tuned value by the target factor divided by the proxy factor.
For example, doubling a hidden layer's input width halves its AdamW rate
and divides its initialization standard deviation by sqrt(2).

Width scaling follows Tensor Programs V, Appendix B.1. Residual updates
use the CompleteP depth exponent of one. Muon already corrects for matrix
shape, so its rate accounts for that correction (Qiu et al., arXiv:2512.05620,
Eq. 89).
"""

from dataclasses import dataclass
from math import sqrt
from typing import Any

from flax.core import meta
import jax
from omegaconf import DictConfig, OmegaConf

from theseus.config import configuration, configure, set_field_value
from theseus.model.module import Module
from theseus.model.parameterization import (
    Parameter,
    ParameterGroup,
    ParametrizationConfig,
)
from theseus.training.optimizers import AdamW, Muon, Optimizer
from theseus.training.parameterization import Parameterizer


@dataclass(frozen=True)
class Scale:
    """Initialization and learning rate settings for one parameter group.

    Attributes:
        init_factor: Relative scale of the standard deviation at this shape.
        lr_factor: Relative scale of the learning rate at this shape.
    """

    init_factor: float = 1.0
    lr_factor: float = 1.0


@dataclass(frozen=True)
class MuP:
    """Transfer GPT settings using the selected optimizer's width rules."""

    optimizer: Optimizer[Any]
    model: type[Module]

    def __post_init__(self) -> None:
        if self.optimizer not in (AdamW, Muon):
            raise ValueError("GPT transfer requires AdamW or Muon")

    @staticmethod
    def inspect(model: type[Module], config: DictConfig) -> Any:
        """Read the shapes and annotations of a token model without constructing a job."""
        arch = config.architecture
        missing = OmegaConf.missing_keys(arch)
        if missing:
            raise ValueError(f"Missing architecture settings: {sorted(missing)}")
        with configuration(config):
            tokens = jax.ShapeDtypeStruct((1, arch.block_size), jax.numpy.int32)  # type: ignore[no-untyped-call]
            return configure(Parameterizer).bind(configure(model), tokens)

    def scale(self, parameter: Parameter, config: DictConfig) -> Scale:
        """Compute the initialization and learning rate factors for a parameter."""
        group = parameter.group
        if not isinstance(group, ParameterGroup):
            raise ValueError(f"No automatic transfer rule for group {group.value!r}")
        if group in (
            ParameterGroup.TOKEN_EMBEDDING,
            ParameterGroup.POSITION_EMBEDDING,
            ParameterGroup.BIAS,
            ParameterGroup.NORM,
        ):
            return Scale()
        if group not in (
            ParameterGroup.ATTN_QKV,
            ParameterGroup.ATTN_OUT,
            ParameterGroup.MLP_UP,
            ParameterGroup.MLP_DOWN,
            ParameterGroup.ROUTER,
        ):
            raise ValueError(f"No automatic transfer rule for group {group.value!r}")
        fan_in, fan_out = parameter.shape[-2:]
        # Muon already applies sqrt(max(1, out/in)) before NorMuon.
        lr = 1 / fan_in if self.optimizer == AdamW else sqrt(min(1.0, fan_out / fan_in))
        variance = 1 / fan_in
        return Scale(sqrt(variance), lr)

    def scales(self, config: DictConfig, params: Any) -> dict[str, Scale]:
        """Check that all parameters in a group use the same scaling rule."""
        scales: dict[str, Scale] = {}
        for path, p in jax.tree_util.tree_leaves_with_path(
            params, is_leaf=meta.is_axis_metadata
        ):
            if not isinstance(p, Parameter):
                if jax.tree.leaves(p)[0].ndim > 1:
                    raise ValueError(
                        f"Unannotated matrix at {jax.tree_util.keystr(path)}"
                    )
                continue
            name = p.group.value
            scale = self.scale(p, config)
            if scales.setdefault(name, scale) != scale:
                raise ValueError(f"Conflicting scales for group {name}")
        return scales

    def validate(self, source: DictConfig, target: DictConfig) -> None:
        """Require compatible decoder shapes for this rule."""
        for arch in (source, target):
            if arch.bidirectional:
                raise ValueError("Decoder transfer requires causal attention")
            if (
                min(arch.n_layers, arch.n_embd, arch.n_head) <= 0
                or arch.n_embd % arch.n_head
            ):
                raise ValueError(
                    "Use positive depth and width with n_head dividing n_embd"
                )
            if arch.pos_embed.type == "rope" and (arch.n_embd // arch.n_head) % 2:
                raise ValueError("RoPE requires an even head width")
        if (source.pos_embed.type, source.vocab_size, source.bias) != (
            target.pos_embed.type,
            target.vocab_size,
            target.bias,
        ):
            raise ValueError(
                "Keep position encoding, vocabulary size and bias settings fixed"
            )

    def transfer(self, proxy: DictConfig, target: DictConfig) -> DictConfig:
        """Apply the proxy's tuned settings to a copy of the target config.

        Args:
            proxy: Configuration used to tune the learning rate.
            target: Configuration with the desired model dimensions.

        Returns:
            A training config with editable group settings and activation scales.
        """
        source = proxy.architecture
        result = target.copy()
        arch = result.architecture
        self.validate(source, arch)
        old_params = self.inspect(self.model, proxy)
        new_params = self.inspect(self.model, target)
        before = self.scales(proxy, old_params)
        after = self.scales(target, new_params)
        if before.keys() != after.keys():
            raise ValueError(
                f"Unmatched parameter groups: {sorted(before.keys() ^ after.keys())}"
            )
        with configuration(proxy):
            tuned = configure(ParametrizationConfig)
        settings = result.optimization.parameterization
        initial = dict(settings.initialization_multipliers)
        multipliers = dict(settings.lr_multipliers)
        for name, old in before.items():
            new = after[name]
            initial[name] = tuned.initialization_multipliers.get(name, 1.0) * (
                new.init_factor / old.init_factor
            )
            multipliers[name] = tuned.lr_multipliers.get(name, 1.0) * (
                new.lr_factor / old.lr_factor
            )

        result.optimization.lr = float(proxy.optimization.lr)
        set_field_value(settings, "lr_multipliers", multipliers)
        set_field_value(settings, "initialization_multipliers", initial)
        previous = proxy.optimization.parameterization.activation_scale
        scales = settings.activation_scale
        scales.residual = previous.residual * (source.n_layers / arch.n_layers)
        scales.readout = previous.readout * (source.n_embd / arch.n_embd)
        old_head = source.n_embd // source.n_head
        new_head = arch.n_embd // arch.n_head
        scales.query = previous.query * sqrt(old_head / new_head)
        return result
