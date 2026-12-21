from dataclasses import dataclass
from theseus.config import field
from .base import Optimizer

import optax


@dataclass
class SGDConfig:
    momentum: float = field("optimization/sgd/momentum", default=0.95)


def sgd(
    lr: optax._src.base.Schedule | float, cfg: SGDConfig
) -> optax.GradientTransformation:
    return optax.sgd(learning_rate=lr, momentum=cfg.momentum)


# About 4 FLOPs: the momentum update (2), the LR scale and the parameter addition.
SGD = Optimizer(SGDConfig, sgd, flops_per_param=4.0)
