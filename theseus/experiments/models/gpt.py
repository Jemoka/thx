from theseus.data.datasets import FineWeb
from theseus.training.flywheel.strategy import Sampling
from theseus.training.schedules import WSD

from theseus.training.base import BaseTrainer, BaseTrainerConfig
from theseus.training.diffusion import MaskedDiffusionTrainer
from theseus.model.models import GPT, Bert
from theseus.registry import job


@job("gpt/train/pretrain")
class PretrainGPT(BaseTrainer[BaseTrainerConfig, GPT]):
    DATASET = Sampling(FineWeb, 1.0, "pmd")
    MODEL = GPT
    CONFIG = BaseTrainerConfig

    SCHEDULE = WSD


@job("gpt/train/masked_diffusion")
class MaskedDiffusionGPT(MaskedDiffusionTrainer[Bert]):
    DATASET = Sampling(FineWeb, 1.0, "pmd")
    MODEL = Bert

    SCHEDULE = WSD
