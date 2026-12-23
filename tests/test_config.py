from dataclasses import dataclass

from theseus.config import build, field, hydrate


def test_build_keeps_parent_and_sibling_fields_in_nested_schemas():
    @dataclass
    class Schedule:
        rate: float = field("optimization/rate", default=0.01)

    @dataclass
    class Optimizer:
        schedule: Schedule
        momentum: float = field("optimization/momentum", default=0.9)

    @dataclass
    class Trainer:
        optimizer: Optimizer
        steps: int = field("training/steps", default=100)

    @dataclass
    class Data:
        batch_size: int = field("data/batch_size", default=8)

    cfg = build(Trainer, Data)
    cfg.training.steps = 200
    cfg.optimization.rate = 0.02
    cfg.data.batch_size = 16
    assert hydrate(Trainer, cfg) == Trainer(Optimizer(Schedule(0.02), 0.9), 200)
    assert hydrate(Data, cfg) == Data(16)
