from dataclasses import dataclass
from hytorch.callbacks import EarlyStoppingCallback


@dataclass(frozen=True)
class TrainingPlan:
    epochs: int
    test_after_fit: bool
    early_stopping: EarlyStoppingCallback | None


def build_training_plan(training_cfg):
    settings = training_cfg["early_stopping"]
    callback = EarlyStoppingCallback(**settings) if settings else None
    return TrainingPlan(training_cfg["epochs"], training_cfg["test_after_fit"], callback)
