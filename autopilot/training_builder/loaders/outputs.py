from dataclasses import dataclass
from functools import partial

import numpy as np
from hytorch import metrics as M
from hytorch.callbacks import Callback, CheckpointCallback
from hytorch.recorder import MetricRecorder
from hytorch.training import Trainer


class EpochClassification:
    """Accumulate class counts without retaining per-sample predictions."""

    def __init__(self, num_classes, average):
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
        self.average = average

    def __call__(self, predictions, targets):
        self.matrix += M.confusion_matrix(targets, predictions, len(self.matrix))
        return {}

    def summary(self):
        tp = self.matrix.diagonal().astype(float)
        support = self.matrix.sum(axis=1)
        predicted = self.matrix.sum(axis=0)
        if self.average == "micro":
            score = float(tp.sum() / max(1, support.sum()))
            return dict(precision=score, recall=score, f1=score)
        weights = support / max(1, support.sum()) if self.average == "weighted" else None
        values = (tp / predicted.clip(min=1), tp / support.clip(min=1),
                  2 * tp / (support + predicted).clip(min=1))
        return {key: float(np.average(value, weights=weights))
                for key, value in zip(("precision", "recall", "f1"), values)}


class ConfiguredTrainer(Trainer):
    """Finalize nonlinear metrics before Trainer publishes each phase's logs."""

    def __init__(self, *args, classification=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.classification = classification

    def _phase(self, operation, *args):
        if self.classification is None:
            return operation(*args)
        self.classification.matrix.fill(0)
        result = operation(*args)
        result.update(self.classification.summary())
        return result

    def train_one_epoch(self, train_loader, epoch=1):
        return self._phase(super().train_one_epoch, train_loader, epoch)

    def evaluate(self, loader, prefix=None):
        result = self._phase(super().evaluate, loader)
        return {f"{prefix}_{k}": v for k, v in result.items()} if prefix else result


class EpochPlots(Callback):
    def __init__(self, names, recorder):
        self.names = names
        self.recorder = recorder

    def on_train_end(self, logs=None):
        from matplotlib.figure import Figure

        history = self.trainer.history
        for name in self.names:
            metric = name.removesuffix("_epoch")
            figure = Figure()
            axis = figure.subplots()
            for key in (metric, "val_" + metric):
                axis.plot([row["epoch"] for row in history], [row[key] for row in history], label=key)
            axis.set(xlabel="Epoch", ylabel=metric)
            axis.legend()
            figure.savefig(self.recorder.artifact_path(name + ".png"))


class DeviceCheckpoint(CheckpointCallback):
    def on_epoch_end(self, epoch, logs=None):
        # Hytorch.save_weights moves parameters to CPU even on a CUDA run.
        from hytorch import cuda
        model = self.trainer.model
        gpu = any(p.data is not None and cuda.get_array_module(p.data) is not np for p in model.params())
        try:
            super().on_epoch_end(epoch, logs)
        finally:
            if gpu:
                model.to_gpu()


@dataclass
class Outputs:
    metrics: dict
    classification: EpochClassification | None
    callbacks: list
    recorder: MetricRecorder
    log_batches: bool


def build_outputs(outputs_cfg, *, run_dir, num_classes):
    metrics = {}
    classification = None
    for spec in outputs_cfg["metrics"]:
        name = spec["type"]
        if name == "top_k_accuracy":
            k = spec["params"]["k"]
            if k > num_classes:
                raise ValueError("outputs.metrics: k exceeds dataset.num_classes")
            key, fn = f"top{k}_accuracy", partial(M.top_k_accuracy, k=k)
        elif name == "accuracy":
            key, fn = name, M.accuracy_score
        elif name == "precision_recall_f1":
            classification = EpochClassification(num_classes, spec["params"]["average"])
            key, fn = name, classification
        else:
            raise ValueError(f"Unknown metric {name}")
        if key in metrics:
            raise ValueError(f"Duplicate metric output {key}")
        metrics[key] = fn
    artifacts = outputs_cfg["artifacts"]
    recorder = MetricRecorder(run_dir=run_dir)
    callbacks = []
    if artifacts["checkpoint"]:
        callbacks.append(DeviceCheckpoint(**artifacts["checkpoint"]))
    if outputs_cfg["visualization"]:
        callbacks.append(EpochPlots(outputs_cfg["visualization"], recorder))
    return Outputs(metrics, classification, callbacks, recorder, artifacts["log_batches"])
