from dataclasses import dataclass
from functools import partial
from contextlib import nullcontext
from time import perf_counter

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
        self.handwritten = False
        self.sample_step = False

    def _phase(self, operation, *args):
        if self.classification is None:
            return operation(*args)
        if isinstance(self.classification, EpochRegression):
            self.classification.reset()
        else:
            self.classification.matrix.fill(0)
        result = operation(*args)
        result.update(self.classification.summary())
        return result

    def train_one_epoch(self, train_loader, epoch=1):
        self.monitor_epoch = epoch
        if self.handwritten:
            self.graphs = {}
        if getattr(self, 'monitor', None):
            train_loader = self._timed_batches(train_loader, epoch)
            self.sample_step = True
        with self.monitor.phase('train', epoch, self.monitor_sync) if getattr(self, 'monitor', None) else nullcontext():
            return self._phase(super().train_one_epoch, train_loader, epoch)

    def _timed_batches(self, loader, epoch):
        wait = compute = 0.0
        start = perf_counter()
        for batch in loader:
            ready = perf_counter()
            wait += ready - start
            yield batch
            start = perf_counter()
            compute += start - ready
        self.recorder.log("training_phase_times", epoch=epoch, loader_wait_s=wait,
                          batch_processing_s=compute)

    def _eager_step(self, x, t):
        from hytorch import Variable, cuda
        if not isinstance(x, Variable):
            x = Variable(x, requires_grad=False)
        if not self.sample_step:
            return super().training_step(x, t)
        self.sample_step = False
        if cuda.get_array_module(x) is np:
            return super().training_step(x, t)
        events = [cuda.cp.cuda.Event() for _ in range(4)]
        events[0].record()
        outputs = super().training_step(x, t, events)
        events[-1].synchronize()
        times = [cuda.cp.cuda.get_elapsed_time(a, b) for a, b in zip(events, events[1:])]
        self.recorder.log("sampled_eager_step", epoch=self.monitor_epoch, step=self.global_step,
                          forward_loss_ms=times[0], backward_ms=times[1], sgd_ms=times[2])
        return outputs

    def training_step(self, x, t):
        if not self.handwritten:
            return self._eager_step(x, t)
        from hytorch.backends.cuda.graph import CapturedStep
        from hytorch.backends.cuda import full_native, runtime

        key = (x.shape, t.shape, x.dtype, t.dtype, self.optimizer.lr)
        if key not in self.graphs:
            # Keep only one shape so param.grad always belongs to the last step.
            self.graphs.clear()
            with full_native.profile(strict=False) as calls:
                result = self._eager_step(x, t)
            reasons = [f"{op}: {reason}" for op,backend,reason in calls if backend != 'native']
            if reasons:
                self.handwritten = False
                if self.recorder:
                    self.recorder.log('cuda_graph_fallback', reasons=reasons)
            else:
                self.graphs[key] = None
            return result
        if self.graphs[key] is None:
            from hytorch import cuda
            cuda.cp.get_default_memory_pool().free_all_blocks()
            try:
                with full_native.profile() as calls:
                    self.graphs[key] = CapturedStep(self._eager_step, x, t)
            except (full_native.NativeUnsupported, cuda.cp.cuda.runtime.CUDARuntimeError) as exc:
                if isinstance(exc,cuda.cp.cuda.runtime.CUDARuntimeError) and exc.status not in (900,901):
                    raise
                self.handwritten = False
                if self.recorder:
                    self.recorder.log('cuda_graph_fallback', reasons=[str(exc)])
                return self._eager_step(x,t)
            runtime._counts["graph_captures"] += 1
            if self.recorder:
                self.recorder.log('cuda_graph_capture', input_shape=x.shape, target_shape=t.shape,
                                  operators={op:n for (op,backend,_),n in calls.items() if backend=='native'})
        runtime._counts["graph_replays"] += 1
        return self.graphs[key](x, t)

    def evaluate(self, loader, prefix=None):
        with self.monitor.phase('validation' if prefix else 'test', getattr(self, 'monitor_epoch', 0), self.monitor_sync) if getattr(self, 'monitor', None) else nullcontext():
            result = self._phase(super().evaluate, loader)
        return {f"{prefix}_{k}": v for k, v in result.items()} if prefix else result


class EpochRegression:
    def __init__(self, names):
        self.names = names
        self.reset()

    def reset(self):
        self.count = 0
        self.absolute = self.squared = 0.0

    def __call__(self, predictions, targets):
        error = M.to_numpy(predictions).astype(float) - M.to_numpy(targets).astype(float)
        self.count += error.size
        self.absolute += float(np.abs(error).sum())
        self.squared += float((error ** 2).sum())
        return {}

    def summary(self):
        values = {"mae": self.absolute / max(self.count, 1),
                  "rmse": np.sqrt(self.squared / max(self.count, 1))}
        return {key: values[key] for key in self.names}


class EpochPlots(Callback):
    def __init__(self, names, recorder):
        self.names = names
        self.recorder = recorder

    def on_train_end(self, logs=None):
        from matplotlib.figure import Figure

        history = self.trainer.history
        for name in self.names:
            if name == "steering_trace":
                continue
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
    visualization: list


def build_outputs(outputs_cfg, *, run_dir, num_classes):
    metrics = {}
    classification = None
    regression = [s["type"] for s in outputs_cfg["metrics"] if s["type"] in ("mae", "rmse")]
    if regression:
        classification = EpochRegression(regression)
        metrics["regression"] = classification
    for spec in outputs_cfg["metrics"]:
        name = spec["type"]
        if name in ("mae", "rmse"):
            continue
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
    return Outputs(metrics, classification, callbacks, recorder, artifacts["log_batches"],
                   list(outputs_cfg["visualization"]))
