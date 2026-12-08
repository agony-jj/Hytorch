"""Qualify and time complete training plans before starting the live Trainer."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from math import isfinite
import random
from statistics import median
from time import perf_counter

import numpy as np

from hytorch import cuda
from hytorch.callbacks import Callback
from hytorch.backends.cuda import full_native, runtime

from .training_builder.loaders.loss import build_loss
from .training_builder.loaders.outputs import ConfiguredTrainer


PLANS = {
    "cupy": ("cupy", "off"),
    "native-eager": ("handwritten", "off"),
    "native": ("handwritten", "auto"),
}


class FiniteTrainingLoss(Callback):
    def on_batch_end(self, step, logs=None):
        if not isfinite(logs["loss"]):
            raise FloatingPointError(f"nonfinite training loss at step {step}")


def configure_gpu_execution(trainer, backend, graph, eligible, stack):
    """Use the same backend and Graph setup in probes and formal training."""
    if backend == "cupy":
        stack.enter_context(runtime.backend())
    elif backend == "handwritten":
        stack.enter_context(runtime.handwritten_backend())
    trainer.handwritten = eligible and runtime.training_kernels_enabled() and graph == "auto"
    if trainer.handwritten:
        parent = cuda.cp.cuda.get_current_stream()
        stream = cuda.cp.cuda.Stream(non_blocking=True)
        stream.wait_event(parent.record())
        stack.enter_context(stream)
        stack.callback(lambda: parent.wait_event(stream.record()))
        stack.callback(setattr, trainer.optimizer, "backend", trainer.optimizer.backend)
        trainer.optimizer.backend = "native"


@contextmanager
def _probe_randomness(seed):
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    cupy_state = cuda.cp.random.get_random_state()
    try:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        cuda.cp.random.set_random_state(cuda.cp.random.RandomState(seed % 2**32))
        yield
    finally:
        cuda.cp.random.set_random_state(cupy_state)
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def _sample_batches(loader):
    dataset = deepcopy(loader.dataset)
    batch_size = loader.batch_size
    full_batches, tail = divmod(len(dataset), batch_size)
    batches = []
    indices = np.linspace(0, full_batches - 1, min(full_batches, 6), dtype=int).tolist()
    if tail:
        indices.append(full_batches)
    for index in indices:
        start = index * batch_size
        rows = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
        batches.append(tuple(np.stack(column) for column in zip(*rows)))
    if not batches:
        raise ValueError("execution plan selection requires training data")
    return batches, full_batches, bool(tail)


def _snapshot(model, prediction, loss):
    arrays = {"predictions": cuda.as_numpy(prediction), "loss": cuda.as_numpy(loss)}
    parameters = {}
    model._flatten_params(parameters)
    for name, parameter in parameters.items():
        if parameter.data is not None:
            arrays[f"parameter/{name}"] = cuda.as_numpy(parameter.data)
        if parameter.grad is not None:
            arrays[f"gradient/{name}"] = cuda.as_numpy(parameter.grad)
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise FloatingPointError(f"nonfinite probe result: {name}")
    return arrays


def _project_training(durations, full_batches, tail, epochs):
    tail_seconds = durations[-1] if tail else 0.0
    full_seconds = durations[:-1] if tail else durations
    # The trainer rebuilds its Graph each epoch, so keep the first two steps
    # (warmup and capture) separate from the extrapolated steady-state steps.
    epoch_seconds = sum(full_seconds) + tail_seconds
    if full_batches > len(full_seconds):
        epoch_seconds += (full_batches - len(full_seconds)) * median(full_seconds[2:])
    return epochs * epoch_seconds


def _probe_plan(program, config, plan, inputs):
    batches, full_batches, tail = inputs
    backend, graph = PLANS[plan]
    with _probe_randomness(program.runtime.seed):
        model, optimizer = deepcopy((program.model, program.optimizer))
        loss = build_loss(config["loss"], model=model, num_classes=config["dataset"].get("num_classes"))
        trainer = ConfiguredTrainer(model, optimizer, loss, batch_augment=deepcopy(program.transforms.batch_augmentation))
        trainer.graphs = {}
        start_counts = Counter(runtime.dispatch_stats())
        durations = []
        with ExitStack() as stack:
            configure_gpu_execution(trainer, backend, graph, program.graph_eligible, stack)
            stream = cuda.cp.cuda.get_current_stream()
            for index, (features, targets) in enumerate(batches):
                x, target = cuda.cp.asarray(features), cuda.cp.asarray(targets)
                stream.synchronize()
                started = perf_counter()
                x, target, _ = trainer._augment_batch(x, target)
                prediction, loss_value = trainer.training_step(x, target)
                stream.synchronize()
                durations.append(perf_counter() - started)
                if index == 0:
                    first_step = {"first_predictions": cuda.as_numpy(prediction), "first_loss": cuda.as_numpy(loss_value)}
            dispatch = dict(Counter(runtime.dispatch_stats()) - start_counts)
            if graph == "auto" and (not trainer.handwritten or not dispatch.get("graph_replays")):
                raise ValueError("probe did not sustain CUDA Graph replay")
            snapshot = _snapshot(model, prediction, loss_value)
            if not all(np.isfinite(value).all() for value in first_step.values()):
                raise FloatingPointError("nonfinite first-step probe result")
            snapshot.update(first_step)
    return {
        "sample_seconds": durations,
        "estimated_training_seconds": _project_training(durations, full_batches, tail, program.plan.epochs),
        "dispatch": dispatch,
    }, snapshot


def _verify_candidate(actual, expected, *, same_backend):
    if actual.keys() != expected.keys():
        raise ValueError("probe parameter or gradient structure differs from the reference")
    for name, reference in expected.items():
        value = actual[name]
        if value.shape != reference.shape:
            raise ValueError(f"probe result shape differs from the reference: {name}")
        # Small forward differences can change ReLU and max-pool gradients
        # across implementations. Both probes check gradient finiteness; only
        # Graph versus handwritten eager requires elementwise gradient parity.
        if not same_backend and name.startswith("gradient/"):
            continue
        atol = 1e-4 if not same_backend and name == "predictions" else 2e-5
        if not np.allclose(value, reference, rtol=2e-3, atol=atol):
            raise ValueError(f"probe result differs from the reference: {name}")


def select_execution_plan(program, config, *, allow_graph):
    """Search three fixed plans using private weights, optimizer and RNG state."""
    if not program.runtime.gpu:
        raise ValueError("execution plan selection requires GPU training")
    started = perf_counter()
    with _probe_randomness(program.runtime.seed):
        inputs = _sample_batches(program.dataloaders.train)
    baseline, reference = _probe_plan(program, config, "cupy", inputs)
    candidates = {"cupy": {"status": "validated", **baseline}}
    eager_reference = None
    unsupported = (ValueError, FloatingPointError, NotImplementedError, OSError,
                   full_native.NativeUnsupported, cuda.cp.cuda.memory.OutOfMemoryError)
    for plan in ("native-eager", "native"):
        if plan == "native" and (not allow_graph or not program.graph_eligible):
            reason = "CUDA Graph is disabled" if not allow_graph else "training is not eligible for CUDA Graph"
            candidates[plan] = {"status": "skipped", "reason": reason}
            continue
        if plan == "native" and eager_reference is None:
            candidates[plan] = {"status": "skipped", "reason": "no validated handwritten eager reference"}
            continue
        same_backend = plan == "native"
        evidence = {"reference_plan": "native-eager" if same_backend else "cupy"}
        try:
            measurements, snapshot = _probe_plan(program, config, plan, inputs)
            evidence.update(measurements)
            _verify_candidate(snapshot, eager_reference if same_backend else reference, same_backend=same_backend)
        except unsupported as exc:
            candidates[plan] = {"status": "rejected", "reason": str(exc), **evidence}
        else:
            candidates[plan] = {"status": "validated", **evidence}
            if plan == "native-eager":
                eager_reference = snapshot

    search_seconds = perf_counter() - started
    estimates = {name: result["estimated_training_seconds"] for name, result in candidates.items()
                 if result["status"] == "validated"}
    fastest = min(estimates, key=estimates.__getitem__)
    savings = estimates["cupy"] - estimates[fastest]
    selected = fastest if savings > search_seconds else "cupy"
    return {
        "baseline_plan": "cupy",
        "selected_plan": selected,
        "search_seconds": search_seconds,
        "reason": "estimated training savings cover selection cost" if selected != "cupy"
                  else "no validated plan is estimated to recover the selection cost",
        "candidates": candidates,
    }
