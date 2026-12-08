"""Matched Udacity ResNet-50 regression through HyTorch TrainingRunner."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np

from autopilot.training_builder.train import build_training_program, load_training_config
from autopilot.training_builder.loaders.outputs import EpochRegression
from autopilot.training_runner import TrainingRunner
from hytorch import no_grad, test_mode
from hytorch.backends.cuda import runtime
from hytorch.callbacks import Callback
from hytorch.metrics import to_numpy


class DrivingMetrics(EpochRegression):
    def reset(self):
        super().reset()
        self.rows = []

    def __call__(self, predictions, targets):
        result = super().__call__(predictions, targets)
        self.rows.append((to_numpy(targets).ravel(), to_numpy(predictions).ravel()))
        return result

    def summary(self):
        summary = super().summary()
        target, prediction = (np.concatenate(column).astype(np.float64) for column in zip(*self.rows))
        corners = np.abs(target) >= 0.1
        summary["corner_samples"] = int(corners.sum())
        if corners.any():
            summary["corner_mae"] = float(np.abs(prediction[corners] - target[corners]).mean())
        return summary


class Progress(Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"epoch={epoch} train={logs['loss']:.7f} validation={logs['val_loss']:.7f} "
              f"training_seconds={logs['epoch_time']:.2f}", flush=True)


def initialize(program):
    with no_grad(), test_mode():
        program.model(cp.zeros((1, 3, 66, 200), dtype=cp.float32))
    # Small initial steering outputs keep the randomly initialized regression head stable.
    program.model.fc6.W.data *= np.float32(0.05)


def save_weights(program, adapter, directory):
    if adapter is None:
        state = {}
        program.model._flatten_params(state)
        weights = {key: cp.asnumpy(p.data) for key, p in state.items()}
    else:
        weights = {}
        for key, _, p in adapter.net.pairs:
            value = p.detach().cpu().numpy()
            weights[key] = value.T if key == "fc6/W" else value
    np.savez(directory/"final_weights.npz", **weights)


def run(args):
    started = perf_counter()
    config = load_training_config(args.config)
    directory = args.run_dir
    directory.mkdir(parents=True,exist_ok=True)
    program = build_training_program(config,run_dir=directory)
    # Materialize each arm from the same RNG state through the same eager path.
    with runtime.backend() if args.backend in ("auto", "cupy", "torch") else runtime.handwritten_backend():
        initialize(program)
    metric = DrivingMetrics(["mae", "rmse"])
    program.outputs.classification = metric
    program.outputs.metrics["regression"] = metric
    program.outputs.callbacks.append(Progress())
    if args.checkpoint_each_epoch:
        from .steering_checkpoint import EpochCheckpoint
        program.outputs.callbacks.append(EpochCheckpoint(program.model,directory))
    adapter = None
    if args.backend == "torch":
        from benchmarks.resnet_steering_torch import TorchSteering
        adapter = TorchSteering(program.model, program.optimizer.lr)
        for parameter in program.model.params():
            parameter.data = None
        cp.get_default_memory_pool().free_all_blocks()
        trainer = program.create_trainer()
        trainer.model = adapter

        def torch_step(x, t):
            if not trainer.sample_step:
                return adapter.step(x, t)
            trainer.sample_step = False
            events = [cp.cuda.Event() for _ in range(4)]
            events[0].record()
            outputs = adapter.step(x, t, events)
            events[-1].synchronize()
            elapsed = [cp.cuda.get_elapsed_time(a, b) for a, b in zip(events, events[1:])]
            trainer.recorder.log("sampled_eager_step", epoch=trainer.monitor_epoch, step=trainer.global_step,
                                 forward_loss_ms=elapsed[0], backward_ms=elapsed[1], sgd_ms=elapsed[2])
            return outputs
        trainer.training_step = torch_step
        program.create_trainer = lambda: trainer
    # The shared DataLoader gets the same shuffles regardless of adapter setup.
    np.random.seed(config["runtime"]["seed"])
    selecting = args.backend == "auto"
    controls = dict(run_id=directory.name, gpu_monitor={"activation": "on" if args.monitor else "off"},
                    operator_optimization={"activation": "on" if selecting else "off"},
                    record_timing=True, record_dispatch=True, check_training_loss=True)
    controls["steering_backend"] = ("auto" if selecting else
                                    "cupy" if args.backend in ("cupy", "torch") else "handwritten")
    controls["cuda_graph"] = "auto" if args.backend in ("auto", "native") else "off"
    program.outputs.recorder.log("benchmark_backend", backend=args.backend, input_gradients=False)
    outcome = TrainingRunner().run(program,controls)
    (directory/"runner.json").write_text(json.dumps(outcome, indent=2))
    if outcome["status"] != "succeeded":
        raise RuntimeError(outcome["error"])
    target, prediction = (np.concatenate(col) for col in zip(*metric.rows))
    with (directory/"test_predictions.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["frame_index", "target", "prediction"])
        for i, (t, p) in enumerate(zip(target, prediction)):
            writer.writerow([program.dataloaders.test.dataset.identity(i)["frame_index"], float(t), float(p)])
    if args.save:
        save_weights(program, adapter, directory)
    training = outcome["payload"]["training"]
    timing = {key: training["metrics"][key] for key in
              ("search_seconds", "training_seconds", "formal_run_seconds", "runner_end_to_end_seconds")}
    timing["end_to_end_seconds"] = perf_counter() - started
    timing["selected_plan"] = outcome["payload"]["resource_optimization"].get(
        "execution_plan", {}).get("selected_plan", args.backend)
    (directory/"timing.json").write_text(json.dumps(timing, indent=2))
    print(training, flush=True)



if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--backend",choices=["auto","cupy","native-eager","native","torch"],default="native",
                        help="auto selects one execution plan before training")
    parser.add_argument("--checkpoint-each-epoch",action="store_true")
    parser.add_argument("--monitor",action="store_true")
    parser.add_argument("--save",action="store_true")
    run(parser.parse_args())
