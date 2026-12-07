"""Run an assembled TrainingProgram and return one Scheduler result."""
from math import isfinite
from numbers import Real
from contextlib import ExitStack
from collections import Counter
import csv
import hashlib

import numpy as np
from hytorch import cuda, no_grad, test_mode

from .contracts import AgentResult


def _metrics(values, prefix=""):
    return {f"{prefix}{name}": float(value) for name, value in values.items()
            if name != "epoch" and isinstance(value, Real) and not isinstance(value, bool)
            and isfinite(value)}


def _artifacts(recorder):
    paths = [("configuration", recorder.config_path), ("metrics", recorder.metrics_path),
             ("summary", recorder.summary_path)]
    paths.extend(("checkpoint", path) for path in sorted(recorder.checkpoint_dir.glob("*.npz")))
    paths.extend(("visualization", path) for path in sorted(recorder.artifact_dir.glob("*.png")))
    paths.extend(("predictions", path) for path in sorted(recorder.artifact_dir.glob("*.csv")))
    return [{"kind": kind, "path": str(path)} for kind, path in paths if path.is_file()]


class TrainingRunner:
    def run(self, program, controls) -> AgentResult:
        recorder = program.outputs.recorder
        training = {"status": "failed", "completed_epochs": 0, "metrics": {}}
        resource = {"status": "not_enabled"}
        payload = {"training": training, "resource_optimization": resource, "artifacts": []}
        trainer = None
        test_metrics = {}
        error = None
        monitor = None
        optimization = None
        execution = ExitStack()
        try:
            trainer = program.create_trainer()
            selection = controls.get('steering_backend', 'auto')
            eligible = getattr(program, 'graph_eligible', False)
            tuning = controls['operator_optimization']['activation'] != 'off'
            if selection == 'handwritten' and (not program.runtime.gpu or tuning):
                raise ValueError('Fixed handwritten CUDA requires a GPU and operator optimization off')
            if selection == 'cupy' and tuning:
                raise ValueError('Fixed CuPy and automatic operator selection cannot be combined')
            if program.runtime.gpu:
                from hytorch.backends.cuda import runtime as rt
                if selection == 'cupy':
                    execution.enter_context(rt.backend())
                elif selection == 'handwritten':
                    execution.enter_context(rt.handwritten_backend())
                trainer.handwritten = (eligible and not tuning and rt.training_kernels_enabled()
                                       and controls.get('cuda_graph','auto') == 'auto')
                if trainer.handwritten:
                    parent = cuda.cp.cuda.get_current_stream()
                    stream = cuda.cp.cuda.Stream(non_blocking=True)
                    stream.wait_event(parent.record())
                    execution.enter_context(stream)
                    execution.callback(lambda: parent.wait_event(stream.record()))
                    execution.callback(setattr, trainer.optimizer, 'backend', trainer.optimizer.backend)
                    trainer.optimizer.backend = 'native'
                counts_before = Counter(rt.dispatch_stats())
                implementation = 'operator_loop' if tuning else rt.backend_name()
                recorder.log('steering_backend', implementation=implementation, graph_eligible=trainer.handwritten,
                             operators=rt.current_config())
            if controls['gpu_monitor']['activation'] == 'on':
                from .gpu_monitor import GPUMonitor
                try:
                    if not program.runtime.gpu:
                        raise ValueError('GPU Monitor requires GPU training')
                    monitor = GPUMonitor(controls['run_id'], [cuda.cp.cuda.runtime.getDevice()],
                                         recorder.artifact_dir / 'monitor').start()
                    trainer.monitor = monitor
                    trainer.monitor_sync = lambda: cuda.cp.cuda.get_current_stream().synchronize()
                    resource.update(status='partial', monitor_windows=[])
                except Exception as exc:
                    resource.update(status='partial', note=str(exc))
            loaders = program.dataloaders
            if controls['operator_optimization']['activation'] != 'off':
                if not program.runtime.gpu:
                    raise ValueError('operator optimization requires GPU training')
                if monitor is None:
                    raise ValueError('operator optimization requires GPU Monitor enabled')
                from .operator_loop import OperatorLoop
                optimization = OperatorLoop(program,trainer,controls['run_id'],controls.get('optimization_options'))
            if hasattr(loaders.train.dataset, "manifest_sha256"):
                recorder.log("dataset", manifest_sha256=loaders.train.dataset.manifest_sha256,
                             train_samples=len(loaders.train.dataset),
                             validation_samples=len(loaders.validation.dataset),
                             test_samples=len(loaders.test.dataset))
            trainer.fit(loaders.train, loaders.validation, epochs=program.plan.epochs)
            if program.plan.test_after_fit:
                if program.outputs.classification is not None:
                    from .training_builder.loaders.outputs import EpochRegression

                    if isinstance(program.outputs.classification, EpochRegression):
                        best = recorder.checkpoint_dir / "best.npz"
                        if best.exists():
                            program.model.load_weights(best)
                            if program.runtime.gpu:
                                program.model.to_gpu()
                            recorder.log("evaluation_checkpoint", path=str(best),
                                         sha256=hashlib.sha256(best.read_bytes()).hexdigest())
                test_metrics = _metrics(trainer.evaluate(loaders.test), "test_")
                recorder.log("evaluation", phase="test", **test_metrics)
                if "steering_trace" in program.outputs.visualization:
                    _steering_trace(program, loaders.test)
            training["status"] = "completed"
            if program.runtime.gpu:
                recorder.log('steering_dispatch', counts=dict(Counter(rt.dispatch_stats()) - counts_before),
                             updates=trainer.global_step)
        except (Exception, KeyboardInterrupt) as exc:
            error = str(exc) or type(exc).__name__
        finally:
            execution.close()
            if optimization is not None:
                try:
                    optimization.close()
                    resource['strategy_records']=optimization.report_records()
                    resource['memory_incomplete']=optimization.memory_incomplete
                    resource['unevaluated']=optimization.unevaluated
                except Exception as exc:
                    resource['note']='Optimization finalization: '+str(exc)
            if monitor is not None:
                try:
                    monitor.stop()
                    resource['monitor_windows'] = [w['payload'] for w in monitor.windows]
                    resource['monitor_errors'] = monitor.errors
                    resource['status'] = ('completed' if monitor.windows and not monitor.errors
                        and all(d['quality'] == 'ok' for w in monitor.windows for d in w['payload']['devices']) else 'partial')
                except Exception as exc:
                    resource['monitor_errors'] = [str(exc)]

        if trainer is not None and trainer.history:
            training["completed_epochs"] = len(trainer.history)
            training["metrics"].update(_metrics(trainer.history[-1]))
        training["metrics"].update(test_metrics)

        try:
            recorder.save_summary(training, run_id=controls["run_id"], error=error)
        except (OSError, ValueError) as exc:
            error = f"{error}；保存训练摘要失败：{exc}" if error else f"保存训练摘要失败：{exc}"
            training["status"] = "failed"
        payload["artifacts"] = _artifacts(recorder)
        if monitor is not None:
            payload['artifacts'].extend(monitor.artifacts())
        if optimization is not None:
            payload['artifacts'].extend(optimization.artifacts())
        return {"status": "failed" if error else "succeeded", "payload": payload,
                "events": [], "error": error, "mock": False}


def _steering_trace(program, loader):
    from matplotlib.figure import Figure

    # Dataset order is stable even when an evaluation loader was configured to shuffle.
    target, predicted, identities = [], [], []
    with no_grad(), test_mode():
        for i in range(len(loader.dataset)):
            x, t = loader.dataset[i]
            batch = np.asarray(x)[None]
            if program.runtime.gpu:
                batch = cuda.as_cupy(batch)
            y = cuda.as_numpy(program.model(batch)).reshape(-1)
            target.append(float(np.asarray(t).reshape(-1)[0]))
            predicted.append(float(y[0]))
            identities.append(loader.dataset.identity(i))
    with program.outputs.recorder.artifact_path("steering_predictions.csv").open(
            "w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_index", "target", "prediction", "recording_id", "segment_id", "frame_index"])
        writer.writerows((i, t, p, meta["recording_id"], meta["segment_id"], meta["frame_index"])
                         for i, (t, p, meta) in enumerate(zip(target, predicted, identities)))
    figure = Figure()
    axis = figure.subplots()
    first = min(loader.dataset.views, key=lambda view: (view.segment["start_frame"], view.segment["segment_id"]))
    indices = [i for i, meta in enumerate(identities) if meta["segment_id"] == first.segment["segment_id"]]
    axis.plot([identities[i]["frame_index"] for i in indices], [target[i] for i in indices], label="target")
    axis.plot([identities[i]["frame_index"] for i in indices], [predicted[i] for i in indices], label="prediction")
    axis.set(xlabel="Frame", ylabel="Steering [-1, 1]", title=first.segment["segment_id"])
    axis.legend()
    figure.savefig(program.outputs.recorder.artifact_path("steering_trace.png"))
