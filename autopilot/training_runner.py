"""Run an assembled TrainingProgram and return one Scheduler result."""
from math import isfinite
from numbers import Real
from contextlib import ExitStack
from collections import Counter
import csv
import hashlib
import json
from time import perf_counter

import numpy as np
from hytorch import cuda, no_grad, test_mode

from .contracts import AgentResult
from .execution_plan import FiniteTrainingLoss, PLANS, configure_gpu_execution, select_execution_plan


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
        started = formal_started = perf_counter()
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
        plan_path = None
        search_seconds = 0.0
        record_timing = controls.get("record_timing", False)
        try:
            selection = controls.get("steering_backend", "auto")
            graph = controls.get("cuda_graph", "auto")
            enabled = controls["operator_optimization"]["activation"] != "off"
            mode = controls.get("operator_optimization_mode", "pretrain")
            if enabled and mode not in ("pretrain", "online"):
                raise ValueError("operator_optimization_mode must be pretrain or online")
            tuning = enabled and mode == "online"
            selecting = enabled and mode == "pretrain"
            if enabled and selection != "auto":
                raise ValueError("operator optimization requires an automatic backend")
            if selection == "handwritten" and not program.runtime.gpu:
                raise ValueError("fixed handwritten CUDA requires a GPU")
            eligible = getattr(program, "graph_eligible", False)
            if selecting:
                record_timing = True
                config = json.loads(recorder.config_path.read_text(encoding="utf8"))
                choice = select_execution_plan(program, config, allow_graph=graph == "auto")
                search_seconds = choice["search_seconds"]
                selection, graph = PLANS[choice["selected_plan"]]
                resource["status"] = "completed"
                resource["execution_plan"] = {key: choice[key] for key in
                                              ("baseline_plan", "selected_plan", "search_seconds", "reason")}
                plan_path = recorder.artifact_dir / "execution_plan.json"
                plan_path.write_text(json.dumps(choice, indent=2, allow_nan=False), encoding="utf8")
                recorder.log("execution_plan", **resource["execution_plan"])
            formal_started = perf_counter()
            trainer = program.create_trainer()
            if selecting or controls.get("check_training_loss", False):
                guard = FiniteTrainingLoss()
                guard.set_trainer(trainer)
                trainer.callbacks.append(guard)
            if program.runtime.gpu:
                from hytorch.backends.cuda import runtime as rt

                configure_gpu_execution(trainer, selection, graph, eligible and not tuning, execution)
                counts_before = Counter(rt.dispatch_stats())
                implementation = "operator_loop" if tuning else rt.backend_name()
                recorder.log("steering_backend", implementation=implementation, graph_eligible=trainer.handwritten,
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
            if tuning:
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
                dispatch = dict(Counter(rt.dispatch_stats()) - counts_before)
                recorder.log("steering_dispatch", counts=dispatch, updates=trainer.global_step)
                if controls.get("record_dispatch"):
                    (recorder.run_dir / "dispatch.json").write_text(json.dumps(dispatch, indent=2), encoding="utf8")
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
        if record_timing:
            finished = perf_counter()
            history = trainer.history if trainer is not None else []
            training["metrics"].update(
                search_seconds=search_seconds,
                training_seconds=sum(epoch.get("epoch_time", 0.0) for epoch in history),
                formal_run_seconds=finished - formal_started,
                runner_end_to_end_seconds=finished - started,
            )

        try:
            recorder.save_summary(training, run_id=controls["run_id"], error=error)
        except (OSError, ValueError) as exc:
            error = f"{error}；保存训练摘要失败：{exc}" if error else f"保存训练摘要失败：{exc}"
            training["status"] = "failed"
        payload["artifacts"] = _artifacts(recorder)
        if plan_path is not None and plan_path.is_file():
            payload["artifacts"].append({"kind": "execution_plan", "path": str(plan_path)})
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
