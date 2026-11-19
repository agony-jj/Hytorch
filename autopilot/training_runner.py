"""Run an assembled TrainingProgram and return one Scheduler result."""
from math import isfinite
from numbers import Real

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
        try:
            if any(controls[name]["activation"] != "off"
                   for name in ("gpu_monitor", "operator_optimization")):
                resource.update(status="failed", note="真实 Runner 尚未接入 GPU 监控和算子优化")
                raise NotImplementedError(resource["note"])
            trainer = program.create_trainer()
            loaders = program.dataloaders
            trainer.fit(loaders.train, loaders.validation, epochs=program.plan.epochs)
            if program.plan.test_after_fit:
                test_metrics = _metrics(trainer.evaluate(loaders.test), "test_")
                recorder.log("evaluation", phase="test", **test_metrics)
            training["status"] = "completed"
        except (Exception, KeyboardInterrupt) as exc:
            error = str(exc) or type(exc).__name__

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
        return {"status": "failed" if error else "succeeded", "payload": payload,
                "events": [], "error": error, "mock": False}
