"""Run the local driving workflow through Autopilot with fixed semantic responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from autopilot.contracts import AgentResult, TaskContext
from autopilot.master import Master
from autopilot.module_mocks import ModuleMocks, result, validate
from autopilot.module_scheduler import execute

from .offline_evaluation import evaluate_driving


class LocalDrivingModules(ModuleMocks):
    """Temporary CPU adapter for the Scheduler's driving build and run stages."""

    def __init__(self, run_dir: Path, *, epochs: int, batch_size: int, learning_rate: float, seed: int):
        super().__init__()
        self.run_dir = run_dir
        self.training = dict(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed)

    def training_builder(self, context: TaskContext) -> AgentResult:
        benchmark = context["upstream"]["benchmark"]
        validate("benchmark/output.schema.json", result(benchmark))
        if benchmark["task"]["type"] != "steering_regression":
            raise ValueError("本地小车适配器需要 steering_regression")
        dataset = benchmark["dataset"]
        if dataset["source"]["type"] != "UdacityCenterFrames" or dataset["split"]["type"] != "driving_segment_manifest":
            raise ValueError("小车适配器需要 UdacityCenterFrames 数据和 driving_segment_manifest 切分")
        config = {
            "task": benchmark["task"],
            "dataset": dataset,
            "model": {"name": "DonkeyNet"},
            "runtime": {"device": "cpu"},
            "training": self.training.copy(),
            "outputs": {"metrics": benchmark["metrics"], "visualization": benchmark["visualization"]},
        }
        return dict(result(config), mock=False)

    def training_build(self, context: TaskContext) -> dict:
        upstream = context["upstream"]
        if "ps_training" in upstream:
            raise ValueError("本地小车适配器使用 CPU 单进程")
        config = upstream["training_builder"]
        dataset = config["dataset"]
        data_dir = Path(dataset["source"]["params"]["data_dir"])
        split_path = Path(dataset["split"]["path"])
        if not data_dir.is_dir():
            raise ValueError(f"dataset.source.params.data_dir 不存在或非目录：{data_dir}")
        if not split_path.is_file():
            raise ValueError(f"dataset.split.path 不存在或非文件：{split_path}")
        return config

    def run(self, program: dict, controls: dict) -> AgentResult:
        if any(controls[name]["activation"] != "off" for name in ("gpu_monitor", "operator_optimization")):
            raise ValueError("本地小车评估适配器需关闭 GPU 监控和算子优化")
        dataset = program["dataset"]
        outputs = program["outputs"]
        metric_types = tuple(item["type"] for item in outputs["metrics"])
        plot_types = tuple(item["type"] for item in outputs["visualization"])
        summary = evaluate_driving(
            Path(dataset["source"]["params"]["data_dir"]), Path(dataset["split"]["path"]), self.run_dir,
            **program["training"], metric_types=metric_types, plot_types=plot_types, run_id=controls["run_id"],
        )
        files = [
            ("configuration", self.run_dir / "config.json"),
            ("configuration", self.run_dir / "split_manifest.json"),
            ("checkpoint", Path(summary["checkpoint"])),
            ("metrics", self.run_dir / "metrics.jsonl"),
            ("summary", self.run_dir / "summary.json"),
            ("predictions", self.run_dir / "artifacts" / "steering_predictions.csv"),
        ]
        files.extend(("visualization", self.run_dir / "artifacts" / f"{name}.png") for name in plot_types)
        for _, path in files:
            if not path.is_file():
                raise FileNotFoundError(f"小车评估缺少预期产物：{path}")
        payload = {
            "training": {field: summary[field] for field in ("status", "completed_epochs", "metrics")},
            "resource_optimization": {"status": "not_enabled"},
            "artifacts": [{"kind": kind, "path": str(path)} for kind, path in files],
        }
        return dict(result(payload), mock=False)


class _FixedResponse:
    def __init__(self, value: dict):
        self.response = json.dumps(value, ensure_ascii=False)

    def complete(self, messages: list[dict[str, str]]) -> str:
        return self.response


def run_scheduled_driving(
    data_dir: Path, split_path: Path, run_dir: Path, *, epochs: int = 3, batch_size: int = 16,
    learning_rate: float = 0.001, seed: int = 42,
) -> dict:
    goal = "小车转向回归"
    data_requirement = f"数据目录 {data_dir}"
    split_requirement = f"切分清单 {split_path}"
    training_requirement = f"CPU 训练 {epochs} 轮"
    task = f"用 Udacity 中心相机记录做{goal}，{data_requirement}，{split_requirement}。{training_requirement}，允许默认设置。"
    master_model = _FixedResponse({
        "primary_intent": "train", "summary": "训练 DonkeyNet 预测转向",
        "modules": {
            "benchmark": {"request": "requested", "context_summary": goal,
                          "evidence": [goal, data_requirement, split_requirement], "trigger": None},
            "training_builder": {"request": "requested", "context_summary": training_requirement,
                                 "evidence": [training_requirement], "trigger": None},
        },
        "missing": [],
    })
    benchmark_model = _FixedResponse({
        "requirements": {
            "task": {"description": goal},
            "dataset": {
                "source": {"type": "UdacityCenterFrames", "params": {"data_dir": str(data_dir)}},
                "split": {"type": "driving_segment_manifest", "path": str(split_path)},
            },
        },
        "evidence": {"task": [goal], "dataset": ["Udacity 中心相机记录", data_requirement, split_requirement]},
        "unresolved": [],
    })
    master = Master(master_model).analyze(task, default_policy="allowed")
    modules = LocalDrivingModules(run_dir, epochs=epochs, batch_size=batch_size,
                                  learning_rate=learning_rate, seed=seed)
    outcome = execute(master, modules, benchmark_model=benchmark_model)
    if outcome["status"] == "succeeded":
        with (run_dir / "scheduler_result.json").open("x", encoding="utf-8") as report:
            json.dump(outcome, report, ensure_ascii=False, indent=2)
            report.write("\n")
    return outcome


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="本地中心相机目录")
    parser.add_argument("--split", type=Path, required=True, help="固定切分清单 JSON")
    parser.add_argument("--output", type=Path, required=True, help="本次运行的新目录")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    outcome = run_scheduled_driving(
        args.data, args.split, args.output, epochs=args.epochs, batch_size=args.batch_size,
        learning_rate=args.learning_rate, seed=args.seed,
    )
    report_input = outcome["report_input"]
    print(json.dumps({
        "run_id": outcome["run_id"], "status": outcome["status"], "calls": outcome["calls"],
        "training": report_input["training"], "artifacts": report_input["artifacts"],
    }, ensure_ascii=False, indent=2))
    return 0 if outcome["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
