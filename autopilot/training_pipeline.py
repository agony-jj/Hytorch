"""Run real Benchmark, Builder and Runner from Scheduler-shaped context."""
import argparse
import json
import os
from pathlib import Path

from .benchmark import run_benchmark, select_benchmark
from .deepseek import DeepSeekModel
from .deepseek import ModelTransportError
from .training_builder.configuration import ConfigurationBuilder
from .training_builder.train import build_training_program
from .training_runner import TrainingRunner


def run(context, model, *, run_dir, requirements=None, gpu_monitor=False, operator_optimization=False):
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise ValueError("run_dir must be new or empty")
    benchmark = (run_benchmark(context, model) if requirements is None else
                 select_benchmark(requirements, default_policy=context["default_policy"]))
    if benchmark["status"] != "succeeded":
        return benchmark
    builder_context = dict(context, upstream={"benchmark": benchmark["payload"]})
    draft = ConfigurationBuilder(model).draft(builder_context)
    config = draft.finalize()
    program = build_training_program(config, run_dir=run_dir)
    (run_dir / "benchmark.json").write_text(json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf8")
    (run_dir / "configuration_sources.json").write_text(
        json.dumps(draft.sources, ensure_ascii=False, indent=2), encoding="utf8")
    off = {"activation": "off"}
    outcome = TrainingRunner().run(program, {
        "run_id": context["run_id"], "gpu_monitor": {'activation': 'on' if gpu_monitor or operator_optimization else 'off'}, "operator_optimization": {'activation':'on' if operator_optimization else 'off'},
    })
    outcome["payload"]["artifacts"].extend([
        {"kind": "benchmark", "path": str(run_dir / "benchmark.json")},
        {"kind": "configuration_sources", "path": str(run_dir / "configuration_sources.json")},
    ])
    (run_dir / "result.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2), encoding="utf8")
    return outcome


def main():
    parser = argparse.ArgumentParser(description="Run real Benchmark → Builder → Runner")
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument('--gpu-monitor', action='store_true')
    parser.add_argument('--operator-optimization', action='store_true')
    args = parser.parse_args()
    context = json.loads(args.context.read_text(encoding="utf-8-sig"))
    try:
        outcome = run(context, DeepSeekModel(os.environ.get("DEEPSEEK_API_KEY", "")), run_dir=args.run_dir, gpu_monitor=args.gpu_monitor,operator_optimization=args.operator_optimization)
    except (ValueError, OSError, ModelTransportError) as exc:
        print(str(exc))
        return 2
    print(json.dumps(outcome, ensure_ascii=False, indent=2))
    return 0 if outcome["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
