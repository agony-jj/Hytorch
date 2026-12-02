"""Interactive Master demo and mock workflow runner."""

from __future__ import annotations

import argparse
import json
import os

from .contracts import RunPolicy
from .master import Master, MasterError
from .memory import JsonlMemory
from .mocks import ScriptedAgent, TrainingRunner
from .profiles import ProfileError
from .deepseek import ModelTransportError, DeepSeekModel
from .workflow import Scheduler, SchedulerError, make_default_mocks


class _DemoModel:
    def complete(self, messages: list[dict[str, str]]) -> str:
        return json.dumps({
            "primary_intent": "train",
            "summary": "训练图像分类模型，完成 benchmark、监控和报告。",
            "modules": {
                "gpu_monitor": {"request": "requested", "context_summary": "训练时监控显存。",
                                "evidence": ["监控显存"], "trigger": None},
                "operator_optimization": {"request": "conditional", "context_summary": "显存紧张时考虑算子优化。",
                                          "evidence": ["显存紧张时考虑算子优化"], "trigger": "resource_pressure"},
            },
            "missing": [],
        }, ensure_ascii=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Hytorch Autopilot Master 与 mock 调度演示")
    parser.add_argument("--demo", action="store_true", help="离线固定样例，不调用模型")
    parser.add_argument('--real',action='store_true',help='Use real single-process training modules')
    parser.add_argument('--run-dir',help='New directory for the real workflow')
    parser.add_argument('--default-policy',choices=('allowed','declined','undecided'),help='Explicit user permission for field defaults')
    parser.add_argument("--master-only", action="store_true", help="只输出 Master 结果")
    parser.add_argument("--prepare-only", action="store_true", help="仅执行阶段 A 的 mock 准备流程")
    parser.add_argument("--simulate-training", action="store_true", help="离线运行阶段 B 的固定训练 fixture，需配合 --demo")
    parser.add_argument("--simulate-optimization", action="store_true", help="离线运行阶段 C 的单策略与 Memory fixture，需配合 --demo")
    parser.add_argument("--simulate-full", action="store_true", help="运行默认的完整模块 mock 流程；可用 --demo 离线测试")
    parser.add_argument("--memory-file", help="阶段 C 的 JSONL 历史文件路径")
    parser.add_argument("--mock-resource-pressure", action="store_true", help="模拟 GPU 资源压力事件")
    parser.add_argument("--legacy-full", action="store_true", help="复现旧阶段 D 流程")
    parser.add_argument("--mock-fail-epoch", type=int, choices=range(1, 5), help="在指定轮次模拟失败")
    args = parser.parse_args()
    if args.real and (args.demo or args.master_only or args.prepare_only or args.simulate_training or args.simulate_optimization or args.simulate_full or args.legacy_full):
        parser.error('--real cannot be combined with demo/mock modes')
    if args.real and not args.run_dir:
        parser.error('--real requires --run-dir')
    use_benchmark_model = not (args.demo or args.simulate_full)
    modern = not any((args.master_only, args.prepare_only, args.simulate_training,
                      args.simulate_optimization, args.legacy_full))
    if not modern and (args.mock_fail_epoch or args.simulate_full):
        parser.error("完整流程选项不能与其他阶段混用")
    args.simulate_full = args.legacy_full
    simulation_count = sum((args.simulate_training, args.simulate_optimization, args.simulate_full))
    if simulation_count and (args.master_only or args.prepare_only or simulation_count > 1
                             or ((args.simulate_training or args.simulate_optimization) and not args.demo)):
        print("阶段入口不能同时使用；阶段 B/C 模拟需配合 --demo。")
        return 2
    if (args.simulate_optimization or args.simulate_full) and not args.memory_file:
        print("阶段 C/D 演示需通过 --memory-file 指定 JSONL 历史文件。")
        return 2

    if args.demo:
        user_text = "训练图像分类模型，监控显存，显存紧张时考虑算子优化。"
        model = _DemoModel()
        policy = "allowed"
    else:
        key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        if not key:
            print("接入失败：请先在当前 PowerShell 会话设置 $env:DEEPSEEK_API_KEY。")
            return 2
        try:
            model = DeepSeekModel(key)
        except ValueError as exc:
            print(f"接入失败：{exc}")
            return 2
        user_text = input("请描述任务：").strip()
        policy = "undecided"
    if args.default_policy is not None:
        policy=args.default_policy
    try:
        master = Master(model)
    except ProfileError as exc:
        print(f"Agent profile 库错误：{exc}")
        return 2
    supplements: list[str] = []
    try:
        while True:
            result = master.analyze(user_text, supplements, policy)
            if result["status"] == "ready":
                if args.real and policy=='undecided':
                    choice=input('任务已识别。输入 d 允许默认配置，或输入 s 自行补充配置要求：').strip().lower()
                    if choice in ('d','默认','使用默认配置','采用默认配置','采用默认设置'):
                        policy='allowed'
                    elif choice=='s':
                        policy='declined'
                        supplement=input('请补充配置要求：').strip()
                        if supplement:supplements.append(supplement)
                    else:print('请选择 d 或 s。')
                    continue
                break
            print(result["clarification"]["message"])
            if result["status"] == "needs_rephrase":
                user_text = input("请重新描述任务：").strip()
                supplements = []
                policy = "undecided"
                continue
            print("涉及的信息方面：" + "、".join(result["clarification"]["affected_modules"]))
            print('具体内容：'+'；'.join(result['clarification']['missing_aspects']))
            if policy == "undecided":
                choice = input("输入 d 允许后续模块使用默认设置，或输入 s 补充要求：").strip().lower()
                if choice in ("d",'默认','使用默认配置','采用默认配置','采用默认设置'):
                    policy = "allowed"
                    continue
                if choice != "s":
                    print("请选择 d 或 s。")
                    continue
                policy = "declined"
            supplement = input("请补充要求：").strip()
            if supplement.lower() in ('d','默认','使用默认配置','采用默认配置','采用默认设置'):
                if policy=='allowed':
                    print('默认设置已获许可；请处理上面列出的冲突，而非再次选择默认。')
                policy='allowed'
                continue
            if supplement:
                supplements.append(supplement)
    except (EOFError, KeyboardInterrupt):
        print("\n已取消。")
        return 1
    except (MasterError, ModelTransportError) as exc:
        print(f"Master 处理失败：{exc}")
        return 2

    print("Master 输出：")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.real:
        from .real_workflow import execute_real
        try:
            workflow=execute_real(result,model,run_dir=args.run_dir)
        except (SchedulerError,ValueError,OSError) as exc:
            print(f'真实工作流失败：{exc}')
            return 1
        print(json.dumps(workflow,ensure_ascii=False,indent=2))
        return 0 if workflow['status']=='succeeded' else 1
    if modern:
        from .module_mocks import ModuleMocks
        from .module_scheduler import execute
        if not args.demo:
            print("执行模式：Master 在线，训练与报告采用 mock。")
        modules = ModuleMocks(resource_pressure=args.mock_resource_pressure,
                              fail_epoch=args.mock_fail_epoch, memory_file=args.memory_file)
        try:
            workflow = execute(result, modules, benchmark_model=model if use_benchmark_model else None)
        except SchedulerError as exc:
            print(f"调度失败：{exc}")
            return 2
        print("完整工作流结果：")
        print(json.dumps(workflow, ensure_ascii=False, indent=2))
        return 0 if workflow["status"] == "succeeded" else 1
    if not args.master_only:
        if args.simulate_full and not args.demo:
            print("执行模式：Master 在线；子模块、训练指标和资源事件使用固定 mock fixture。")
        events = ["resource_pressure"] if args.mock_resource_pressure else []
        try:
            scheduler = Scheduler(make_default_mocks(events))
            if simulation_count:
                policy = RunPolicy(total_epochs=5, checkpoint_interval=2, evaluation_window=2,
                                   workload_key="demo_image_classification", objective_metric="loss",
                                   objective_direction="minimize")
                frames = [{"metrics": {"loss": round(1 / epoch, 3)}, "throughput": 100 + epoch,
                           "elapsed_seconds": float(epoch), "resources": {"gpu_memory_mb": 1000 + epoch}}
                          for epoch in range(1, 6)]
                monitor_events = ["resource_pressure"] if args.mock_resource_pressure else []
                scheduler.executors["gpu_monitor"] = ScriptedAgent([
                    {"status": "succeeded", "payload": {"resource_state": "mock"},
                     "events": monitor_events if index == 0 or args.simulate_training else [],
                     "error": None, "mock": True}
                    for index in range(2)
                ], expected_epochs=[2, 4])
                runner = TrainingRunner(frames)
                if args.simulate_optimization or args.simulate_full:
                    scheduler.executors["operator_optimization"] = ScriptedAgent([{
                        "status": "succeeded", "payload": {"strategy_id": "demo_double_batch",
                        "change": {"parameter": "batch_size", "before": 32, "after": 64}},
                        "events": [], "error": None, "mock": True,
                    }], expected_epochs=[2])
                    scheduler.executors["ps_training"] = ScriptedAgent([{
                        "status": "succeeded", "payload": {"strategy_id": "demo_ps_workers",
                        "change": {"parameter": "ps_workers", "before": 2, "after": 4}},
                        "events": [], "error": None, "mock": True,
                    }], expected_epochs=[2])
                    if args.simulate_full:
                        workflow = scheduler.run_full(result, policy, runner, JsonlMemory(args.memory_file))
                    else:
                        workflow = scheduler.run_optimization_stage(result, policy, runner,
                                                                     JsonlMemory(args.memory_file))
                else:
                    workflow = scheduler.run_training_stage(result, policy, runner)
            else:
                workflow = scheduler.prepare(result) if args.prepare_only else scheduler.run(result)
        except SchedulerError as exc:
            print(f"调度失败：{exc}")
            return 2
        print("阶段 D 完整工作流结果：" if args.simulate_full else
              "阶段 C 单策略模拟结果：" if args.simulate_optimization else
              "阶段 B 训练模拟结果：" if args.simulate_training else
              "阶段 A 准备结果：" if args.prepare_only else "Mock 调度结果：")
        print(json.dumps(workflow, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
