"""Fixed full task graph, deterministic scheduling, and mock submodules."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Callable
from uuid import uuid4

from .contracts import (RunPolicy, TaskContext, TrainingSessionRunner,
                        normalize_agent_result, validate_training_snapshot)
from .master import MasterError, TRIGGERS, validate_master_output
from .memory import StrategyMemory
from .reporter import mock_reporter, validate_report
from .strategy import StrategyController


@dataclass(frozen=True)
class NodeSpec:
    node_id: str
    dependencies: tuple[str, ...]


# The full graph exists before activation decisions are applied. Order is topological.
FULL_GRAPH = (
    NodeSpec("benchmark", ()),
    NodeSpec("training_builder", ("benchmark",)),
    NodeSpec("ps_training", ("training_builder",)),
    NodeSpec("training_build", ("training_builder", "ps_training")),
    NodeSpec("transfer_learning", ("training_build",)),
    NodeSpec("training_start", ("training_build", "transfer_learning")),
    NodeSpec("gpu_monitor", ("training_start",)),
    NodeSpec("operator_optimization", ("gpu_monitor",)),
    NodeSpec("training_finish", ("training_start", "gpu_monitor", "operator_optimization", "ps_training")),
    NodeSpec("reporter", ("benchmark", "transfer_learning", "training_builder", "training_start",
                          "gpu_monitor", "operator_optimization", "ps_training", "training_finish")),
)
STRATEGIES = {"operator_optimization"}
PREPARATION_NODES = ("benchmark", "training_builder", "ps_training", "training_build", "transfer_learning", "training_start")


class SchedulerError(Exception):
    pass


def build_graph(master_output: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve activation on a fixed graph, without executing any submodule."""
    raw = master_output.get("shared_context", {}).get("raw_input", "")
    policy = master_output.get("default_policy", "")
    try:
        validate_master_output(master_output, raw, policy)
    except MasterError as exc:
        raise SchedulerError(f"Master 输出无效：{exc}") from exc
    if master_output["status"] != "ready":
        raise SchedulerError("用户输入尚未完成，不能构建可执行任务图")
    modules = master_output["modules"]
    for name in ("benchmark", "training_builder", "ps_training", "transfer_learning"):
        if modules[name]["activation"] == "conditional":
            raise SchedulerError(f"准备阶段模块 {name} 不能等待训练事件触发")
    training_on = modules["training_builder"]["activation"] == "on"
    if modules["ps_training"]["activation"] == "on" and not training_on:
        raise SchedulerError("PS Training 需要启用 Training Builder")
    if modules["transfer_learning"]["activation"] == "on" and not training_on:
        raise SchedulerError("Transfer Learning 需要启用 Train Builder")
    graph = []
    seen: set[str] = set()
    for spec in FULL_GRAPH:
        if not set(spec.dependencies) <= seen:
            raise SchedulerError(f"固定图依赖顺序无效：{spec.node_id}")
        seen.add(spec.node_id)
        if spec.node_id in {"training_build", "training_start", "training_finish"}:
            activation, trigger = ("on" if training_on else "off"), None
        else:
            activation = modules[spec.node_id]["activation"]
            trigger = modules[spec.node_id]["trigger"]
        graph.append({"node_id": spec.node_id, "dependencies": list(spec.dependencies),
                      "activation": activation, "trigger": trigger})
    if any(x["activation"] != "off" for x in graph if x["node_id"] in STRATEGIES):
        monitor = next(x for x in graph if x["node_id"] == "gpu_monitor")
        if monitor["activation"] == "off":
            raise SchedulerError("优化模块需要 GPU Monitor 提供监控结果")
    return graph


class Scheduler:
    def __init__(self, executors: dict[str, Callable[[TaskContext], dict[str, Any]]]):
        self.executors = executors

    def prepare(self, master_output: dict[str, Any], *, run_id: str | None = None) -> dict[str, Any]:
        """Execute only the preparation subgraph, stopping on a failed dependency.

        The training_start executor creates a session descriptor. It does not
        advance epochs; checkpoint execution belongs to the next development phase.
        """
        graph = build_graph(master_output)
        if run_id is None:
            run_id = uuid4().hex
        if not isinstance(run_id, str) or not run_id.strip():
            raise SchedulerError("run_id 必须为非空字符串")
        nodes = {node["node_id"]: node for node in graph}
        states: dict[str, str] = {node["node_id"]: "not_started" for node in graph}
        outputs: dict[str, dict[str, Any]] = {}
        trace: list[dict[str, Any]] = []
        failed = False
        for node_id in PREPARATION_NODES:
            node = nodes[node_id]
            if node["activation"] == "off":
                states[node_id] = "skipped"
                trace.append({"node_id": node_id, "status": "skipped", "reason": "disabled"})
                continue
            if failed or any(states[dep] == "failed" for dep in node["dependencies"]):
                states[node_id] = "skipped"
                trace.append({"node_id": node_id, "status": "skipped", "reason": "upstream_failed"})
                continue
            executor = self.executors.get(node_id)
            if executor is None:
                states[node_id] = "failed"
                failed = True
                trace.append({"node_id": node_id, "status": "failed", "reason": "executor_missing"})
                continue
            module = master_output["modules"].get("training_builder" if node_id == "training_build" else node_id)
            task_input: TaskContext = {
                "run_id": run_id,
                "shared_context": master_output["shared_context"],
                "module_context": module["context_summary"] if module else "",
                "module_evidence": list(module["evidence"]) if module else [],
                "default_policy": master_output["default_policy"],
                "epoch": None,
                "upstream": {dep: outputs[dep] for dep in node["dependencies"] if dep in outputs},
                "memory_summary": [],
                "prior_trace": [],
            }
            try:
                result = normalize_agent_result(executor(task_input))
                if result["status"] == "failed":
                    states[node_id] = "failed"
                    failed = True
                    trace.append({"node_id": node_id, "status": "failed", "reason": "agent_failed",
                                  "error": result["error"], "mock": result["mock"]})
                    continue
                outputs[node_id] = result["payload"]
                states[node_id] = "succeeded"
                trace.append({"node_id": node_id, "status": "succeeded", "input": task_input,
                              "output": result["payload"], "events": result["events"],
                              "mock": result["mock"]})
            except Exception as exc:
                states[node_id] = "failed"
                failed = True
                trace.append({"node_id": node_id, "status": "failed", "reason": type(exc).__name__,
                              "error": str(exc)})
        status = "failed" if failed else ("ready_for_training" if states["training_start"] == "succeeded" else "prepared")
        return {"run_id": run_id, "status": status, "graph": graph, "states": states,
                "outputs": outputs, "trace": trace, "training_session": outputs.get("training_start")}

    def run_training_stage(self, master_output: dict[str, Any], policy: RunPolicy,
                           runner: TrainingSessionRunner, *, run_id: str | None = None,
                           strategy_memory: StrategyMemory | None = None) -> dict[str, Any]:
        """Prepare and advance training; optionally run phase C at checkpoints.

        Without strategy_memory this is the phase B monitor-only entry point.
        Reporter belongs to phase D and is never called here.
        """
        if not isinstance(policy, RunPolicy):
            raise SchedulerError("训练运行策略必须是 RunPolicy")
        if strategy_memory is not None and not all(hasattr(runner, name) for name in ("apply_strategy", "rollback_strategy")):
            raise SchedulerError("阶段 C 的 Runner 必须支持策略应用与回退")
        result = self.prepare(master_output, run_id=run_id)
        result["checkpoints"] = []
        if strategy_memory is not None:
            result.update({"strategy_records": [], "unevaluated_strategies": [],
                           "memory_incomplete": False, "pending_strategy": None})
        if result["status"] == "failed":
            result["status"] = "preparation_failed"
            return result
        if result["status"] != "ready_for_training":
            return result
        controller = (StrategyController(policy=policy, memory=strategy_memory, runner=runner,
                                         executors=self.executors, master_output=master_output, result=result)
                      if strategy_memory is not None else None)
        graph_by_id = {node["node_id"]: node for node in result["graph"]}
        monitor_node = graph_by_id["gpu_monitor"]
        states = result["states"]
        trace = result["trace"]
        outputs = result["outputs"]
        previous_epoch = 0
        monitor_attempted = False
        try:
            runner.start(result["training_session"], policy)
            while True:
                snapshot = validate_training_snapshot(
                    runner.advance_to_next_checkpoint(policy.checkpoint_interval), previous_epoch, policy)
                previous_epoch = snapshot["epoch"]
                checkpoint: dict[str, Any] = {"snapshot": snapshot, "monitor": None, "observed_events": []}
                if controller is not None:
                    checkpoint["strategy_actions"] = []
                result["checkpoints"].append(checkpoint)
                trace.append({"node_id": "training_progress", "status": snapshot["status"],
                              "epoch": snapshot["epoch"], "output": snapshot, "mock": snapshot["mock"]})
                if controller is not None:
                    controller.on_snapshot(snapshot, checkpoint)
                if snapshot["status"] == "failed":
                    states["training_finish"] = "failed"
                    result["status"] = "training_failed"
                    trace.append({"node_id": "training_finish", "status": "failed", "epoch": snapshot["epoch"],
                                  "reason": "runner_failed", "error": snapshot["error"]})
                    break
                if snapshot["status"] == "completed":
                    states["training_finish"] = "succeeded"
                    outputs["training_finish"] = snapshot
                    result["status"] = "training_completed"
                    trace.append({"node_id": "training_finish", "status": "succeeded", "epoch": snapshot["epoch"],
                                  "output": snapshot, "mock": snapshot["mock"]})
                    break
                activation = monitor_node["activation"]
                if activation == "off":
                    states["gpu_monitor"] = "skipped"
                    trace.append({"node_id": "gpu_monitor", "status": "skipped", "epoch": snapshot["epoch"],
                                  "reason": "disabled"})
                    continue
                if activation == "conditional" and monitor_node["trigger"] not in snapshot["events"]:
                    if states["gpu_monitor"] == "not_started":
                        states["gpu_monitor"] = "skipped"
                    trace.append({"node_id": "gpu_monitor", "status": "skipped", "epoch": snapshot["epoch"],
                                  "reason": "trigger_not_met"})
                    continue
                monitor_attempted = True
                executor = self.executors.get("gpu_monitor")
                if executor is None:
                    states["gpu_monitor"] = "failed"
                    trace.append({"node_id": "gpu_monitor", "status": "failed", "epoch": snapshot["epoch"],
                                  "reason": "executor_missing"})
                    continue
                module = master_output["modules"]["gpu_monitor"]
                task_input: TaskContext = {
                    "run_id": result["run_id"], "shared_context": master_output["shared_context"],
                    "module_context": module["context_summary"],
                    "module_evidence": list(module["evidence"]),
                    "default_policy": master_output["default_policy"], "epoch": snapshot["epoch"],
                    "upstream": {"training_start": result["training_session"],
                                 "training_snapshot": snapshot},
                    "memory_summary": [], "prior_trace": [],
                }
                try:
                    agent_result = normalize_agent_result(executor(task_input))
                    if agent_result["status"] == "failed":
                        states["gpu_monitor"] = "failed"
                        trace.append({"node_id": "gpu_monitor", "status": "failed", "epoch": snapshot["epoch"],
                                      "reason": "agent_failed", "error": agent_result["error"],
                                      "mock": agent_result["mock"]})
                        continue
                    payload = agent_result["payload"]
                    events = agent_result["events"] or payload.get("events", [])
                    if not isinstance(events, list) or not all(isinstance(x, str) for x in events):
                        raise SchedulerError("GPU Monitor 事件必须为字符串数组")
                    observed = [event for event in events if event in TRIGGERS]
                    checkpoint["monitor"] = payload
                    checkpoint["observed_events"] = observed
                    if states["gpu_monitor"] != "failed":
                        states["gpu_monitor"] = "succeeded"
                    trace.append({"node_id": "gpu_monitor", "status": "succeeded", "epoch": snapshot["epoch"],
                                  "input": task_input, "output": payload, "events": observed,
                                  "mock": agent_result["mock"]})
                except Exception as exc:
                    states["gpu_monitor"] = "failed"
                    trace.append({"node_id": "gpu_monitor", "status": "failed", "epoch": snapshot["epoch"],
                                  "reason": type(exc).__name__, "error": str(exc)})
                if controller is not None and checkpoint["monitor"] is not None:
                    try:
                        controller.on_monitor(checkpoint)
                    except Exception as exc:
                        controller.selection_disabled = True
                        trace.append({"node_id": "strategy_selection", "status": "failed",
                                      "epoch": snapshot["epoch"], "reason": type(exc).__name__,
                                      "error": str(exc)})
        except Exception as exc:
            states["training_finish"] = "failed"
            result["status"] = "training_failed"
            trace.append({"node_id": "training_progress", "status": "failed", "epoch": previous_epoch,
                          "reason": type(exc).__name__, "error": str(exc)})
            trace.append({"node_id": "training_finish", "status": "failed", "epoch": previous_epoch,
                          "reason": "runner_error"})
            if controller is not None:
                controller.abort(previous_epoch, "runner_error")
        if not monitor_attempted and states["gpu_monitor"] == "not_started":
            reason = "disabled" if monitor_node["activation"] == "off" else "no_intermediate_checkpoint"
            states["gpu_monitor"] = "skipped"
            trace.append({"node_id": "gpu_monitor", "status": "skipped", "reason": reason})
        if controller is not None:
            controller.finalize()
        return result

    def run_optimization_stage(self, master_output: dict[str, Any], policy: RunPolicy,
                               runner: TrainingSessionRunner, memory: StrategyMemory,
                               *, run_id: str | None = None) -> dict[str, Any]:
        """Phase C entry point: training, one strategy at a time, and Memory."""
        if memory is None:
            raise SchedulerError("阶段 C 必须提供 Memory 实现")
        return self.run_training_stage(master_output, policy, runner, run_id=run_id,
                                       strategy_memory=memory)

    def run_full(self, master_output: dict[str, Any], policy: RunPolicy | None = None,
                 runner: TrainingSessionRunner | None = None, memory: StrategyMemory | None = None,
                 *, run_id: str | None = None) -> dict[str, Any]:
        """Run activated graph nodes through Reporter, including failure paths."""
        graph = build_graph(master_output)
        training_on = next(x for x in graph if x["node_id"] == "training_start")["activation"] == "on"
        strategies_on = any(x["activation"] != "off" for x in graph if x["node_id"] in STRATEGIES)
        monitor_on = next(x for x in graph if x["node_id"] == "gpu_monitor")["activation"] != "off"
        if not training_on and (monitor_on or strategies_on):
            raise SchedulerError("完整执行监控或优化任务需要训练会话")
        if strategies_on and memory is None:
            raise SchedulerError("启用优化模块时必须提供 Memory 实现")
        if training_on:
            if not isinstance(policy, RunPolicy) or runner is None:
                raise SchedulerError("训练任务必须显式提供 RunPolicy 和 Runner")
            result = self.run_training_stage(master_output, policy, runner, run_id=run_id,
                                             strategy_memory=memory)
        else:
            result = self.prepare(master_output, run_id=run_id)
            result["checkpoints"] = []
        execution_status = result["status"]
        result["execution_status"] = execution_status
        result["report"] = None
        result["report_status"] = "not_started"
        reporter_node = next(x for x in result["graph"] if x["node_id"] == "reporter")
        activation = reporter_node["activation"]
        observed_events = {event for checkpoint in result["checkpoints"]
                           for event in checkpoint["observed_events"]}
        if activation == "off" or (activation == "conditional" and reporter_node["trigger"] not in observed_events):
            reason = "disabled" if activation == "off" else "trigger_not_met"
            result["states"]["reporter"] = "skipped"
            result["report_status"] = "skipped"
            result["trace"].append({"node_id": "reporter", "status": "skipped", "reason": reason})
            return result
        executor = self.executors.get("reporter")
        if executor is None:
            result["states"]["reporter"] = "failed"
            result["report_status"] = "failed"
            result["status"] = "report_failed"
            result["trace"].append({"node_id": "reporter", "status": "failed", "reason": "executor_missing"})
            return result
        run_summary = {
            "execution_status": execution_status,
            "states": deepcopy(result["states"]),
            "checkpoints": deepcopy(result["checkpoints"]),
            "strategy_records": deepcopy(result.get("strategy_records", [])),
            "unevaluated_strategies": deepcopy(result.get("unevaluated_strategies", [])),
            "memory_incomplete": result.get("memory_incomplete", False),
        }
        reporter_module = master_output["modules"]["reporter"]
        task_input: TaskContext = {
            "run_id": result["run_id"], "shared_context": deepcopy(master_output["shared_context"]),
            "module_context": reporter_module["context_summary"],
            "module_evidence": list(reporter_module["evidence"]),
            "default_policy": master_output["default_policy"],
            "epoch": (result["checkpoints"][-1]["snapshot"]["epoch"] if result["checkpoints"] else None),
            "upstream": {**deepcopy(result["outputs"]), "run_summary": run_summary},
            "memory_summary": deepcopy(result.get("strategy_records", [])),
            "prior_trace": deepcopy(result["trace"]),
        }
        try:
            agent_result = normalize_agent_result(executor(task_input))
            if agent_result["status"] == "failed":
                result["trace"].append({"node_id": "reporter", "status": "failed",
                                        "reason": "agent_failed", "error": agent_result["error"],
                                        "mock": agent_result["mock"]})
                result["states"]["reporter"] = "failed"
                result["report_status"] = "failed"
                result["status"] = "report_failed"
                return result
            report = validate_report(agent_result["payload"], result["run_id"],
                                     execution_status, task_input)
            result["report"] = report
            result["outputs"]["reporter"] = report
            result["states"]["reporter"] = "succeeded"
            result["report_status"] = "succeeded"
            result["trace"].append({"node_id": "reporter", "status": "succeeded", "input": task_input,
                                    "output": report, "mock": agent_result["mock"]})
        except Exception as exc:
            result["states"]["reporter"] = "failed"
            result["report_status"] = "failed"
            result["status"] = "report_failed"
            result["trace"].append({"node_id": "reporter", "status": "failed",
                                    "reason": type(exc).__name__, "error": str(exc)})
        return result

    def run(self, master_output: dict[str, Any]) -> dict[str, Any]:
        graph = build_graph(master_output)
        states: dict[str, str] = {}
        outputs: dict[str, dict[str, Any]] = {}
        trace: list[dict[str, Any]] = []
        events: set[str] = set()
        strategy_applied: str | None = None
        blocked_nodes: set[str] = set()
        active_by_id = {node["node_id"]: node["activation"] != "off" for node in graph}
        for node in graph:
            node_id = node["node_id"]
            activation = node["activation"]
            reason: str | None = None
            if activation == "off":
                reason = "disabled"
            elif node_id != "reporter" and any(dep in blocked_nodes for dep in node["dependencies"] if active_by_id[dep]):
                reason = "upstream_failed"
            elif activation == "conditional" and node["trigger"] not in events:
                reason = "trigger_not_met"
            elif node_id in STRATEGIES and strategy_applied is not None:
                reason = "one_strategy_per_run"
            if reason:
                states[node_id] = "skipped"
                if reason == "upstream_failed":
                    blocked_nodes.add(node_id)
                trace.append({"node_id": node_id, "status": "skipped", "reason": reason})
                continue
            executor = self.executors.get(node_id)
            if executor is None:
                states[node_id] = "failed"
                blocked_nodes.add(node_id)
                trace.append({"node_id": node_id, "status": "failed", "reason": "executor_missing"})
                continue
            module = master_output["modules"].get("training_builder" if node_id == "training_build" else node_id)
            upstream = {dep: outputs[dep] for dep in node["dependencies"] if dep in outputs}
            task_input = {
                "shared_context": master_output["shared_context"],
                "module_context": module["context_summary"] if module else "",
                "module_evidence": list(module["evidence"]) if module else [],
                "default_policy": master_output["default_policy"],
                "upstream": upstream,
                "prior_trace": [dict(entry) for entry in trace] if node_id == "reporter" else [],
            }
            try:
                result = executor(task_input)
                if not isinstance(result, dict):
                    raise TypeError("子模块必须返回对象")
                outputs[node_id] = result
                states[node_id] = "succeeded"
                if node_id == "gpu_monitor":
                    emitted = result.get("events", [])
                    if isinstance(emitted, list):
                        events.update(x for x in emitted if x in {"resource_pressure", "training_anomaly"})
                if node_id in STRATEGIES:
                    strategy_applied = node_id
                trace.append({"node_id": node_id, "status": "succeeded", "input": task_input, "output": result})
            except Exception as exc:
                states[node_id] = "failed"
                blocked_nodes.add(node_id)
                trace.append({"node_id": node_id, "status": "failed", "reason": type(exc).__name__})
        return {"graph": graph, "trace": trace, "outputs": outputs, "states": states,
                "strategy_applied": strategy_applied}


def make_default_mocks(events: list[str] | None = None) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Deterministic stand-ins; they do not train or choose real Hytorch settings."""
    emitted = list(events or [])

    def simple(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def execute(task_input: dict[str, Any]) -> dict[str, Any]:
            return {"mock": True, "agent": name, "received_context": task_input["module_context"],
                    "upstream_agents": list(task_input["upstream"])}
        return execute

    executors = {spec.node_id: simple(spec.node_id) for spec in FULL_GRAPH}

    def benchmark(task_input: dict[str, Any]) -> dict[str, Any]:
        result = simple("benchmark")(task_input)
        result.update({"selection": "mock_benchmark", "selection_reason": "模拟 profile 匹配结果",
                       "dataset_source": "mock_dataset",
                       "dataset_spec": {"source": "mock_dataset", "name": "mock_dataset"},
                       "metrics": ["mock_metric"],
                       "visualizations": ["mock_curve"]})
        return result

    def training_builder(task_input: dict[str, Any]) -> dict[str, Any]:
        result = simple("training_builder")(task_input)
        result["training_config"] = {"mode": "mock_only", "resolved_by": "training_builder"}
        result["train_plan"] = {"config": result["training_config"],
                                "benchmark": task_input["upstream"].get("benchmark")}
        return result

    def training_start(task_input: dict[str, Any]) -> dict[str, Any]:
        result = simple("training_start")(task_input)
        result["session_id"] = f"mock-{task_input.get('run_id', 'legacy')}"
        result["train_plan"] = task_input["upstream"].get("training_build", {}).get("train_plan")
        result["transfer"] = task_input["upstream"].get("transfer_learning")
        return result

    def ps_training(task_input: dict[str, Any]) -> dict[str, Any]:
        result = simple("ps_training")(task_input)
        result["distributed_config"] = {"mode": "mock_ps", "worker_count": 2}
        return result

    def training_build(task_input: dict[str, Any]) -> dict[str, Any]:
        result = simple("training_build")(task_input)
        upstream = task_input["upstream"]
        result["train_plan"] = {"training_config": upstream["training_builder"]["training_config"],
                                "distributed_config": upstream.get("ps_training", {}).get("distributed_config", {"mode": "single"})}
        return result

    def training_finish(task_input: dict[str, Any]) -> dict[str, Any]:
        result = simple("training_finish")(task_input)
        result["training_metrics"] = {"mock_loss": 0.5}
        return result

    def monitor(task_input: dict[str, Any]) -> dict[str, Any]:
        result = simple("gpu_monitor")(task_input)
        result["events"] = emitted
        return result

    def reporter(task_input: dict[str, Any]) -> dict[str, Any]:
        if "run_summary" in task_input["upstream"]:
            return mock_reporter(task_input)
        upstream = task_input["upstream"]
        benchmark_result = upstream.get("benchmark", {})
        builder_result = upstream.get("training_builder", {})
        training_result = upstream.get("training_finish", {})
        return {
            "mock": True,
            "agent": "reporter",
            "module_calls": [x["node_id"] for x in task_input["prior_trace"] if x["status"] == "succeeded"],
            "benchmark": {"selection": benchmark_result.get("selection"),
                          "reason": benchmark_result.get("selection_reason")},
            "training_config": builder_result.get("training_config"),
            "training_metrics": training_result.get("training_metrics"),
            "optimization_trace": [x for x in task_input["prior_trace"] if x["node_id"] in STRATEGIES],
            "training_effect": "mock_only",
            "received_context": task_input["module_context"],
        }

    executors["benchmark"] = benchmark
    executors["training_builder"] = training_builder
    executors["ps_training"] = ps_training
    executors["training_build"] = training_build
    executors["training_start"] = training_start
    executors["training_finish"] = training_finish
    executors["gpu_monitor"] = monitor
    executors["reporter"] = reporter
    return executors
