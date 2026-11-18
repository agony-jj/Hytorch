"""Deterministic v1 Reporter mock and its output contract."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .contracts import AgentResult, ContractError, TaskContext


REPORT_FIELDS = {"schema_version", "run_id", "run_status", "mock", "task_summary",
                 "module_calls", "agent_trace", "node_states", "benchmark", "training", "optimization",
                 "failures", "memory_incomplete"}


def validate_report(raw: Any, run_id: str, run_status: str,
                    source_context: TaskContext | None = None) -> dict[str, Any]:
    """Reject a malformed or mismatched report instead of claiming success."""
    if not isinstance(raw, dict) or set(raw) != REPORT_FIELDS:
        raise ContractError("Reporter 输出字段不匹配")
    if raw["schema_version"] != "1.0" or raw["run_id"] != run_id or raw["run_status"] != run_status:
        raise ContractError("Reporter 报告身份或执行状态不匹配")
    if not isinstance(raw["mock"], bool) or not isinstance(raw["memory_incomplete"], bool):
        raise ContractError("Reporter 布尔标记无效")
    if not isinstance(raw["task_summary"], str):
        raise ContractError("Reporter 任务摘要无效")
    if not isinstance(raw["module_calls"], list) or not all(
        isinstance(x, dict) and set(x) == {"node_id", "epoch", "mock"}
        and isinstance(x["node_id"], str) and (x["epoch"] is None or type(x["epoch"]) is int)
        and isinstance(x["mock"], bool) for x in raw["module_calls"]
    ):
        raise ContractError("Reporter 模块调用列表无效")
    if not isinstance(raw["agent_trace"], list) or not all(
        isinstance(x, dict) and set(x) == {"node_id", "status", "epoch", "reason", "error", "mock", "output"}
        for x in raw["agent_trace"]
    ):
        raise ContractError("Reporter Agent trace 无效")
    if not isinstance(raw["node_states"], dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw["node_states"].items()
    ):
        raise ContractError("Reporter 节点状态无效")
    if raw["benchmark"] is not None and not isinstance(raw["benchmark"], dict):
        raise ContractError("Reporter Benchmark 摘要无效")
    if not isinstance(raw["training"], dict) or not isinstance(raw["optimization"], dict):
        raise ContractError("Reporter 训练或优化摘要无效")
    if not isinstance(raw["failures"], list) or not all(isinstance(x, dict) for x in raw["failures"]):
        raise ContractError("Reporter 失败摘要无效")
    if source_context is not None:
        expected = mock_reporter(source_context)["payload"]
        for name in sorted(REPORT_FIELDS - {"schema_version", "run_id", "run_status"}):
            if raw[name] != expected[name]:
                raise ContractError(f"Reporter.{name} 与执行记录不一致")
    return raw


def mock_reporter(context: TaskContext) -> AgentResult:
    """Summarize executed facts without inventing metrics or optimization effects."""
    upstream = context["upstream"]
    run_summary = upstream["run_summary"]
    trace = context["prior_trace"]
    benchmark = upstream.get("benchmark")
    builder = upstream.get("training_builder")
    session = upstream.get("training_start")
    final = upstream.get("training_finish")
    graph_ids = set(run_summary["states"])
    calls = [{"node_id": item["node_id"], "epoch": item.get("epoch"),
              "mock": item.get("mock", False)}
             for item in trace if item.get("status") == "succeeded" and item.get("node_id") in graph_ids]
    agent_trace = [
        {"node_id": item["node_id"], "status": item["status"], "epoch": item.get("epoch"),
         "reason": item.get("reason"), "error": item.get("error"),
         "mock": item.get("mock", False), "output": deepcopy(item.get("output"))}
        for item in trace if item.get("node_id") in graph_ids
    ]
    failures = [{"node_id": item["node_id"], "epoch": item.get("epoch"),
                 "reason": item.get("reason"), "error": item.get("error")}
                for item in trace if item.get("status") == "failed"]
    benchmark_summary = None if benchmark is None else {
        "selection": benchmark.get("selection"), "selection_reason": benchmark.get("selection_reason"),
        "dataset_spec": benchmark.get("dataset_spec"), "metrics": benchmark.get("metrics"),
        "visualizations": benchmark.get("visualizations"), "mock": benchmark.get("mock", False),
    }
    training = {
        "config": builder.get("training_config") if builder else None,
        "train_plan": upstream.get("training_build", {}).get("train_plan"),
        "distributed_config": upstream.get("training_build", {}).get("train_plan", {}).get("distributed_config"),
        "session_id": session.get("session_id") if session else None,
        "transfer": upstream.get("transfer_learning"),
        "final_metrics": final.get("metrics") if final else None,
        "final_epoch": final.get("epoch") if final else None,
        "last_observed_metrics": (run_summary["checkpoints"][-1]["snapshot"]["metrics"]
                                  if run_summary["checkpoints"] else None),
        "checkpoints": [{"epoch": item["snapshot"]["epoch"],
                         "status": item["snapshot"]["status"],
                         "metrics": item["snapshot"]["metrics"],
                         "observed_events": item["observed_events"]}
                        for item in run_summary["checkpoints"]],
    }
    optimization_trace = [
        {"node_id": item["node_id"], "status": item["status"], "epoch": item.get("epoch"),
         "reason": item.get("reason"), "strategy_id": item.get("strategy_id")}
        for item in trace if item.get("node_id") in {"operator_optimization", "strategy_selection"}
    ]
    report = {
        "schema_version": "1.0", "run_id": context["run_id"],
        "run_status": run_summary["execution_status"], "mock": True,
        "task_summary": context["shared_context"]["summary"], "module_calls": calls,
        "agent_trace": agent_trace,
        "node_states": deepcopy(run_summary["states"]), "benchmark": benchmark_summary,
        "training": training,
        "optimization": {"records": deepcopy(run_summary["strategy_records"]),
                         "unevaluated": deepcopy(run_summary["unevaluated_strategies"]),
                         "trace": optimization_trace},
        "failures": failures, "memory_incomplete": run_summary["memory_incomplete"],
    }
    return {"status": "succeeded", "payload": report, "events": [], "error": None, "mock": True}
