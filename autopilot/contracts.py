"""The scheduler boundary shared by real agents and deterministic mocks.

Master only routes intent. Each executor owns the interpretation of its own
context and returns an AgentResult; the scheduler never chooses its settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Literal, Protocol, TypedDict


class TaskContext(TypedDict):
    run_id: str
    shared_context: dict[str, Any]
    module_context: str
    module_evidence: list[str]
    default_policy: str
    epoch: int | None
    upstream: dict[str, dict[str, Any]]
    memory_summary: list[dict[str, Any]]
    prior_trace: list[dict[str, Any]]


class AgentResult(TypedDict):
    status: Literal["succeeded", "failed"]
    payload: dict[str, Any]
    events: list[str]
    error: str | None
    mock: bool


@dataclass(frozen=True)
class RunPolicy:
    total_epochs: int
    checkpoint_interval: int
    evaluation_window: int
    workload_key: str
    objective_metric: str
    objective_direction: Literal["minimize", "maximize"]

    def __post_init__(self) -> None:
        for name in ("total_epochs", "checkpoint_interval", "evaluation_window"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ContractError(f"RunPolicy.{name} 必须为正整数")
        if self.evaluation_window % self.checkpoint_interval:
            raise ContractError("evaluation_window 必须是 checkpoint_interval 的整数倍")
        for name in ("workload_key", "objective_metric"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ContractError(f"RunPolicy.{name} 必须为非空字符串")
        if self.objective_direction not in {"minimize", "maximize"}:
            raise ContractError("RunPolicy.objective_direction 无效")


class TrainingSnapshot(TypedDict):
    epoch: int
    metrics: dict[str, float]
    throughput: float
    elapsed_seconds: float
    resources: dict[str, float]
    events: list[str]
    status: Literal["running", "completed", "failed"]
    error: str | None
    mock: bool


class TrainingSessionRunner(Protocol):
    def start(self, session: dict[str, Any], policy: RunPolicy) -> None: ...
    def advance_to_next_checkpoint(self, interval: int) -> TrainingSnapshot: ...


class StrategySessionRunner(TrainingSessionRunner, Protocol):
    def apply_strategy(self, change: dict[str, Any]) -> None: ...
    def rollback_strategy(self, change: dict[str, Any]) -> None: ...


class StrategyRecord(TypedDict):
    run_id: str
    workload_key: str
    objective_metric: str
    objective_direction: Literal["minimize", "maximize"]
    agent_id: str
    strategy_id: str
    applied_epoch: int
    evaluated_epoch: int
    change: dict[str, Any]
    before_value: float
    after_value: float
    effect: float
    accepted: bool
    outcome: Literal["accepted", "rolled_back", "rollback_failed"]
    mock: bool


def validate_strategy_change(raw: Any) -> dict[str, Any]:
    """A proposal may change exactly one named configuration value."""
    if not isinstance(raw, dict) or set(raw) != {"parameter", "before", "after"}:
        raise ContractError("策略改动必须且只能包含 parameter、before、after")
    if not isinstance(raw["parameter"], str) or not raw["parameter"].strip():
        raise ContractError("策略改动的 parameter 无效")
    for name in ("before", "after"):
        value = raw[name]
        if type(value) not in {str, int, float, bool} or (type(value) is float and not isfinite(value)):
            raise ContractError(f"策略改动的 {name} 必须为有限的 JSON 标量")
    if raw["before"] == raw["after"]:
        raise ContractError("策略改动前后值必须不同")
    return raw


def validate_training_snapshot(raw: Any, previous_epoch: int, policy: RunPolicy) -> TrainingSnapshot:
    required = {"epoch", "metrics", "throughput", "elapsed_seconds", "resources", "events", "status", "error", "mock"}
    if not isinstance(raw, dict) or set(raw) != required:
        raise ContractError("TrainingSnapshot 字段不匹配")
    target = min(((previous_epoch // policy.checkpoint_interval) + 1) * policy.checkpoint_interval,
                 policy.total_epochs)
    epoch = raw["epoch"]
    if type(epoch) is not int or not previous_epoch < epoch <= target:
        raise ContractError("TrainingSnapshot.epoch 不在本次推进范围内")
    status = raw["status"]
    if status not in {"running", "completed", "failed"}:
        raise ContractError("TrainingSnapshot.status 无效")
    if status != "failed" and epoch != target:
        raise ContractError("非失败快照必须到达下一个检查点")
    if (status == "completed") != (epoch == policy.total_epochs and status != "failed"):
        raise ContractError("完成状态与最终轮数不一致")
    if (status == "failed") != (isinstance(raw["error"], str) and bool(raw["error"])):
        raise ContractError("失败状态与 error 不一致")
    for name in ("metrics", "resources"):
        values = raw[name]
        if not isinstance(values, dict) or not all(
            isinstance(k, str) and k and type(v) in {int, float} and isfinite(v)
            for k, v in values.items()
        ):
            raise ContractError(f"TrainingSnapshot.{name} 无效")
    for name in ("throughput", "elapsed_seconds"):
        value = raw[name]
        if type(value) not in {int, float} or not isfinite(value) or value < 0:
            raise ContractError(f"TrainingSnapshot.{name} 无效")
    if not isinstance(raw["events"], list) or not all(isinstance(x, str) for x in raw["events"]):
        raise ContractError("TrainingSnapshot.events 无效")
    if not isinstance(raw["mock"], bool):
        raise ContractError("TrainingSnapshot.mock 无效")
    return raw


class ContractError(ValueError):
    """An Autopilot value violates a shared contract."""


def validate_benchmark_data_paths(dataset: dict, evidence: list[str]) -> None:
    """Check that explicitly extracted dataset paths occur in the supplied evidence."""
    source = dataset.get("source")
    params = source.get("params") if isinstance(source, dict) else None
    for section, key, field in (
        (params, "data_dir", "dataset.source.params.data_dir"),
        (dataset.get("split"), "path", "dataset.split.path"),
    ):
        if isinstance(section, dict) and key in section:
            path = section[key]
            if not isinstance(path, str) or not path.strip():
                raise ContractError(f"{field} 缺少有效值，请提供非空字符串")
            if not any(path.strip() in quote for quote in evidence):
                raise ContractError(f"{field} 必须来自对应的原文依据")


def normalize_agent_result(raw: Any) -> AgentResult:
    """Validate the v1 envelope; wrap legacy dict mocks during migration."""
    if not isinstance(raw, dict):
        raise ContractError("子模块必须返回 JSON 对象")
    if "status" not in raw:
        return {"status": "succeeded", "payload": raw, "events": [],
                "error": None, "mock": raw.get("mock") is True}
    required = {"status", "payload", "events", "error", "mock"}
    if set(raw) != required:
        raise ContractError("AgentResult 字段不匹配")
    if raw["status"] not in {"succeeded", "failed"}:
        raise ContractError("AgentResult.status 无效")
    if not isinstance(raw["payload"], dict):
        raise ContractError("AgentResult.payload 必须为对象")
    if not isinstance(raw["events"], list) or not all(isinstance(x, str) for x in raw["events"]):
        raise ContractError("AgentResult.events 必须为字符串数组")
    if raw["error"] is not None and not isinstance(raw["error"], str):
        raise ContractError("AgentResult.error 必须为字符串或 null")
    if not isinstance(raw["mock"], bool):
        raise ContractError("AgentResult.mock 必须为布尔值")
    if raw["status"] == "failed" and not raw["error"]:
        raise ContractError("失败结果必须提供 error")
    if raw["status"] == "succeeded" and raw["error"] is not None:
        raise ContractError("成功结果不能提供 error")
    return raw
