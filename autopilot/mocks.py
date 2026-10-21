"""Deterministic fixtures for scheduler development; no training or GPU work."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from typing import Any, Mapping, Sequence

from .contracts import (AgentResult, ContractError, RunPolicy, TaskContext, TrainingSnapshot,
                        normalize_agent_result, validate_strategy_change)


class ScriptedAgent:
    """Return the next configured result and retain every received context."""

    def __init__(self, responses: Sequence[AgentResult], *, expected_epochs: Sequence[int | None] | None = None):
        if not responses:
            raise ContractError("ScriptedAgent 至少需要一个响应")
        if expected_epochs is not None and len(expected_epochs) != len(responses):
            raise ContractError("预期 epoch 数量必须与响应数量相同")
        self.responses = [deepcopy(normalize_agent_result(x)) for x in responses]
        self.expected_epochs = list(expected_epochs) if expected_epochs is not None else None
        self.calls: list[TaskContext] = []

    def __call__(self, context: TaskContext) -> AgentResult:
        index = len(self.calls)
        if index >= len(self.responses):
            raise ContractError("ScriptedAgent 响应已耗尽")
        if self.expected_epochs is not None and context["epoch"] != self.expected_epochs[index]:
            raise ContractError(f"ScriptedAgent 预期 epoch={self.expected_epochs[index]}")
        self.calls.append(deepcopy(context))
        return deepcopy(self.responses[index])


class TrainingRunner:
    """Advance a preset per-epoch series to the next checkpoint or terminal epoch."""

    def __init__(self, frames: Sequence[Mapping[str, Any]]):
        self.frames = [self._validate_frame(x) for x in frames]
        self.epoch = 0
        self.policy: RunPolicy | None = None
        self.session: dict[str, Any] | None = None
        self.advance_calls = 0
        self.last_snapshot: TrainingSnapshot | None = None
        self.active_config: dict[str, Any] = {}
        self.change_log: list[dict[str, Any]] = []

    @staticmethod
    def _validate_frame(frame: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(frame, Mapping):
            raise ContractError("训练 fixture 的每轮数据必须为对象")
        required = {"metrics", "throughput", "elapsed_seconds", "resources"}
        if not required <= set(frame) or set(frame) - (required | {"events", "failed", "error"}):
            raise ContractError("训练 fixture 字段无效")
        for name in ("metrics", "resources"):
            values = frame[name]
            if not isinstance(values, Mapping) or not all(
                isinstance(k, str) and k and type(v) in {int, float} and isfinite(v)
                for k, v in values.items()
            ):
                raise ContractError(f"训练 fixture 的 {name} 无效")
        for name in ("throughput", "elapsed_seconds"):
            value = frame[name]
            if type(value) not in {int, float} or not isfinite(value) or value < 0:
                raise ContractError(f"训练 fixture 的 {name} 无效")
        events = frame.get("events", [])
        if not isinstance(events, list) or not all(isinstance(x, str) for x in events):
            raise ContractError("训练 fixture 的 events 无效")
        failed = frame.get("failed", False)
        error = frame.get("error")
        if not isinstance(failed, bool) or (failed and (not isinstance(error, str) or not error)) or (not failed and error is not None):
            raise ContractError("训练 fixture 的失败状态与 error 不一致")
        return deepcopy(dict(frame))

    def start(self, session: dict[str, Any], policy: RunPolicy) -> None:
        if self.policy is not None:
            raise ContractError("训练会话只能启动一次")
        if not isinstance(session, dict) or not session:
            raise ContractError("训练会话描述不能为空")
        if not isinstance(policy, RunPolicy):
            raise ContractError("训练策略必须是 RunPolicy")
        if len(self.frames) != policy.total_epochs:
            raise ContractError("训练 fixture 轮数与 RunPolicy.total_epochs 不一致")
        elapsed = [frame["elapsed_seconds"] for frame in self.frames]
        if elapsed != sorted(elapsed):
            raise ContractError("elapsed_seconds 必须随 epoch 单调不减")
        self.session = deepcopy(session)
        self.policy = policy

    def advance_to_next_checkpoint(self, interval: int) -> TrainingSnapshot:
        if self.policy is None or self.session is None:
            raise ContractError("训练会话尚未启动")
        if type(interval) is not int or interval != self.policy.checkpoint_interval:
            raise ContractError("检查间隔与 RunPolicy 不一致")
        if self.last_snapshot is not None and self.last_snapshot["status"] != "running":
            raise ContractError("训练已结束，不能继续推进")
        target = min(((self.epoch // interval) + 1) * interval, self.policy.total_epochs)
        self.advance_calls += 1
        while self.epoch < target:
            self.epoch += 1
            frame = self.frames[self.epoch - 1]
            if frame.get("failed", False):
                self.last_snapshot = self._snapshot(frame, "failed")
                return deepcopy(self.last_snapshot)
        frame = self.frames[self.epoch - 1]
        status = "completed" if self.epoch == self.policy.total_epochs else "running"
        self.last_snapshot = self._snapshot(frame, status)
        return deepcopy(self.last_snapshot)

    def _snapshot(self, frame: dict[str, Any], status: str) -> TrainingSnapshot:
        return {"epoch": self.epoch, "metrics": deepcopy(dict(frame["metrics"])),
                "throughput": float(frame["throughput"]), "elapsed_seconds": float(frame["elapsed_seconds"]),
                "resources": deepcopy(dict(frame["resources"])), "events": list(frame.get("events", [])),
                "status": status, "error": frame.get("error"), "mock": True}

    def apply_strategy(self, change: dict[str, Any]) -> None:
        if self.policy is None or self.last_snapshot is None or self.last_snapshot["status"] != "running":
            raise ContractError("只能在训练中的检查点应用策略")
        validate_strategy_change(change)
        parameter = change["parameter"]
        if parameter in self.active_config and self.active_config[parameter] != change["before"]:
            raise ContractError("策略改动的 before 与当前模拟配置不一致")
        self.active_config[parameter] = deepcopy(change["after"])
        self.change_log.append({"action": "apply", "epoch": self.epoch, "change": deepcopy(change)})

    def rollback_strategy(self, change: dict[str, Any]) -> None:
        validate_strategy_change(change)
        parameter = change["parameter"]
        if self.active_config.get(parameter) != change["after"]:
            raise ContractError("回退目标与当前模拟配置不一致")
        self.active_config[parameter] = deepcopy(change["before"])
        self.change_log.append({"action": "rollback", "epoch": self.epoch, "change": deepcopy(change)})
