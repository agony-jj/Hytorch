"""Programmatic single-strategy selection and evaluation at training checkpoints."""

from __future__ import annotations

from math import isfinite
from typing import Any, Callable

from .contracts import (RunPolicy, StrategyRecord, TaskContext, TrainingSnapshot,
                        normalize_agent_result, validate_strategy_change)
from .memory import StrategyMemory


STRATEGY_ORDER = ("operator_optimization", "ps_training")


class StrategyController:
    def __init__(self, *, policy: RunPolicy, memory: StrategyMemory, runner: Any,
                 executors: dict[str, Callable], master_output: dict[str, Any], result: dict[str, Any]):
        self.policy = policy
        self.memory = memory
        self.runner = runner
        self.executors = executors
        self.master_output = master_output
        self.result = result
        self.nodes = {x["node_id"]: x for x in result["graph"]}
        self.pending: dict[str, Any] | None = None
        self.selection_disabled = False
        result["strategy_records"] = []
        result["unevaluated_strategies"] = []
        result["memory_incomplete"] = False
        result["pending_strategy"] = None

    def _trace(self, node_id: str, status: str, **fields: Any) -> None:
        self.result["trace"].append({"node_id": node_id, "status": status, **fields})

    def _objective_value(self, snapshot: TrainingSnapshot) -> float | None:
        name = self.policy.objective_metric
        if name in snapshot["metrics"]:
            return snapshot["metrics"][name]
        if name == "throughput":
            return snapshot["throughput"]
        return snapshot["resources"].get(name)

    def on_snapshot(self, snapshot: TrainingSnapshot, checkpoint: dict[str, Any]) -> None:
        pending = self.pending
        if pending is None:
            return
        if snapshot["status"] == "failed":
            unevaluated = {"agent_id": pending["agent_id"], "strategy_id": pending["strategy_id"],
                           "applied_epoch": pending["applied_epoch"], "reason": "training_failed"}
            self.result["unevaluated_strategies"].append(unevaluated)
            checkpoint["strategy_actions"].append({"action": "unevaluated", **unevaluated})
            self._trace(pending["agent_id"], "unevaluated", epoch=snapshot["epoch"],
                        reason="training_failed", strategy_id=pending["strategy_id"])
            self.pending = None
            self.result["pending_strategy"] = None
            return
        if snapshot["epoch"] < pending["evaluate_at"]:
            return
        metric = self._objective_value(snapshot)
        if metric is None:
            try:
                self.runner.rollback_strategy(pending["change"])
            except Exception as exc:
                self._trace(pending["agent_id"], "failed", epoch=snapshot["epoch"],
                            reason="rollback_failed", error=str(exc))
            unevaluated = {"agent_id": pending["agent_id"], "strategy_id": pending["strategy_id"],
                           "applied_epoch": pending["applied_epoch"], "reason": "objective_metric_missing"}
            self.result["unevaluated_strategies"].append(unevaluated)
            checkpoint["strategy_actions"].append({"action": "unevaluated", **unevaluated})
            self._trace(pending["agent_id"], "unevaluated", epoch=snapshot["epoch"],
                        reason="objective_metric_missing", strategy_id=pending["strategy_id"])
            self.selection_disabled = True
            self.pending = None
            self.result["pending_strategy"] = None
            return
        before = pending["before_value"]
        effect = float(before - metric if self.policy.objective_direction == "minimize" else metric - before)
        accepted = effect > 0
        outcome = "accepted" if accepted else "rolled_back"
        if not accepted:
            try:
                self.runner.rollback_strategy(pending["change"])
            except Exception as exc:
                outcome = "rollback_failed"
                self.selection_disabled = True
                self._trace(pending["agent_id"], "failed", epoch=snapshot["epoch"],
                            reason="rollback_failed", error=str(exc))
        record: StrategyRecord = {
            "run_id": self.result["run_id"], "workload_key": self.policy.workload_key,
            "objective_metric": self.policy.objective_metric,
            "objective_direction": self.policy.objective_direction,
            "agent_id": pending["agent_id"], "strategy_id": pending["strategy_id"],
            "applied_epoch": pending["applied_epoch"], "evaluated_epoch": snapshot["epoch"],
            "change": pending["change"], "before_value": float(before), "after_value": float(metric),
            "effect": effect, "accepted": accepted, "outcome": outcome,
            "mock": pending["mock"] or snapshot["mock"],
        }
        self.result["strategy_records"].append(record)
        action = {"action": "evaluated", "record": record, "persisted": False}
        checkpoint["strategy_actions"].append(action)
        self._trace(pending["agent_id"], "evaluated", epoch=snapshot["epoch"], record=record)
        try:
            self.memory.append(record)
            action["persisted"] = True
            self._trace("memory", "succeeded", epoch=snapshot["epoch"], strategy_id=pending["strategy_id"])
        except Exception as exc:
            self.result["memory_incomplete"] = True
            self._trace("memory", "failed", epoch=snapshot["epoch"], reason="write_failed",
                        error=str(exc), strategy_id=pending["strategy_id"])
        self.pending = None
        self.result["pending_strategy"] = None

    def on_monitor(self, checkpoint: dict[str, Any]) -> None:
        snapshot = checkpoint["snapshot"]
        events = checkpoint["observed_events"]
        if not events or self.selection_disabled:
            return
        epoch = snapshot["epoch"]
        if self.pending is not None:
            self._trace("strategy_selection", "skipped", epoch=epoch, reason="strategy_pending")
            return
        candidates = [name for name in STRATEGY_ORDER
                      if self.nodes[name]["activation"] == "on"
                      or (self.nodes[name]["activation"] == "conditional"
                          and self.nodes[name]["trigger"] in events)]
        if not candidates:
            self._trace("strategy_selection", "skipped", epoch=epoch, reason="no_enabled_strategy")
            return
        if epoch + self.policy.evaluation_window > self.policy.total_epochs:
            self._trace("strategy_selection", "skipped", epoch=epoch, reason="no_evaluation_window",
                        candidates=candidates)
            return
        before = self._objective_value(snapshot)
        if before is None or not isfinite(before):
            self._trace("strategy_selection", "skipped", epoch=epoch, reason="objective_metric_missing")
            return
        try:
            history = self.memory.list_records(self.policy.workload_key, self.policy.objective_metric,
                                               self.policy.objective_direction)
        except Exception as exc:
            history = []
            self.result["memory_incomplete"] = True
            self._trace("memory", "failed", epoch=epoch, reason="read_failed", error=str(exc))
        scores = {name: self._mean_effect(history, name) for name in candidates}
        selected = min(candidates, key=lambda name: (-scores[name], STRATEGY_ORDER.index(name)))
        self._trace("strategy_selection", "succeeded", epoch=epoch, selected=selected,
                    scores=scores, events=list(events))
        executor = self.executors.get(selected)
        if executor is None:
            self.result["states"][selected] = "failed"
            self._trace(selected, "failed", epoch=epoch, reason="executor_missing")
            return
        module = self.master_output["modules"][selected]
        task_input: TaskContext = {
            "run_id": self.result["run_id"], "shared_context": self.master_output["shared_context"],
            "module_context": module["context_summary"], "module_evidence": list(module["evidence"]),
            "default_policy": self.master_output["default_policy"], "epoch": epoch,
            "upstream": {"gpu_monitor": checkpoint["monitor"], "training_snapshot": snapshot,
                         "training_start": self.result["training_session"]},
            "memory_summary": history, "prior_trace": [],
        }
        try:
            agent_result = normalize_agent_result(executor(task_input))
            if agent_result["status"] == "failed":
                self.result["states"][selected] = "failed"
                self._trace(selected, "failed", epoch=epoch, reason="agent_failed",
                            error=agent_result["error"], mock=agent_result["mock"])
                return
            payload = agent_result["payload"]
            if set(payload) != {"strategy_id", "change"} or not isinstance(payload["strategy_id"], str) or not payload["strategy_id"].strip():
                raise ValueError("优化 Agent 必须返回 strategy_id 和唯一 change")
            change = validate_strategy_change(payload["change"])
            self.runner.apply_strategy(change)
            self.pending = {"agent_id": selected, "strategy_id": payload["strategy_id"],
                            "change": change, "applied_epoch": epoch,
                            "evaluate_at": epoch + self.policy.evaluation_window,
                            "before_value": float(before), "mock": agent_result["mock"]}
            self.result["pending_strategy"] = dict(self.pending)
            self.result["states"][selected] = "succeeded"
            self.result["outputs"][selected] = payload
            checkpoint["strategy_actions"].append({"action": "applied", "agent_id": selected,
                                                   "strategy_id": payload["strategy_id"], "change": change})
            self._trace(selected, "succeeded", epoch=epoch, input=task_input,
                        output=payload, mock=agent_result["mock"])
        except Exception as exc:
            self.result["states"][selected] = "failed"
            self._trace(selected, "failed", epoch=epoch, reason=type(exc).__name__, error=str(exc))

    @staticmethod
    def _mean_effect(history: list[StrategyRecord], agent_id: str) -> float:
        effects = [x["effect"] for x in history if x["agent_id"] == agent_id]
        return sum(effects) / len(effects) if effects else 0.0

    def finalize(self) -> None:
        for name in STRATEGY_ORDER:
            if self.result["states"][name] == "not_started":
                self.result["states"][name] = "skipped"
                reason = "disabled" if self.nodes[name]["activation"] == "off" else "no_matching_event"
                self._trace(name, "skipped", reason=reason)

    def abort(self, epoch: int, reason: str) -> None:
        if self.pending is None:
            return
        pending = self.pending
        unevaluated = {"agent_id": pending["agent_id"], "strategy_id": pending["strategy_id"],
                       "applied_epoch": pending["applied_epoch"], "reason": reason}
        self.result["unevaluated_strategies"].append(unevaluated)
        self._trace(pending["agent_id"], "unevaluated", epoch=epoch, reason=reason,
                    strategy_id=pending["strategy_id"])
        self.pending = None
        self.result["pending_strategy"] = None
