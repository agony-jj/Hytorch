"""Minimal evaluated-strategy history; no raw prompts or credentials are stored."""

from __future__ import annotations

from copy import deepcopy
import json
from math import isfinite
from pathlib import Path
from typing import Any, Protocol

from .contracts import StrategyRecord, validate_strategy_change


class MemoryStoreError(ValueError):
    pass


class StrategyMemory(Protocol):
    def append(self, record: StrategyRecord) -> None: ...
    def list_records(self, workload_key: str, objective_metric: str,
                     objective_direction: str) -> list[StrategyRecord]: ...


RECORD_FIELDS = {"run_id", "workload_key", "objective_metric", "objective_direction", "agent_id",
                 "strategy_id", "applied_epoch", "evaluated_epoch", "change", "before_value",
                 "after_value", "effect", "accepted", "outcome", "mock"}


def validate_record(raw: Any) -> StrategyRecord:
    if not isinstance(raw, dict) or set(raw) != RECORD_FIELDS:
        raise MemoryStoreError("StrategyRecord 字段不匹配")
    for name in ("run_id", "workload_key", "objective_metric", "agent_id", "strategy_id"):
        if not isinstance(raw[name], str) or not raw[name].strip():
            raise MemoryStoreError(f"StrategyRecord.{name} 无效")
    if raw["objective_direction"] not in {"minimize", "maximize"}:
        raise MemoryStoreError("StrategyRecord.objective_direction 无效")
    if raw["agent_id"] not in {"operator_optimization", "ps_training"}:
        raise MemoryStoreError("StrategyRecord.agent_id 无效")
    for name in ("applied_epoch", "evaluated_epoch"):
        if type(raw[name]) is not int or raw[name] <= 0:
            raise MemoryStoreError(f"StrategyRecord.{name} 无效")
    if raw["evaluated_epoch"] <= raw["applied_epoch"]:
        raise MemoryStoreError("评估轮次必须晚于应用轮次")
    try:
        validate_strategy_change(raw["change"])
    except ValueError as exc:
        raise MemoryStoreError(str(exc)) from exc
    for name in ("before_value", "after_value", "effect"):
        value = raw[name]
        if type(value) not in {int, float} or not isfinite(value):
            raise MemoryStoreError(f"StrategyRecord.{name} 无效")
    if type(raw["accepted"]) is not bool or type(raw["mock"]) is not bool:
        raise MemoryStoreError("StrategyRecord 布尔标记无效")
    if raw["outcome"] not in {"accepted", "rolled_back", "rollback_failed"}:
        raise MemoryStoreError("StrategyRecord.outcome 无效")
    if raw["accepted"] != (raw["outcome"] == "accepted"):
        raise MemoryStoreError("StrategyRecord 采纳标记与 outcome 不一致")
    return raw


def _matching(records: list[StrategyRecord], workload_key: str, objective_metric: str,
              objective_direction: str) -> list[StrategyRecord]:
    return [deepcopy(x) for x in records if x["workload_key"] == workload_key
            and x["objective_metric"] == objective_metric
            and x["objective_direction"] == objective_direction]


class InMemoryMemory:
    def __init__(self, records: list[StrategyRecord] | None = None):
        self.records = [deepcopy(validate_record(x)) for x in (records or [])]

    def append(self, record: StrategyRecord) -> None:
        self.records.append(deepcopy(validate_record(record)))

    def list_records(self, workload_key: str, objective_metric: str,
                     objective_direction: str) -> list[StrategyRecord]:
        return _matching(self.records, workload_key, objective_metric, objective_direction)


class JsonlMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def append(self, record: StrategyRecord) -> None:
        validate_record(record)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            raise MemoryStoreError(f"Memory 写入失败：{exc}") from exc

    def list_records(self, workload_key: str, objective_metric: str,
                     objective_direction: str) -> list[StrategyRecord]:
        if not self.path.exists():
            return []
        records: list[StrategyRecord] = []
        try:
            with self.path.open("r", encoding="utf-8") as file:
                for line_number, line in enumerate(file, 1):
                    if not line.strip():
                        continue
                    try:
                        records.append(validate_record(json.loads(line)))
                    except (ValueError, TypeError) as exc:
                        raise MemoryStoreError(f"Memory 第 {line_number} 行无效：{exc}") from exc
        except OSError as exc:
            raise MemoryStoreError(f"Memory 读取失败：{exc}") from exc
        return _matching(records, workload_key, objective_metric, objective_direction)
