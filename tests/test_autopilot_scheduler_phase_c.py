"""Offline integration tests for single-strategy control and Memory."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys

from autopilot.master import Master
from autopilot.memory import InMemoryMemory, JsonlMemory, MemoryStoreError
from autopilot.mocks import ScriptedAgent, TrainingRunner
from autopilot.contracts import RunPolicy
from autopilot.workflow import Scheduler, make_default_mocks


class FakeModel:
    def __init__(self, modules):
        self.modules = modules

    def complete(self, _messages):
        return json.dumps({"primary_intent": "train", "summary": "训练分类模型并优化资源",
                           "modules": self.modules, "missing": []}, ensure_ascii=False)


def master(*, operator=True, ps=False):
    pieces = ["训练分类模型"]
    modules = {}
    if operator:
        phrase = "显存紧张时优化算子"
        pieces.append(phrase)
        modules["operator_optimization"] = {"request": "conditional", "context_summary": phrase,
                                             "evidence": [phrase], "trigger": "resource_pressure"}
    if ps:
        phrase = "显存紧张时调整并行训练"
        pieces.append(phrase)
        modules["ps_training"] = {"request": "conditional", "context_summary": phrase,
                                  "evidence": [phrase], "trigger": "resource_pressure"}
    return Master(FakeModel(modules)).analyze("，".join(pieces), default_policy="allowed")


def policy(total=5, interval=2, window=2):
    return RunPolicy(total, interval, window, "classification", "loss", "minimize")


def frames(losses, *, fail_epoch=None):
    return [{"metrics": {"loss": loss}, "throughput": 100.0,
             "elapsed_seconds": float(epoch), "resources": {"gpu_memory_mb": 1000.0},
             "failed": epoch == fail_epoch,
             **({"error": "training fixture failure"} if epoch == fail_epoch else {})}
            for epoch, loss in enumerate(losses, 1)]


def response(strategy_id, parameter="batch_size", before=32, after=64):
    return {"status": "succeeded", "payload": {"strategy_id": strategy_id,
            "change": {"parameter": parameter, "before": before, "after": after}},
            "events": [], "error": None, "mock": True}


def monitor_responses(count, *, pressure=True):
    return [{"status": "succeeded", "payload": {"gpu_memory_mb": 1000.0},
             "events": ["resource_pressure"] if pressure else [], "error": None, "mock": True}
            for _ in range(count)]


class StrategyStageTests(unittest.TestCase):
    def run_case(self, master_output, losses, memory, *, window=2, monitor=None,
                 operator=None, ps=None, run_id="phase-c", fail_epoch=None):
        executors = make_default_mocks()
        executors["gpu_monitor"] = monitor or ScriptedAgent(monitor_responses((len(losses) - 1) // 2),
                                                               expected_epochs=list(range(2, len(losses), 2)))
        if operator is not None:
            executors["operator_optimization"] = operator
        if ps is not None:
            executors["ps_training"] = ps
        runner = TrainingRunner(frames(losses, fail_epoch=fail_epoch))
        result = Scheduler(executors).run_optimization_stage(
            master_output, policy(len(losses), 2, window), runner, memory, run_id=run_id)
        return result, runner

    def test_one_change_is_evaluated_then_persisted(self):
        memory = InMemoryMemory()
        agent = ScriptedAgent([response("double_batch")], expected_epochs=[2])
        result, runner = self.run_case(master(), [1.0, 0.8, 0.7, 0.5, 0.4], memory, operator=agent)
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual([x["epoch"] for x in agent.calls], [2])
        self.assertEqual([x["action"] for x in runner.change_log], ["apply"])
        self.assertEqual(len(memory.records), 1)
        record = memory.records[0]
        self.assertEqual((record["applied_epoch"], record["evaluated_epoch"]), (2, 4))
        self.assertAlmostEqual(record["effect"], 0.3)
        self.assertEqual(record["outcome"], "accepted")
        self.assertEqual(result["pending_strategy"], None)
        self.assertIn("no_evaluation_window", [x.get("reason") for x in result["trace"]])
        self.assertEqual(result["states"]["ps_training"], "skipped")

    def test_pending_strategy_blocks_second_application(self):
        memory = InMemoryMemory()
        agent = ScriptedAgent([response("first")], expected_epochs=[2])
        result, runner = self.run_case(master(), [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3],
                                       memory, window=4, operator=agent)
        self.assertEqual([x["epoch"] for x in agent.calls], [2])
        self.assertEqual([x["action"] for x in runner.change_log], ["apply"])
        self.assertEqual(memory.records[0]["evaluated_epoch"], 6)
        self.assertIn("strategy_pending", [x.get("reason") for x in result["trace"]])

    def test_negative_effect_rolls_back(self):
        memory = InMemoryMemory()
        agent = ScriptedAgent([response("bad_batch")], expected_epochs=[2])
        result, runner = self.run_case(master(), [0.5, 0.4, 0.5, 0.6, 0.5], memory, operator=agent)
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual([x["action"] for x in runner.change_log], ["apply", "rollback"])
        self.assertEqual(runner.active_config["batch_size"], 32)
        self.assertEqual(memory.records[0]["outcome"], "rolled_back")
        self.assertFalse(memory.records[0]["accepted"])
        self.assertAlmostEqual(memory.records[0]["effect"], -0.2)

    def test_maximize_throughput_objective(self):
        series = frames([1.0, 0.8, 0.7, 0.5, 0.4])
        series[1]["throughput"] = 100.0
        series[3]["throughput"] = 120.0
        executors = make_default_mocks()
        executors["gpu_monitor"] = ScriptedAgent(monitor_responses(2), expected_epochs=[2, 4])
        executors["operator_optimization"] = ScriptedAgent([response("throughput_gain")], expected_epochs=[2])
        memory = InMemoryMemory()
        run_policy = RunPolicy(5, 2, 2, "classification", "throughput", "maximize")
        result = Scheduler(executors).run_optimization_stage(master(), run_policy, TrainingRunner(series),
                                                               memory, run_id="maximize")
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual(memory.records[0]["effect"], 20.0)
        self.assertTrue(memory.records[0]["accepted"])

    def test_training_failure_leaves_pending_unevaluated(self):
        memory = InMemoryMemory()
        agent = ScriptedAgent([response("pending")], expected_epochs=[2])
        result, _ = self.run_case(master(), [1.0, 0.8, 0.7, 0.6, 0.5], memory,
                                  operator=agent, fail_epoch=3)
        self.assertEqual(result["status"], "training_failed")
        self.assertEqual(memory.records, [])
        self.assertEqual(result["unevaluated_strategies"][0]["reason"], "training_failed")
        self.assertIsNone(result["pending_strategy"])

    def test_second_run_prefers_relevant_positive_history(self):
        memory = InMemoryMemory()
        first_ps = ScriptedAgent([response("ps_first", "workers", 2, 4)], expected_epochs=[2])
        first, _ = self.run_case(master(operator=False, ps=True), [1.0, 0.8, 0.7, 0.4, 0.3],
                                 memory, ps=first_ps, run_id="first")
        self.assertEqual(first["strategy_records"][0]["agent_id"], "ps_training")
        # An unrelated workload must not influence the next choice.
        unrelated = dict(memory.records[0], run_id="unrelated", workload_key="other",
                         agent_id="operator_optimization", effect=100.0)
        memory.append(unrelated)
        second_ps = ScriptedAgent([response("ps_second", "workers", 2, 4)], expected_epochs=[2])
        operator = ScriptedAgent([response("operator_unused")], expected_epochs=[2])
        second, _ = self.run_case(master(operator=True, ps=True), [1.0, 0.8, 0.7, 0.5, 0.4],
                                  memory, operator=operator, ps=second_ps, run_id="second")
        self.assertEqual(len(operator.calls), 0)
        self.assertEqual(len(second_ps.calls), 1)
        selection = next(x for x in second["trace"] if x["node_id"] == "strategy_selection" and x["status"] == "succeeded")
        self.assertEqual(selection["selected"], "ps_training")
        self.assertEqual(len(second_ps.calls[0]["memory_summary"]), 1)

    def test_tie_uses_fixed_operator_first(self):
        memory = InMemoryMemory()
        operator = ScriptedAgent([response("operator_first")], expected_epochs=[2])
        ps = ScriptedAgent([response("ps_unused")], expected_epochs=[2])
        result, _ = self.run_case(master(operator=True, ps=True), [1.0, 0.8, 0.7, 0.5, 0.4],
                                  memory, operator=operator, ps=ps)
        self.assertEqual(len(operator.calls), 1)
        self.assertEqual(len(ps.calls), 0)
        self.assertEqual(result["strategy_records"][0]["agent_id"], "operator_optimization")

    def test_two_agents_run_in_separate_evaluation_windows(self):
        memory = InMemoryMemory()
        operator = ScriptedAgent([response("operator_bad")], expected_epochs=[2])
        ps = ScriptedAgent([response("ps_good", "workers", 2, 4)], expected_epochs=[4])
        result, runner = self.run_case(master(operator=True, ps=True),
                                       [1.0, 0.8, 0.85, 0.9, 0.8, 0.7, 0.6],
                                       memory, operator=operator, ps=ps)
        self.assertEqual([x["epoch"] for x in operator.calls], [2])
        self.assertEqual([x["epoch"] for x in ps.calls], [4])
        self.assertEqual([x["action"] for x in runner.change_log], ["apply", "rollback", "apply"])
        self.assertEqual([(x["agent_id"], x["applied_epoch"], x["evaluated_epoch"])
                          for x in memory.records],
                         [("operator_optimization", 2, 4), ("ps_training", 4, 6)])
        self.assertEqual(result["status"], "training_completed")

    def test_invalid_multi_change_cannot_modify_runner(self):
        memory = InMemoryMemory()
        invalid = {"status": "succeeded", "payload": {"strategy_id": "invalid",
                   "change": {"batch_size": 64, "lr": 0.01}}, "events": [], "error": None, "mock": True}
        agent = ScriptedAgent([invalid], expected_epochs=[2])
        result, runner = self.run_case(master(), [1.0, 0.8, 0.7, 0.5, 0.4], memory, operator=agent)
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual(result["states"]["operator_optimization"], "failed")
        self.assertEqual(runner.change_log, [])
        self.assertEqual(memory.records, [])

    def test_memory_write_failure_preserves_training_and_trace(self):
        class BrokenMemory(InMemoryMemory):
            def append(self, _record):
                raise MemoryStoreError("mock disk failure")

        result, _ = self.run_case(master(), [1.0, 0.8, 0.7, 0.5, 0.4], BrokenMemory(),
                                  operator=ScriptedAgent([response("write_fail")], expected_epochs=[2]))
        self.assertEqual(result["status"], "training_completed")
        self.assertTrue(result["memory_incomplete"])
        self.assertEqual(len(result["strategy_records"]), 1)
        self.assertIn("write_failed", [x.get("reason") for x in result["trace"]])

    def test_memory_read_failure_uses_fixed_order_and_records_error(self):
        class BrokenReadMemory(InMemoryMemory):
            def list_records(self, *_args):
                raise MemoryStoreError("mock read failure")

        operator = ScriptedAgent([response("fallback_operator")], expected_epochs=[2])
        ps = ScriptedAgent([response("unused_ps")], expected_epochs=[2])
        result, _ = self.run_case(master(operator=True, ps=True), [1.0, 0.8, 0.7, 0.5, 0.4],
                                  BrokenReadMemory(), operator=operator, ps=ps)
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual(len(operator.calls), 1)
        self.assertEqual(len(ps.calls), 0)
        self.assertTrue(result["memory_incomplete"])
        self.assertIn("read_failed", [x.get("reason") for x in result["trace"]])

    def test_jsonl_memory_persists_only_structured_record(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.jsonl"
            memory = JsonlMemory(path)
            self.run_case(master(), [1.0, 0.8, 0.7, 0.5, 0.4], memory,
                          operator=ScriptedAgent([response("jsonl")], expected_epochs=[2]))
            found = JsonlMemory(path).list_records("classification", "loss", "minimize")
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["strategy_id"], "jsonl")
            self.assertNotIn("raw_input", path.read_text(encoding="utf-8"))
            self.assertEqual(JsonlMemory(path).list_records("other", "loss", "minimize"), [])

    def test_cli_demo_writes_a_jsonl_strategy_record(self):
        from autopilot.__main__ import main

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.jsonl"
            argv = ["autopilot", "--demo", "--simulate-optimization", "--mock-resource-pressure",
                    "--memory-file", str(path)]
            with patch.object(sys, "argv", argv), patch("builtins.print"):
                self.assertEqual(main(), 0)
            records = JsonlMemory(path).list_records("demo_image_classification", "loss", "minimize")
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["strategy_id"], "demo_double_batch")


if __name__ == "__main__":
    unittest.main()
