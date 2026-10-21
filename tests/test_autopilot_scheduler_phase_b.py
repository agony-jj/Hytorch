"""Offline integration tests for the phase B training checkpoint state machine."""

import json
import unittest

from autopilot.contracts import ContractError, RunPolicy
from autopilot.master import Master
from autopilot.mocks import ScriptedAgent, TrainingRunner
from autopilot.workflow import Scheduler, make_default_mocks


class FakeModel:
    def __init__(self, modules=None):
        self.modules = modules or {}

    def complete(self, _messages):
        return json.dumps({"primary_intent": "train", "summary": "训练分类模型",
                           "modules": self.modules, "missing": []}, ensure_ascii=False)


def ready(raw="训练分类模型", modules=None):
    return Master(FakeModel(modules)).analyze(raw, default_policy="allowed")


def policy(total=5, interval=2):
    return RunPolicy(total_epochs=total, checkpoint_interval=interval, evaluation_window=interval,
                     workload_key="classification", objective_metric="loss", objective_direction="minimize")


def frames(total, *, events=None, fail_epoch=None):
    return [
        {"metrics": {"loss": round(1 / epoch, 3)}, "throughput": 100 + epoch,
         "elapsed_seconds": float(epoch), "resources": {"gpu_memory_mb": 1000 + epoch},
         "events": (events or {}).get(epoch, []), "failed": epoch == fail_epoch,
         **({"error": "fixture training failure"} if epoch == fail_epoch else {})}
        for epoch in range(1, total + 1)
    ]


def agent_result(events=None, *, failed=False):
    return {"status": "failed" if failed else "succeeded", "payload": {"signal": "fixture"},
            "events": list(events or []), "error": "monitor fixture failure" if failed else None,
            "mock": True}


class TrainingStageTests(unittest.TestCase):
    def test_checkpoints_monitor_calls_and_event_handoff(self):
        raw = "训练分类模型，监控显存"
        modules = {"gpu_monitor": {"request": "requested", "context_summary": "监控显存",
                                   "evidence": ["监控显存"], "trigger": None}}
        monitor = ScriptedAgent([agent_result(), agent_result(["resource_pressure"])],
                                expected_epochs=[2, 4])
        executors = make_default_mocks()
        executors["gpu_monitor"] = monitor
        runner = TrainingRunner(frames(5))
        result = Scheduler(executors).run_training_stage(ready(raw, modules), policy(), runner, run_id="phase-b-1")
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual([x["snapshot"]["epoch"] for x in result["checkpoints"]], [2, 4, 5])
        self.assertEqual([x["epoch"] for x in monitor.calls], [2, 4])
        self.assertEqual(runner.advance_calls, 3)
        self.assertEqual(result["checkpoints"][1]["observed_events"], ["resource_pressure"])
        self.assertEqual(monitor.calls[0]["upstream"]["training_snapshot"]["metrics"], {"loss": 0.5})
        self.assertEqual(monitor.calls[0]["module_context"], "监控显存")
        self.assertEqual(result["states"]["training_finish"], "succeeded")
        self.assertEqual(result["states"]["reporter"], "not_started")
        self.assertEqual(result["states"]["operator_optimization"], "not_started")

    def test_short_training_has_no_intermediate_monitor_call(self):
        raw = "训练分类模型，监控显存"
        modules = {"gpu_monitor": {"request": "requested", "context_summary": "监控显存",
                                   "evidence": ["监控显存"], "trigger": None}}
        monitor = ScriptedAgent([agent_result()], expected_epochs=[2])
        executors = make_default_mocks()
        executors["gpu_monitor"] = monitor
        result = Scheduler(executors).run_training_stage(ready(raw, modules), policy(3, 5),
                                                          TrainingRunner(frames(3)), run_id="phase-b-short")
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual([x["snapshot"]["epoch"] for x in result["checkpoints"]], [3])
        self.assertEqual(len(monitor.calls), 0)
        self.assertEqual(result["states"]["gpu_monitor"], "skipped")
        self.assertEqual(result["trace"][-1]["reason"], "no_intermediate_checkpoint")

    def test_final_epoch_on_checkpoint_boundary_does_not_monitor(self):
        raw = "训练分类模型，监控显存"
        modules = {"gpu_monitor": {"request": "requested", "context_summary": "监控显存",
                                   "evidence": ["监控显存"], "trigger": None}}
        monitor = ScriptedAgent([agent_result()], expected_epochs=[2])
        executors = make_default_mocks()
        executors["gpu_monitor"] = monitor
        result = Scheduler(executors).run_training_stage(ready(raw, modules), policy(4, 2),
                                                          TrainingRunner(frames(4)), run_id="phase-b-boundary")
        self.assertEqual([x["snapshot"]["epoch"] for x in result["checkpoints"]], [2, 4])
        self.assertEqual(len(monitor.calls), 1)
        self.assertEqual(result["trace"][-1]["node_id"], "training_finish")

    def test_conditional_monitor_uses_snapshot_trigger(self):
        raw = "训练分类模型，资源压力时监控显存"
        modules = {"gpu_monitor": {"request": "conditional", "context_summary": "资源压力时监控显存",
                                   "evidence": ["资源压力时监控显存"], "trigger": "resource_pressure"}}
        monitor = ScriptedAgent([agent_result(["resource_pressure"])], expected_epochs=[2])
        executors = make_default_mocks()
        executors["gpu_monitor"] = monitor
        result = Scheduler(executors).run_training_stage(
            ready(raw, modules), policy(), TrainingRunner(frames(5, events={2: ["resource_pressure"]})),
            run_id="phase-b-conditional")
        self.assertEqual(len(monitor.calls), 1)
        self.assertEqual(result["checkpoints"][0]["observed_events"], ["resource_pressure"])
        self.assertEqual(result["checkpoints"][1]["observed_events"], [])
        self.assertIn("trigger_not_met", [x.get("reason") for x in result["trace"]])

    def test_monitor_failure_does_not_stop_training(self):
        raw = "训练分类模型，监控显存"
        modules = {"gpu_monitor": {"request": "requested", "context_summary": "监控显存",
                                   "evidence": ["监控显存"], "trigger": None}}
        monitor = ScriptedAgent([agent_result(failed=True), agent_result()], expected_epochs=[2, 4])
        executors = make_default_mocks()
        executors["gpu_monitor"] = monitor
        result = Scheduler(executors).run_training_stage(ready(raw, modules), policy(),
                                                          TrainingRunner(frames(5)), run_id="phase-b-monitor-fail")
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual(result["states"]["gpu_monitor"], "failed")
        self.assertEqual([x["snapshot"]["epoch"] for x in result["checkpoints"]], [2, 4, 5])
        self.assertEqual(result["checkpoints"][0]["observed_events"], [])

    def test_training_failure_stops_before_next_monitor(self):
        raw = "训练分类模型，监控显存"
        modules = {"gpu_monitor": {"request": "requested", "context_summary": "监控显存",
                                   "evidence": ["监控显存"], "trigger": None}}
        monitor = ScriptedAgent([agent_result()], expected_epochs=[2])
        executors = make_default_mocks()
        executors["gpu_monitor"] = monitor
        result = Scheduler(executors).run_training_stage(ready(raw, modules), policy(),
                                                          TrainingRunner(frames(5, fail_epoch=3)), run_id="phase-b-train-fail")
        self.assertEqual(result["status"], "training_failed")
        self.assertEqual([x["snapshot"]["epoch"] for x in result["checkpoints"]], [2, 3])
        self.assertEqual(len(monitor.calls), 1)
        self.assertEqual(result["states"]["training_finish"], "failed")
        self.assertNotIn("training_finish", result["outputs"])

    def test_policy_and_fixture_validation_precede_execution(self):
        with self.assertRaises(ContractError):
            RunPolicy(5, 0, 2, "task", "loss", "minimize")
        with self.assertRaises(ContractError):
            RunPolicy(5, 2, 3, "task", "loss", "minimize")
        runner = TrainingRunner(frames(4))
        result = Scheduler(make_default_mocks()).run_training_stage(ready(), policy(), runner,
                                                                     run_id="phase-b-wrong-fixture")
        self.assertEqual(result["status"], "training_failed")
        self.assertEqual(result["checkpoints"], [])
        self.assertEqual(runner.advance_calls, 0)

    def test_disabled_monitor_never_calls_executor(self):
        executors = make_default_mocks()
        executors["gpu_monitor"] = lambda _: self.fail("monitor should be disabled")
        result = Scheduler(executors).run_training_stage(ready(), policy(), TrainingRunner(frames(5)),
                                                          run_id="phase-b-no-monitor")
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual(result["states"]["gpu_monitor"], "skipped")
        self.assertEqual([x["snapshot"]["epoch"] for x in result["checkpoints"]], [2, 4, 5])

    def test_fixed_fixture_is_reproducible_with_fixed_run_id(self):
        def execute():
            return Scheduler(make_default_mocks()).run_training_stage(
                ready(), policy(), TrainingRunner(frames(5)), run_id="repeatable-run")

        self.assertEqual(execute(), execute())


if __name__ == "__main__":
    unittest.main()
