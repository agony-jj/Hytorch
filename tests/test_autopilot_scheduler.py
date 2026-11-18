"""End-to-end offline acceptance tests for the A-D scheduler workflow."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from autopilot.contracts import RunPolicy
from autopilot.master import Master
from autopilot.memory import InMemoryMemory, JsonlMemory, MemoryStoreError
from autopilot.mocks import ScriptedAgent, TrainingRunner
from autopilot.reporter import mock_reporter
from autopilot.workflow import Scheduler, SchedulerError, make_default_mocks


class FakeModel:
    def __init__(self, modules):
        self.modules = modules

    def complete(self, _messages):
        return json.dumps({"primary_intent": "train", "summary": "训练图像分类模型",
                           "modules": self.modules, "missing": []}, ensure_ascii=False)


def master(*, monitor=False, optimize=False, transfer=False, report=True):
    phrases = ["训练图像分类模型"]
    modules = {}
    if monitor:
        phrase = "监控显存"
        phrases.append(phrase)
        modules["gpu_monitor"] = {"request": "requested", "context_summary": phrase,
                                  "evidence": [phrase], "trigger": None}
    if optimize:
        phrase = "显存紧张时优化算子"
        phrases.append(phrase)
        modules["operator_optimization"] = {"request": "conditional", "context_summary": phrase,
                                             "evidence": [phrase], "trigger": "resource_pressure"}
    if transfer:
        phrase = "使用迁移学习"
        phrases.append(phrase)
        modules["transfer_learning"] = {"request": "requested", "context_summary": phrase,
                                        "evidence": [phrase], "trigger": None}
    if not report:
        phrase = "不要生成报告"
        phrases.append(phrase)
        modules["reporter"] = {"request": "negated", "context_summary": phrase,
                               "evidence": [phrase], "trigger": None}
    return Master(FakeModel(modules)).analyze("，".join(phrases), default_policy="allowed")


def policy(total=5):
    return RunPolicy(total, 2, 2, "image_classification", "loss", "minimize")


def frames(*, fail_epoch=None):
    losses = [1.0, 0.8, 0.7, 0.5, 0.4]
    return [{"metrics": {"loss": loss}, "throughput": 100.0 + epoch,
             "elapsed_seconds": float(epoch), "resources": {"gpu_memory_mb": 1000.0},
             "failed": epoch == fail_epoch,
             **({"error": "fixture training failed"} if epoch == fail_epoch else {})}
            for epoch, loss in enumerate(losses, 1)]


def monitor_agent(*, pressure=True, fail_first=False):
    return ScriptedAgent([
        {"status": "failed" if fail_first and index == 0 else "succeeded",
         "payload": {"gpu_memory_mb": 1000.0},
         "events": ["resource_pressure"] if pressure and index == 0 and not fail_first else [],
         "error": "fixture monitor failed" if fail_first and index == 0 else None, "mock": True}
        for index in range(2)
    ], expected_epochs=[2, 4])


def optimizer_agent():
    return ScriptedAgent([{"status": "succeeded", "payload": {
        "strategy_id": "double_batch", "change": {"parameter": "batch_size", "before": 32, "after": 64}},
        "events": [], "error": None, "mock": True}], expected_epochs=[2])


class FullWorkflowTests(unittest.TestCase):
    def test_report_distinguishes_ps_configuration_and_operator_effect(self):
        phrase = "使用 PS 并行训练"
        output = Master(FakeModel({"ps_training": {"request": "requested", "context_summary": phrase,
                          "evidence": [phrase], "trigger": None}})).analyze(
                              "训练图像分类模型，" + phrase, default_policy="allowed")
        result, _, _ = self.execute(output)
        self.assertEqual(result["report_status"], "succeeded")
        self.assertEqual(result["report"]["training"]["distributed_config"]["mode"], "mock_ps")
        self.assertEqual(result["report"]["optimization"]["records"], [])
        self.assertFalse(any(x["node_id"] == "ps_training" for x in result["report"]["optimization"]["trace"]))

    def test_report_single_mode_and_ps_failure(self):
        result, _, _ = self.execute(master())
        self.assertEqual(result["report"]["training"]["distributed_config"]["mode"], "single")
        phrase = "使用 PS 并行训练"
        output = Master(FakeModel({"ps_training": {"request": "requested", "context_summary": phrase,
                          "evidence": [phrase], "trigger": None}})).analyze(
                              "训练图像分类模型，" + phrase, default_policy="allowed")
        executors = make_default_mocks()
        executors["ps_training"] = lambda _: {"status": "failed", "payload": {}, "events": [], "error": "PS failed", "mock": True}
        result = Scheduler(executors).run_full(output, policy(), TrainingRunner(frames()), InMemoryMemory())
        self.assertEqual(result["execution_status"], "preparation_failed")
        self.assertEqual(result["report_status"], "succeeded")
        self.assertIsNone(result["report"]["training"]["distributed_config"])
        self.assertTrue(any(x["node_id"] == "ps_training" for x in result["report"]["failures"]))
    def execute(self, output, *, fail_epoch=None, memory=None, pressure=True,
                fail_monitor=False, reporter=None, benchmark=None, builder=None, run_id="full-run"):
        executors = make_default_mocks()
        monitor = monitor_agent(pressure=pressure, fail_first=fail_monitor)
        executors["gpu_monitor"] = monitor
        executors["operator_optimization"] = optimizer_agent()
        if reporter is not None:
            executors["reporter"] = reporter
        if benchmark is not None:
            executors["benchmark"] = benchmark
        if builder is not None:
            executors["training_builder"] = builder
        runner = TrainingRunner(frames(fail_epoch=fail_epoch))
        result = Scheduler(executors).run_full(output, policy(), runner, memory, run_id=run_id)
        return result, runner, monitor

    def test_complete_report_contains_actual_calls_configs_and_effect(self):
        memory = InMemoryMemory()
        result, runner, monitor = self.execute(master(optimize=True), memory=memory)
        report = result["report"]
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual(result["report_status"], "succeeded")
        self.assertEqual(report["run_status"], "training_completed")
        self.assertEqual(report["benchmark"]["selection"], "mock_benchmark")
        self.assertEqual(report["benchmark"]["selection_reason"], "模拟 profile 匹配结果")
        self.assertEqual(report["benchmark"]["dataset_spec"]["source"], "mock_dataset")
        self.assertEqual(report["benchmark"]["metrics"], ["mock_metric"])
        self.assertEqual(report["training"]["config"]["mode"], "mock_only")
        self.assertEqual(report["training"]["final_metrics"], {"loss": 0.4})
        self.assertEqual([x["epoch"] for x in report["training"]["checkpoints"]], [2, 4, 5])
        calls = [x["node_id"] for x in report["module_calls"]]
        self.assertEqual(calls[:4], ["benchmark", "training_builder", "training_build", "training_start"])
        self.assertEqual(calls.count("gpu_monitor"), 2)
        self.assertEqual(calls.count("operator_optimization"), 1)
        self.assertEqual(len(report["optimization"]["records"]), 1)
        self.assertAlmostEqual(report["optimization"]["records"][0]["effect"], 0.3)
        self.assertEqual(len(memory.records), 1)
        self.assertEqual(runner.advance_calls, 3)
        self.assertEqual(len(monitor.calls), 2)
        self.assertTrue(report["mock"])

    def test_reporter_receives_structured_upstream_and_prior_trace(self):
        received = []

        def reporter(context):
            received.append(context)
            return mock_reporter(context)

        result, _, _ = self.execute(master(transfer=True), reporter=reporter)
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0]["upstream"]["run_summary"]["execution_status"], "training_completed")
        self.assertEqual(received[0]["upstream"]["training_builder"]["training_config"]["mode"], "mock_only")
        self.assertTrue(any(x["node_id"] == "transfer_learning" for x in received[0]["prior_trace"]))
        self.assertIsNotNone(result["report"]["training"]["transfer"])
        calls = [x["node_id"] for x in result["report"]["module_calls"]]
        self.assertLess(calls.index("training_builder"), calls.index("transfer_learning"))
        self.assertLess(calls.index("transfer_learning"), calls.index("training_start"))
        transfer_trace = next(x for x in result["report"]["agent_trace"] if x["node_id"] == "transfer_learning")
        self.assertEqual(transfer_trace["status"], "succeeded")
        self.assertTrue(transfer_trace["output"]["mock"])

    def test_preparation_failure_still_produces_honest_report(self):
        failed = {"status": "failed", "payload": {}, "events": [],
                  "error": "fixture benchmark failed", "mock": True}
        result, runner, _ = self.execute(master(), benchmark=lambda _: failed)
        self.assertEqual(result["execution_status"], "preparation_failed")
        self.assertEqual(result["report_status"], "succeeded")
        self.assertIsNone(result["report"]["benchmark"])
        self.assertIsNone(result["report"]["training"]["config"])
        self.assertIsNone(result["report"]["training"]["final_metrics"])
        self.assertEqual(result["report"]["module_calls"], [])
        self.assertTrue(any(x["node_id"] == "benchmark" for x in result["report"]["failures"]))
        self.assertEqual(runner.advance_calls, 0)

    def test_builder_failure_reports_benchmark_but_no_training(self):
        failed = {"status": "failed", "payload": {}, "events": [],
                  "error": "fixture builder failed", "mock": True}
        result, runner, _ = self.execute(master(), builder=lambda _: failed)
        self.assertEqual(result["execution_status"], "preparation_failed")
        self.assertEqual(result["report"]["benchmark"]["selection"], "mock_benchmark")
        self.assertIsNone(result["report"]["training"]["config"])
        self.assertTrue(any(x["node_id"] == "training_builder" for x in result["report"]["failures"]))
        self.assertEqual(runner.advance_calls, 0)

    def test_training_failure_reports_last_observation_without_fake_final_metric(self):
        memory = InMemoryMemory()
        result, _, _ = self.execute(master(optimize=True), fail_epoch=3, memory=memory)
        report = result["report"]
        self.assertEqual(result["execution_status"], "training_failed")
        self.assertEqual(result["report_status"], "succeeded")
        self.assertIsNone(report["training"]["final_metrics"])
        self.assertEqual(report["training"]["last_observed_metrics"], {"loss": 0.7})
        self.assertEqual(report["optimization"]["records"], [])
        self.assertEqual(report["optimization"]["unevaluated"][0]["reason"], "training_failed")
        self.assertEqual(memory.records, [])
        self.assertTrue(any(x["node_id"] == "training_finish" for x in report["failures"]))

    def test_monitor_failure_is_in_report_but_training_completes(self):
        result, _, _ = self.execute(master(monitor=True), fail_monitor=True)
        self.assertEqual(result["execution_status"], "training_completed")
        self.assertEqual(result["report_status"], "succeeded")
        self.assertTrue(any(x["node_id"] == "gpu_monitor" for x in result["report"]["failures"]))
        self.assertEqual(result["report"]["optimization"]["records"], [])

    def test_monitor_without_resource_event_does_not_optimize(self):
        memory = InMemoryMemory()
        result, _, monitor = self.execute(master(optimize=True), memory=memory, pressure=False)
        self.assertEqual(result["execution_status"], "training_completed")
        self.assertEqual(len(monitor.calls), 2)
        self.assertEqual(result["report"]["optimization"]["records"], [])
        self.assertEqual(memory.records, [])
        self.assertNotIn("operator_optimization", [x["node_id"] for x in result["report"]["module_calls"]])

    def test_memory_write_failure_is_explicit_in_report(self):
        class BrokenMemory(InMemoryMemory):
            def append(self, _record):
                raise MemoryStoreError("fixture memory write failed")

        result, _, _ = self.execute(master(optimize=True), memory=BrokenMemory())
        self.assertEqual(result["execution_status"], "training_completed")
        self.assertTrue(result["report"]["memory_incomplete"])
        self.assertEqual(len(result["report"]["optimization"]["records"]), 1)
        self.assertTrue(any(x["node_id"] == "memory" for x in result["report"]["failures"]))

    def test_reporter_failure_preserves_execution_trace(self):
        failed = {"status": "failed", "payload": {}, "events": [],
                  "error": "fixture reporter failed", "mock": True}
        result, _, _ = self.execute(master(), reporter=lambda _: failed)
        self.assertEqual(result["status"], "report_failed")
        self.assertEqual(result["execution_status"], "training_completed")
        self.assertEqual(result["report_status"], "failed")
        self.assertIsNone(result["report"])
        self.assertEqual(result["states"]["training_finish"], "succeeded")
        self.assertTrue(any(x["node_id"] == "training_finish" and x["status"] == "succeeded"
                            for x in result["trace"]))
        self.assertEqual(result["trace"][-1]["reason"], "agent_failed")

    def test_malformed_report_fails_validation(self):
        result, _, _ = self.execute(master(), reporter=lambda _: {"mock": True, "incomplete": True})
        self.assertEqual(result["status"], "report_failed")
        self.assertIsNone(result["report"])
        self.assertEqual(result["trace"][-1]["reason"], "ContractError")

    def test_reporter_cannot_invent_final_metric(self):
        def fabricated(context):
            response = mock_reporter(context)
            response["payload"]["training"]["final_metrics"] = {"loss": 0.0}
            return response

        result, _, _ = self.execute(master(), reporter=fabricated)
        self.assertEqual(result["status"], "report_failed")
        self.assertIsNone(result["report"])
        self.assertIn("与执行记录不一致", result["trace"][-1]["error"])

    def test_reporter_cannot_label_mock_run_as_real(self):
        def fabricated(context):
            response = mock_reporter(context)
            response["payload"]["mock"] = False
            return response

        result, _, _ = self.execute(master(), reporter=fabricated)
        self.assertEqual(result["status"], "report_failed")
        self.assertIsNone(result["report"])

    def test_explicitly_disabled_reporter_is_not_called(self):
        result, _, _ = self.execute(master(report=False), reporter=lambda _: self.fail("reporter disabled"))
        self.assertEqual(result["status"], "training_completed")
        self.assertEqual(result["report_status"], "skipped")
        self.assertIsNone(result["report"])
        self.assertEqual(result["trace"][-1]["reason"], "disabled")

    def test_fixed_fixture_produces_same_report(self):
        def run():
            memory = InMemoryMemory()
            report = self.execute(master(optimize=True), memory=memory, run_id="repeatable")[0]["report"]
            return report, memory.records

        self.assertEqual(run(), run())

    def test_full_training_requires_policy_runner_and_memory(self):
        with self.assertRaises(SchedulerError):
            Scheduler(make_default_mocks()).run_full(master())
        with self.assertRaises(SchedulerError):
            Scheduler(make_default_mocks()).run_full(master(optimize=True), policy(), TrainingRunner(frames()))

    def test_cli_full_demo_persists_history_and_prints_report(self):
        from autopilot.__main__ import main

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.jsonl"
            argv = ["autopilot", "--demo", "--simulate-full", "--mock-resource-pressure",
                    "--memory-file", str(path)]
            with patch.object(sys, "argv", argv), patch("builtins.print") as printed:
                self.assertEqual(main(), 0)
            self.assertEqual(len(path.read_text(encoding="utf8").splitlines()), 1)
            output = "\n".join(str(call.args[0]) for call in printed.call_args_list)
            self.assertIn('"format": "markdown"', output)
            self.assertIn('"completed_epochs": 4', output)

    def test_cli_online_master_runs_full_mock_workflow(self):
        from autopilot.__main__ import main

        phrase = "显存紧张时优化算子"
        raw = "训练图像分类模型，" + phrase
        modules = {"operator_optimization": {"request": "conditional", "context_summary": phrase,
                                             "evidence": [phrase], "trigger": "resource_pressure"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "online-history.jsonl"
            argv = ["autopilot", "--simulate-full", "--mock-resource-pressure", "--memory-file", str(path)]
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "secret-for-test"}), \
                 patch.object(sys, "argv", argv), \
                 patch("autopilot.__main__.DeepSeekModel", return_value=FakeModel(modules)) as model_class, \
                 patch("builtins.input", return_value=raw), \
                 patch("builtins.print") as printed:
                self.assertEqual(main(), 0)
            model_class.assert_called_once_with("secret-for-test")
            records = path.read_text(encoding="utf8").splitlines()
            self.assertEqual(len(records), 1)
            output = "\n".join(str(call.args[0]) for call in printed.call_args_list)
            self.assertIn("Master 在线", output)
            self.assertIn('"format": "markdown"', output)
            self.assertNotIn("secret-for-test", output)

    def test_cli_training_failure_still_reports_partial_results(self):
        from autopilot.__main__ import main
        argv = ["autopilot", "--demo", "--mock-resource-pressure", "--mock-fail-epoch", "3"]
        with patch.object(sys, "argv", argv), patch("builtins.print") as printed:
            self.assertEqual(main(), 1)
        run = json.loads(printed.call_args_list[-1].args[0])
        self.assertEqual(run["report_input"]["training"]["completed_epochs"], 2)
        self.assertEqual(run["report_input"]["resource_optimization"]["unevaluated"], ["matmul-B"])
        self.assertEqual(run["calls"][-1], {"node_id": "reporter", "status": "succeeded"})
        self.assertIn(run["report_input"]["execution"]["reason"], run["report"]["content"])

    def test_cli_online_ps_route_has_a_valid_mock_executor(self):
        from autopilot.__main__ import main

        phrase = "显存紧张时调整并行训练"
        modules = {"ps_training": {"request": "requested", "context_summary": phrase,
                                   "evidence": [phrase], "trigger": None}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ps-history.jsonl"
            argv = ["autopilot", "--simulate-full", "--mock-resource-pressure", "--memory-file", str(path)]
            with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "secret-for-test"}), \
                 patch.object(sys, "argv", argv), \
                 patch("autopilot.__main__.DeepSeekModel", return_value=FakeModel(modules)), \
                 patch("builtins.input", return_value="训练图像分类模型，" + phrase), \
                 patch("builtins.print"):
                self.assertEqual(main(), 0)
            records = JsonlMemory(path).list_records("demo_image_classification", "loss", "minimize")
            self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
