import json
import re
import unittest

from autopilot.module_mocks import ModuleMocks, ROOT, validate


def example(module):
    doc = (ROOT / module / "README.md").read_text(encoding="utf-8")
    return json.loads(re.search(r"```json\s*(.*?)\s*```", doc, re.S)[1])


class ContractMockTests(unittest.TestCase):
    def setUp(self):
        self.m = ModuleMocks()
        self.ctx = example("benchmark")
        self.ctx["upstream"]["benchmark"] = self.m.benchmark(self.ctx)["payload"]
        self.cfg = self.m.training_builder(self.ctx)["payload"]
        self.ctx["upstream"] = {"training_builder": self.cfg}
        self.ctx["module_context"] = "使用两张GPU"
        ps = self.m.ps_training(self.ctx)
        self.assertEqual(ps["payload"]["distributed_config"]["worker_count"], 2)
        self.ctx["upstream"]["ps_training"] = ps["payload"]
        self.program = self.m.training_build(self.ctx)
        self.controls = example("training_runner")

    def test_full(self):
        self.controls["operator_optimization"].update(activation="conditional", trigger="resource_pressure")
        res = self.m.run(self.program, self.controls)
        self.assertEqual(res["status"], "succeeded", res["error"])
        resource = res["payload"]["resource_optimization"]
        self.assertEqual(len(resource["monitor_windows"]), 4)
        self.assertEqual(resource["strategy_records"][0]["outcome"], "kept")
        self.assertEqual(len(self.m.records), 1)
        report = example("reporter")
        report.update(res["payload"])
        report["task"]["run_id"] = self.controls["run_id"]
        summary = self.m.reporter(report)
        self.assertEqual(summary["status"], "succeeded", summary["error"])
        self.assertIn("samples_per_second", summary["payload"]["content"])

    def test_rollback_and_history(self):
        self.program.frames = ((100, 90),) * 4
        res = self.m.run(self.program, self.controls)
        self.assertEqual(res["payload"]["resource_optimization"]["strategy_records"][0]["outcome"], "rolled_back")
        self.assertEqual(res["payload"]["training"]["metrics"]["samples_per_second"], 100)
        self.assertEqual(len(self.m.records), 1)

    def test_disabled_and_resource_failure(self):
        self.controls["operator_optimization"]["activation"] = "off"
        self.controls["gpu_monitor"]["activation"] = "off"
        res = self.m.run(self.program, self.controls)
        self.assertEqual(res["payload"]["resource_optimization"]["monitor_windows"], [])
        self.assertEqual(ModuleMocks((0,)).ps_training(self.ctx)["status"], "failed")

    def test_partial_failure(self):
        self.program.frames = ((100, 110), (100, 110), ())
        res = self.m.run(self.program, self.controls)
        validate("common/agent_result.schema.json", res)
        self.assertEqual(res["status"], "failed")
        self.assertEqual(res["payload"]["training"]["completed_epochs"], 2)
        self.assertEqual(res["payload"]["resource_optimization"]["unevaluated"], ["matmul-B"])
