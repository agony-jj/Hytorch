"""Contract and workflow tests; no network access or API key required."""

import copy
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from autopilot.master import Master, MasterError, validate_master_output
from autopilot.profiles import PROFILE_PATH, ProfileError, load_agent_profiles
from autopilot.deepseek import ModelTransportError, DeepSeekModel
from autopilot.workflow import Scheduler, SchedulerError, build_graph, make_default_mocks


class FakeModel:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages = []

    def complete(self, messages):
        self.calls += 1
        self.messages.append(copy.deepcopy(messages))
        return self.responses.pop(0)


def semantics(intent="train", summary="训练一个模型", modules=None, missing=None):
    return json.dumps({"primary_intent": intent, "summary": summary,
                       "modules": modules or {}, "missing": missing or []}, ensure_ascii=False)


def requested(context, evidence, request="requested", trigger=None):
    return {"request": request, "context_summary": context, "evidence": evidence, "trigger": trigger}


class MasterTests(unittest.TestCase):
    def test_capability_profiles_are_sent_to_model(self):
        self.assertEqual(len(load_agent_profiles()), 7)
        model = FakeModel(semantics())
        Master(model).analyze("训练图像分类模型", default_policy="allowed")
        prompt = model.messages[0][0]["content"]
        self.assertIn("子 Agent 能力 profile 库", prompt)
        self.assertIn("评价指标", prompt)
        self.assertIn("benchmark", prompt)

    def test_baseline_routing_comes_from_profile_library(self):
        catalog = json.loads(PROFILE_PATH.read_text(encoding="utf-8"))
        for agent in catalog["agents"]:
            if agent["id"] == "benchmark":
                agent["base_intents"].remove("train")
            if agent["id"] == "transfer_learning":
                agent["base_intents"].append("train")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "agents.json"
            path.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
            result = Master(FakeModel(semantics()), profiles_path=path).analyze("训练分类模型", default_policy="allowed")
        self.assertEqual(result["modules"]["benchmark"]["activation"], "off")
        self.assertEqual(result["modules"]["transfer_learning"]["activation"], "on")

    def test_invalid_profile_fails_before_model_call(self):
        model = FakeModel()
        with self.assertRaises(ProfileError):
            Master(model, profiles_path="nonexistent-agent-profile.json")
        self.assertEqual(model.calls, 0)

    def test_empty_input_does_not_call_model(self):
        model = FakeModel()
        result = Master(model).analyze("  ")
        self.assertEqual(result["status"], "needs_rephrase")
        self.assertEqual(model.calls, 0)

    def test_unknown_intent_blocks_dispatch(self):
        result = Master(FakeModel(semantics("unknown", "无法判断目标"))).analyze("帮我处理一下")
        self.assertEqual(result["status"], "needs_rephrase")
        self.assertEqual(result["modules"], {})

    def test_sparse_input_and_default_permission(self):
        parsed = semantics(missing=[{"module": "training_builder", "aspect": "任务或数据"}])
        pending = Master(FakeModel(parsed)).analyze("帮我训练一个模型")
        self.assertEqual(pending["status"], "needs_more_info")
        self.assertEqual(pending["clarification"]["affected_modules"], ["training_builder"])
        ready = Master(FakeModel(parsed)).analyze("帮我训练一个模型", default_policy="allowed")
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["modules"]["benchmark"]["activation"], "on")
        self.assertEqual(ready["modules"]["training_builder"]["activation"], "on")
        self.assertEqual(ready["modules"]["reporter"]["activation"], "on")
        self.assertNotIn("batch_size", json.dumps(ready))

    def test_supplement_preserves_original(self):
        model = FakeModel(semantics(summary="训练图像分类模型"))
        result = Master(model).analyze("帮我训练一个模型", ["做图像分类"], "declined")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["shared_context"]["raw_input"], "帮我训练一个模型\n做图像分类")

    def test_dataset_metrics_and_visualization_go_to_benchmark(self):
        user_text = "用 MNIST 做分类训练，报告准确率和 F1，画 loss 曲线"
        benchmark_context = "用户要求使用 MNIST 做分类训练，评价准确率和 F1，并绘制 loss 曲线。"
        modules = {"benchmark": requested(benchmark_context,
                    ["用 MNIST 做分类训练", "报告准确率和 F1", "画 loss 曲线"])}
        result = Master(FakeModel(semantics(summary="分类训练", modules=modules))).analyze(user_text, default_policy="allowed")
        self.assertEqual(result["modules"]["benchmark"]["context_summary"], benchmark_context)
        self.assertEqual(result["modules"]["training_builder"]["context_summary"], "")
        workflow = Scheduler(make_default_mocks()).run(result)
        benchmark_task = next(x for x in workflow["trace"] if x["node_id"] == "benchmark")
        builder_task = next(x for x in workflow["trace"] if x["node_id"] == "training_builder")
        self.assertEqual(benchmark_task["input"]["module_evidence"], modules["benchmark"]["evidence"])
        self.assertEqual(benchmark_task["input"]["shared_context"]["raw_input"], user_text)
        self.assertIn("benchmark", builder_task["input"]["upstream"])

    def test_task_goal_can_be_shared_between_modules(self):
        raw = "训练一个CNN模型，用于手写数字识别。"
        goal = "手写数字识别"
        modules = {
            "benchmark": requested(goal, [goal]),
            "training_builder": requested("训练CNN用于手写数字识别", ["训练一个CNN模型", goal]),
        }
        model = FakeModel(semantics(summary=raw, modules=modules))
        result = Master(model).analyze(raw)
        self.assertEqual(result["modules"]["benchmark"]["evidence"], [goal])
        self.assertIn(goal, result["modules"]["training_builder"]["evidence"])
        self.assertIn("同一段用户原文可以同时属于多个模块", model.messages[0][0]["content"])
        workflow = Scheduler(make_default_mocks()).run(result)
        benchmark = next(x for x in workflow["trace"] if x["node_id"] == "benchmark")
        self.assertEqual(benchmark["input"]["module_context"], goal)

    def test_conditional_optimization_adds_monitor(self):
        modules = {"operator_optimization": requested("显存紧张时优化算子", ["显存紧张时优化算子"],
                                                    "conditional", "resource_pressure")}
        result = Master(FakeModel(semantics("optimize", "显存紧张时优化算子", modules))).analyze("显存紧张时优化算子", default_policy="allowed")
        self.assertEqual(result["modules"]["operator_optimization"]["activation"], "conditional")
        self.assertEqual(result["modules"]["gpu_monitor"]["activation"], "on")

    def test_unconditional_module_ignores_model_trigger(self):
        modules = {"gpu_monitor": requested("监控显存", ["监控显存"], trigger="resource_pressure")}
        model = FakeModel(semantics(modules=modules))
        result = Master(model).analyze("训练图像分类模型并监控显存", default_policy="allowed")
        self.assertEqual(model.calls, 1)
        self.assertEqual(result["modules"]["gpu_monitor"]["activation"], "on")
        self.assertIsNone(result["modules"]["gpu_monitor"]["trigger"])

    def test_explicit_negation_overrides_baseline(self):
        modules = {"benchmark": requested("不运行 benchmark", ["不要 benchmark"], "negated")}
        result = Master(FakeModel(semantics(modules=modules))).analyze("训练一个模型，不要 benchmark", default_policy="allowed")
        self.assertEqual(result["modules"]["benchmark"]["activation"], "off")

    def test_conflicting_monitor_request_blocks_dispatch(self):
        modules = {
            "gpu_monitor": requested("不监控", ["不要监控"], "negated"),
            "operator_optimization": requested("优化算子", ["优化算子"]),
        }
        result = Master(FakeModel(semantics(modules=modules))).analyze("训练并优化算子，但不要监控", default_policy="allowed")
        self.assertEqual(result["status"], "needs_more_info")
        self.assertIn("gpu_monitor", result["clarification"]["affected_modules"])

    def test_invalid_evidence_retries_then_fails(self):
        modules = {"gpu_monitor": requested("监控", ["并不存在的原话"])}
        model = FakeModel(semantics(modules=modules), semantics(modules=modules))
        with self.assertRaises(MasterError):
            Master(model).analyze("训练并监控")
        self.assertEqual(model.calls, 2)

    def test_invalid_json_can_recover(self):
        model = FakeModel("not json", semantics())
        result = Master(model).analyze("训练图像分类模型")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(model.calls, 2)
        self.assertIn("上次输出无效", model.messages[1][-1]["content"])

    def test_invalid_policy_is_rejected(self):
        with self.assertRaises(MasterError):
            Master(FakeModel()).analyze("训练", default_policy="silently_allowed")


class SchedulerTests(unittest.TestCase):
    def setUp(self):
        self.ready = Master(FakeModel(semantics(summary="训练图像分类模型"))).analyze("训练图像分类模型", default_policy="allowed")

    def test_full_graph_and_disabled_nodes(self):
        graph = build_graph(self.ready)
        self.assertEqual(len(graph), 10)
        result = Scheduler(make_default_mocks()).run(self.ready)
        self.assertEqual(result["states"]["training_finish"], "succeeded")
        self.assertEqual(result["states"]["gpu_monitor"], "skipped")
        self.assertEqual(result["outputs"]["reporter"]["training_effect"], "mock_only")
        self.assertEqual(result["outputs"]["reporter"]["benchmark"]["selection"], "mock_benchmark")
        self.assertEqual(result["outputs"]["reporter"]["training_metrics"], {"mock_loss": 0.5})

    def test_blocked_master_cannot_schedule(self):
        pending = Master(FakeModel(semantics(missing=[{"module": "training_builder", "aspect": "任务"}]))).analyze("训练")
        with self.assertRaises(SchedulerError):
            build_graph(pending)

    def test_conditional_trigger_and_single_strategy(self):
        modules = {
            "operator_optimization": requested("显存紧张时算子优化", ["显存紧张时算子优化"], "conditional", "resource_pressure"),
        }
        master = Master(FakeModel(semantics(modules=modules))).analyze("训练图像分类模型，显存紧张时算子优化，显存紧张时调整并行训练", default_policy="allowed")
        quiet = Scheduler(make_default_mocks()).run(master)
        self.assertEqual(quiet["states"]["operator_optimization"], "skipped")
        self.assertIsNone(quiet["strategy_applied"])
        pressured = Scheduler(make_default_mocks(["resource_pressure"])).run(master)
        self.assertEqual(pressured["strategy_applied"], "operator_optimization")
        self.assertEqual(pressured["states"]["ps_training"], "skipped")
        self.assertEqual(pressured["states"]["reporter"], "succeeded")

    def test_failure_propagates_but_reporter_runs(self):
        executors = make_default_mocks()

        def broken(_):
            raise RuntimeError("mock failure")

        executors["training_builder"] = broken
        result = Scheduler(executors).run(self.ready)
        self.assertEqual(result["states"]["training_start"], "skipped")
        self.assertEqual(result["states"]["training_finish"], "skipped")
        self.assertEqual(result["states"]["reporter"], "succeeded")

    def test_contract_rejects_tampering(self):
        changed = copy.deepcopy(self.ready)
        changed["shared_context"]["raw_input"] = "changed"
        with self.assertRaises(MasterError):
            validate_master_output(changed, "训练图像分类模型", "allowed")


class PreparationPhaseTests(unittest.TestCase):
    def setUp(self):
        self.raw = "训练图像分类模型"
        self.ready = Master(FakeModel(semantics(summary=self.raw))).analyze(self.raw, default_policy="allowed")

    def test_ps_configuration_handoff_and_failure(self):
        raw = "训练图像分类模型，使用 PS"
        modules = {"ps_training": requested("使用 PS", ["使用 PS"])}
        ready = Master(FakeModel(semantics(modules=modules))).analyze(raw, default_policy="allowed")
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["modules"]["gpu_monitor"]["activation"], "off")
        result = Scheduler(make_default_mocks()).prepare(ready)
        ps_trace = next(x for x in result["trace"] if x["node_id"] == "ps_training")
        self.assertIn("training_config", ps_trace["input"]["upstream"]["training_builder"])
        self.assertEqual(result["training_session"]["train_plan"]["distributed_config"]["mode"], "mock_ps")
        executors = make_default_mocks()
        def fail(_):
            raise RuntimeError("PS failed")
        executors["ps_training"] = fail
        failed = Scheduler(executors).prepare(ready)
        self.assertEqual(failed["states"]["ps_training"], "failed")
        self.assertEqual(failed["states"]["training_build"], "skipped")
        self.assertEqual(failed["states"]["training_start"], "skipped")

    def test_fixed_graph_and_preparation_handoff(self):
        graph = build_graph(self.ready)
        self.assertEqual([node["node_id"] for node in graph[:4]],
                         ["benchmark", "training_builder", "ps_training", "training_build"])
        self.assertEqual(graph[1]["dependencies"], ["benchmark"])
        self.assertEqual(graph[2]["dependencies"], ["training_builder"])
        self.assertEqual(graph[3]["dependencies"], ["training_builder", "ps_training"])
        result = Scheduler(make_default_mocks()).prepare(self.ready, run_id="phase-a-1")
        self.assertEqual(result["status"], "ready_for_training")
        self.assertEqual([x["node_id"] for x in result["trace"]],
                         ["benchmark", "training_builder", "ps_training", "training_build", "transfer_learning", "training_start"])
        self.assertEqual(result["states"]["transfer_learning"], "skipped")
        self.assertEqual(result["states"]["gpu_monitor"], "not_started")
        builder_input = result["trace"][1]["input"]
        self.assertEqual(builder_input["shared_context"]["raw_input"], self.raw)
        self.assertEqual(builder_input["run_id"], "phase-a-1")
        self.assertEqual(builder_input["upstream"]["benchmark"]["dataset_spec"]["source"], "mock_dataset")
        self.assertEqual(result["training_session"]["train_plan"], result["outputs"]["training_build"]["train_plan"])
        self.assertTrue(result["training_session"]["mock"])

    def test_transfer_runs_after_builder_and_reaches_session(self):
        raw = "训练图像分类模型，并使用迁移学习"
        modules = {"transfer_learning": requested("使用迁移学习", ["使用迁移学习"])}
        ready = Master(FakeModel(semantics(modules=modules))).analyze(raw, default_policy="allowed")
        result = Scheduler(make_default_mocks()).prepare(ready, run_id="phase-a-transfer")
        self.assertEqual([x["node_id"] for x in result["trace"] if x["status"] == "succeeded"],
                         ["benchmark", "training_builder", "training_build", "transfer_learning", "training_start"])
        self.assertIn("training_build", next(x for x in result["trace"] if x["node_id"] == "transfer_learning")["input"]["upstream"])
        self.assertEqual(result["training_session"]["transfer"], result["outputs"]["transfer_learning"])

    def test_module_summary_and_evidence_reach_only_its_executor(self):
        raw = "用 MNIST 训练图像分类模型"
        modules = {"benchmark": requested("使用 MNIST 数据集", ["用 MNIST"])}
        ready = Master(FakeModel(semantics(modules=modules))).analyze(raw, default_policy="allowed")
        result = Scheduler(make_default_mocks()).prepare(ready, run_id="phase-a-context")
        benchmark_input = result["trace"][0]["input"]
        builder_input = result["trace"][1]["input"]
        self.assertEqual(benchmark_input["module_context"], "使用 MNIST 数据集")
        self.assertEqual(benchmark_input["module_evidence"], ["用 MNIST"])
        self.assertEqual(builder_input["module_context"], "")
        self.assertEqual(builder_input["module_evidence"], [])
        self.assertEqual(builder_input["shared_context"]["raw_input"], raw)

    def test_blocked_master_invokes_nothing(self):
        pending = Master(FakeModel(semantics(missing=[{"module": "training_builder", "aspect": "任务"}]))).analyze("训练")
        calls = []
        with self.assertRaises(SchedulerError):
            Scheduler({"benchmark": lambda _: calls.append("benchmark")}).prepare(pending)
        self.assertEqual(calls, [])

    def test_benchmark_failure_stops_preparation(self):
        executors = make_default_mocks()
        executors["benchmark"] = lambda _: {"status": "failed", "payload": {}, "events": [],
                                              "error": "mock benchmark failed", "mock": True}
        result = Scheduler(executors).prepare(self.ready, run_id="phase-a-fail")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["states"]["benchmark"], "failed")
        self.assertEqual(result["states"]["training_builder"], "skipped")
        self.assertEqual(result["states"]["training_start"], "skipped")
        self.assertIsNone(result["training_session"])
        self.assertEqual(result["trace"][1]["reason"], "upstream_failed")

    def test_invalid_agent_result_fails_without_starting_training(self):
        executors = make_default_mocks()
        executors["benchmark"] = lambda _: {"status": "succeeded", "payload": {}}
        result = Scheduler(executors).prepare(self.ready, run_id="phase-a-contract")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["trace"][0]["reason"], "ContractError")
        self.assertIsNone(result["training_session"])

    def test_builder_failure_stops_transfer_and_session(self):
        raw = "训练图像分类模型，并使用迁移学习"
        modules = {"transfer_learning": requested("使用迁移学习", ["使用迁移学习"])}
        ready = Master(FakeModel(semantics(modules=modules))).analyze(raw, default_policy="allowed")
        executors = make_default_mocks()
        executors["training_builder"] = lambda _: (_ for _ in ()).throw(RuntimeError("builder failed"))
        result = Scheduler(executors).prepare(ready, run_id="phase-a-builder-fail")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["states"]["transfer_learning"], "skipped")
        self.assertEqual(result["states"]["training_start"], "skipped")
        self.assertIsNone(result["training_session"])

    def test_transfer_failure_stops_session(self):
        raw = "训练图像分类模型，并使用迁移学习"
        modules = {"transfer_learning": requested("使用迁移学习", ["使用迁移学习"])}
        ready = Master(FakeModel(semantics(modules=modules))).analyze(raw, default_policy="allowed")
        executors = make_default_mocks()
        executors["transfer_learning"] = lambda _: {"status": "failed", "payload": {}, "events": [],
                                                     "error": "mock transfer failed", "mock": True}
        result = Scheduler(executors).prepare(ready, run_id="phase-a-transfer-fail")
        self.assertEqual(result["states"]["training_builder"], "succeeded")
        self.assertEqual(result["states"]["transfer_learning"], "failed")
        self.assertEqual(result["states"]["training_start"], "skipped")
        self.assertIsNone(result["training_session"])

    def test_conditional_preparation_module_is_rejected(self):
        raw = "资源压力时再选 benchmark，训练图像分类模型"
        modules = {"benchmark": requested("资源压力时再选 benchmark", ["资源压力时再选 benchmark"],
                                          "conditional", "resource_pressure")}
        ready = Master(FakeModel(semantics(modules=modules))).analyze(raw, default_policy="allowed")
        with self.assertRaisesRegex(SchedulerError, "准备阶段模块 benchmark"):
            build_graph(ready)


class DeepSeekTests(unittest.TestCase):
    def test_request_uses_selected_model_and_json_mode(self):
        class Response(BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.close()

        response = Response(json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode())
        with patch("autopilot.deepseek.urlopen", return_value=response) as call:
            content = DeepSeekModel("secret-for-test").complete([{"role": "user", "content": "test"}])
        self.assertEqual(content, "{}")
        request = call.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "deepseek-flash")
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertEqual(payload["max_tokens"], 8192)
        self.assertEqual(request.full_url, "https://api.deepseek.com/chat/completions")
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-for-test")

    def test_http_failure_does_not_expose_key(self):
        with patch("autopilot.deepseek.urlopen", side_effect=HTTPError("url", 401, "bad key", None,
                BytesIO(json.dumps({"error": {"message": "Invalid key secret-for-test"}}).encode()))):
            with self.assertRaises(ModelTransportError) as raised:
                DeepSeekModel("secret-for-test").complete([])
        self.assertNotIn("secret-for-test", str(raised.exception))

    def test_truncated_response_has_specific_error(self):
        class Response(BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.close()

        response = Response(json.dumps({"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}).encode())
        with patch("autopilot.deepseek.urlopen", return_value=response):
            with self.assertRaisesRegex(ModelTransportError, "token 上限"):
                DeepSeekModel("secret-for-test").complete([])


class CliTests(unittest.TestCase):
    def test_missing_environment_key_does_not_prompt(self):
        from autopilot.__main__ import main

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "", "API_KEY": ""}), \
             patch.object(sys, "argv", ["autopilot", "--master-only"]), \
             patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
             patch("builtins.print") as printed:
            self.assertEqual(main(), 2)
        self.assertIn("DEEPSEEK_API_KEY", printed.call_args.args[0])

    def test_environment_key_is_used_without_key_prompt_or_echo(self):
        from autopilot.__main__ import main

        ready = Master(FakeModel(semantics())).analyze("训练图像分类模型", default_policy="allowed")
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "secret-for-test"}), \
             patch.object(sys, "argv", ["autopilot", "--master-only"]), \
             patch("autopilot.__main__.DeepSeekModel") as model_class, \
             patch("autopilot.__main__.Master") as master_class, \
             patch("builtins.input", return_value="训练图像分类模型") as prompted, \
             patch("builtins.print") as printed:
            master_class.return_value.analyze.return_value = ready
            self.assertEqual(main(), 0)
        model_class.assert_called_once_with("secret-for-test")
        prompted.assert_called_once_with("请描述任务：")
        self.assertNotIn("secret-for-test", " ".join(str(call.args) for call in printed.call_args_list))

    def test_other_provider_keys_are_not_used(self):
        from autopilot.__main__ import main

        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "", "API_KEY": "old-secret",
                                    "SILICONFLOW_API_KEY": "old-provider-secret"}), \
             patch.object(sys, "argv", ["autopilot", "--master-only"]), \
             patch("autopilot.__main__.DeepSeekModel") as model_class, \
             patch("builtins.input", side_effect=AssertionError("unexpected prompt")), \
             patch("builtins.print") as printed:
            self.assertEqual(main(), 2)
        model_class.assert_not_called()
        self.assertNotIn("old-secret", str(printed.call_args_list))
        self.assertNotIn("old-provider-secret", str(printed.call_args_list))



if __name__ == "__main__":
    unittest.main()
