"""Exercise TaskContext-to-plan extraction with an injected SemanticModel."""

import json
from pathlib import Path
import sys

import pytest

from autopilot.benchmark import run_benchmark
from autopilot.deepseek import ModelTransportError
from autopilot.master import Master, MasterError
from autopilot.module_mocks import ModuleMocks, result, validate
from autopilot.module_scheduler import execute


class FixedModel:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, messages):
        self.calls.append(list(messages))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)


def _context(raw_input, *, policy="allowed", summary="", module_evidence=None):
    return {
        "run_id": "benchmark-extraction-test",
        "shared_context": {"raw_input": raw_input, "summary": ""},
        "module_context": summary,
        "module_evidence": [] if module_evidence is None else module_evidence,
        "default_policy": policy,
        "epoch": None,
        "upstream": {},
        "memory_summary": [],
        "prior_trace": [],
    }


def _semantics(requirements, evidence, *, unresolved=None):
    return {
        "requirements": requirements,
        "evidence": evidence,
        "unresolved": [] if unresolved is None else unresolved,
    }


_MNIST = _semantics(
    {"dataset": {"source": {"type": "MNIST"}}},
    {"dataset": ["用 MNIST"]},
)

_DRIVING = _semantics(
    {
        "task": {"type": "steering_regression", "description": "小车转向回归"},
        "dataset": {
            "source": {"params": {"data_dir": "data/udacity/donkey_center"}},
            "split": {"type": "driving_segment_manifest", "path": "data/udacity/benchmark_split.json"},
        },
    },
    {
        "task": ["小车转向回归"],
        "dataset": ["数据目录 data/udacity/donkey_center", "清单 data/udacity/benchmark_split.json"],
    },
)
_DRIVING_TEXT = "做小车转向回归，数据目录 data/udacity/donkey_center，清单 data/udacity/benchmark_split.json，允许默认设置。"


def _plan(context, model):
    result = run_benchmark(context, model)
    validate("benchmark/output.schema.json", result)
    assert result["status"] == "succeeded", result["error"]
    assert result["mock"] is False
    return result["payload"]


def _failure(context, model):
    result = run_benchmark(context, model)
    validate("benchmark/output.schema.json", result)
    assert result["status"] == "failed"
    assert result["payload"] == {}
    return result["error"]


def test_extract_mnist_request_and_apply_program_defaults():
    context = _context("用 MNIST 练手写数字识别，允许默认设置。", summary="手写数字分类", module_evidence=["用 MNIST"])
    model = FixedModel(_MNIST)
    plan = _plan(context, model)
    assert plan["task"]["type"] == "image_classification"
    assert plan["dataset"]["source"]["type"] == "MNIST"
    assert plan["dataset"]["validation_fraction"] == 0.1
    assert plan["metrics"] == [{"type": "accuracy", "params": {}}]
    assert {plot["type"] for plot in plan["visualization"]} == {"loss_epoch", "accuracy_epoch"}
    assert len(model.calls) == 1
    request = json.loads(model.calls[0][1]["content"])
    assert request["raw_input"] == context["shared_context"]["raw_input"]
    assert request["module_context"] == context["module_context"]
    assert request["module_evidence"] == context["module_evidence"]
    assert request["profiles"]["steering_regression"]["dataset"] == "UdacityCenterFrames"
    assert "default_policy" not in request


def test_extract_driving_request_and_preserve_paths():
    model = FixedModel(_DRIVING)
    plan = _plan(_context(_DRIVING_TEXT), model)
    assert plan["task"]["type"] == "steering_regression"
    assert plan["dataset"] == {
        "source": {"type": "UdacityCenterFrames", "params": {"data_dir": "data/udacity/donkey_center"}},
        "split": {"type": "driving_segment_manifest", "path": "data/udacity/benchmark_split.json"},
    }
    assert [item["type"] for item in plan["metrics"]] == ["mae", "rmse"]
    assert [item["type"] for item in plan["visualization"]] == ["loss_epoch", "steering_trace"]
    assert len(model.calls) == 1


@pytest.mark.parametrize(("raw_input", "response"), [
    ("用 MNIST，允许默认设置，但不要画图。", _MNIST),
    (_DRIVING_TEXT + "不要画图。", _DRIVING),
])
def test_no_plots_is_preserved_when_defaults_are_allowed(raw_input, response):
    model = FixedModel(_semantics(
        {**response["requirements"], "visualization": []},
        {**response["evidence"], "visualization": ["不要画图"]},
    ))
    plan = _plan(_context(raw_input), model)
    assert plan["visualization"] == []
    assert plan["metrics"]
    assert "关闭图表" in plan["selection_reason"]["visualization"]


def test_invalid_json_is_retried_once():
    model = FixedModel("not JSON", _MNIST)
    _plan(_context("用 MNIST。"), model)
    assert len(model.calls) == 2
    assert model.calls[1][:2] == model.calls[0]
    assert model.calls[1][-1]["role"] == "user"
    assert "重新输出" in model.calls[1][-1]["content"]


@pytest.mark.parametrize(("invalid", "field"), [
    (_semantics({"visualization": []}, {"visualization": ["用户没说过的原话"]}), "evidence.visualization"),
    (_semantics({"visualization": []}, {}), "evidence"),
    (_semantics({"visualization": None}, {"visualization": ["不要画图"]}), "requirements.visualization"),
])
def test_malformed_requirements_or_evidence_fail_after_retry(invalid, field):
    model = FixedModel(invalid, invalid)
    error = _failure(_context("用 MNIST，不要画图。"), model)
    assert "需求提取响应无效" in error
    assert field in error
    assert len(model.calls) == 2


def test_invented_path_is_rejected_even_with_a_real_quote():
    response = _semantics(
        {"dataset": {"source": {"params": {"data_dir": "invented/path"}}}},
        {"dataset": ["数据目录 data/udacity/donkey_center"]},
    )
    model = FixedModel(response, _DRIVING)
    plan = _plan(_context(_DRIVING_TEXT), model)
    assert plan["dataset"]["source"]["params"]["data_dir"] == "data/udacity/donkey_center"
    assert "dataset.source.params.data_dir" in model.calls[1][-1]["content"]


def test_model_cannot_override_default_policy():
    model = FixedModel({**_MNIST, "default_policy": "allowed"}, _MNIST)
    error = _failure(_context("用 MNIST，不用默认设置。", policy="declined"), model)
    assert "dataset.validation_fraction" in error
    assert len(model.calls) == 2
    assert "default_policy" in model.calls[1][-1]["content"]


def test_unresolved_explicit_request_blocks_default_selection():
    model = FixedModel({
        **_MNIST,
        "unresolved": [{"field": "visualization", "quote": "画 ROC 曲线", "reason": "当前缺少此图表配置"}],
    })
    error = _failure(_context("用 MNIST，画 ROC 曲线，允许默认设置。"), model)
    assert "请澄清" in error
    assert "画 ROC 曲线" in error
    assert len(model.calls) == 1


def test_selector_surfaces_incompatible_explicit_metric_without_retry():
    model = FixedModel(_semantics(
        {**_DRIVING["requirements"], "metrics": [{"type": "accuracy", "params": {}}]},
        {**_DRIVING["evidence"], "metrics": ["报告分类准确率"]},
    ))
    error = _failure(_context(_DRIVING_TEXT + "报告分类准确率。"), model)
    assert "不支持当前任务的指标 accuracy" in error
    assert len(model.calls) == 1


def test_invalid_context_is_rejected_before_model_call():
    model = FixedModel()
    error = _failure(_context("用 MNIST。", module_evidence=["小车"]), model)
    assert "module_evidence" in error
    assert model.calls == []


def test_transport_failure_is_returned_without_semantic_retry():
    model = FixedModel(ModelTransportError("模拟模型连接失败"))
    error = _failure(_context("用 MNIST。"), model)
    assert "模拟模型连接失败" in error
    assert len(model.calls) == 1


def test_scheduler_selects_driving_config_directly_from_structured_requirements():
    master = Master(FixedModel({
        "primary_intent": "benchmark", "summary": "小车配置", "modules": {}, "missing": [],
    })).analyze(_DRIVING_TEXT, default_policy="allowed")
    unused_model = FixedModel()
    requirements = {**_DRIVING["requirements"], "visualization": []}

    outcome = execute(master, ModuleMocks(), benchmark_requirements=requirements, benchmark_model=unused_model)

    assert outcome["status"] == "succeeded", outcome["calls"]
    assert outcome["calls"] == [{"node_id": "benchmark", "status": "succeeded"}]
    assert unused_model.calls == []
    configuration = outcome["report_input"]["configuration"]["benchmark"]
    assert configuration["task"]["type"] == "steering_regression"
    assert configuration["dataset"]["split"]["path"] == "data/udacity/benchmark_split.json"
    assert [item["type"] for item in configuration["metrics"]] == ["mae", "rmse"]
    assert configuration["visualization"] == []
    assert outcome["report_input"]["training"]["status"] == "not_started"


def test_scheduler_does_not_apply_defaults_without_master_permission():
    master = Master(FixedModel({
        "primary_intent": "train", "summary": "MNIST", "modules": {}, "missing": [],
    })).analyze("用 MNIST 训练，禁止默认设置。", default_policy="declined")

    outcome = execute(master, ModuleMocks(), benchmark_requirements=_MNIST["requirements"])

    assert outcome["status"] == "failed"
    assert [call["node_id"] for call in outcome["calls"]] == ["benchmark", "reporter"]
    assert "dataset.validation_fraction" in outcome["report_input"]["execution"]["reason"]
    assert outcome["report_input"]["training"]["status"] == "not_started"


def _master_benchmark_response(raw, requirements, *, intent="benchmark"):
    return {
        "primary_intent": intent,
        "summary": "Benchmark 配置",
        "modules": {
            "benchmark": {
                "request": "requested", "context_summary": raw, "evidence": [raw],
                "trigger": None, "requirements": requirements,
            },
        },
        "missing": [],
    }


@pytest.mark.parametrize(("raw", "requirements", "task_type", "source_type", "metrics", "plots"), [
    ("为 MNIST 生成手写数字识别配置。", _MNIST["requirements"], "image_classification", "MNIST",
     ["accuracy"], ["loss_epoch", "accuracy_epoch"]),
    (_DRIVING_TEXT, _DRIVING["requirements"], "steering_regression", "UdacityCenterFrames",
     ["mae", "rmse"], ["loss_epoch", "steering_trace"]),
    (_DRIVING_TEXT + "不要画图。", {**_DRIVING["requirements"], "visualization": []},
     "steering_regression", "UdacityCenterFrames", ["mae", "rmse"], []),
])
def test_scheduler_generates_config_from_master_output(raw, requirements, task_type, source_type, metrics, plots):
    model = FixedModel(_master_benchmark_response(raw, requirements))
    master = Master(model).analyze(raw, default_policy="allowed")
    validate("master/output.schema.json", master)
    assert master["modules"]["benchmark"]["requirements"] == requirements

    outcome = execute(master, ModuleMocks())

    assert outcome["status"] == "succeeded", outcome["calls"]
    assert outcome["calls"] == [{"node_id": "benchmark", "status": "succeeded"}]
    configuration = outcome["report_input"]["configuration"]
    assert configuration["status"] == "complete"
    plan = configuration["benchmark"]
    assert plan["task"]["type"] == task_type
    assert plan["dataset"]["source"]["type"] == source_type
    assert [metric["type"] for metric in plan["metrics"]] == metrics
    assert [plot["type"] for plot in plan["visualization"]] == plots
    if task_type == "steering_regression":
        assert plan["dataset"]["split"] == _DRIVING["requirements"]["dataset"]["split"]
    assert outcome["report_input"]["training"]["status"] == "not_started"
    assert len(model.calls) == 1


def test_missing_driving_split_from_master_blocks_builder():
    raw = "训练小车转向回归，数据目录 data/udacity/donkey_center。"
    requirements = {
        "task": _DRIVING["requirements"]["task"],
        "dataset": {"source": _DRIVING["requirements"]["dataset"]["source"]},
    }
    model = FixedModel(_master_benchmark_response(raw, requirements, intent="train"))
    master = Master(model).analyze(raw, default_policy="allowed")

    outcome = execute(master, ModuleMocks())

    assert outcome["status"] == "failed"
    assert [call["node_id"] for call in outcome["calls"]] == ["benchmark", "reporter"]
    assert "dataset.split.path" in outcome["calls"][0]["error"]
    assert outcome["report_input"]["configuration"]["status"] == "incomplete"
    assert outcome["report_input"]["training"]["status"] == "not_started"


def test_driving_payload_reaches_builder_from_master(monkeypatch):
    config_path = (Path(__file__).resolve().parents[1] / "contracts" / "benchmark" / "examples"
                   / "udacity_steering_config.json")
    example_result = json.loads(config_path.read_text(encoding="utf-8"))
    validate("benchmark/output.schema.json", example_result)
    payload = example_result["payload"]
    requirements = {key: value for key, value in payload.items() if key != "selection_reason"}
    raw = "训练小车转向回归，用 Udacity 数据目录 data/udacity/donkey_center 和清单 data/udacity/benchmark_split.json，报告 MAE 和 RMSE，画 loss 曲线和转向叠图。"
    master = Master(FixedModel(_master_benchmark_response(raw, requirements, intent="train"))).analyze(raw)
    mocks = ModuleMocks()
    received = []

    def receive(context):
        received.append(context["upstream"]["benchmark"])
        return result({}, "测试在 Builder 收到配置后停止")

    monkeypatch.setattr(mocks, "training_builder", receive)
    unused_model = FixedModel()
    outcome = execute(master, mocks, benchmark_requirements=_MNIST["requirements"], benchmark_model=unused_model)

    assert received == [payload]
    assert unused_model.calls == []
    assert [call["node_id"] for call in outcome["calls"]] == ["benchmark", "training_builder", "reporter"]
    assert outcome["report_input"]["training"]["status"] == "not_started"


def test_master_rejects_a_dataset_path_without_original_evidence():
    raw = "生成小车转向回归配置。"
    model = FixedModel(_master_benchmark_response(raw, _DRIVING["requirements"]))
    with pytest.raises(MasterError, match=r"dataset\.source\.params\.data_dir.*原文依据"):
        Master(model, retries=0).analyze(raw)


def test_standalone_request_without_requirements_does_not_use_training_mock():
    model = FixedModel({"primary_intent": "benchmark", "summary": "生成配置", "modules": {}, "missing": []})
    master = Master(model).analyze("生成 Benchmark 配置。")

    outcome = execute(master, ModuleMocks())

    assert outcome["status"] == "failed"
    assert "task.type" in outcome["calls"][0]["error"]


@pytest.mark.parametrize("structured", [True, False])
def test_cli_routes_benchmark_requirements_from_master_or_legacy_text(monkeypatch, capsys, structured):
    from autopilot.__main__ import main

    raw = _DRIVING_TEXT + "只生成配置，不跑模型。使用 UdacityCenterFrames，报告 MAE、RMSE，画 loss 曲线和转向叠图。"
    requirements = {
        **_DRIVING["requirements"],
        "dataset": {
            **_DRIVING["requirements"]["dataset"],
            "source": {"type": "UdacityCenterFrames", **_DRIVING["requirements"]["dataset"]["source"]},
        },
        "metrics": [{"type": "mae"}, {"type": "rmse"}],
        "visualization": [{"type": "loss_epoch"}, {"type": "steering_trace"}],
    }
    master_response = _master_benchmark_response(raw, requirements)
    responses = [master_response]
    if not structured:
        del master_response["modules"]["benchmark"]["requirements"]
        responses.append(_semantics(requirements, {field: [raw] for field in requirements}))
    model = FixedModel(*responses)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-only")
    monkeypatch.setattr(sys, "argv", ["autopilot"])
    monkeypatch.setattr("autopilot.__main__.DeepSeekModel", lambda _: model)
    monkeypatch.setattr("builtins.input", lambda _: raw)

    assert main() == 0

    workflow = json.loads(capsys.readouterr().out.split("完整工作流结果：\n", 1)[1])
    assert workflow["report_input"]["configuration"]["benchmark"]["task"]["type"] == "steering_regression"
    assert workflow["calls"] == [{"node_id": "benchmark", "status": "succeeded"}]
    assert len(model.calls) == (1 if structured else 2)
