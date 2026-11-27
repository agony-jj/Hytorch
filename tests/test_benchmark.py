"""Offline tests for Benchmark task selection and configuration validation."""

import json
from pathlib import Path

import pytest

from autopilot.benchmark import select_benchmark
from autopilot.module_mocks import validate


_EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "benchmark" / "examples"


@pytest.fixture
def driving():
    return {
        "task": {"description": "小车转向回归"},
        "dataset": {
            "source": {"params": {"data_dir": "data/udacity/donkey_center"}},
            "split": {"type": "driving_segment_manifest", "path": "data/udacity/benchmark_split.json"},
        },
    }


def _payload(result):
    validate("benchmark/output.schema.json", result)
    assert result["status"] == "succeeded", result["error"]
    assert result["mock"] is False
    assert set(result["payload"]["selection_reason"]) == {"task", "dataset", "metrics", "visualization"}
    return result["payload"]


def _assert_failure(request, field, policy="allowed"):
    result = select_benchmark(request, default_policy=policy)
    validate("benchmark/output.schema.json", result)
    assert result["status"] == "failed"
    assert result["mock"] is False
    assert result["payload"] == {}
    assert field in result["error"]


def test_mnist_goal_selects_classification_defaults():
    payload = _payload(select_benchmark(
        {"task": {"description": "手写数字识别"}}, default_policy="allowed",
    ))
    assert payload["task"] == {"type": "image_classification", "description": "手写数字识别"}
    assert payload["dataset"] == {
        "source": {"type": "MNIST", "params": {}}, "num_classes": 10, "validation_fraction": 0.1,
    }
    assert payload["metrics"] == [{"type": "accuracy", "params": {}}]
    assert payload["visualization"] == [{"type": "loss_epoch"}, {"type": "accuracy_epoch"}]


def test_mnist_explicit_source_infers_task_and_preserves_zero_and_opt_out():
    request = {
        "dataset": {"source": {"type": "mnist"}, "validation_fraction": 0},
        "metrics": [],
        "visualization": [],
    }
    payload = _payload(select_benchmark(request, default_policy="allowed"))
    assert payload["task"]["type"] == "image_classification"
    assert payload["dataset"]["source"]["type"] == "MNIST"
    assert payload["dataset"]["validation_fraction"] == 0
    assert payload["metrics"] == payload["visualization"] == []
    assert "按要求关闭" in payload["selection_reason"]["metrics"]
    assert "按要求关闭" in payload["selection_reason"]["visualization"]


@pytest.mark.parametrize("policy", ["undecided", "declined"])
def test_mnist_succeeds_with_sufficient_explicit_settings_under_nondefault_policy(policy):
    request = {
        "dataset": {"source": {"type": "MNIST"}, "validation_fraction": 0.2},
        "metrics": [{"type": "top_k_accuracy", "params": {"k": 3}}],
    }
    payload = _payload(select_benchmark(request, default_policy=policy))
    assert payload["dataset"]["validation_fraction"] == 0.2
    assert payload["metrics"] == request["metrics"]
    assert payload["visualization"] == []
    assert "未指定" in payload["selection_reason"]["visualization"]


def test_mnist_empty_optional_settings_with_policy_undecided():
    request = {"dataset": {"source": {"type": "MNIST"}, "validation_fraction": 0.2}}
    payload = _payload(select_benchmark(request))
    assert payload["metrics"] == payload["visualization"] == []


def test_metric_parameter_defaults_and_plot_follows_selected_metrics():
    request = {
        "task": {"type": "image_classification"},
        "metrics": [{"type": "top_k_accuracy"}, {"type": "precision_recall_f1"}],
    }
    payload = _payload(select_benchmark(request, default_policy="allowed"))
    assert payload["metrics"] == [
        {"type": "top_k_accuracy", "params": {"k": 5}},
        {"type": "precision_recall_f1", "params": {"average": "macro"}},
    ]
    assert payload["visualization"] == [{"type": "loss_epoch"}]
    assert "k=5" in payload["selection_reason"]["metrics"]
    assert "average=macro" in payload["selection_reason"]["metrics"]


def test_steering_goal_selects_regression_plan(driving):
    result = select_benchmark(driving, default_policy="allowed")
    payload = _payload(result)
    example = json.loads((_EXAMPLES / "steering_regression_context.json").read_text(encoding="utf-8"))
    expected = example["upstream"]["benchmark"]
    assert payload["task"]["type"] == "steering_regression"
    for field in ("dataset", "metrics", "visualization"):
        assert payload[field] == expected[field]
    assert "num_classes" not in payload["dataset"]
    assert "validation_fraction" not in payload["dataset"]


def test_steering_accepts_explicit_metric_and_plot_choices(driving):
    driving.pop("task")
    driving["dataset"]["source"]["type"] = "UdacityCenterFrames"
    driving["metrics"] = [{"type": "rmse", "params": {}}]
    driving["visualization"] = [{"type": "steering_trace"}]
    payload = _payload(select_benchmark(driving, default_policy="declined"))
    assert payload["task"]["type"] == "steering_regression"
    assert payload["metrics"] == driving["metrics"]
    assert payload["visualization"] == driving["visualization"]


def test_steering_split_type_can_be_defaulted_with_permission(driving):
    driving["dataset"]["source"]["type"] = "UdacityCenterFrames"
    driving["dataset"]["split"].pop("type")
    payload = _payload(select_benchmark(driving, default_policy="allowed"))
    assert payload["dataset"]["split"]["type"] == "driving_segment_manifest"
    _assert_failure(driving, "dataset.split.type", policy="declined")


@pytest.mark.parametrize("field", ["data_dir", "split_path"])
def test_steering_requires_data_and_manifest_paths(driving, field):
    expected = "dataset.source.params.data_dir"
    if field == "data_dir":
        driving["dataset"]["source"]["params"]["data_dir"] = " "
    else:
        del driving["dataset"]["split"]
        expected = "dataset.split.path"
    _assert_failure(driving, expected)


def test_steering_rejects_random_split_and_classification_metric(driving):
    driving["dataset"]["split"]["type"] = "random"
    _assert_failure(driving, "dataset.split.type")
    driving["dataset"]["split"]["type"] = "driving_segment_manifest"
    driving["metrics"] = [{"type": "accuracy"}]
    _assert_failure(driving, "metrics[0].type")


@pytest.mark.parametrize(
    "requirements, field",
    [
        ({}, "task.type"),
        ({"task": {"description": "训练一个模型"}}, "task.type"),
        ({"task": {"type": "object_detection"}}, "task.type"),
        ({"dataset": {"source": {"type": "FashionMNIST"}}}, "dataset.source.type"),
        ({"task": {"type": "steering_regression"}, "dataset": {"source": {"type": "MNIST"}}}, "dataset.source.type"),
        ({"task": {"type": "image_classification", "description": "小车转向回归"}}, "task.description"),
    ],
)
def test_unsupported_or_conflicting_task_and_data_fail(requirements, field):
    _assert_failure(requirements, field)


@pytest.mark.parametrize("value", [-0.1, 1, True, "0.1", float("nan"), float("inf")])
def test_mnist_rejects_invalid_validation_fraction(value):
    _assert_failure(
        {"task": {"type": "image_classification"}, "dataset": {"validation_fraction": value}},
        "dataset.validation_fraction",
    )


@pytest.mark.parametrize("value", [0, 11, True, "3"])
def test_top_k_requires_integer_in_class_range(value):
    _assert_failure({
        "task": {"type": "image_classification"},
        "metrics": [{"type": "top_k_accuracy", "params": {"k": value}}],
    }, "metrics.top_k_accuracy.params.k")


@pytest.mark.parametrize(("metric", "field"), [("top_k_accuracy", "k"), ("precision_recall_f1", "average")])
def test_missing_metric_parameter_requires_default_permission(metric, field):
    request = {
        "dataset": {"source": {"type": "MNIST"}, "validation_fraction": 0.2},
        "metrics": [{"type": metric}],
    }
    _assert_failure(request, f"metrics.{metric}.params.{field}", policy="declined")


def test_repeated_metrics_and_plot_aliases_are_normalized():
    request = {
        "dataset": {"source": {"type": "MNIST"}},
        "metrics": [
            {"type": "top_k_accuracy", "params": {"k": 3}},
            {"type": "top_k_accuracy", "params": {"k": 3}},
            {"type": "top_k_accuracy", "params": {"k": 5}},
        ],
        "visualization": [{"type": "loss_curve"}, {"type": "loss_epoch"}],
    }
    payload = _payload(select_benchmark(request, default_policy="allowed"))
    assert [metric["params"]["k"] for metric in payload["metrics"]] == [3, 5]
    assert payload["visualization"] == [{"type": "loss_epoch"}]


def test_two_f1_average_modes_conflict():
    _assert_failure({
        "task": {"type": "image_classification"},
        "metrics": [
            {"type": "precision_recall_f1", "params": {"average": "micro"}},
            {"type": "precision_recall_f1", "params": {"average": "macro"}},
        ],
    }, "metrics.precision_recall_f1")


@pytest.mark.parametrize("plot", ["loss_epoch", "accuracy_epoch"])
def test_epoch_plots_require_validation_set(plot):
    request = {"task": {"type": "image_classification"}, "dataset": {"validation_fraction": 0}}
    payload = _payload(select_benchmark(request, default_policy="allowed"))
    assert payload["visualization"] == []
    request["visualization"] = [{"type": plot}]
    _assert_failure(request, "dataset.validation_fraction")


def test_accuracy_curve_requires_accuracy_metric():
    _assert_failure({
        "task": {"type": "image_classification"},
        "metrics": [],
        "visualization": [{"type": "accuracy_curve"}],
    }, "metrics 包含 accuracy")


def test_unapproved_defaults_request_missing_source_or_split():
    _assert_failure({"task": {"type": "image_classification"}}, "dataset.source.type", policy="undecided")
    _assert_failure({"dataset": {"source": {"type": "MNIST"}}}, "dataset.validation_fraction", policy="declined")


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"metrics": None}, "metrics"),
        ({"visualization": {"type": "loss_epoch"}}, "visualization"),
        ({"metrics": [{"type": "accuracy", "params": {"unexpected": 1}}]}, "metrics.accuracy.params"),
        ({"dataset": {"num_classes": 9}}, "dataset.num_classes"),
        ({"dataset": {"split": {"path": "unused.json"}}}, "dataset"),
    ],
)
def test_malformed_and_incompatible_fields_fail(extra, field):
    _assert_failure({"task": {"type": "image_classification"}, **extra}, field)
