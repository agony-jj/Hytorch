import json

import pytest

from autopilot.training_builder.configuration import ConfigurationBuilder, ConfigurationError


class ScriptedModel:
    def __init__(self, *patches):
        self.responses = iter(patches)
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return json.dumps({"config_patch": next(self.responses), "unresolved": []})


@pytest.fixture
def context():
    return {
        "run_id": "config-test", "shared_context": {"raw_input": "用 MLP 训练 20 轮", "summary": "分类"},
        "module_context": "用 MLP 训练 20 轮", "module_evidence": ["20 轮"], "default_policy": "allowed",
        "epoch": None, "upstream": {"benchmark": {
            "task": {"type": "image_classification"}, "dataset": {"name": "MNIST", "validation_fraction": 0.1},
            "metrics": [{"name": "accuracy"}], "visualization": [{"name": "loss_curve"}],
        }}, "memory_summary": [], "prior_trace": [],
    }


@pytest.fixture
def patch():
    return {"model": {"type": "named", "name": "MLP", "params": {"fc_output_sizes": [16, 10]}},
            "training": {"epochs": 20}, "dataloader": {"train": {"batch_size": 32}},
            "optimizer": {"algorithm": {"type": "Adam"}}}


def test_patch_retry_and_mapping(context, patch):
    model = ScriptedModel(dict(patch, dataset={}), patch)
    draft = ConfigurationBuilder(model).draft(context)
    assert model.calls == 2
    config = draft.finalize()
    assert config["training"]["epochs"] == 20
    assert config["dataloader"]["train"]["batch_size"] == 32
    assert config["dataloader"]["train"]["shuffle"] is True
    assert config["optimizer"]["algorithm"]["params"] == {"alpha": 0.001}
    assert config["transforms"]["eval"][-1]["type"] == "Flatten"
    assert config["outputs"]["visualization"] == ["loss_epoch"]
    assert draft.sources["optimizer.algorithm.params.alpha"] == "optimizer_mapping:mlp/Adam"


def test_upstream_missing_stops_before_llm(context):
    del context["upstream"]["benchmark"]["dataset"]["validation_fraction"]
    model = ScriptedModel()
    with pytest.raises(ConfigurationError, match="upstream_missing"):
        ConfigurationBuilder(model).draft(context)
    assert model.calls == 0


@pytest.mark.parametrize("policy,error", [("declined", "needs_user_values"),
                                           ("undecided", "needs_default_confirmation")])
def test_defaults_require_permission(context, patch, policy, error):
    context["default_policy"] = policy
    with pytest.raises(ConfigurationError, match=error) as exc:
        ConfigurationBuilder(ScriptedModel(patch)).draft(context)
    assert "dataloader.train.shuffle" in exc.value.fields


def test_ps_finalization_does_not_regenerate(context, patch):
    model = ScriptedModel(patch)
    draft = ConfigurationBuilder(model).draft(context, ps_enabled=True)
    assert "distributed_config" not in draft.config["runtime"]
    assert draft.ps_request["training"]["global_batch_size"] == 32
    assert draft.ps_request["data"]["sample_shape"] == [784]
    dist = {"mode": "ps", "worker_count": 2, "communication": {},
            "workers": [{"worker_id": 0, "gpu_id": 0}, {"worker_id": 1, "gpu_id": 1}]}
    config = draft.finalize({"distributed_config": dist})
    assert config["runtime"]["distributed_config"] == dist
    assert model.calls == 1
    dist["workers"][1]["gpu_id"] = 0
    with pytest.raises(ConfigurationError, match="一一对应"):
        draft.finalize({"distributed_config": dist})


def test_incompatible_image_shape(context, patch):
    patch["transforms"] = {"train": [], "eval": []}
    with pytest.raises(ConfigurationError, match="transforms.train / model"):
        ConfigurationBuilder(ScriptedModel(patch)).draft(context)


@pytest.mark.parametrize("kind", ["missing_value", "explicit_requirement"])
def test_optimizer_clarification_only_blocks_explicit_requirements(context, patch, kind):
    patch.pop("optimizer")
    if kind == "explicit_requirement":
        context["shared_context"]["raw_input"] += "，指定未知优化器。"

    class Model:
        def complete(self, messages):
            requirement = "优化器算法未指定" if kind == "missing_value" else "指定未知优化器"
            return json.dumps({"config_patch": patch, "unresolved": [
                {"kind": kind, "field": "optimizer", "requirement": requirement, "reason": "无法确定"}
            ]})

    builder = ConfigurationBuilder(Model())
    if kind == "explicit_requirement":
        with pytest.raises(ConfigurationError, match="needs_clarification"):
            builder.draft(context)
    else:
        algorithm = builder.draft(context).config["optimizer"]["algorithm"]
        assert algorithm == {"type": "SGD", "params": {"lr": 0.01}}
