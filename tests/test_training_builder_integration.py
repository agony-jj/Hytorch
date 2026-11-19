"""Integration across Master, Scheduler, Benchmark mock and the real Builder."""
import json
from pathlib import Path

import numpy as np
import pytest

from autopilot.master import Master
from autopilot.module_mocks import ModuleMocks, result
from autopilot.module_scheduler import execute
from autopilot.training_builder.configuration import ConfigurationBuilder
from autopilot.training_builder.train import build_training_program, load_training_config
from autopilot.training_builder.loaders.outputs import ConfiguredTrainer
from autopilot.training_runner import TrainingRunner
from hytorch import datasets


TASK = "用 CNN 做手写数字识别，加 Dropout，CPU 训练 20 轮，允许默认设置。"


class BuilderIntegration(ModuleMocks):
    def __init__(self, model, run_dir):
        super().__init__()
        self.builder = ConfigurationBuilder(model)
        self.run_dir = run_dir

    def training_builder(self, context):
        draft = self.builder.draft(context)
        return dict(result(draft.finalize()), mock=False)

    def training_build(self, context):
        self.config = context["upstream"]["training_builder"]
        return build_training_program(self.config, run_dir=self.run_dir)


def run_integration(model, run_dir):
    master = Master(model).analyze(TASK, default_policy="allowed")
    assert master["status"] == "ready", master
    assert master["modules"]["benchmark"]["activation"] == "on"
    assert master["modules"]["training_builder"]["activation"] == "on"
    modules = BuilderIntegration(model, run_dir)
    outcome = execute(master, modules, runner=TrainingRunner())
    assert outcome["status"] == "succeeded", outcome["calls"]
    assert [call["node_id"] for call in outcome["calls"]][:4] == [
        "benchmark", "training_builder", "training_build", "training_runner"]
    config = modules.config
    assert config["dataset"]["source"]["type"] == "MNIST"
    assert config["training"]["epochs"] == 20
    assert config["runtime"]["device"] == "cpu"
    assert config["optimizer"]["algorithm"]["type"] == "SGD"
    assert any(layer["type"] in {"Dropout", "Dropout2d"} for layer in config["model"]["layers"])
    training = outcome["report_input"]["training"]
    assert training["completed_epochs"] == 20
    assert training["status"] == "completed"
    assert {"loss", "val_accuracy", "test_accuracy"} <= training["metrics"].keys()
    assert outcome["report"] is not None
    assert {"configuration", "metrics", "summary", "visualization"} <= {
        artifact["kind"] for artifact in outcome["report_input"]["artifacts"]}
    return outcome


def test_master_to_builder(tmp_path, monkeypatch):
    def prepare(dataset):
        n = 80 if dataset.train else 10
        dataset.data = np.zeros((n, 1, 28, 28), dtype=np.uint8)
        dataset.label = np.arange(n) % 10

    monkeypatch.setattr(datasets.MNIST, "prepare", prepare)
    intent = {"primary_intent": "train", "summary": "CNN 手写数字识别",
              "modules": {"training_builder": {"request": "requested",
                         "context_summary": "CNN 加 Dropout，CPU 训练 20 轮",
                         "evidence": ["加 Dropout", "CPU 训练 20 轮"], "trigger": None}},
              "missing": []}
    patch = {"config_patch": {"runtime": {"device": "cpu"}, "training": {"epochs": 20},
             "model": {"type": "sequential", "layers": [
                 {"type": "Conv2d", "params": {"out_channels": 4, "kernel_size": 3, "pad": 1}},
                 {"type": "flatten", "params": {}},
                 {"type": "Dropout", "params": {"p": 0.3}},
                 {"type": "Linear", "params": {"out_size": 10}},
             ]}}, "unresolved": []}

    class ScriptedModel:
        def complete(self, messages):
            return json.dumps(responses.pop(0), ensure_ascii=False)

    responses = [intent, patch]
    run_integration(ScriptedModel(), tmp_path)
    assert not responses


@pytest.mark.parametrize("fail_epoch", [None, 2])
def test_runner_preserves_completed_epochs(tmp_path, monkeypatch, fail_epoch):
    path = Path(__file__).resolve().parents[1] / "contracts/training_builder/examples/spiral_mlp.json"
    config = load_training_config(path)
    config["training"].update(epochs=5, early_stopping={
        "monitor": "val_loss", "mode": "min", "patience": 1, "min_delta": 100.0,
    })
    original = ConfiguredTrainer.train_one_epoch

    def train_one_epoch(self, loader, epoch):
        if epoch == fail_epoch:
            raise RuntimeError("injected training failure")
        return original(self, loader, epoch)

    monkeypatch.setattr(ConfiguredTrainer, "train_one_epoch", train_one_epoch)
    program = build_training_program(config, run_dir=tmp_path)
    controls = {"run_id": "spiral-test", "gpu_monitor": {"activation": "off"},
                "operator_optimization": {"activation": "off"}}
    final = TrainingRunner().run(program, controls)
    training = final["payload"]["training"]
    assert final["mock"] is False
    assert training["completed_epochs"] == (1 if fail_epoch else 2)
    assert "val_loss" in training["metrics"]
    assert ("test_accuracy" in training["metrics"]) is (fail_epoch is None)
    assert final["status"] == ("failed" if fail_epoch else "succeeded")
    assert "checkpoint" in {artifact["kind"] for artifact in final["payload"]["artifacts"]}
    summary = json.loads(program.outputs.recorder.summary_path.read_text(encoding="utf8"))
    assert summary["completed_epochs"] == training["completed_epochs"]
    assert summary["error"] == final["error"]
