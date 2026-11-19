from pathlib import Path

import numpy as np
import pytest

from autopilot.training_builder import loaders
from autopilot.training_builder.train import build_training_program, load_training_config
from hytorch import datasets, models
from hytorch.metrics import precision_recall_f1


EXAMPLES = Path(__file__).resolve().parents[1] / "contracts/training_builder/examples"


def test_spiral_program_and_artifacts(tmp_path):
    config = load_training_config(EXAMPLES / "spiral_mlp.json")
    config["outputs"]["metrics"].append({"type": "precision_recall_f1", "params": {"average": "macro"}})
    config["outputs"]["artifacts"]["log_batches"] = True
    program = build_training_program(config, run_dir=tmp_path)
    data = program.dataloaders
    assert isinstance(program.model, models.MLP)
    assert set(data.train.dataset.indices).isdisjoint(data.validation.dataset.indices)
    assert len(data.train.dataset) + len(data.validation.dataset) == len(data.train.dataset.source)
    trainer = program.create_trainer()
    history = trainer.fit(data.train, data.validation, program.plan.epochs)
    assert len(history) == 2
    x, labels = zip(*(data.validation.dataset[i] for i in range(len(data.validation.dataset))))
    expected = precision_recall_f1(np.array(labels), program.model(np.array(x)), num_classes=3)
    assert history[-1]["val_f1"] == pytest.approx(expected["f1"])
    assert np.isfinite(trainer.evaluate(data.test)["loss"])
    for path in ("config.json", "metrics.jsonl", "summary.json", "checkpoints/best.npz",
                 "artifacts/accuracy_epoch.png", "artifacts/loss_epoch.png"):
        assert (tmp_path / path).stat().st_size > 0


@pytest.mark.parametrize("augmentation,penalty", [("CutMix", "l1"), ("MixUp", "l2")])
def test_cnn_with_soft_targets(tmp_path, monkeypatch, augmentation, penalty):
    def prepare(dataset):
        n = 40 if dataset.train else 10
        dataset.data = np.random.default_rng(5).integers(0, 256, (n, 1, 28, 28), dtype=np.uint8)
        dataset.label = np.arange(n) % 10

    monkeypatch.setattr(datasets.MNIST, "prepare", prepare)
    config = load_training_config(EXAMPLES / "mnist_cnn.json")
    config["loss"].update(type="softmax_cross_entropy_soft_label",
                          regularization={"type": penalty, "coefficient": 0.001})
    config["transforms"]["batch_augmentation"] = {"type": augmentation, "params": {}}
    config["dataloader"]["train"]["num_workers"] = 2
    config["optimizer"]["hooks"] = [{"type": "ClipGrad", "params": {"max_norm": 1}}]
    program = build_training_program(config, run_dir=tmp_path)
    assert isinstance(program.model, models.Sequential)
    trainer = program.create_trainer()
    history = trainer.fit(program.dataloaders.train, program.dataloaders.validation, 1)
    assert np.isfinite(history[0]["val_loss"])
    assert np.isfinite(trainer.evaluate(program.dataloaders.test)["loss"])


def test_config_conflicts(tmp_path):
    config = load_training_config(EXAMPLES / "spiral_mlp.json")
    config["dataset"]["validation_fraction"] = 0
    with pytest.raises(ValueError, match="validation"):
        build_training_program(config, run_dir=tmp_path)
    config["dataset"]["validation_fraction"] = 0.2
    config["loss"]["regularization"] = {"type": "l2", "coefficient": 0.1}
    config["optimizer"]["algorithm"] = {"type": "AdamW", "params": {}}
    with pytest.raises(ValueError, match="decay"):
        build_training_program(config, run_dir=tmp_path)
    with pytest.raises(NotImplementedError, match="PS"):
        loaders.resolve_runtime(dict(config["runtime"], distributed_config={"mode": "ps"}))
    with pytest.raises(NotImplementedError, match="SqueezeNet"):
        loaders.build_model({"type": "named", "name": "SqueezeNet", "params": {}})


@pytest.mark.parametrize("name", ["sigmoid_cross_entropy", "binary_cross_entropy", "mean_square_error"])
def test_elementwise_losses_use_class_targets(name):
    from hytorch import Variable

    loss = loaders.build_loss({"type": name, "params": {}, "regularization": None},
                              model=None, num_classes=3)
    scores = Variable(np.full((2, 3), 0.5, dtype=np.float32))
    value = loss(scores, np.array([0, 2]))
    value.backward()
    assert np.isfinite(value.data)
    assert np.all(np.isfinite(scores.grad.data))
