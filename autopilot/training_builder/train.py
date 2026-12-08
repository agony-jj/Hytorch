"""Training Builder entry points. Importing this module does not start training."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

from jsonschema import Draft202012Validator, ValidationError
from referencing import Registry, Resource

from . import loaders

TrainingConfig = dict[str, Any]
CONTRACTS = Path(__file__).resolve().parents[2] / "contracts"


def validate_training_config(config: TrainingConfig) -> None:
    """Validate a resolved internal configuration, including local references."""
    registry = Registry().with_resources(
        (p.as_uri(), Resource.from_contents(json.loads(p.read_text(encoding="utf8"))))
        for p in CONTRACTS.rglob("*.schema.json")
    ).crawl()
    schema = CONTRACTS / "training_builder/internal.schema.json"
    Draft202012Validator({"$ref": schema.as_uri()}, registry=registry).validate(config)


def load_training_config(path: Path) -> TrainingConfig:
    """Read a resolved internal configuration from JSON."""
    config = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    validate_training_config(config)
    return config


@dataclass
class TrainingProgram:
    """Assembled components handed to Runner in the same process."""
    runtime: Any
    transforms: Any
    dataloaders: Any
    model: Any
    loss_fn: Any
    optimizer: Any
    outputs: Any
    plan: Any
    handwritten_steering: bool = False

    @property
    def graph_eligible(self):
        from hytorch.optimizers import SGD
        return self.runtime.gpu and type(self.optimizer) is SGD and not self.optimizer.hooks

    def create_trainer(self):
        """Give the Runner a configured Trainer; fitting and final testing belong to it."""
        from .loaders.outputs import ConfiguredTrainer

        callbacks = list(self.outputs.callbacks)
        if self.plan.early_stopping is not None:
            callbacks.append(self.plan.early_stopping)
        return ConfiguredTrainer(
            self.model, self.optimizer, self.loss_fn, metrics=self.outputs.metrics,
            classification=self.outputs.classification, callbacks=callbacks,
            recorder=self.outputs.recorder, log_batches=self.outputs.log_batches,
            batch_augment=self.transforms.batch_augmentation,
        )


def _check_sections(config):
    outputs = config["outputs"]
    has_validation = "split" in config["dataset"] or config["dataset"]["validation_fraction"] > 0
    has_accuracy = any(item["type"] == "accuracy" for item in outputs["metrics"])
    if config["dataset"]["source"]["type"] == "UdacityCenterFrames":
        if config["loss"]["type"] != "mean_square_error":
            raise ValueError("steering_regression requires mean_square_error")
        if any(item["type"] not in ("mae", "rmse") for item in outputs["metrics"]):
            raise ValueError("steering_regression requires regression metrics")
        if "accuracy_epoch" in outputs["visualization"] or config["transforms"]["batch_augmentation"]:
            raise ValueError("steering_regression cannot use classification curves or batch augmentation")
        geometry = {"RandomHorizontalFlip", "RandomVerticalFlip", "RandomRotate90", "RandomShift", "RandomCrop"}
        if any(step["type"] in geometry for step in config["transforms"]["train"]):
            raise ValueError("Steering geometric augmentation requires paired label adaptation")
    if outputs["visualization"] and not has_validation:
        raise ValueError("outputs.visualization requires a validation split for paired curves")
    for callback in (config["training"]["early_stopping"], outputs["artifacts"]["checkpoint"]):
        if callback:
            monitor = callback["monitor"]
            if monitor.startswith("val_") and not has_validation:
                raise ValueError(f"Monitor {monitor} requires a validation split")
            if monitor.endswith("accuracy") and not has_accuracy:
                raise ValueError(f"Monitor {monitor} requires outputs.metrics.accuracy")
    algorithm = config["optimizer"]["algorithm"]
    decays = sum(hook["type"] == "WeightDecay" and hook["params"]["rate"] > 0
                 for hook in config["optimizer"]["hooks"])
    if algorithm["type"] == "AdamW" and algorithm["params"].get("weight_decay", 0.01) > 0:
        decays += 1
    if config["loss"]["regularization"]:
        decays += 1
    if decays > 1:
        raise ValueError("Configure only one of loss regularization, WeightDecay or AdamW weight decay")


def build_training_program(config: TrainingConfig, *, run_dir: Path) -> TrainingProgram:
    """Assemble an already validated config. Runner owns execution."""
    _check_sections(config)
    classes = config["dataset"].get("num_classes")
    runtime = loaders.resolve_runtime(config["runtime"])
    transforms = loaders.build_transforms(config["transforms"], num_classes=classes)
    datasets = loaders.build_datasets(config["dataset"], transforms=transforms, seed=config["runtime"]["seed"])
    batches = loaders.build_dataloaders(config["dataloader"], datasets=datasets, runtime=runtime)
    model = loaders.build_model(config["model"])
    if runtime.gpu:
        model.to_gpu()
    loss_fn = loaders.build_loss(config["loss"], model=model, num_classes=classes)
    optimizer = loaders.build_optimizer(config["optimizer"], model=model)
    outputs = loaders.build_outputs(config["outputs"], run_dir=run_dir, num_classes=classes)
    plan = loaders.build_training_plan(config["training"])
    outputs.recorder.save_config(config)
    # Older DonkeyNet benchmark clients use this flag to construct their matching model.
    steering = (runtime.gpu and config["dataset"]["source"]["type"] == "UdacityCenterFrames"
                and config["model"].get("name") == "DonkeyNet" and model.drop.p == 0
                and config["optimizer"]["algorithm"]["type"] == "SGD" and not optimizer.hooks
                and config["loss"]["regularization"] is None)
    return TrainingProgram(runtime, transforms, batches, model, loss_fn, optimizer, outputs, plan, steering)


def main(argv=None, *, runner=None) -> int:
    parser = argparse.ArgumentParser(description="从 Training Builder 内部配置装配训练程序")
    parser.add_argument("--config", type=Path, required=True, help="完整训练配置 JSON")
    parser.add_argument('--gpu-monitor', action='store_true', help='Enable GPU resource monitoring')
    parser.add_argument('--operator-optimization', action='store_true',
                        help='Select an execution plan before formal training')
    parser.add_argument('--operator-optimization-mode', choices=('pretrain', 'online'), default='pretrain',
                        help='Use online to reproduce the earlier per-epoch operator trials')
    parser.add_argument('--cuda-backend', '--steering-backend', dest='steering_backend',
                        choices=('auto', 'cupy', 'handwritten'), default='auto',
                        help='GPU models use handwritten CUDA operators by default; cupy selects the reference')
    parser.add_argument('--cuda-graph', choices=('auto','off'), default='auto',
                        help='Select off to measure the same CUDA operators in eager mode')
    parser.add_argument("--run-dir", type=Path, help="本次运行的独立产物目录")
    parser.add_argument("--check-config", action="store_true", help="只校验配置结构")
    args = parser.parse_args(argv)
    try:
        config = load_training_config(args.config)
        if args.check_config:
            print("配置结构校验通过")
            return 0
        run_id = uuid4().hex
        run_dir = args.run_dir or Path(config["outputs"]["artifacts"]["root_dir"]) / run_id
        program = build_training_program(config, run_dir=run_dir)
        if runner is None:
            from ..training_runner import TrainingRunner

            runner = TrainingRunner()
        off = {"activation": "off", "context_summary": "", "evidence": [], "trigger": None}
        monitor = args.gpu_monitor or (args.operator_optimization and args.operator_optimization_mode == "online")
        outcome = runner.run(program, {"run_id": run_id, "gpu_monitor": dict(off, activation='on' if monitor else 'off'),
                                       "operator_optimization_mode": args.operator_optimization_mode,
                                       "steering_backend": args.steering_backend,
                                       "cuda_graph": args.cuda_graph,
                                       "operator_optimization": dict(off,activation='on' if args.operator_optimization else 'off')})
        print(json.dumps(outcome, ensure_ascii=False, indent=2))
        if outcome["status"] == "failed":
            print(outcome["error"], file=sys.stderr)
            return 1
        return 0
    except ValidationError as exc:
        print(f"配置无效 {exc.json_path}：{exc.message}", file=sys.stderr)
    except (NotImplementedError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
