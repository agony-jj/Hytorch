"""Train and evaluate DonkeyNet against a fixed driving-segment manifest."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from hytorch.callbacks import CheckpointCallback
from hytorch.core import no_grad, test_mode, using_config
from hytorch.dataloaders import DataLoader
from hytorch.functions import mean_square_error
from hytorch.metrics import mean_absolute_error, root_mean_squared_error
from hytorch.optimizers import AdamW
from hytorch.recorder import MetricRecorder
from hytorch.training import Trainer

from .model import build_model
from .tub_dataset import DonkeyDataset


_SPLITS = ("train", "validation", "test")
_METRICS = {"mae": mean_absolute_error, "rmse": root_mean_squared_error}
_PLOTS = ("loss_epoch", "steering_trace")


@dataclass(frozen=True)
class DrivingSegment:
    segment_id: str
    recording_id: str
    split: str
    start_frame: int
    end_frame_exclusive: int

    @property
    def frames(self) -> range:
        return range(self.start_frame, self.end_frame_exclusive)


def load_driving_splits(manifest: dict, frame_indices: tuple[int, ...]) -> dict[str, list[DrivingSegment]]:
    """Validate manifest ranges against dataset frame IDs, not array positions."""
    if not isinstance(manifest, dict) or manifest.get("schema_version") != "1.0":
        raise ValueError("切分清单 schema_version 必须为 1.0")
    guard_frames = manifest.get("guard_frames")
    if type(guard_frames) is not int or guard_frames < 0:
        raise ValueError("guard_frames 必须是非负整数")
    entries = manifest.get("segments")
    if not isinstance(entries, list) or not entries:
        raise ValueError("切分清单需要非空的 segments")
    available = set(frame_indices)
    if len(available) != len(frame_indices):
        raise ValueError("驾驶数据含重复的原始帧号")

    used_frames = set()
    segment_ids = set()
    by_recording = defaultdict(list)
    by_split = {split: [] for split in _SPLITS}
    for number, entry in enumerate(entries):
        if not isinstance(entry, dict) or set(entry) != set(DrivingSegment.__annotations__):
            raise ValueError(f"segments[{number}] 字段不匹配")
        segment = DrivingSegment(**entry)
        if not all(isinstance(value, str) and value.strip()
                   for value in (segment.segment_id, segment.recording_id)):
            raise ValueError(f"segments[{number}] 的片段或录制标识无效")
        if segment.segment_id in segment_ids or segment.split not in _SPLITS:
            raise ValueError(f"片段 {segment.segment_id} 的标识重复或集合无效")
        first, stop = segment.start_frame, segment.end_frame_exclusive
        if type(first) is not int or type(stop) is not int or not 0 <= first < stop:
            raise ValueError(f"片段 {segment.segment_id} 的帧范围无效")
        if stop - first > len(available) or not available.issuperset(segment.frames):
            raise ValueError(f"片段 {segment.segment_id} 引用了缺失帧")
        if not used_frames.isdisjoint(segment.frames):
            raise ValueError(f"片段 {segment.segment_id} 与其他片段的帧重复")
        used_frames.update(segment.frames)
        segment_ids.add(segment.segment_id)
        by_recording[segment.recording_id].append(segment)
        by_split[segment.split].append(segment)

    for recording_id, segments in by_recording.items():
        segments.sort(key=lambda segment: segment.start_frame)
        for first, second in zip(segments, segments[1:]):
            if first.split != second.split and (
                guard_frames == 0 or second.start_frame - first.end_frame_exclusive < guard_frames
            ):
                raise ValueError(f"录制 {recording_id} 的跨集合片段隔离帧不足")
    for split, segments in by_split.items():
        if not segments:
            raise ValueError(f"{split} 集合为空")
        segments.sort(key=lambda segment: segment.start_frame)
    return by_split


def _test_predictions(model, loader, frame_indices):
    truth, predictions = [], []
    with no_grad(), test_mode():
        for images, targets in loader:
            output = model(images).data
            if output.shape != targets.shape or targets.shape != (len(images), 1):
                raise ValueError("小车模型必须为每帧返回一个转向值，形状为 [N, 1]")
            truth.append(targets.reshape(-1))
            predictions.append(output.reshape(-1))
    expected, predicted = np.concatenate(truth), np.concatenate(predictions)
    if len(expected) != len(frame_indices):
        raise ValueError("测试输出数量与切分清单不一致")
    invalid = np.flatnonzero(~np.isfinite(expected) | ~np.isfinite(predicted))
    if invalid.size:
        raise ValueError(f"原始帧 {frame_indices[invalid[0]]} 的标签或预测不是有限数值")
    return expected, predicted


def _save_plots(recorder, history, frame_indices, truth, predictions, trace_segment, plot_types):
    from matplotlib.figure import Figure

    if "loss_epoch" in plot_types:
        figure = Figure(figsize=(8, 4), layout="constrained")
        axis = figure.subplots()
        epochs = [record["epoch"] for record in history]
        axis.plot(epochs, [record["loss"] for record in history], marker="o", label="Train")
        axis.plot(epochs, [record["val_loss"] for record in history], marker="o", label="Validation")
        axis.set(xlabel="Epoch", ylabel="MSE", title="DonkeyNet training and validation loss", xticks=epochs)
        axis.legend()
        axis.grid(alpha=0.2)
        figure.savefig(recorder.artifact_path("loss_epoch.png"), dpi=150)

    if "steering_trace" in plot_types:
        figure = Figure(figsize=(11, 4.8), layout="constrained")
        axis = figure.subplots()
        count = len(trace_segment.frames)
        axis.plot(frame_indices[:count], truth[:count], lw=1.2, label="Human steering")
        axis.plot(frame_indices[:count], predictions[:count], lw=1.2, label="DonkeyNet prediction")
        axis.set(xlabel="Original frame index", ylabel="Steering (normalized)",
                 title=f"Held-out steering trace: {trace_segment.segment_id}")
        axis.legend()
        axis.grid(alpha=0.2)
        figure.savefig(recorder.artifact_path("steering_trace.png"), dpi=150)


def evaluate_driving(
    data_dir: Path, split_path: Path, run_dir: Path, *, epochs: int, batch_size: int,
    learning_rate: float, seed: int, metric_types: tuple[str, ...] = tuple(_METRICS),
    plot_types: tuple[str, ...] = _PLOTS, run_id: str | None = None,
) -> dict:
    """Train on designated frames, restore the best validation checkpoint, and assess held-out frames."""
    if epochs < 1 or batch_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs、batch_size 和 learning_rate 必须为正")
    if any(name not in _METRICS for name in metric_types):
        raise ValueError("小车离线评估指标只支持 mae、rmse")
    if any(name not in _PLOTS for name in plot_types):
        raise ValueError("小车离线评估图表只支持 loss_epoch、steering_trace")
    manifest_bytes = split_path.read_bytes()
    dataset = DonkeyDataset(str(data_dir))
    segments = load_driving_splits(json.loads(manifest_bytes), dataset.frame_indices)
    position = {frame: i for i, frame in enumerate(dataset.frame_indices)}
    subsets = {
        split: dataset._subset([position[frame] for segment in parts for frame in segment.frames], augment=False)
        for split, parts in segments.items()
    }
    if any(not np.isfinite(subset.label).all() for subset in subsets.values()):
        raise ValueError("切分中存在非有限转向标签")
    run_dir.mkdir(parents=True, exist_ok=False)
    recorder = MetricRecorder(run_dir=run_dir)
    split_hash = sha256(manifest_bytes).hexdigest()
    (run_dir / "split_manifest.json").write_bytes(manifest_bytes)
    counts = {split: len(subset) for split, subset in subsets.items()}
    recorder.save_config({
        "model": "DonkeyNet", "device": "cpu", "data_dir": data_dir.resolve(),
        "split_sha256": split_hash, "split_counts": counts, "epochs": epochs,
        "batch_size": batch_size, "learning_rate": learning_rate, "seed": seed,
        "metrics": metric_types, "visualization": plot_types,
    })
    print(f"Driving frames: {counts}", flush=True)

    np.random.seed(seed)
    train_loader = DataLoader(subsets["train"], batch_size, shuffle=True)
    val_loader = DataLoader(subsets["validation"], batch_size, shuffle=False)
    test_loader = DataLoader(subsets["test"], batch_size, shuffle=False)
    model = build_model()
    checkpoint = recorder.checkpoint_path("best.npz")
    trainer = Trainer(model, AdamW(lr=learning_rate, weight_decay=1e-4), mean_square_error,
                      callbacks=[CheckpointCallback(path=checkpoint)], recorder=recorder, log_batches=False)
    with using_config("train", True):
        history = trainer.fit(train_loader, val_loader, epochs=epochs)
    if not all(np.isfinite([record["loss"], record["val_loss"]]).all() for record in history):
        raise ValueError("训练或验证 loss 出现非有限值")
    best = min(history, key=lambda record: record["val_loss"])
    model.load_weights(checkpoint)
    test_frames = subsets["test"].frame_indices
    truth, predictions = _test_predictions(model, test_loader, test_frames)
    metrics = {"test_sample_count": len(test_frames)}
    metrics.update({f"test_{name}": _METRICS[name](predictions, truth) for name in metric_types})

    test_segment_ids = (segment.segment_id for segment in segments["test"] for _ in segment.frames)
    with recorder.artifact_path("steering_predictions.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("segment_id", "frame_index", "steering_true", "steering_pred"))
        writer.writerows(zip(test_segment_ids, test_frames, truth.astype(float), predictions.astype(float)))
    trace_segment = segments["test"][0]
    if plot_types:
        _save_plots(recorder, history, test_frames, truth, predictions, trace_segment, plot_types)
    recorder.log("evaluation", phase="test", **metrics)
    return recorder.save_summary(
        status="completed", completed_epochs=len(history), metrics=metrics,
        best_epoch=best["epoch"], best_val_loss=best["val_loss"], checkpoint=str(checkpoint),
        split_counts=counts, split_sha256=split_hash,
        trace_segment=trace_segment.segment_id if "steering_trace" in plot_types else None,
        run_id=run_id or recorder.run_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="包含 {index}_{angle}.jpg 的中心相机目录")
    parser.add_argument("--split", type=Path, required=True, help="固定切分清单 JSON")
    parser.add_argument("--output", type=Path, required=True, help="本次运行的新目录")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        summary = evaluate_driving(
            args.data, args.split, args.output, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, seed=args.seed,
        )
    except (OSError, ValueError) as exc:
        parser.exit(1, f"小车离线评估失败：{exc}\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
