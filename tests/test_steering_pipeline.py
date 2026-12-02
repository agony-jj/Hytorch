"""Steering regression through real Benchmark selection, Builder and Runner."""
import json

import numpy as np
import pytest
from PIL import Image

from autopilot.training_pipeline import run
from autopilot.training_builder.loaders.steering import steering_splits
from autopilot.training_builder.loaders import build_transforms


@pytest.mark.parametrize('monitor', [False, True])
def test_steering_pipeline(tmp_path, monitor):
    data = tmp_path / "frames"
    data.mkdir()
    for i in range(14):
        Image.fromarray(np.full((120, 160, 3), i * 10, dtype=np.uint8)).save(data / f"{i}_{i/20:.4f}.jpg")
    manifest = tmp_path / "split.json"
    segments = [{"segment_id": name, "recording_id": "test-recording", "split": name,
                 "start_frame": start, "end_frame_exclusive": end}
                for name, start, end in [("train", 0, 6), ("validation", 8, 10), ("test", 12, 14)]]
    manifest.write_text(json.dumps({"schema_version": "1.0", "guard_frames": 2, "segments": segments}))
    context = {"run_id": "steering-test", "shared_context": {"raw_input": "小车转向回归", "summary": "回归"},
               "module_context": "小 CNN，CPU 训练两轮", "module_evidence": [], "default_policy": "allowed",
               "epoch": None, "upstream": {}, "memory_summary": [], "prior_trace": []}
    requirements = {"task": {"type": "steering_regression"}, "dataset": {
        "source": {"type": "UdacityCenterFrames", "params": {"data_dir": str(data)}},
        "split": {"type": "driving_segment_manifest", "path": str(manifest)}}}

    class Model:
        def complete(self, messages):
            return json.dumps({"config_patch": {
                "runtime": {"device": "cpu"}, "training": {"epochs": 2},
                "dataloader": {"train": {"batch_size": 4}, "eval": {"batch_size": 3}},
                "model": {"type": "sequential", "layers": [
                    {"type": "Conv2d", "params": {"out_channels": 2, "kernel_size": 3, "stride": 8}},
                    {"type": "relu", "params": {}}, {"type": "flatten", "params": {}},
                    {"type": "Linear", "params": {"out_size": 1}},
                ]}}, "unresolved": []})

    outcome = run(context, Model(), run_dir=tmp_path / "run", requirements=requirements, gpu_monitor=monitor)
    assert outcome["status"] == "succeeded", outcome
    if monitor:
        assert outcome['payload']['resource_optimization']['status'] == 'partial'
        assert 'requires GPU' in outcome['payload']['resource_optimization']['note']
    else:
        assert not (tmp_path / 'run/artifacts/monitor').exists()
    metrics = outcome["payload"]["training"]["metrics"]
    assert {"test_mae", "test_rmse", "val_mae", "val_rmse"} <= metrics.keys()
    assert metrics["test_rmse"] >= metrics["test_mae"]
    predictions = np.loadtxt(tmp_path / "run/artifacts/steering_predictions.csv", delimiter=",",
                             skiprows=1, usecols=(0, 1, 2))
    error = predictions[:, 2] - predictions[:, 1]
    assert metrics["test_mae"] == pytest.approx(np.abs(error).mean())
    assert metrics["test_rmse"] == pytest.approx(np.sqrt((error ** 2).mean()))
    assert (tmp_path / "run/artifacts/loss_epoch.png").is_file()
    assert (tmp_path / "run/artifacts/steering_trace.png").is_file()
    config = json.loads((tmp_path / "run/config.json").read_text(encoding="utf8"))
    transforms = build_transforms(config["transforms"], num_classes=None)
    segments[1]["start_frame"] = 5
    manifest.write_text(json.dumps({"schema_version": "1.0", "guard_frames": 2, "segments": segments}))
    with pytest.raises(ValueError, match="Overlapping"):
        steering_splits(config["dataset"], transforms)
