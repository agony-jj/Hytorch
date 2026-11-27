import csv
import json

import numpy as np
from PIL import Image
import pytest

from autopilot.master import Master
from autopilot.module_scheduler import execute
from donkeycar_hy.offline_evaluation import evaluate_driving, load_driving_splits
from donkeycar_hy.scheduled_evaluation import LocalDrivingModules, _FixedResponse, run_scheduled_driving


@pytest.fixture
def manifest():
    return {
        "schema_version": "1.0",
        "guard_frames": 2,
        "segments": [
            {"segment_id": "test", "recording_id": "drive-a", "split": "test",
             "start_frame": 28, "end_frame_exclusive": 31},
            {"segment_id": "train", "recording_id": "drive-a", "split": "train",
             "start_frame": 20, "end_frame_exclusive": 23},
            {"segment_id": "validation", "recording_id": "drive-a", "split": "validation",
             "start_frame": 25, "end_frame_exclusive": 26},
        ],
    }


@pytest.mark.parametrize(("test_start", "field"), [(25, "帧重复"), (27, "隔离帧不足"), (29, "缺失帧")])
def test_rejects_leaking_or_missing_frames(manifest, test_start, field):
    manifest["segments"][0].update(start_frame=test_start, end_frame_exclusive=test_start + 3)
    with pytest.raises(ValueError, match=field):
        load_driving_splits(manifest, tuple(range(20, 31)))


@pytest.fixture
def driving_files(tmp_path, manifest):
    data_dir = tmp_path / "center"
    data_dir.mkdir()
    for frame in range(20, 31):
        label = (frame - 25) / 10
        pixels = np.full((160, 320, 3), frame * 4, dtype=np.uint8)
        Image.fromarray(pixels).save(data_dir / f"{frame}_{label:.1f}.jpg")
    manifest_path = tmp_path / "split.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return data_dir, manifest_path


def test_driving_evaluation_restores_checkpoint_and_aligns_csv(tmp_path, driving_files):
    data_dir, manifest_path = driving_files
    run_dir = tmp_path / "run"

    summary = evaluate_driving(data_dir, manifest_path, run_dir, epochs=2,
                               batch_size=2, learning_rate=0.001, seed=42)

    assert summary["status"] == "completed"
    assert summary["split_counts"] == {"train": 3, "validation": 1, "test": 3}
    assert summary["trace_segment"] == "test"
    assert (run_dir / "checkpoints" / "best.npz").is_file()
    assert (run_dir / "split_manifest.json").read_bytes() == manifest_path.read_bytes()
    with (run_dir / "artifacts" / "steering_predictions.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    assert [int(row["frame_index"]) for row in rows] == [28, 29, 30]
    assert [row["segment_id"] for row in rows] == ["test"] * 3
    truth = np.array([float(row["steering_true"]) for row in rows])
    predictions = np.array([float(row["steering_pred"]) for row in rows])
    np.testing.assert_allclose(truth, [0.3, 0.4, 0.5])
    errors = predictions - truth
    assert summary["metrics"] == pytest.approx({
        "test_sample_count": 3,
        "test_mae": np.abs(errors).mean(),
        "test_rmse": np.sqrt(np.square(errors).mean()),
    })
    for name in ("steering_trace.png", "loss_epoch.png"):
        with Image.open(run_dir / "artifacts" / name) as figure:
            figure.verify()


def test_scheduler_driving_workflow_returns_real_artifacts(tmp_path, driving_files):
    data_dir, manifest_path = driving_files
    run_dir = tmp_path / "scheduled"
    outcome = run_scheduled_driving(data_dir, manifest_path, run_dir, epochs=1, batch_size=2)
    assert outcome["status"] == "succeeded", outcome["calls"]
    assert [(call["node_id"], call["status"]) for call in outcome["calls"]] == [
        ("benchmark", "succeeded"), ("training_builder", "succeeded"),
        ("training_build", "succeeded"), ("training_runner", "succeeded"), ("reporter", "succeeded"),
    ]
    report_input = outcome["report_input"]
    benchmark = report_input["configuration"]["benchmark"]
    assert benchmark["task"]["type"] == "steering_regression"
    assert benchmark["dataset"]["split"]["path"] == str(manifest_path)
    assert report_input["configuration"]["training"]["dataset"] == benchmark["dataset"]
    assert report_input["training"]["completed_epochs"] == 1
    assert set(report_input["training"]["metrics"]) == {"test_sample_count", "test_mae", "test_rmse"}
    assert report_input["training"]["metrics"]["test_sample_count"] == 3
    assert {"steering_predictions.csv", "steering_trace.png", "loss_epoch.png"} <= {
        path.name for path in (run_dir / "artifacts").iterdir()
    }
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["run_id"] == outcome["run_id"]
    assert summary["metrics"] == report_input["training"]["metrics"]
    assert json.loads((run_dir / "scheduler_result.json").read_text(encoding="utf-8")) == outcome


def test_scheduler_driving_workflow_honors_selected_metrics_and_no_plots(tmp_path, driving_files):
    data_dir, manifest_path = driving_files
    paths = f"数据目录 {data_dir}，切分清单 {manifest_path}"
    task = f"做小车转向回归，{paths}。只报告 MAE，不要画图。"
    master = Master(_FixedResponse({
        "primary_intent": "train", "summary": "小车", "modules": {}, "missing": [],
    })).analyze(task, default_policy="allowed")
    benchmark_model = _FixedResponse({
        "requirements": {
            "task": {"description": "小车转向回归"},
            "dataset": {
                "source": {"params": {"data_dir": str(data_dir)}},
                "split": {"path": str(manifest_path)},
            },
            "metrics": [{"type": "mae", "params": {}}],
            "visualization": [],
        },
        "evidence": {"task": ["小车转向回归"], "dataset": [paths],
                     "metrics": ["只报告 MAE"], "visualization": ["不要画图"]},
        "unresolved": [],
    })
    run_dir = tmp_path / "selected"
    modules = LocalDrivingModules(run_dir, epochs=1, batch_size=2, learning_rate=0.001, seed=42)
    outcome = execute(master, modules, benchmark_model=benchmark_model)

    assert outcome["status"] == "succeeded", outcome["calls"]
    report_input = outcome["report_input"]
    assert set(report_input["training"]["metrics"]) == {"test_sample_count", "test_mae"}
    assert {path.name for path in (run_dir / "artifacts").iterdir()} == {"steering_predictions.csv"}
    assert all(artifact["kind"] != "visualization" for artifact in report_input["artifacts"])


def test_scheduler_cannot_start_runner_without_manifest(tmp_path, driving_files):
    run_dir = tmp_path / "missing-split-run"
    outcome = run_scheduled_driving(driving_files[0], tmp_path / "missing.json", run_dir, epochs=1)
    assert outcome["status"] == "failed"
    assert [(call["node_id"], call["status"]) for call in outcome["calls"]] == [
        ("benchmark", "succeeded"), ("training_builder", "succeeded"),
        ("training_build", "failed"), ("reporter", "succeeded"),
    ]
    assert "dataset.split.path" in outcome["report_input"]["execution"]["reason"]
    assert outcome["report_input"]["training"]["status"] == "not_started"
    assert not run_dir.exists()
