import argparse
import json
import time
from pathlib import Path
import math


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_demo_run(root, run_id, loss_start, acc_start, speed):
    run_dir = Path(root) / run_id
    write_json(run_dir / "config.json", {
        "model": "demo_mlp",
        "dataset": "synthetic",
        "epochs": 8,
        "batch_size": 32,
    })
    records = [{"type": "event", "event": "train_begin", "time": time.time(), "elapsed": 0.0}]
    elapsed = 0.0
    for epoch in range(1, 9):
        elapsed += 0.8
        loss = max(0.08, loss_start * (0.78 ** (epoch - 1)))
        acc = min(0.98, acc_start + 0.055 * epoch)
        val_loss = loss * 1.12
        val_acc = max(0.0, acc - 0.04)
        weight_counts = [2 + epoch, 5 + epoch * 2, 9 + epoch, 7, 3]
        grad_counts = [8, 5 + epoch, 3 + epoch, 2, 1]
        heatmap = [
            [round(math.sin(epoch * 0.4 + r * 0.7 + c * 0.3), 4) for c in range(8)]
            for r in range(8)
        ]
        records.append({
            "type": "epoch",
            "phase": "epoch",
            "epoch": epoch,
            "time": time.time(),
            "elapsed": elapsed,
            "loss": round(loss, 6),
            "accuracy": round(acc, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "epoch_time": round(0.72 + epoch * 0.02, 4),
            "samples_per_sec": speed,
            "global_grad_norm": round(2.8 / epoch, 6),
            "weight_std": round(0.11 + epoch * 0.004, 6),
            "grad_std": round(0.22 / epoch, 6),
            "weight_histogram": {
                "bins": [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6],
                "counts": weight_counts,
            },
            "gradient_histogram": {
                "bins": [-0.12, -0.06, 0.0, 0.06, 0.12, 0.18],
                "counts": grad_counts,
            },
            "weight_heatmap": heatmap,
        })
    append_jsonl(run_dir / "metrics.jsonl", records)
    write_json(run_dir / "summary.json", {
        "run_id": run_id,
        "final_loss": records[-1]["loss"],
        "final_accuracy": records[-1]["accuracy"],
        "note": "phase4 dashboard demo run",
    })


def main():
    parser = argparse.ArgumentParser(description="Create demo runs for HyTorch training dashboard.")
    parser.add_argument("--runs-dir", default="runs/phase4_dashboard_demo")
    args = parser.parse_args()

    create_demo_run(args.runs_dir, "demo-baseline", loss_start=1.35, acc_start=0.42, speed=1120.5)
    create_demo_run(args.runs_dir, "demo-mixup", loss_start=1.18, acc_start=0.46, speed=1048.3)

    print(f"demo_runs={args.runs_dir}")
    print(f"dashboard=python serving/train_dashboard.py --runs_dir {args.runs_dir} --host 127.0.0.1 --port 8010")
    print("open=http://127.0.0.1:8010/train")
    print("report_api=POST http://127.0.0.1:8010/api/report")


if __name__ == "__main__":
    main()
