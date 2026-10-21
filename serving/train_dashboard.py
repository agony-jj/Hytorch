import argparse
import importlib.util
from io import BytesIO
import os
from pathlib import Path
import sys

try:
    from flask import Flask, Response, jsonify, render_template, request
except ModuleNotFoundError as e:
    Flask = None
    Response = None
    jsonify = None
    render_template = None
    request = None
    _FLASK_IMPORT_ERROR = e
else:
    _FLASK_IMPORT_ERROR = None

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from hytorch.run_inspector import (
        compare_runs,
        diagnostics_payload,
        export_markdown_report,
        latest_diagnostics,
        latest_record,
        list_runs,
        load_run,
        metric_series,
    )
except ModuleNotFoundError:
    inspector_path = Path(__file__).resolve().parents[1] / "hytorch" / "run_inspector.py"
    spec = importlib.util.spec_from_file_location("hytorch_run_inspector_light", inspector_path)
    inspector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(inspector)
    compare_runs = inspector.compare_runs
    diagnostics_payload = inspector.diagnostics_payload
    export_markdown_report = inspector.export_markdown_report
    latest_diagnostics = inspector.latest_diagnostics
    latest_record = inspector.latest_record
    list_runs = inspector.list_runs
    load_run = inspector.load_run
    metric_series = inspector.metric_series


def create_app(runs_dir="runs"):
    if _FLASK_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Flask is required for the training dashboard. Install dependencies from requirements.txt."
        ) from _FLASK_IMPORT_ERROR
    app = Flask(__name__)
    root = Path(runs_dir)

    @app.get("/")
    @app.get("/train")
    def index():
        return render_template("train_dashboard.html")

    @app.get("/api/runs")
    def api_runs():
        return jsonify({"code": 0, "runs": list_runs(root)})

    @app.get("/api/runs/<run_id>")
    def api_run(run_id):
        run_dir = _safe_run_dir(root, run_id)
        if run_dir is None:
            return jsonify({"code": 404, "message": "run not found"}), 404
        run = load_run(run_dir)
        records = run.pop("records")
        run["num_records"] = len(records)
        run["last_record"] = records[-1] if records else {}
        return jsonify({"code": 0, "run": run})

    @app.get("/api/runs/<run_id>/metrics")
    def api_run_metrics(run_id):
        run_dir = _safe_run_dir(root, run_id)
        if run_dir is None:
            return jsonify({"code": 404, "message": "run not found"}), 404
        metric_names = _split_csv(request.args.get("metrics"))
        record_type = request.args.get("type") or "epoch"
        run = load_run(run_dir)
        records = run["records"]
        if not metric_names:
            metric_names = run["metrics"]
        payload = {
            metric: metric_series(records, metric, record_type=record_type)
            for metric in metric_names
        }
        return jsonify({"code": 0, "run_id": run_id, "record_type": record_type, "series": payload})

    @app.get("/api/runs/<run_id>/latest")
    def api_run_latest(run_id):
        run_dir = _safe_run_dir(root, run_id)
        if run_dir is None:
            return jsonify({"code": 404, "message": "run not found"}), 404
        record_type = request.args.get("type") or "epoch"
        run = load_run(run_dir)
        records = run["records"]
        latest = latest_record(records, record_type=record_type)
        return jsonify({
            "code": 0,
            "run_id": run_id,
            "record_type": record_type,
            "latest": latest,
            "diagnostics": latest_diagnostics(records, record_type=record_type),
        })

    @app.get("/api/runs/<run_id>/diagnostics")
    def api_run_diagnostics(run_id):
        run_dir = _safe_run_dir(root, run_id)
        if run_dir is None:
            return jsonify({"code": 404, "message": "run not found"}), 404
        record_type = request.args.get("type") or "epoch"
        run = load_run(run_dir)
        return jsonify({
            "code": 0,
            "run_id": run_id,
            "record_type": record_type,
            "diagnostics": diagnostics_payload(run["records"], record_type=record_type),
        })

    @app.get("/api/runs/<run_id>/plot")
    def api_run_plot(run_id):
        run_dir = _safe_run_dir(root, run_id)
        if run_dir is None:
            return jsonify({"code": 404, "message": "run not found"}), 404
        kind = request.args.get("kind") or "loss"
        record_type = request.args.get("type") or "epoch"
        metric_name = request.args.get("metric")
        run = load_run(run_dir)
        try:
            image = render_matplotlib_plot(
                run["records"],
                kind=kind,
                record_type=record_type,
                metric_name=metric_name,
            )
        except ValueError as exc:
            return jsonify({"code": 400, "message": str(exc)}), 400
        except RuntimeError as exc:
            return jsonify({"code": 500, "message": str(exc)}), 500
        return Response(
            image,
            mimetype="image/png",
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    @app.get("/api/compare")
    def api_compare():
        run_ids = _split_csv(request.args.get("runs"))
        metric_names = _split_csv(request.args.get("metrics"))
        run_dirs = []
        for run_id in run_ids:
            run_dir = _safe_run_dir(root, run_id)
            if run_dir is not None:
                run_dirs.append(run_dir)
        if not run_dirs:
            return jsonify({"code": 400, "message": "no valid runs selected"}), 400
        return jsonify({"code": 0, "comparison": compare_runs(run_dirs, metric_names or None)})

    @app.post("/api/report")
    def api_report():
        payload = request.get_json(silent=True) or {}
        run_ids = payload.get("runs") or []
        metrics = payload.get("metrics") or None
        run_dirs = []
        for run_id in run_ids:
            run_dir = _safe_run_dir(root, str(run_id))
            if run_dir is not None:
                run_dirs.append(run_dir)
        if not run_dirs:
            return jsonify({"code": 400, "message": "no valid runs selected"}), 400
        report_path = root / "comparison_report.md"
        export_markdown_report(run_dirs, report_path, metrics=metrics)
        return jsonify({"code": 0, "report_path": str(report_path)})

    return app


def render_matplotlib_plot(records, kind, record_type="epoch", metric_name=None):
    plot_kinds = {
        "loss",
        "accuracy",
        "grad_norm",
        "weight_histogram",
        "gradient_histogram",
        "weight_heatmap",
        "metric",
    }
    if kind not in plot_kinds:
        raise ValueError(f"unknown plot kind: {kind}")
    if kind == "metric" and not metric_name:
        raise ValueError("metric plot requires a metric query parameter")

    plt = _load_pyplot()
    fig, ax = plt.subplots(figsize=(7.8, 3.35), dpi=150)
    fig.patch.set_facecolor("#ffffff")
    _style_plot_axes(ax)

    if kind == "loss":
        _draw_metric_lines(
            ax,
            records,
            [
                ("loss", "train loss", "#2563eb"),
                ("train_loss", "train loss", "#2563eb"),
                ("val_loss", "val loss", "#dc2626"),
            ],
            record_type,
            "Loss Curve",
            "loss",
        )
    elif kind == "accuracy":
        _draw_metric_lines(
            ax,
            records,
            [
                ("accuracy", "accuracy", "#059669"),
                ("acc", "accuracy", "#059669"),
                ("val_accuracy", "val accuracy", "#d97706"),
                ("val_acc", "val accuracy", "#d97706"),
            ],
            record_type,
            "Accuracy Curve",
            "accuracy",
        )
    elif kind == "grad_norm":
        _draw_metric_lines(
            ax,
            records,
            [("global_grad_norm", "global grad norm", "#7c3aed")],
            record_type,
            "Gradient Norm",
            "norm",
        )
    elif kind == "metric":
        _draw_metric_lines(
            ax,
            records,
            [(metric_name, metric_name, "#2563eb")],
            record_type,
            f"Metric: {metric_name}",
            metric_name,
        )
    elif kind == "weight_histogram":
        _draw_histogram(
            ax,
            latest_diagnostics(records, record_type=record_type).get("weight_histogram"),
            "Weight Histogram",
            "#2563eb",
        )
    elif kind == "gradient_histogram":
        _draw_histogram(
            ax,
            latest_diagnostics(records, record_type=record_type).get("gradient_histogram"),
            "Gradient Histogram",
            "#dc2626",
        )
    elif kind == "weight_heatmap":
        _draw_heatmap(fig, ax, latest_diagnostics(records, record_type=record_type).get("weight_heatmap"))

    fig.tight_layout(pad=1.15)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buffer.getvalue()


def _load_pyplot():
    cache_dir = Path(__file__).resolve().parents[1] / ".matplotlib_cache"
    cache_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "matplotlib is required for PNG plots. Install dependencies from requirements.txt."
        ) from exc
    return plt


def _style_plot_axes(ax):
    ax.set_facecolor("#fbfdff")
    ax.grid(True, color="#e5e7eb", linewidth=0.8)
    ax.tick_params(colors="#475569", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#cbd5e1")
        spine.set_linewidth(0.8)


def _draw_metric_lines(ax, records, metric_specs, record_type, title, ylabel):
    used_labels = set()
    has_data = False
    for metric, label, color in metric_specs:
        if label in used_labels:
            continue
        series = metric_series(records, metric, record_type=record_type)
        if not series:
            continue
        used_labels.add(label)
        has_data = True
        xs = [point["x"] for point in series]
        ys = [point["y"] for point in series]
        ax.plot(xs, ys, marker="o", linewidth=2.0, markersize=3.6, color=color, label=label)
        if len(xs) > 1:
            ax.fill_between(xs, ys, color=color, alpha=0.08)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#0f172a", pad=9)
    ax.set_xlabel(record_type, fontsize=8.5, color="#475569")
    ax.set_ylabel(ylabel, fontsize=8.5, color="#475569")
    if has_data:
        ax.legend(loc="best", fontsize=8, frameon=True, framealpha=0.9)
    else:
        _draw_empty(ax, title, "No numeric data")


def _draw_histogram(ax, histogram, title, color):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#0f172a", pad=9)
    ax.set_xlabel("value", fontsize=8.5, color="#475569")
    ax.set_ylabel("count", fontsize=8.5, color="#475569")
    if not histogram or not histogram.get("counts"):
        _draw_empty(ax, title, "No histogram data")
        return
    counts = [float(value) for value in histogram.get("counts", [])]
    bins = [float(value) for value in histogram.get("bins", [])]
    if len(bins) == len(counts) + 1:
        centers = [(bins[i] + bins[i + 1]) / 2 for i in range(len(counts))]
        widths = [max(abs(bins[i + 1] - bins[i]) * 0.88, 1e-9) for i in range(len(counts))]
    else:
        centers = list(range(len(counts)))
        widths = [0.82 for _ in counts]
    ax.bar(centers, counts, width=widths, color=color, alpha=0.82, edgecolor="#ffffff", linewidth=0.7)


def _draw_heatmap(fig, ax, matrix):
    ax.set_title("Weight Heatmap", loc="left", fontsize=11, fontweight="bold", color="#0f172a", pad=9)
    if not _is_matrix(matrix):
        _draw_empty(ax, "Weight Heatmap", "No heatmap data")
        return
    image = ax.imshow(matrix, aspect="auto", cmap="coolwarm", interpolation="nearest")
    ax.set_xlabel("column", fontsize=8.5, color="#475569")
    ax.set_ylabel("row", fontsize=8.5, color="#475569")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.035)
    colorbar.ax.tick_params(labelsize=7, colors="#475569")


def _draw_empty(ax, title, message):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#0f172a", pad=9)
    ax.text(
        0.5,
        0.5,
        message,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=10,
        color="#94a3b8",
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _is_matrix(value):
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(row, list) and row for row in value)
    )


def _split_csv(value):
    if not value:
        return []
    return [item.strip() for item in value.split(",") if item.strip()]


def _safe_run_dir(root, run_id):
    if "/" in run_id or "\\" in run_id or run_id in {"", ".", ".."}:
        return None
    run_dir = (root / run_id).resolve()
    root_resolved = root.resolve()
    try:
        run_dir.relative_to(root_resolved)
    except ValueError:
        return None
    if not run_dir.exists() or not run_dir.is_dir():
        return None
    return run_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs_dir", default="runs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()

    app = create_app(args.runs_dir)
    app.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
