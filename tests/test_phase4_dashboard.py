import json
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

INSPECTOR_PATH = ROOT / "hytorch" / "run_inspector.py"
SPEC = importlib.util.spec_from_file_location("hytorch_run_inspector_light", INSPECTOR_PATH)
INSPECTOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(INSPECTOR)
compare_runs = INSPECTOR.compare_runs
export_markdown_report = INSPECTOR.export_markdown_report
list_runs = INSPECTOR.list_runs
load_run = INSPECTOR.load_run
from serving.train_dashboard import create_app

try:
    import flask  # noqa: F401
except ModuleNotFoundError:
    HAS_FLASK = False
else:
    HAS_FLASK = True


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def create_run(root, run_id, base_loss):
    run_dir = Path(root) / run_id
    write_json(run_dir / "config.json", {"model": "unit", "epochs": 3})
    write_jsonl(run_dir / "metrics.jsonl", [
        {"type": "epoch", "epoch": 1, "loss": base_loss, "accuracy": 0.5},
        {"type": "epoch", "epoch": 2, "loss": base_loss * 0.8, "accuracy": 0.6},
        {"type": "epoch", "epoch": 3, "loss": base_loss * 0.6, "accuracy": 0.7},
    ])
    write_json(run_dir / "summary.json", {"final_loss": base_loss * 0.6})
    return run_dir


class Phase4DashboardTest(unittest.TestCase):
    def test_run_inspector_lists_loads_compares_and_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_a = create_run(tmp, "run-a", 1.0)
            run_b = create_run(tmp, "run-b", 0.8)

            runs = list_runs(tmp)
            self.assertEqual({run["run_id"] for run in runs}, {"run-a", "run-b"})

            loaded = load_run(run_a)
            self.assertEqual(loaded["run_id"], "run-a")
            self.assertIn("loss", loaded["metrics"])

            comparison = compare_runs([run_a, run_b], metrics=["loss"])
            self.assertEqual(comparison["metrics"], ["loss"])
            self.assertEqual(len(comparison["runs"]), 2)
            self.assertEqual(len(comparison["runs"][0]["series"]["loss"]), 3)

            report = export_markdown_report([run_a, run_b], Path(tmp) / "report.md", metrics=["loss"])
            self.assertTrue(report.exists())
            self.assertIn("HyTorch Run Comparison Report", report.read_text(encoding="utf-8"))

    def test_dashboard_api_routes(self):
        if not HAS_FLASK:
            self.skipTest("Flask is not installed in this Python environment")
        with tempfile.TemporaryDirectory() as tmp:
            create_run(tmp, "run-a", 1.0)
            create_run(tmp, "run-b", 0.8)
            app = create_app(tmp)
            client = app.test_client()

            page = client.get("/train")
            self.assertEqual(page.status_code, 200)
            self.assertIn("HyTorch Training Dashboard", page.get_data(as_text=True))

            runs = client.get("/api/runs").get_json()
            self.assertEqual(runs["code"], 0)
            self.assertEqual(len(runs["runs"]), 2)

            metrics = client.get("/api/runs/run-a/metrics?metrics=loss&type=epoch").get_json()
            self.assertEqual(metrics["code"], 0)
            self.assertEqual(len(metrics["series"]["loss"]), 3)

            compare = client.get("/api/compare?runs=run-a,run-b&metrics=loss").get_json()
            self.assertEqual(compare["code"], 0)
            self.assertEqual(len(compare["comparison"]["runs"]), 2)

            report = client.post("/api/report", json={"runs": ["run-a", "run-b"], "metrics": ["loss"]}).get_json()
            self.assertEqual(report["code"], 0)
            self.assertTrue(Path(report["report_path"]).exists())

    def test_dashboard_demo_script_help(self):
        result = subprocess.run(
            [sys.executable, "examples/phase4_dashboard_demo.py", "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0)
        self.assertIn("--runs-dir", result.stdout)


if __name__ == "__main__":
    unittest.main()
