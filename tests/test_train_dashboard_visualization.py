import json
import tempfile
import unittest
from pathlib import Path


def _write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


class TrainDashboardVisualizationTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        run = self.root / "demo-run"
        run.mkdir()
        _write_json(run / "config.json", {"model": "demo", "dataset": "synthetic"})
        _write_json(run / "summary.json", {"final_accuracy": 0.78})
        _write_jsonl(
            run / "metrics.jsonl",
            [
                {"type": "event", "event": "train_begin", "elapsed": 0.0},
                {
                    "type": "epoch",
                    "epoch": 1,
                    "loss": 1.2,
                    "accuracy": 0.41,
                    "val_loss": 1.3,
                    "val_accuracy": 0.38,
                    "epoch_time": 0.8,
                    "samples_per_sec": 120.0,
                    "global_grad_norm": 2.5,
                    "weight_histogram": {"bins": [-1.0, 0.0, 1.0], "counts": [2, 5]},
                    "gradient_histogram": {"bins": [-0.5, 0.0, 0.5], "counts": [3, 4]},
                    "weight_heatmap": [[0.1, -0.2], [0.3, 0.4]],
                },
                {
                    "type": "epoch",
                    "epoch": 2,
                    "loss": 0.9,
                    "accuracy": 0.62,
                    "val_loss": 1.0,
                    "val_accuracy": 0.58,
                    "epoch_time": 0.7,
                    "samples_per_sec": 150.0,
                    "global_grad_norm": 1.7,
                    "weight_histogram": {"bins": [-1.0, 0.0, 1.0], "counts": [1, 6]},
                    "gradient_histogram": {"bins": [-0.5, 0.0, 0.5], "counts": [2, 5]},
                    "weight_heatmap": [[0.2, -0.1], [0.5, 0.6]],
                },
            ],
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_latest_endpoint_returns_live_metrics_and_diagnostics(self):
        from serving.train_dashboard import create_app

        app = create_app(self.root)
        client = app.test_client()

        response = client.get("/api/runs/demo-run/latest")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["code"], 0)
        self.assertEqual(payload["latest"]["epoch"], 2)
        self.assertEqual(payload["latest"]["accuracy"], 0.62)
        self.assertEqual(payload["diagnostics"]["global_grad_norm"], 1.7)
        self.assertEqual(payload["diagnostics"]["weight_histogram"]["counts"], [1, 6])
        self.assertEqual(payload["diagnostics"]["gradient_histogram"]["counts"], [2, 5])
        self.assertEqual(payload["diagnostics"]["weight_heatmap"], [[0.2, -0.1], [0.5, 0.6]])

    def test_diagnostics_endpoint_returns_gradient_norm_series(self):
        from serving.train_dashboard import create_app

        app = create_app(self.root)
        client = app.test_client()

        response = client.get("/api/runs/demo-run/diagnostics")

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertEqual(payload["code"], 0)
        self.assertEqual(
            payload["diagnostics"]["global_grad_norm_series"],
            [
                {"x": 1, "y": 2.5, "record_type": "epoch"},
                {"x": 2, "y": 1.7, "record_type": "epoch"},
            ],
        )

    def test_plot_endpoint_renders_loss_png_with_matplotlib(self):
        from serving.train_dashboard import create_app

        app = create_app(self.root)
        client = app.test_client()

        response = client.get("/api/runs/demo-run/plot?kind=loss")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content_type, "image/png")
        self.assertTrue(response.data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(response.data), 1024)

    def test_plot_endpoint_renders_heatmap_png_with_matplotlib(self):
        from serving.train_dashboard import create_app

        app = create_app(self.root)
        client = app.test_client()

        response = client.get("/api/runs/demo-run/plot?kind=weight_heatmap")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content_type, "image/png")
        self.assertTrue(response.data.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertGreater(len(response.data), 1024)

    def test_plot_endpoint_rejects_unknown_kind(self):
        from serving.train_dashboard import create_app

        app = create_app(self.root)
        client = app.test_client()

        response = client.get("/api/runs/demo-run/plot?kind=unknown")

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["code"], 400)

    def test_dashboard_page_exposes_training_visualization_regions(self):
        from serving.train_dashboard import create_app

        app = create_app(self.root)
        client = app.test_client()

        response = client.get("/train")
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("lossPlot", html)
        self.assertIn("accuracyPlot", html)
        self.assertIn("weightHistogramPlot", html)
        self.assertIn("gradientHistogramPlot", html)
        self.assertIn("heatmapPlot", html)


if __name__ == "__main__":
    unittest.main()
