import json
import subprocess
import sys

import numpy as np

from serving.client import ServingClient
from serving.predictor import Predictor
from serving.server import create_app


def _write_demo_model(tmp_path):
    model_json = tmp_path / "model.json"
    weights_npz = tmp_path / "weights.npz"
    spec = {
        "model_name": "demo_mlp",
        "model_version": "1.0",
        "input_size": 4,
        "layers": [
            {"type": "Linear", "out_size": 5, "activation": "relu"},
            {"type": "Linear", "out_size": 3, "activation": None},
        ],
    }
    model_json.write_text(json.dumps(spec), encoding="utf-8")
    np.savez_compressed(
        weights_npz,
        **{
            "layer0/W": np.arange(20, dtype=np.float32).reshape(4, 5) / 20,
            "layer0/b": np.linspace(-0.2, 0.2, 5, dtype=np.float32),
            "layer1/W": np.arange(15, dtype=np.float32).reshape(5, 3) / 15,
            "layer1/b": np.array([0.1, -0.1, 0.05], dtype=np.float32),
        },
    )
    return model_json, weights_npz


def _loaded_predictor(tmp_path):
    model_json, weights_npz = _write_demo_model(tmp_path)
    predictor = Predictor(model_json, weights_npz)
    predictor.load()
    return predictor


def test_ping_health_predict_and_metrics(tmp_path):
    app = create_app(_loaded_predictor(tmp_path))
    client = app.test_client()

    ping = client.get("/ping").get_json()
    assert ping == {"code": 0, "message": "pong"}

    health = client.get("/health").get_json()
    assert health["code"] == 0
    assert health["status"] == "healthy"
    assert health["model_loaded"] is True
    assert health["model_name"] == "demo_mlp"
    assert health["model_version"] == "1.0"

    ok = client.post(
        "/predict",
        json={"request_id": "abc001", "input": [0.1, 0.2, 0.3, 0.4]},
    ).get_json()
    assert ok["code"] == 0
    assert ok["message"] == "ok"
    assert ok["request_id"] == "abc001"
    assert len(ok["prediction"]) == 3
    assert ok["label"] == int(np.argmax(ok["prediction"]))
    assert ok["time_ms"] >= 0

    bad = client.post("/predict", json={"input": ["bad"]})
    assert bad.status_code == 400
    assert bad.get_json()["code"] == 4001

    metrics = client.get("/metrics").get_json()
    assert metrics["code"] == 0
    assert metrics["total_requests"] == 2
    assert metrics["success_requests"] == 1
    assert metrics["failed_requests"] == 1
    assert metrics["max_latency_ms"] >= metrics["avg_latency_ms"] >= 0


def test_demo_dashboard_routes_and_assets(tmp_path):
    app = create_app(_loaded_predictor(tmp_path))
    client = app.test_client()

    index = client.get("/")
    assert index.status_code == 302
    assert index.headers["Location"].endswith("/demo")

    demo = client.get("/demo")
    assert demo.status_code == 200
    html = demo.get_data(as_text=True)
    assert "HyTorch 模型服务演示" in html
    assert "客户端输入" in html
    assert "服务调用流程" in html
    assert "运行指标" in html

    css = client.get("/static/demo.css")
    assert css.status_code == 200
    assert "teaching-console" in css.get_data(as_text=True)

    js = client.get("/static/demo.js")
    assert js.status_code == 200
    assert "loadValidBtn" in js.get_data(as_text=True)


def test_predict_returns_model_not_loaded_error(tmp_path):
    model_json, weights_npz = _write_demo_model(tmp_path)
    app = create_app(Predictor(model_json, weights_npz))
    client = app.test_client()

    response = client.post(
        "/predict",
        json={"request_id": "abc001", "input": [0.1, 0.2, 0.3, 0.4]},
    )

    assert response.status_code == 503
    assert response.get_json()["code"] == 5002


def test_serving_client_builds_requests_with_timeout(monkeypatch):
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return {"code": 0, "message": "ok"}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return FakeResponse()

    monkeypatch.setattr("requests.post", fake_post)

    client = ServingClient("http://127.0.0.1:8000", timeout=3)
    result = client.predict([0.1, 0.2, 0.3, 0.4], request_id="abc001")

    assert result == {"code": 0, "message": "ok"}
    assert captured["url"] == "http://127.0.0.1:8000/predict"
    assert captured["json"] == {"request_id": "abc001", "input": [0.1, 0.2, 0.3, 0.4]}
    assert captured["timeout"] == 3


def test_server_script_can_be_run_directly():
    result = subprocess.run(
        [sys.executable, "serving/server.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--model_json" in result.stdout
