import json
import subprocess
import sys

import numpy as np

from serving.grpc_client import GrpcServingClient
from serving.grpc_server import create_grpc_server
from serving.predictor import Predictor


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
    return Predictor(model_json, weights_npz).load()


def test_grpc_ping_health_predict_and_invalid_input(tmp_path):
    server = create_grpc_server(_loaded_predictor(tmp_path))
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    try:
        client = GrpcServingClient(f"127.0.0.1:{port}")

        ping = client.ping()
        assert ping["code"] == 0
        assert ping["message"] == "pong"

        health = client.health()
        assert health["code"] == 0
        assert health["status"] == "healthy"
        assert health["model_loaded"] is True
        assert health["model_name"] == "demo_mlp"
        assert health["model_version"] == "1.0"
        assert health["weight_format"] == "fp32"

        ok = client.predict([0.1, 0.2, 0.3, 0.4], request_id="grpc001")
        assert ok["code"] == 0
        assert ok["message"] == "ok"
        assert ok["request_id"] == "grpc001"
        assert len(ok["prediction"]) == 3
        assert ok["label"] == int(np.argmax(ok["prediction"]))
        assert ok["time_ms"] >= 0

        bad = client.predict([0.1], request_id="bad001")
        assert bad["code"] == 4002
        assert "expected 4" in bad["message"]
        assert bad["request_id"] == "bad001"
    finally:
        server.stop(0).wait()


def test_grpc_server_script_can_be_run_directly():
    result = subprocess.run(
        [sys.executable, "serving/grpc_server.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--model_json" in result.stdout
