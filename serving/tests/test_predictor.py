import json

import numpy as np

import hytorch.quantization as Q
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


def test_predictor_loads_json_npz_and_predicts_stably(tmp_path):
    model_json, weights_npz = _write_demo_model(tmp_path)
    predictor = Predictor(model_json, weights_npz)

    predictor.load()
    first = predictor.predict([0.1, 0.2, 0.3, 0.4])
    second = predictor.predict([0.1, 0.2, 0.3, 0.4])

    assert predictor.loaded is True
    assert predictor.model_name == "demo_mlp"
    assert predictor.model_version == "1.0"
    assert first == second
    assert set(first) == {"prediction", "label"}
    assert len(first["prediction"]) == 3
    assert first["label"] == int(np.argmax(first["prediction"]))


def test_predictor_rejects_prediction_before_load(tmp_path):
    model_json, weights_npz = _write_demo_model(tmp_path)
    predictor = Predictor(model_json, weights_npz)

    try:
        predictor.predict([0.1, 0.2, 0.3, 0.4])
    except RuntimeError as e:
        assert "not loaded" in str(e)
    else:
        raise AssertionError("predict() should fail before load()")


def test_predictor_loads_int8_quantized_weights(tmp_path):
    model_json, weights_npz = _write_demo_model(tmp_path)
    quantized_npz = tmp_path / "weights_int8.npz"
    Q.quantize_npz_weights(weights_npz, quantized_npz)

    fp32 = Predictor(model_json, weights_npz).load()
    int8 = Predictor(model_json, quantized_npz, quantized=True).load()

    fp32_result = fp32.predict([0.1, 0.2, 0.3, 0.4])
    int8_result = int8.predict([0.1, 0.2, 0.3, 0.4])

    assert int8.weight_format == "int8"
    assert int8_result["label"] == fp32_result["label"]
    np.testing.assert_allclose(
        int8_result["prediction"],
        fp32_result["prediction"],
        rtol=0.02,
        atol=0.02,
    )
