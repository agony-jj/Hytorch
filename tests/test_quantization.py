import numpy as np

import hytorch.quantization as Q
from examples.create_medium_mlp_model import create_medium_mlp_demo
from serving.predictor import Predictor


def test_quantize_and_dequantize_array_int8_roundtrip():
    array = np.array([-1.0, -0.25, 0.0, 0.5, 1.0], dtype=np.float32)

    quantized = Q.quantize_array_int8(array)
    restored = Q.dequantize_array_int8(quantized.values, quantized.scale)

    assert quantized.values.dtype == np.int8
    assert quantized.scale.dtype == np.float32
    assert restored.dtype == np.float32
    np.testing.assert_allclose(restored, array, atol=float(quantized.scale), rtol=0)


def test_quantize_npz_weights_and_load_dequantized(tmp_path):
    source = tmp_path / "weights.npz"
    target = tmp_path / "weights_int8.npz"
    W = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
    b = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    np.savez_compressed(source, **{"layer0/W": W, "layer0/b": b})

    report = Q.quantize_npz_weights(source, target)
    loaded = np.load(target)
    restored = Q.load_quantized_npz_weights(target)

    assert report["format"] == "int8_symmetric_v1"
    assert loaded["layer0/W"].dtype == np.int8
    assert loaded["layer0/b"].dtype == np.int8
    assert "layer0/W.scale" in loaded
    assert "layer0/b.scale" in loaded
    np.testing.assert_allclose(restored["layer0/W"], W, atol=float(loaded["layer0/W.scale"]), rtol=0)
    np.testing.assert_allclose(restored["layer0/b"], b, atol=float(loaded["layer0/b.scale"]), rtol=0)


def test_quantization_report_includes_error_statistics(tmp_path):
    source = tmp_path / "weights.npz"
    target = tmp_path / "weights_int8.npz"
    W = np.linspace(-2.0, 2.0, 25, dtype=np.float32).reshape(5, 5)
    b = np.linspace(-0.2, 0.2, 5, dtype=np.float32)
    np.savez_compressed(source, **{"layer0/W": W, "layer0/b": b})

    report = Q.quantize_npz_weights(source, target)
    compare = Q.quantization_report(source, target)

    assert report["max_abs_error"] == compare["max_abs_error"]
    assert report["mean_abs_error"] == compare["mean_abs_error"]
    assert compare["format"] == "int8_symmetric_v1"
    assert compare["num_tensors"] == 2
    assert compare["max_abs_error"] > 0.0
    assert compare["mean_abs_error"] > 0.0
    assert "layer0/W" in compare["tensors"]
    assert compare["tensors"]["layer0/W"]["dtype"] == "int8"


def test_quantized_linear_int8_matches_integer_accumulator_formula():
    x = np.array(
        [
            [0.25, -0.5, 1.0],
            [-0.75, 0.125, 0.5],
        ],
        dtype=np.float32,
    )
    W = np.array(
        [
            [0.2, -0.4],
            [0.6, 0.1],
            [-0.8, 0.3],
        ],
        dtype=np.float32,
    )
    b = np.array([0.05, -0.15], dtype=np.float32)

    qx = Q.quantize_array_int8(x)
    qW = Q.quantize_array_int8(W)

    y, info = Q.quantized_linear_int8(
        x,
        qW.values,
        qW.scale,
        bias=b,
        return_info=True,
    )

    expected_acc = qx.values.astype(np.int32) @ qW.values.astype(np.int32)
    expected = expected_acc.astype(np.float32) * qx.scale * qW.scale + b

    np.testing.assert_allclose(y, expected, rtol=1e-6, atol=1e-6)
    assert info["input_dtype"] == "int8"
    assert info["weight_dtype"] == "int8"
    assert info["accumulator_dtype"] == "int32"
    assert info["accumulator_shape"] == [2, 2]
    np.testing.assert_allclose(info["input_scale"], qx.scale)


def test_quantized_linear_int8_rejects_non_int8_weights():
    x = np.ones((1, 2), dtype=np.float32)
    W = np.ones((2, 1), dtype=np.float32)

    with np.testing.assert_raises(Q.QuantizationError):
        Q.quantized_linear_int8(x, W, np.float32(1.0))


def test_create_medium_mlp_demo_generates_quantized_model(tmp_path):
    paths = create_medium_mlp_demo(tmp_path)

    assert paths["model_json"].exists()
    assert paths["weights_npz"].exists()
    assert paths["weights_int8_npz"].exists()
    assert paths["input_json"].exists()
    assert paths["weights_int8_npz"].stat().st_size < paths["weights_npz"].stat().st_size

    fp32 = Predictor(paths["model_json"], paths["weights_npz"]).load()
    int8 = Predictor(paths["model_json"], paths["weights_int8_npz"], quantized=True).load()
    sample = np.asarray(paths["input"], dtype=np.float32)

    assert fp32.input_size == 128
    assert len(fp32.model.layers) == 3
    assert int8.weight_format == "int8"

    fp32_result = fp32.predict(sample)
    int8_result = int8.predict(sample)

    assert int8_result["label"] == fp32_result["label"]
    np.testing.assert_allclose(
        int8_result["prediction"],
        fp32_result["prediction"],
        rtol=0.05,
        atol=0.05,
    )
