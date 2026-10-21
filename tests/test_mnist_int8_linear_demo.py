import numpy as np

import hytorch.quantization as Q
from examples.mnist_int8_linear_demo import (
    forward_mnist_mlp_fp32,
    forward_mnist_mlp_int8,
    sigmoid,
)


def test_forward_mnist_mlp_int8_uses_int8_linear_layers(tmp_path):
    weights_path = tmp_path / "toy_mlp.npz"
    int8_path = tmp_path / "toy_mlp_int8.npz"
    weights = {
        "l0/W": np.array([[0.3, -0.2, 0.5], [-0.4, 0.1, 0.2]], dtype=np.float32),
        "l0/b": np.array([0.01, -0.02, 0.03], dtype=np.float32),
        "l1/W": np.array([[0.2, -0.1], [0.3, 0.4], [-0.5, 0.6]], dtype=np.float32),
        "l1/b": np.array([0.05, -0.04], dtype=np.float32),
    }
    x = np.array([[0.25, -0.75], [0.5, 0.125]], dtype=np.float32)
    np.savez_compressed(weights_path, **weights)
    Q.quantize_npz_weights(weights_path, int8_path)

    fp32_out = forward_mnist_mlp_fp32(x, np.load(weights_path))
    int8_out, infos = forward_mnist_mlp_int8(x, np.load(int8_path), return_info=True)

    assert fp32_out.shape == (2, 2)
    assert int8_out.shape == (2, 2)
    assert len(infos) == 2
    assert infos[0]["accumulator_dtype"] == "int32"
    assert infos[1]["accumulator_dtype"] == "int32"
    np.testing.assert_allclose(int8_out, fp32_out, rtol=0.05, atol=0.05)


def test_sigmoid_matches_numpy_formula():
    x = np.array([-1.0, 0.0, 1.0], dtype=np.float32)

    np.testing.assert_allclose(sigmoid(x), 1.0 / (1.0 + np.exp(-x)))
