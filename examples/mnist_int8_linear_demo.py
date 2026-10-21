from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hytorch.quantization as Q


DEFAULT_WEIGHTS = ROOT / "test_cnn" / "my_mlp.npz"
DEFAULT_TEST_IMAGES = ROOT / "contrast_exp" / "cnn" / "Mnist" / "data" / "MNIST" / "raw" / "t10k-images-idx3-ubyte"
DEFAULT_TEST_LABELS = ROOT / "contrast_exp" / "cnn" / "Mnist" / "data" / "MNIST" / "raw" / "t10k-labels-idx1-ubyte"
DEFAULT_OUT_DIR = ROOT / "outputs" / "ppt_figures" / "int8_quantization" / "mnist_int8_linear"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _array(npz, key):
    return np.asarray(npz[key])


def _bias_from_quantized_npz(npz, key):
    scale_key = f"{key}.scale"
    if scale_key in npz.files:
        return Q.dequantize_array_int8(npz[key], npz[scale_key])
    return np.asarray(npz[key], dtype=np.float32)


def forward_mnist_mlp_fp32(x, weights):
    x = np.asarray(x, dtype=np.float32)
    h = sigmoid(x @ _array(weights, "l0/W").astype(np.float32) + _array(weights, "l0/b").astype(np.float32))
    return h @ _array(weights, "l1/W").astype(np.float32) + _array(weights, "l1/b").astype(np.float32)


def forward_mnist_mlp_int8(x, quantized_weights, return_info=False):
    x = np.asarray(x, dtype=np.float32)
    h, info0 = Q.quantized_linear_int8(
        x,
        _array(quantized_weights, "l0/W"),
        _array(quantized_weights, "l0/W.scale"),
        bias=_bias_from_quantized_npz(quantized_weights, "l0/b"),
        return_info=True,
    )
    h = sigmoid(h)
    y, info1 = Q.quantized_linear_int8(
        h,
        _array(quantized_weights, "l1/W"),
        _array(quantized_weights, "l1/W.scale"),
        bias=_bias_from_quantized_npz(quantized_weights, "l1/b"),
        return_info=True,
    )
    if return_info:
        return y, [info0, info1]
    return y


def _open_idx(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return open(path, "rb")


def load_mnist_images(path, limit=None):
    with _open_idx(path) as f:
        magic = int.from_bytes(f.read(4), "big")
        count = int.from_bytes(f.read(4), "big")
        rows = int.from_bytes(f.read(4), "big")
        cols = int.from_bytes(f.read(4), "big")
        if magic != 2051:
            raise ValueError(f"Unexpected MNIST image magic: {magic}")
        if limit is None:
            limit = count
        raw = f.read(int(limit) * rows * cols)
    data = np.frombuffer(raw, dtype=np.uint8).reshape(int(limit), rows * cols)
    return data.astype(np.float32) / 255.0


def load_mnist_labels(path, limit=None):
    with _open_idx(path) as f:
        magic = int.from_bytes(f.read(4), "big")
        count = int.from_bytes(f.read(4), "big")
        if magic != 2049:
            raise ValueError(f"Unexpected MNIST label magic: {magic}")
        if limit is None:
            limit = count
        raw = f.read(int(limit))
    return np.frombuffer(raw, dtype=np.uint8).astype(np.int64)


def accuracy(logits, labels):
    pred = np.argmax(logits, axis=1)
    return float(np.mean(pred == labels))


def run_mnist_int8_linear_demo(
    weights_path=DEFAULT_WEIGHTS,
    images_path=DEFAULT_TEST_IMAGES,
    labels_path=DEFAULT_TEST_LABELS,
    out_dir=DEFAULT_OUT_DIR,
    limit=1000,
):
    weights_path = Path(weights_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    int8_weights_path = out_dir / "mnist_mlp_weights_int8.npz"
    Q.quantize_npz_weights(weights_path, int8_weights_path)

    x = load_mnist_images(images_path, limit=limit)
    t = load_mnist_labels(labels_path, limit=limit)
    fp32_weights = np.load(weights_path)
    int8_weights = np.load(int8_weights_path)

    start = time.perf_counter()
    fp32_logits = forward_mnist_mlp_fp32(x, fp32_weights)
    fp32_time = time.perf_counter() - start

    start = time.perf_counter()
    int8_logits, layer_infos = forward_mnist_mlp_int8(x, int8_weights, return_info=True)
    int8_time = time.perf_counter() - start

    diff = np.abs(fp32_logits.astype(np.float32) - int8_logits.astype(np.float32))
    result = {
        "weights_fp32": str(weights_path),
        "weights_int8": str(int8_weights_path),
        "num_samples": int(len(x)),
        "fp32_weight_file_bytes": int(weights_path.stat().st_size),
        "int8_weight_file_bytes": int(int8_weights_path.stat().st_size),
        "file_size_ratio_int8_over_fp32": float(int8_weights_path.stat().st_size / weights_path.stat().st_size),
        "fp32_accuracy": accuracy(fp32_logits, t),
        "int8_linear_accuracy": accuracy(int8_logits, t),
        "same_prediction_rate": float(np.mean(np.argmax(fp32_logits, axis=1) == np.argmax(int8_logits, axis=1))),
        "output_max_abs_error": float(diff.max()) if diff.size else 0.0,
        "output_mean_abs_error": float(diff.mean()) if diff.size else 0.0,
        "fp32_forward_seconds": fp32_time,
        "int8_linear_forward_seconds": int8_time,
        "int8_layer_infos": [
            {
                "input_dtype": info["input_dtype"],
                "weight_dtype": info["weight_dtype"],
                "accumulator_dtype": info["accumulator_dtype"],
                "accumulator_shape": info["accumulator_shape"],
            }
            for info in layer_infos
        ],
    }
    result_path = out_dir / "mnist_int8_linear_results.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result, result_path


def main():
    parser = argparse.ArgumentParser(description="Compare FP32 MNIST MLP with INT8 Linear inference.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--images", type=Path, default=DEFAULT_TEST_IMAGES)
    parser.add_argument("--labels", type=Path, default=DEFAULT_TEST_LABELS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--limit", type=int, default=1000)
    args = parser.parse_args()

    result, result_path = run_mnist_int8_linear_demo(
        weights_path=args.weights,
        images_path=args.images,
        labels_path=args.labels,
        out_dir=args.out_dir,
        limit=args.limit,
    )
    print(json.dumps({"result_path": str(result_path), **result}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
