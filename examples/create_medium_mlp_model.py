import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hytorch.quantization as Q


def create_medium_mlp_demo(output_dir=".", seed=42):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_json = output_dir / "medium_mlp.json"
    weights_npz = output_dir / "medium_mlp_weights.npz"
    weights_int8_npz = output_dir / "medium_mlp_weights_int8.npz"
    input_json = output_dir / "medium_mlp_input.json"

    spec = {
        "model_name": "medium_mlp_int8_demo",
        "model_version": "1.0",
        "input_size": 128,
        "layers": [
            {"type": "Linear", "out_size": 256, "activation": "relu"},
            {"type": "Linear", "out_size": 128, "activation": "relu"},
            {"type": "Linear", "out_size": 10, "activation": None},
        ],
    }
    model_json.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    rng = np.random.default_rng(seed)
    weights = {
        "layer0/W": (rng.standard_normal((128, 256)).astype(np.float32) * np.sqrt(1 / 128)),
        "layer0/b": np.zeros(256, dtype=np.float32),
        "layer1/W": (rng.standard_normal((256, 128)).astype(np.float32) * np.sqrt(1 / 256)),
        "layer1/b": np.zeros(128, dtype=np.float32),
        "layer2/W": (rng.standard_normal((128, 10)).astype(np.float32) * np.sqrt(1 / 128)),
        "layer2/b": np.array([0.0, -0.2, -0.4, -0.6, -0.8, 2.0, -1.0, -1.2, -1.4, -1.6], dtype=np.float32),
    }
    np.savez_compressed(weights_npz, **weights)
    quant_report = Q.quantize_npz_weights(weights_npz, weights_int8_npz)

    sample = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
    input_json.write_text(
        json.dumps({"request_id": "medium001", "input": sample.astype(float).tolist()}, indent=2),
        encoding="utf-8",
    )

    return {
        "model_json": model_json,
        "weights_npz": weights_npz,
        "weights_int8_npz": weights_int8_npz,
        "input_json": input_json,
        "input": sample,
        "quant_report": quant_report,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default=".")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = create_medium_mlp_demo(args.output_dir, seed=args.seed)
    report = {
        "model_json": str(paths["model_json"]),
        "weights_npz": str(paths["weights_npz"]),
        "weights_int8_npz": str(paths["weights_int8_npz"]),
        "input_json": str(paths["input_json"]),
        **paths["quant_report"],
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
