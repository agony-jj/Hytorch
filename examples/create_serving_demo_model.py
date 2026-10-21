import argparse
import json
from pathlib import Path

import numpy as np


def create_demo_model(model_json, model_npz):
    spec = {
        "model_name": "demo_mlp",
        "model_version": "1.0",
        "input_size": 4,
        "layers": [
            {"type": "Linear", "out_size": 5, "activation": "relu"},
            {"type": "Linear", "out_size": 3, "activation": None},
        ],
    }

    model_json = Path(model_json)
    model_npz = Path(model_npz)
    model_json.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    np.savez_compressed(
        model_npz,
        **{
            "layer0/W": np.arange(20, dtype=np.float32).reshape(4, 5) / 20,
            "layer0/b": np.linspace(-0.2, 0.2, 5, dtype=np.float32),
            "layer1/W": np.arange(15, dtype=np.float32).reshape(5, 3) / 15,
            "layer1/b": np.array([0.1, -0.1, 0.05], dtype=np.float32),
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_json", default="model.json")
    parser.add_argument("--model_npz", default="weights.npz")
    args = parser.parse_args()

    create_demo_model(args.model_json, args.model_npz)
    print(f"saved {args.model_json} and {args.model_npz}")


if __name__ == "__main__":
    main()
