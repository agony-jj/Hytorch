import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hytorch.quantization as Q


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="weights.npz")
    parser.add_argument("--output", default="weights_int8.npz")
    args = parser.parse_args()

    report = Q.quantize_npz_weights(args.input, args.output)
    print(json.dumps({
        "input": args.input,
        "output": args.output,
        **report,
    }, indent=2))


if __name__ == "__main__":
    main()
