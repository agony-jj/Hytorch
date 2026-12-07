"""Replay the final evaluation from a saved HyTorch-format checkpoint."""
import argparse
import csv
import json
from pathlib import Path

import cupy as cp
import numpy as np
from autopilot.training_builder.train import build_training_program, load_training_config
from hytorch import test_mode, no_grad

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run_dir", type=Path)
args = parser.parse_args()
path = args.run_dir
program = build_training_program(load_training_config(path/"resolved.json"), run_dir=path/"checkpoint-replay")
program.model.load_weights(str(path/"final_weights.npz"))
program.model.to_gpu()
replay = []
with test_mode(), no_grad():
    for x, target in program.dataloaders.test:
        replay.extend(cp.asnumpy(program.model(x).data).ravel().tolist())
with (path/"test_predictions.csv").open() as stream:
    original = [float(row["prediction"]) for row in csv.DictReader(stream)]
diff = np.abs(np.array(original) - replay)
stats = dict(samples=len(replay), max_abs=float(diff.max()), mean_abs=float(diff.mean()))
print(json.dumps(stats))
np.testing.assert_allclose(replay, original, atol=2e-5, rtol=1e-4)
(path/"checkpoint-replay.json").write_text(json.dumps(stats))
