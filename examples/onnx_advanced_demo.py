"""Classroom demo for HyTorch ONNX utility APIs.

Run from the repository root:
    python examples/onnx_advanced_demo.py
"""

from pathlib import Path
import os
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "hytorch_matplotlib_cache"),
)
os.environ.setdefault(
    "XDG_CACHE_HOME",
    str(Path(tempfile.gettempdir()) / "hytorch_cache"),
)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import hytorch
import hytorch.functions as F
import hytorch.layers as L
from hytorch.models import Model


class DemoHyTorchMLP(Model):
    def __init__(self):
        super().__init__()
        self.l1 = L.Linear(5, in_size=4)
        self.l2 = L.Linear(3, in_size=5)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


class DemoTorchMLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 5)
        self.fc2 = torch.nn.Linear(5, 3)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class CustomDouble(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 2

    @staticmethod
    def symbolic(g, x):
        return g.op("hytorch.custom::Double", x)


class CustomModel(torch.nn.Module):
    def forward(self, x):
        return CustomDouble.apply(x)


def show(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        show("1. HyTorch export, load, check, save")
        model = DemoHyTorchMLP()
        sample = np.random.randn(2, 4).astype(np.float32)
        hytorch_path = tmp_dir / "hytorch_mlp.onnx"
        copied_path = tmp_dir / "hytorch_mlp_copy.onnx"
        hytorch.onnx.export(model, sample, hytorch_path)
        loaded = hytorch.onnx.load(hytorch_path)
        hytorch.onnx.check(loaded)
        hytorch.onnx.save(loaded, copied_path)
        print("saved:", copied_path)

        show("2. Print ONNX node information")
        hytorch.onnx.print_node_info(copied_path)

        show("3. Add and remove an ONNX Identity node")
        edited = hytorch.onnx.add_identity_node(
            copied_path,
            input_name="output",
            output_name="identity_output",
            node_name="DemoIdentity",
        )
        print("after add:")
        hytorch.onnx.print_node_info(edited)
        trimmed = hytorch.onnx.remove_node(
            edited,
            index=len(hytorch.onnx.get_node_info(edited)) - 1,
        )
        print("after remove:")
        hytorch.onnx.print_node_info(trimmed)

        show("4. PyTorch to ONNX with dynamic batch")
        torch_path = tmp_dir / "torch_mlp_dynamic.onnx"
        torch_model = DemoTorchMLP().eval()
        torch_input = torch.randn(2, 4)
        hytorch.onnx.export_torch_model(
            torch_model,
            torch_input,
            torch_path,
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        )
        print("saved:", torch_path)
        hytorch.onnx.print_node_info(torch_path)

        show("5. PyTorch custom symbolic operator export")
        custom_path = tmp_dir / "custom_operator.onnx"
        torch.onnx.export(
            CustomModel().eval(),
            torch.ones(2, 3),
            custom_path,
            input_names=["input"],
            output_names=["output"],
            opset_version=13,
            custom_opsets={"hytorch.custom": 13},
            dynamo=False,
        )
        hytorch.onnx.print_node_info(custom_path)


if __name__ == "__main__":
    main()
