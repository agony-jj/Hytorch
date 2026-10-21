import numpy as np
import pytest

import hytorch
import hytorch.functions as F
import hytorch.layers as L
from hytorch import Variable
from hytorch.models import Model

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")


def _run_hytorch(model, x):
    with hytorch.test_mode():
        y = model(Variable(x.copy()))
    return hytorch.cuda.as_numpy(y.data)


def _run_onnx(path, x):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: x})[0]


class TinyMLP(Model):
    def __init__(self):
        super().__init__()
        self.l1 = L.Linear(5, in_size=4)
        self.l2 = L.Linear(3, in_size=5)
        self.l1.W.data = np.arange(20, dtype=np.float32).reshape(4, 5) / 20
        self.l1.b.data = np.linspace(-0.2, 0.2, 5, dtype=np.float32)
        self.l2.W.data = np.arange(15, dtype=np.float32).reshape(5, 3) / 15
        self.l2.b.data = np.linspace(0.1, -0.1, 3, dtype=np.float32)

    def forward(self, x):
        return self.l2(F.relu(self.l1(x)))


class TinyCNN(Model):
    def __init__(self):
        super().__init__()
        self.conv = L.Conv2d(2, kernel_size=3, stride=1, pad=1, in_channels=1)
        self.fc = L.Linear(3, in_size=2 * 2 * 2)
        self.conv.W.data = np.arange(18, dtype=np.float32).reshape(2, 1, 3, 3) / 18
        self.conv.b.data = np.array([0.1, -0.2], dtype=np.float32)
        self.fc.W.data = np.arange(24, dtype=np.float32).reshape(8, 3) / 24
        self.fc.b.data = np.array([0.05, -0.1, 0.2], dtype=np.float32)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = F.pooling(x, kernel_size=2, stride=2)
        x = F.reshape(x, (x.shape[0], -1))
        return self.fc(x)


class SoftmaxModel(Model):
    def forward(self, x):
        return F.softmax(x)


def test_export_mlp_matches_hytorch_output(tmp_path):
    model = TinyMLP()
    x = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(2, 4)
    path = tmp_path / "tiny_mlp.onnx"

    hytorch.onnx.export(model, x, path)

    np.testing.assert_allclose(
        _run_onnx(path, x),
        _run_hytorch(model, x),
        rtol=1e-4,
        atol=1e-5,
    )


def test_export_cnn_matches_hytorch_output(tmp_path):
    model = TinyCNN()
    x = np.linspace(-1.0, 1.0, 32, dtype=np.float32).reshape(2, 1, 4, 4)
    path = tmp_path / "tiny_cnn.onnx"

    hytorch.onnx.export(model, x, path)

    np.testing.assert_allclose(
        _run_onnx(path, x),
        _run_hytorch(model, x),
        rtol=1e-4,
        atol=1e-5,
    )


def test_exported_model_accepts_dynamic_batch(tmp_path):
    model = TinyMLP()
    export_x = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(2, 4)
    runtime_x = np.linspace(-0.5, 0.5, 12, dtype=np.float32).reshape(3, 4)
    path = tmp_path / "dynamic_batch.onnx"

    hytorch.onnx.export(model, export_x, path, dynamic_batch=True)

    onnx_y = _run_onnx(path, runtime_x)
    assert onnx_y.shape[0] == 3
    np.testing.assert_allclose(
        onnx_y,
        _run_hytorch(model, runtime_x),
        rtol=1e-4,
        atol=1e-5,
    )


def test_unsupported_function_raises_clear_error(tmp_path):
    x = np.arange(6, dtype=np.float32).reshape(2, 3)

    with pytest.raises(
        hytorch.onnx.UnsupportedONNXOpError,
        match="Softmax is not supported for ONNX export v1",
    ):
        hytorch.onnx.export(SoftmaxModel(), x, tmp_path / "unsupported.onnx")


def test_load_save_check_and_node_info(tmp_path, capsys):
    model = TinyMLP()
    x = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(2, 4)
    original = tmp_path / "tiny_mlp.onnx"
    copied = tmp_path / "tiny_mlp_copy.onnx"

    hytorch.onnx.export(model, x, original)
    loaded = hytorch.onnx.load(original)
    hytorch.onnx.check(loaded)
    hytorch.onnx.save(loaded, copied)

    info = hytorch.onnx.get_node_info(copied)
    assert info[0]["index"] == 0
    assert {"name", "op_type", "inputs", "outputs"} <= set(info[0])
    assert "MatMul" in {node["op_type"] for node in info}

    hytorch.onnx.print_node_info(copied)
    printed = capsys.readouterr().out
    assert "index" in printed
    assert "op_type=MatMul" in printed


def test_add_and_remove_identity_node_keeps_model_valid(tmp_path):
    model = TinyMLP()
    x = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(2, 4)
    path = tmp_path / "editable.onnx"
    hytorch.onnx.export(model, x, path)

    edited = hytorch.onnx.add_identity_node(
        path,
        input_name="output",
        output_name="identity_output",
        node_name="AddedIdentityForTest",
    )
    hytorch.onnx.check(edited)
    edited_info = hytorch.onnx.get_node_info(edited)
    assert edited_info[-1]["name"] == "AddedIdentityForTest"
    assert edited_info[-1]["op_type"] == "Identity"

    trimmed = hytorch.onnx.remove_node(edited, index=len(edited_info) - 1)
    hytorch.onnx.check(trimmed)
    trimmed_info = hytorch.onnx.get_node_info(trimmed)
    assert all(node["name"] != "AddedIdentityForTest" for node in trimmed_info)


def test_remove_node_requires_exactly_one_selector(tmp_path):
    model = TinyMLP()
    x = np.linspace(-1.0, 1.0, 8, dtype=np.float32).reshape(2, 4)
    path = tmp_path / "selector.onnx"
    hytorch.onnx.export(model, x, path)

    with pytest.raises(ValueError, match="exactly one"):
        hytorch.onnx.remove_node(path)
    with pytest.raises(ValueError, match="exactly one"):
        hytorch.onnx.remove_node(path, index=0, op_type="Gemm")


def test_export_torch_model_matches_torch_output_and_dynamic_batch(tmp_path):
    torch = pytest.importorskip("torch")

    class TorchMLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = torch.nn.Linear(4, 5)
            self.fc2 = torch.nn.Linear(5, 3)
            with torch.no_grad():
                self.fc1.weight.copy_(torch.arange(20, dtype=torch.float32).reshape(5, 4) / 20)
                self.fc1.bias.copy_(torch.linspace(-0.2, 0.2, 5))
                self.fc2.weight.copy_(torch.arange(15, dtype=torch.float32).reshape(3, 5) / 15)
                self.fc2.bias.copy_(torch.linspace(0.1, -0.1, 3))

        def forward(self, x):
            return self.fc2(torch.relu(self.fc1(x)))

    model = TorchMLP().eval()
    export_x = torch.linspace(-1.0, 1.0, 8, dtype=torch.float32).reshape(2, 4)
    runtime_x = np.linspace(-0.5, 0.5, 12, dtype=np.float32).reshape(3, 4)
    path = tmp_path / "torch_mlp.onnx"

    hytorch.onnx.export_torch_model(
        model,
        export_x,
        path,
        input_names=("input",),
        output_names=("output",),
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )

    onnx_y = _run_onnx(path, runtime_x)
    torch_y = model(torch.from_numpy(runtime_x)).detach().numpy()
    assert onnx_y.shape[0] == 3
    np.testing.assert_allclose(onnx_y, torch_y, rtol=1e-4, atol=1e-5)


def test_torch_custom_symbolic_exports_custom_node(tmp_path):
    torch = pytest.importorskip("torch")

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

    path = tmp_path / "custom_node.onnx"
    x = torch.ones(2, 3, dtype=torch.float32)

    torch.onnx.export(
        CustomModel().eval(),
        x,
        path,
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        custom_opsets={"hytorch.custom": 13},
        dynamo=False,
    )

    info = hytorch.onnx.get_node_info(path)
    assert any(
        node["op_type"] == "Double" and node["domain"] == "hytorch.custom"
        for node in info
    )
