import json

import numpy as np

import hytorch
import hytorch.functions as F
import hytorch.layers as L
import hytorch.quantization as Q
from hytorch import Variable
from hytorch.models import Model


class ServingMLP(Model):
    def __init__(self, input_size, layers):
        super().__init__()
        self.layers = []
        in_size = input_size
        for idx, layer_spec in enumerate(layers):
            if layer_spec.get("type") != "Linear":
                raise ValueError("Serving v1 only supports Linear layers.")
            layer = L.Linear(layer_spec["out_size"], in_size=in_size)
            setattr(self, f"layer{idx}", layer)
            self.layers.append((layer, layer_spec.get("activation")))
            in_size = layer_spec["out_size"]

    def forward(self, x):
        for layer, activation in self.layers:
            x = layer(x)
            if activation is None:
                continue
            if activation == "relu":
                x = F.relu(x)
            elif activation == "sigmoid":
                x = F.sigmoid(x)
            elif activation == "tanh":
                x = F.tanh(x)
            else:
                raise ValueError(f"Unsupported activation: {activation}")
        return x


class Predictor:
    def __init__(self, model_json, model_npz, quantized=False):
        self.model_json = str(model_json)
        self.model_npz = str(model_npz)
        self.quantized = quantized
        self.weight_format = "int8" if quantized else "fp32"
        self.model = None
        self.model_name = None
        self.model_version = None
        self.input_size = None
        self.loaded = False

    def load(self):
        with open(self.model_json, "r", encoding="utf-8") as f:
            spec = json.load(f)

        self.model_name = spec.get("model_name", "unknown_model")
        self.model_version = spec.get("model_version", "unknown")
        self.input_size = int(spec["input_size"])
        self.model = ServingMLP(self.input_size, spec["layers"])
        if self.quantized:
            self._load_quantized_weights()
        else:
            self.model.load_weights(self.model_npz)
        self.loaded = True
        return self

    def _load_quantized_weights(self):
        weights = Q.load_quantized_npz_weights(self.model_npz)
        params_dict = {}
        self.model._flatten_params(params_dict)
        for key, param in params_dict.items():
            param.data = weights[key]

    def predict(self, input_data):
        if not self.loaded or self.model is None:
            raise RuntimeError("Predictor is not loaded.")
        x = np.asarray(input_data, dtype=np.float32).reshape(1, self.input_size)
        with hytorch.test_mode(), hytorch.no_grad():
            y = self.model(Variable(x))
        prediction = hytorch.cuda.as_numpy(y.data).reshape(-1).astype(float).tolist()
        return {
            "prediction": prediction,
            "label": int(np.argmax(prediction)),
        }
