from functools import partial

from hytorch import functions as F, layers as L, models, model_zoo

_LAYERS = {name: getattr(L, name) for name in
           ("Linear", "Conv2d", "BatchNorm", "BatchNorm2d", "Dropout", "Dropout2d")}
_FUNCTIONS = {name: getattr(F, name) for name in ("relu", "flatten", "pooling", "average_pooling")}
_MODELS = {name: getattr(models, name) for name in ("MLP", "ResNet50", "ResNet101", "ResNet152", "VGG16")}
_ACTIVATIONS = {"relu": F.relu, "sigmoid_simple": F.sigmoid_simple}


def build_model(model_cfg):
    if model_cfg["type"] == "sequential":
        model = models.Sequential()
        for spec in model_cfg["layers"]:
            name = spec["type"]
            params = {key: tuple(value) if isinstance(value, list) else value
                      for key, value in spec["params"].items()}
            if name in _FUNCTIONS:
                model.add(partial(_FUNCTIONS[name], **params))
            else:
                model.add(_LAYERS[name](**params))
        return model

    name = model_cfg["name"]
    params = dict(model_cfg["params"])
    if name == "DonkeyNet":
        from donkeycar_hy.model import DonkeyNet

        return DonkeyNet(**params)
    if name in ("alexnet", "vgg11", "vgg16"):
        return model_zoo.create_model(name, **params)
    if name == "SqueezeNet":
        raise NotImplementedError("model.name: Hytorch SqueezeNet.forward is unimplemented")
    if "activation" in params:
        params["activation"] = _ACTIVATIONS[params["activation"]]
    return _MODELS[name](**params)
