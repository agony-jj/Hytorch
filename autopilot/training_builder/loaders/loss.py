from hytorch import Variable, cuda, functions as F

_LOSSES = {name: getattr(F, name) for name in (
    "softmax_cross_entropy", "softmax_cross_entropy_soft_label", "mean_square_error",
    "sigmoid_cross_entropy", "binary_cross_entropy")}


def build_loss(loss_cfg, *, model, num_classes):
    name = loss_cfg["type"]
    base = _LOSSES[name]
    penalty = loss_cfg["regularization"]

    def loss(predictions, targets):
        targets = targets.data if isinstance(targets, Variable) else targets
        # The v1 dataset contract supplies class indices. Elementwise losses
        # consume one target per class; the hard softmax loss consumes indices.
        if predictions.ndim != 2 or predictions.shape[1] != (1 if num_classes is None else num_classes):
            raise ValueError(f"model output {predictions.shape} must have {num_classes} class scores per sample")
        if num_classes is not None and name != "softmax_cross_entropy" and targets.ndim == 1:
            xp = cuda.get_array_module(targets)
            targets = xp.eye(num_classes, dtype=predictions.dtype)[targets]
        if name != "softmax_cross_entropy" and targets.shape != predictions.shape:
            raise ValueError(f"loss.{name}: incompatible predictions {predictions.shape} and targets {targets.shape}")
        if name == "binary_cross_entropy":
            data = predictions.data if isinstance(predictions, Variable) else predictions
            if not ((data >= 0) & (data <= 1)).all():
                raise ValueError("loss.binary_cross_entropy requires probabilities in [0, 1]")
        value = base(predictions, targets, **loss_cfg["params"])
        if penalty:
            parameters = {}
            model._flatten_params(parameters)
            for key, weight in parameters.items():
                if key.split("/")[-1] == "W" and weight.data is not None:
                    term = weight ** 2 if penalty["type"] == "l2" else F.relu(weight) + F.relu(-weight)
                    value = value + penalty["coefficient"] * F.sum(term)
        return value

    return loss
