from hytorch import optimizers

_ALGORITHMS = {name: getattr(optimizers, name) for name in
               ("SGD", "MomentumSGD", "AdaGrad", "AdaDelta", "Adam", "AdamW")}
_HOOKS = {"ClipGrad": optimizers.ClipGrad, "WeightDecay": optimizers.WeightDecay}


def build_optimizer(optimizer_cfg, *, model):
    spec = optimizer_cfg["algorithm"]
    optimizer = _ALGORITHMS[spec["type"]](**spec["params"])
    for hook in optimizer_cfg["hooks"]:
        optimizer.add_hook(_HOOKS[hook["type"]](**hook["params"]))
    optimizer.setup(model)
    return optimizer
