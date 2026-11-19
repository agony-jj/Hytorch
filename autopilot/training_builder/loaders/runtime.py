from dataclasses import dataclass
import random

import numpy as np
from hytorch import cuda


@dataclass(frozen=True)
class Runtime:
    device: str
    seed: int

    @property
    def gpu(self):
        return self.device == "cuda"


def resolve_runtime(runtime_cfg):
    if runtime_cfg["distributed_config"]["mode"] != "single":
        raise NotImplementedError("runtime.distributed_config: PS needs a launcher supporting per-worker GPU assignments")
    device = runtime_cfg["device"]
    if device not in ("cpu", "cuda") or runtime_cfg["precision"] != "float32":
        raise ValueError("runtime requires cpu or cuda with float32")
    seed = runtime_cfg["seed"]
    if device == "cuda":
        if not cuda.gpu_enable:
            raise ValueError("runtime.device: CUDA requires CuPy")
        try:
            if cuda.cp.cuda.runtime.getDeviceCount() == 0:
                raise ValueError("runtime.device: no visible CUDA device")
            cuda.cp.random.seed(seed)
        except cuda.cp.cuda.runtime.CUDARuntimeError as exc:
            raise ValueError(f"runtime.device: {exc}") from exc
    # NumPy's legacy global RNG accepts unsigned 32-bit seeds.
    np.random.seed(seed % 2**32)
    random.seed(seed)
    return Runtime(device, seed)
