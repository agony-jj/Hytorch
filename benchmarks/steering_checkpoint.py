"""Save the latest completed epoch for the single-device, plain SGD run."""
import os

import cupy as cp
import numpy as np
from hytorch.callbacks import Callback


class EpochCheckpoint(Callback):
    def __init__(self, model, directory):
        self.model = model
        self.directory = directory

    def on_epoch_end(self, epoch, logs=None):
        params = {}
        self.model._flatten_params(params)
        state = {name: cp.asnumpy(param.data) for name, param in params.items()}
        generator, keys, pos, has_gauss, cached_gaussian = np.random.get_state()
        state.update(_epoch=epoch, _rng_type=generator, _rng_keys=keys, _rng_pos=pos,
                     _rng_has_gauss=has_gauss, _rng_gaussian=cached_gaussian)
        temporary = self.directory/"latest-epoch.tmp"
        with temporary.open("wb") as stream:
            np.savez(stream, **state)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(self.directory/"latest-epoch.npz")
        if os.name != "nt":
            descriptor = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
