from dataclasses import dataclass

import numpy as np
from PIL import Image
from hytorch import augmentations, transforms as T


_SAMPLE_NAMES = (
    "ToArray ToPIL Convert Resize CenterCrop Normalize Standardize Flatten AsType ToInt Pad "
    "RandomHorizontalFlip RandomVerticalFlip RandomRotate90 RandomCrop RandomShift "
    "RandomBrightness RandomContrast ColorJitter RandomGaussianNoise RandomErasing"
).split()
_SAMPLE = {name: getattr(T, name) for name in _SAMPLE_NAMES}
_BATCH = {"MixUp": augmentations.MixUp, "CutMix": augmentations.CutMix}


@dataclass(frozen=True)
class Transforms:
    train: T.Compose
    eval: T.Compose
    batch_augmentation: object


def _to_pil(sample):
    if isinstance(sample, np.ndarray) and sample.ndim == 3 and sample.shape[0] == 1:
        return Image.fromarray(sample[0])
    return T.ToPIL()(sample)


def _compose(specs):
    sequence = []
    for spec in specs:
        name = spec["type"]
        params = dict(spec["params"])
        if "dtype" in params:
            params["dtype"] = np.dtype(params["dtype"]).type
        if isinstance(params.get("size"), list):
            params["size"] = tuple(params["size"])
        if name == "Normalize":
            for key in ("mean", "std"):
                if isinstance(params.get(key), list) and len(params[key]) == 1:
                    params[key] = params[key][0]
            if np.any(np.asarray(params.get("std", 1)) == 0):
                raise ValueError("transforms.Normalize.std must be nonzero")
        sequence.append(_to_pil if name == "ToPIL" else _SAMPLE[name](**params))
    return T.Compose(sequence)


def build_transforms(transforms_cfg, *, num_classes):
    spec = transforms_cfg["batch_augmentation"]
    batch = None if spec is None else _BATCH[spec["type"]](num_classes=num_classes, **spec["params"])
    return Transforms(_compose(transforms_cfg["train"]), _compose(transforms_cfg["eval"]), batch)
