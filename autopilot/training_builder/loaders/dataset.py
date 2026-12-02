from dataclasses import dataclass
from typing import Generic, TypeVar

import numpy as np
from hytorch import datasets as D

T = TypeVar("T")
_SOURCES = {name: getattr(D, name) for name in ("Spiral", "MNIST", "FashionMNIST", "SVHN", "EMNIST")}


@dataclass(frozen=True)
class Splits(Generic[T]):
    train: T
    validation: T | None
    test: T


@dataclass(frozen=True)
class DatasetView:
    source: D.Dataset
    indices: object
    transform: object

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = self.indices[index]
        # RandomErasing writes in place; cached IDX arrays can also be read-only.
        sample = self.source.data[i].copy()
        return self.transform(sample), self.source.target_transform(self.source.label[i])


def build_datasets(dataset_cfg, *, transforms, seed):
    spec = dataset_cfg["source"]
    if spec["type"] == "UdacityCenterFrames":
        from .steering import steering_splits

        return steering_splits(dataset_cfg, transforms)
    factory = _SOURCES[spec["type"]]
    try:
        train = factory(train=True, **spec["params"])
        test = factory(train=False, **spec["params"])
    finally:
        # Spiral resets NumPy's global RNG while generating both splits.
        np.random.seed(seed % 2**32)
    for dataset in (train, test):
        labels = np.asarray(dataset.label)
        if not labels.size or labels.min() < 0 or labels.max() >= dataset_cfg["num_classes"]:
            raise ValueError("dataset labels fall outside dataset.num_classes or dataset is empty")
    train_indices = np.arange(len(train))
    val = None
    fraction = dataset_cfg["validation_fraction"]
    if fraction:
        count = int(len(train) * fraction)
        if not 0 < count < len(train):
            raise ValueError("dataset.validation_fraction must leave nonempty train and validation sets")
        indices = np.random.default_rng(seed).permutation(train_indices)
        val = DatasetView(train, indices[:count], transforms.eval)
        train_indices = indices[count:]
    return Splits(DatasetView(train, train_indices, transforms.train), val,
                  DatasetView(test, range(len(test)), transforms.eval))
