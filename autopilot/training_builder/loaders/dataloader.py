from hytorch.dataloaders import DataLoader

from .dataset import Splits


def build_dataloaders(dataloader_cfg, *, datasets, runtime):
    def make(dataset, phase):
        return DataLoader(dataset, gpu=runtime.gpu, **dataloader_cfg[phase])

    return Splits(make(datasets.train, "train"),
                  None if datasets.validation is None else make(datasets.validation, "eval"),
                  make(datasets.test, "eval"))
