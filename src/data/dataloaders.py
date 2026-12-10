"""Configuration and DataLoader creation for the CIFAR experiments."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
import yaml

from .datasets import create_datasets
from .transforms import ImageAugmentationConfig, NATIVE_IMAGE_SIZE


@dataclass(frozen=True)
class DataConfig:
    dataset: str = "cifar10"
    root: Path = Path("data")
    download: bool = False
    split_seed: int = 42
    loader_seed: int = 42
    image_size: int = NATIVE_IMAGE_SIZE
    batch_size: int = 128
    num_workers: int = 0
    image_augmentation: ImageAugmentationConfig = ImageAugmentationConfig()


def load_data_config(path, *, environment="local"):
    with Path(path).open(encoding="utf-8") as config_file:
        settings = yaml.safe_load(config_file)
    roots = settings.pop("roots")
    return DataConfig(root=Path(roots[environment]), **settings)


def create_dataloaders(config):
    """Return train, validation, and test loaders using independent RNGs."""
    splits = create_datasets(
        config.dataset,
        config.root,
        download=config.download,
        split_seed=config.split_seed,
        image_size=config.image_size,
        loader_seed=config.loader_seed,
        image_augmentation=config.image_augmentation,
    )
    pin_memory = torch.cuda.is_available()
    return {
        split: DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=split == "train",
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            generator=torch.Generator().manual_seed(config.loader_seed),
        )
        for split, dataset in splits.items()
    }
