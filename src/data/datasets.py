"""Load CIFAR and build disjoint, stratified dataset splits."""

from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import datasets

from .transforms import ImageAugmentationConfig, build_transforms, training_channel_stats


class CIFARSplit(Dataset):
    """Apply a split-specific transform to a view of raw CIFAR images."""

    def __init__(self, raw_dataset, indices, transform, stats):
        self._raw_dataset = raw_dataset
        self.indices = tuple(indices)
        self.transform = transform
        self.stats = stats
        self.classes = tuple(raw_dataset.classes)
        self.targets = tuple(raw_dataset.targets[index] for index in self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, target = self._raw_dataset[self.indices[index]]
        return self.transform(image), target


def stratified_split(targets, split_seed=42):
    """Split the original training indices 90/10 while preserving class proportions."""
    return train_test_split(
        list(range(len(targets))), test_size=0.1, stratify=targets, random_state=split_seed
    )


def create_datasets(
    dataset, root, *, download, split_seed, image_size, loader_seed,
    image_augmentation=ImageAugmentationConfig(),
):
    dataset_types = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}
    if dataset not in dataset_types:
        raise ValueError("Dataset must be cifar10 or cifar100.")
    dataset_type = dataset_types[dataset]
    root = Path(root).expanduser()

    # Each torchvision archive contains both original splits, with integrity checks on reuse.
    train_data = dataset_type(root, train=True, download=download)
    test_data = dataset_type(root, train=False, download=False)
    train_indices, validation_indices = stratified_split(train_data.targets, split_seed)
    stats = training_channel_stats(train_data.data, train_indices)
    train_transform, eval_transform = build_transforms(stats, image_size, loader_seed, image_augmentation)

    return {
        "train": CIFARSplit(train_data, train_indices, train_transform, stats),
        "validation": CIFARSplit(train_data, validation_indices, eval_transform, stats),
        "test": CIFARSplit(test_data, range(len(test_data)), eval_transform, stats),
    }
