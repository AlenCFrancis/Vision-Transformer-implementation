"""Offline tests for the CIFAR pipeline using small in-memory datasets."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from scripts.check_data import main
from src.data import datasets
from src.data.dataloaders import DataConfig, create_dataloaders, load_data_config
from src.training import load_training_config, resolve_data_config


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "data.yaml"


class FakeCIFAR:
    def __init__(self, root, train, download, num_classes):
        self.classes = ["class_" + str(label) for label in range(num_classes)]
        examples = 200 // num_classes
        if train:
            examples = max(10, examples)
        self.targets = list(range(num_classes)) * examples
        pattern = np.arange(32 * 32 * 3).reshape(1, 32, 32, 3)
        offsets = np.arange(len(self.targets)).reshape(-1, 1, 1, 1) * 7
        self.data = ((pattern + offsets + (0 if train else 31)) % 256).astype(np.uint8)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        return Image.fromarray(self.data[index]), self.targets[index]


@pytest.fixture
def cifar_types(monkeypatch):
    cifar10 = Mock(side_effect=lambda *args, **kwargs: FakeCIFAR(*args, **kwargs, num_classes=10))
    cifar100 = Mock(side_effect=lambda *args, **kwargs: FakeCIFAR(*args, **kwargs, num_classes=100))
    monkeypatch.setattr(datasets.datasets, "CIFAR10", cifar10)
    monkeypatch.setattr(datasets.datasets, "CIFAR100", cifar100)
    return {"cifar10": cifar10, "cifar100": cifar100}


def test_load_data_config():
    config = load_data_config(CONFIG_PATH)
    assert config == DataConfig()
    colab = load_data_config(CONFIG_PATH, environment="colab")
    assert colab.root.as_posix() == "/content/drive/MyDrive/ViT_Project/datasets"


@pytest.mark.parametrize("dataset", ["cifar10", "cifar100"])
def test_training_augmentation_preserves_legacy_evaluation(dataset, cifar_types, tmp_path):
    legacy = replace(load_data_config(CONFIG_PATH), dataset=dataset, root=tmp_path, batch_size=8)
    settings = load_training_config({
        "dataset": {"name": dataset, "root": str(tmp_path)},
        "training": {"batch_size": 8},
        "augmentation": {"random_erasing_probability": 1.0},
    })
    augmented = create_dataloaders(resolve_data_config(settings))
    baseline = create_dataloaders(legacy)
    for split in ("validation", "test"):
        images, labels = next(iter(augmented[split]))
        legacy_images, legacy_labels = next(iter(baseline[split]))
        assert torch.equal(images, legacy_images)
        assert torch.equal(labels, legacy_labels)

    images, labels = next(iter(augmented["train"]))
    legacy_images, legacy_labels = next(iter(baseline["train"]))
    assert images.shape == (8, 3, 32, 32)
    assert torch.equal(labels, legacy_labels)
    assert not torch.equal(images, legacy_images)
    assert (images == 0).sum() > (legacy_images == 0).sum()


def test_training_crop_and_flip_settings_use_existing_preprocessing(cifar_types, tmp_path):
    settings = load_training_config({
        "dataset": {"root": str(tmp_path), "image_size": 48},
        "augmentation": {
            "crop_padding": 0,
            "horizontal_flip_probability": 1.0,
            "randaugment_num_ops": 0,
            "random_erasing_probability": 0.0,
        },
    })
    loaders = create_dataloaders(resolve_data_config(settings))
    train = loaders["train"].dataset
    raw_train = FakeCIFAR(tmp_path, train=True, download=False, num_classes=10)
    image = Image.fromarray(raw_train.data[train.indices[0]])
    expected = loaders["validation"].dataset.transform(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
    assert train[0][0].shape == (3, 48, 48)
    torch.testing.assert_close(train[0][0], expected)


def test_randaugment_is_independent_and_can_restore_legacy_training(cifar_types, tmp_path):
    legacy = replace(load_data_config(CONFIG_PATH), root=tmp_path, batch_size=8)
    base = {"dataset": {"root": str(tmp_path)}, "training": {"batch_size": 8}}
    enabled = load_training_config(base, overrides={
        "augmentation": {"random_erasing_probability": 0.0},
    })
    disabled = load_training_config(base, overrides={
        "augmentation": {"randaugment_num_ops": 0, "random_erasing_probability": 0.0},
    })
    legacy_images, legacy_labels = next(iter(create_dataloaders(legacy)["train"]))
    disabled_images, disabled_labels = next(iter(create_dataloaders(resolve_data_config(disabled))["train"]))
    enabled_images, enabled_labels = next(iter(create_dataloaders(resolve_data_config(enabled))["train"]))
    assert torch.equal(disabled_images, legacy_images)
    assert torch.equal(disabled_labels, legacy_labels)
    assert torch.equal(enabled_labels, legacy_labels)
    assert not torch.equal(enabled_images, legacy_images)


@pytest.mark.parametrize("num_workers", [0, 1])
def test_configured_image_pipeline_is_reproducible(cifar_types, tmp_path, num_workers):
    settings = load_training_config({
        "dataset": {"root": str(tmp_path), "num_workers": num_workers},
        "training": {"batch_size": 8},
    })
    config = resolve_data_config(settings)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8)
        first = next(iter(create_dataloaders(config)["train"]))
        torch.manual_seed(99)
        second = next(iter(create_dataloaders(config)["train"]))
        before = torch.get_rng_state()
        create_dataloaders(config)["train"].dataset[0]
        assert torch.equal(torch.get_rng_state(), before)
    assert all(torch.equal(left, right) for left, right in zip(first, second))


@pytest.mark.parametrize(("name", "num_classes"), [("cifar10", 10), ("cifar100", 100)])
def test_dataset_selection_and_cpu_batches(name, num_classes, cifar_types, tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    loaders = create_dataloaders(DataConfig(dataset=name, root=tmp_path, download=True))

    assert cifar_types[name].call_count == 2
    assert sum(dataset.call_count for dataset in cifar_types.values()) == 2
    assert cifar_types[name].call_args_list[0].args == (tmp_path,)
    assert cifar_types[name].call_args_list[0].kwargs == {"train": True, "download": True}
    assert cifar_types[name].call_args_list[1].kwargs == {"train": False, "download": False}
    assert isinstance(loaders["train"].sampler, RandomSampler)
    assert isinstance(loaders["validation"].sampler, SequentialSampler)
    assert isinstance(loaders["test"].sampler, SequentialSampler)
    assert loaders["test"].dataset.indices == tuple(range(200))

    for loader in loaders.values():
        assert len(loader.dataset.classes) == num_classes
        assert not loader.pin_memory
        assert loader.num_workers == 0
        images, labels = next(iter(loader))
        batch_size = min(128, len(loader.dataset))
        assert images.shape == (batch_size, 3, 32, 32)
        assert images.dtype == torch.float32
        assert images.device.type == labels.device.type == "cpu"
        assert labels.shape == (batch_size,)
        assert labels.dtype == torch.int64
        assert torch.all((0 <= labels) & (labels < num_classes))


def test_invalid_dataset(cifar_types):
    with pytest.raises(ValueError, match="cifar10 or cifar100"):
        create_dataloaders(DataConfig(dataset="other"))
    assert all(not dataset.called for dataset in cifar_types.values())


@pytest.mark.parametrize("num_classes", [10, 100])
def test_stratified_split_reproducible_and_disjoint(num_classes):
    targets = list(range(num_classes)) * (50000 // num_classes)
    split = datasets.stratified_split(targets)
    assert split == datasets.stratified_split(targets, split_seed=42)
    assert split != datasets.stratified_split(targets, split_seed=43)
    train, validation = split
    assert (len(train), len(validation)) == (45000, 5000)
    assert set(train).isdisjoint(validation)
    assert set(train).union(validation) == set(range(len(targets)))
    assert Counter(targets[index] for index in train) == dict.fromkeys(
        range(num_classes), 45000 // num_classes
    )
    assert Counter(targets[index] for index in validation) == dict.fromkeys(
        range(num_classes), 5000 // num_classes
    )


def test_evaluation_is_deterministic_and_uses_training_statistics(cifar_types, tmp_path):
    loaders = create_dataloaders(DataConfig(root=tmp_path))
    train = loaders["train"].dataset
    raw_train = FakeCIFAR(tmp_path, train=True, download=False, num_classes=10)
    pixels = raw_train.data[list(train.indices)].reshape(-1, 3) / 255
    np.testing.assert_allclose(train.stats.mean, pixels.mean(axis=0))
    np.testing.assert_allclose(train.stats.std, pixels.std(axis=0))
    assert train.transform is not loaders["validation"].dataset.transform
    augmented = [train[0][0] for _ in range(5)]
    assert any(not torch.equal(augmented[0], image) for image in augmented[1:])

    for split in ("validation", "test"):
        dataset = loaders[split].dataset
        image, label = dataset[0]
        for _ in range(5):
            train[0]
            repeated, repeated_label = dataset[0]
            assert torch.equal(image, repeated)
            assert label == repeated_label

        raw = FakeCIFAR(tmp_path, train=split == "validation", download=False, num_classes=10)
        original = torch.from_numpy(raw.data[dataset.indices[0]]).permute(2, 0, 1) / 255
        torch.testing.assert_close(dataset.stats.denormalize(image), original)


@pytest.mark.parametrize("num_workers", [0, 1])
def test_loader_rng_is_reproducible_and_independent_of_global_seed(cifar_types, tmp_path, num_workers):
    config = DataConfig(root=tmp_path, batch_size=8, num_workers=num_workers)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        first = create_dataloaders(config)
        next(iter(first["validation"]))
        first_images, first_labels = next(iter(first["train"]))
        torch.manual_seed(9)
        second = create_dataloaders(config)
        second_images, second_labels = next(iter(second["train"]))
    assert torch.equal(first_images, second_images)
    assert torch.equal(first_labels, second_labels)

    other = create_dataloaders(replace(config, loader_seed=43))
    for split in ("train", "validation", "test"):
        assert first[split].dataset.indices == other[split].dataset.indices


def test_configurable_image_resolution(cifar_types, tmp_path):
    loaders = create_dataloaders(DataConfig(root=tmp_path, batch_size=2, image_size=224))
    for loader in loaders.values():
        images, _ = next(iter(loader))
        assert images.shape == (2, 3, 224, 224)


def test_verification_script_reports_batches_and_saves_grid(cifar_types, tmp_path, capsys):
    output = tmp_path / "figures" / "samples.png"
    main(["--config", str(CONFIG_PATH), "--root", str(tmp_path), "--output", str(output)])
    report = capsys.readouterr().out
    assert "Dataset: CIFAR-10" in report
    assert "Number of classes: 10" in report
    assert "Class distribution:" in report
    assert "Image batch shape: [128, 3, 32, 32]" in report
    assert "Label batch shape: [128]" in report
    with Image.open(output) as grid:
        assert grid.format == "PNG"
        assert grid.width > grid.height
