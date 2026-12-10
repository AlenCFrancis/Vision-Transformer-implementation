"""Verify batch blending with synthetic images and known labels."""

import numpy as np
import pytest
import torch

from src.models.factory import build_model
from src.data.batch_augmentation import BatchAugmenter, cutmix, cutmix_box, mixup
from src.training import load_training_config, resolve_batch_augmentation, resolve_model_config


@pytest.fixture
def batch():
    images = torch.stack((torch.zeros(3, 32, 32), torch.ones(3, 32, 32)))
    return images, torch.tensor([0, 1])


def test_mixup_uses_beta_coefficient_for_images_and_targets(batch):
    images, labels = batch
    labels = torch.eye(2)[labels]
    mixed, targets = mixup(images, labels, alpha=0.8, rng=np.random.default_rng(7))
    coefficient = np.random.default_rng(7).beta(0.8, 0.8)
    assert 0 < coefficient < 1
    expected = torch.tensor([[coefficient, 1 - coefficient], [1 - coefficient, coefficient]])
    torch.testing.assert_close(targets, expected.float())
    torch.testing.assert_close(mixed.mean((1, 2, 3)), targets[:, 1])
    assert torch.equal(images, torch.stack((torch.zeros(3, 32, 32), torch.ones(3, 32, 32))))
    assert torch.equal(labels, torch.eye(2))


def test_cutmix_clips_rectangle_at_image_boundary():
    # With seed 0 the center is at (row=6, column=5) for this 8×8 input.
    box = cutmix_box(8, 8, 0.0, rng=np.random.default_rng(0))
    assert box == (2, 1, 8, 8)


def test_cutmix_uses_actual_replaced_area_for_targets(batch):
    images, labels = batch
    labels = torch.eye(2)[labels]
    original = images.clone()
    mixed, targets = cutmix(images, labels, alpha=1.0, rng=np.random.default_rng(13))
    assert set(torch.unique(mixed).tolist()) == {0.0, 1.0}
    assert 0 < torch.count_nonzero(mixed[0]) < images[0].numel()
    torch.testing.assert_close(mixed.mean((1, 2, 3)), targets[:, 1])
    torch.testing.assert_close(targets.sum(1), torch.ones(2))
    assert torch.equal(images, original)
    assert torch.equal(labels, torch.eye(2))


def test_cutmix_keeps_targets_when_rectangle_rounds_to_zero(batch):
    images, labels = batch
    images = images[:, :, :8, :8]
    labels = torch.eye(2)[labels]
    mixed, targets = cutmix(images, labels, alpha=1.0, rng=np.random.default_rng(13))
    assert torch.equal(mixed, images)
    assert torch.equal(targets, labels)


@pytest.mark.parametrize(
    ("mixup_alpha", "cutmix_alpha", "switch", "mode"),
    [(0.8, 0, 1, "mixup"), (0, 1, 0, "cutmix"), (0.8, 1, 0, "mixup"), (0.8, 1, 1, "cutmix")],
)
def test_controller_selects_one_enabled_operation(batch, mixup_alpha, cutmix_alpha, switch, mode):
    images, labels = batch
    settings = load_training_config({
        "augmentation": {"mixup_alpha": mixup_alpha, "cutmix_alpha": cutmix_alpha,
                         "mix_switch_probability": switch},
        "reproducibility": {"seed": 13},
    })
    mixed, targets = resolve_batch_augmentation(settings)(images.half(), labels)
    assert mixed.shape == images.shape
    assert mixed.device == images.device
    assert mixed.dtype == torch.float16
    assert targets.shape == (2, 10)
    assert targets.dtype == torch.float32
    assert targets.device == images.device
    assert torch.all(targets[:, 2:] == 0)
    torch.testing.assert_close(targets.sum(1), torch.ones(2))
    assert 0 < targets[0, 1] < 1
    if mode == "mixup":
        assert torch.all((mixed > 0) & (mixed < 1))
    else:
        assert set(torch.unique(mixed).tolist()) == {0.0, 1.0}


@pytest.mark.parametrize(
    ("augmentation", "batch_size"),
    [({"mixup_alpha": 0, "cutmix_alpha": 0}, 2), ({"mix_probability": 0}, 2), ({}, 1)],
)
def test_skipped_batches_return_unsmoothed_one_hot_targets(batch, augmentation, batch_size):
    images, labels = batch
    settings = load_training_config({"augmentation": augmentation})
    mixed, targets = resolve_batch_augmentation(settings)(images[:batch_size], labels[:batch_size])
    assert torch.equal(mixed, images[:batch_size])
    assert torch.equal(targets, torch.eye(10)[labels[:batch_size]])


def test_batch_seed_is_reproducible_across_variable_sizes():
    settings = load_training_config({
        "dataset": {"name": "cifar100"},
        "reproducibility": {"seed": 9, "loader_seed": 77},
    })
    left = resolve_batch_augmentation(settings)
    right = resolve_batch_augmentation(settings)
    for size in (5, 1, 3):
        images = torch.arange(size * 3 * 5 * 7, dtype=torch.float32).reshape(size, 3, 5, 7)
        labels = torch.arange(100 - size, 100)
        expected = left(images, labels)
        actual = right(images, labels)
        assert actual[0].shape == images.shape
        assert actual[1].shape == (size, 100)
        assert all(torch.equal(a, b) for a, b in zip(expected, actual))


@pytest.mark.parametrize("preset", ["vit_custom", "resnet18_cifar"])
def test_models_accept_augmented_input(preset):
    settings = load_training_config({"model": {"preset": preset}})
    model = build_model(resolve_model_config(settings)).eval()
    images = torch.linspace(0, 1, 2 * 3 * 32 * 32).reshape(2, 3, 32, 32)
    augmented, targets = resolve_batch_augmentation(settings)(images, torch.tensor([0, 1]))
    with torch.no_grad():
        logits = model(augmented)
    assert logits.shape == targets.shape == (2, 10)


@pytest.mark.parametrize("labels", [torch.tensor([0, 10]), torch.zeros(2, 10)])
def test_controller_rejects_invalid_targets(batch, labels):
    with pytest.raises(ValueError, match="targets"):
        BatchAugmenter(num_classes=10)(batch[0], labels)


def test_existing_soft_targets_are_preserved_when_skipped(batch):
    labels = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    _, targets = BatchAugmenter(num_classes=2, probability=0)(batch[0], labels)
    assert torch.equal(targets, labels)
