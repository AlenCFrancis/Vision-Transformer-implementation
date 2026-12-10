"""Mixup and CutMix on batches of floating-point images."""

from math import isfinite, sqrt

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import one_hot


def _partners(images: Tensor, rng: np.random.Generator) -> Tensor:
    """Assign each sample a different partner using a random cycle."""
    order = rng.permutation(images.shape[0])
    partners = np.empty_like(order)
    partners[order] = np.roll(order, 1)
    return torch.as_tensor(partners, device=images.device)


def mixup(
    images: Tensor, targets: Tensor, *, alpha: float, rng: np.random.Generator
) -> tuple[Tensor, Tensor]:
    """Blend images and their floating-point class distributions."""
    if images.shape[0] < 2 or alpha == 0:
        return images, targets
    coefficient = float(rng.beta(alpha, alpha))
    partners = _partners(images, rng)
    return images.lerp(images[partners], 1 - coefficient), targets.lerp(targets[partners], 1 - coefficient)


def cutmix_box(
    height: int, width: int, coefficient: float, *, rng: np.random.Generator
) -> tuple[int, int, int, int]:
    """Return clipped bounds (top, left, bottom, right) with exclusive end coordinates."""
    ratio = sqrt(1 - coefficient)
    patch_height, patch_width = int(height * ratio), int(width * ratio)
    top = int(rng.integers(height)) - patch_height // 2
    left = int(rng.integers(width)) - patch_width // 2
    return max(top, 0), max(left, 0), min(top + patch_height, height), min(left + patch_width, width)


def cutmix(
    images: Tensor, targets: Tensor, *, alpha: float, rng: np.random.Generator
) -> tuple[Tensor, Tensor]:
    """Replace one shared rectangle per batch and mix labels using its actual area."""
    if images.shape[0] < 2 or alpha == 0:
        return images, targets
    coefficient = float(rng.beta(alpha, alpha))
    height, width = images.shape[-2:]
    top, left, bottom, right = cutmix_box(height, width, coefficient, rng=rng)
    partners = _partners(images, rng)
    mixed = images.clone()
    mixed[:, :, top:bottom, left:right] = images[partners, :, top:bottom, left:right]
    replaced_fraction = (bottom - top) * (right - left) / (height * width)
    return mixed, targets.lerp(targets[partners], replaced_fraction)


class BatchAugmenter:
    """Convert class targets and apply at most one batch augmentation."""

    def __init__(
        self,
        num_classes: int,
        *,
        mixup_alpha: float = 0.8,
        cutmix_alpha: float = 1.0,
        probability: float = 1.0,
        switch_probability: float = 0.5,
        seed: int = 42,
    ):
        if type(num_classes) is not int or num_classes < 1:
            raise ValueError("num_classes must be a positive integer.")
        for name, alpha in (("mixup_alpha", mixup_alpha), ("cutmix_alpha", cutmix_alpha)):
            if type(alpha) not in (int, float) or alpha < 0 or not isfinite(alpha):
                raise ValueError(name + " must be a finite non-negative number.")
        for name, value in (("probability", probability), ("switch_probability", switch_probability)):
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(name + " must be between 0 and 1.")
        self.num_classes = num_classes
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.probability = probability
        self.switch_probability = switch_probability
        self.rng = np.random.default_rng(seed)

    def _soft_targets(self, labels: Tensor, images: Tensor) -> Tensor:
        batch_size = images.shape[0]
        if labels.shape == (batch_size,) and not (
            labels.is_floating_point() or labels.is_complex() or labels.dtype == torch.bool
        ):
            indices = labels.to(device=images.device, dtype=torch.long)
            if not ((indices >= 0) & (indices < self.num_classes)).all():
                raise ValueError("Class index targets must be in [0, num_classes).")
            return one_hot(indices, self.num_classes).float()
        if labels.shape == (batch_size, self.num_classes) and labels.is_floating_point():
            targets = labels.to(device=images.device, dtype=torch.float32)
            sums = targets.sum(dim=1, keepdim=True)
            if (targets >= 0).all() and torch.allclose(sums, torch.ones_like(sums), rtol=0, atol=1e-3):
                return targets / sums
        raise ValueError("Expected integer class targets (B,) or probability targets (B, num_classes).")

    def __call__(self, images: Tensor, labels: Tensor) -> tuple[Tensor, Tensor]:
        if images.ndim != 4 or min(images.shape[-2:]) < 1 or not images.is_floating_point():
            raise ValueError("Expected floating-point images shaped (B, C, H, W) with positive H and W.")
        targets = self._soft_targets(labels, images)
        if (
            images.shape[0] < 2
            or not (self.mixup_alpha or self.cutmix_alpha)
            or self.rng.random() >= self.probability
        ):
            return images, targets
        if self.cutmix_alpha and (
            not self.mixup_alpha or self.rng.random() < self.switch_probability
        ):
            return cutmix(images, targets, alpha=self.cutmix_alpha, rng=self.rng)
        return mixup(images, targets, alpha=self.mixup_alpha, rng=self.rng)
