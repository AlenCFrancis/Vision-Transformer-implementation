"""CIFAR preprocessing and training-split channel statistics."""

from dataclasses import dataclass
import random

import numpy as np
import torch
from torch.utils.data import get_worker_info
from torchvision import transforms
from torchvision.transforms import functional as F


NATIVE_IMAGE_SIZE = 32
CROP_PADDING = 4


@dataclass(frozen=True)
class ImageAugmentationConfig:
    crop_padding: int = CROP_PADDING
    horizontal_flip_probability: float = 0.5
    randaugment_num_ops: int = 0
    randaugment_magnitude: int = 9
    random_erasing_probability: float = 0.0


@dataclass(frozen=True)
class ChannelStats:
    mean: tuple[float, ...]
    std: tuple[float, ...]

    def denormalize(self, images):
        mean = images.new_tensor(self.mean).reshape(3, 1, 1)
        std = images.new_tensor(self.std).reshape(3, 1, 1)
        return images * std + mean


def training_channel_stats(images, train_indices):
    """Measure RGB means and population standard deviations on training pixels."""
    channel_sum = np.zeros(3, dtype=np.float64)
    square_sum = np.zeros(3, dtype=np.float64)
    pixel_count = 0
    chunk_size = 1024
    for start in range(0, len(train_indices), chunk_size):
        indices = train_indices[start : start + chunk_size]
        pixels = images[indices].reshape(-1, 3).astype(np.float64)
        channel_sum += pixels.sum(axis=0)
        square_sum += np.square(pixels).sum(axis=0)
        pixel_count += len(pixels)

    mean = channel_sum / pixel_count
    variance = square_sum / pixel_count - np.square(mean)
    std = np.sqrt(np.maximum(variance, 0)) / 255
    std[std == 0] = 1.0
    return ChannelStats(tuple((mean / 255).tolist()), tuple(std.tolist()))


class RandomCropAndFlip:
    def __init__(self, seed, padding=CROP_PADDING, flip_probability=0.5):
        self.rng = random.Random(seed)
        self.padding = padding
        self.flip_probability = flip_probability

    def __call__(self, image):
        # PyTorch seeds random in each worker. Use a private RNG in the main process.
        rng = self.rng if get_worker_info() is None else random
        if self.padding:
            image = F.pad(image, self.padding)
            top = rng.randint(0, 2 * self.padding)
            left = rng.randint(0, 2 * self.padding)
            image = F.crop(image, top, left, NATIVE_IMAGE_SIZE, NATIVE_IMAGE_SIZE)
        if rng.random() < self.flip_probability:
            image = F.hflip(image)
        return image


class _SeededCompose(transforms.Compose):
    """Use DataLoader's worker RNG or a private seed in the main process."""

    def __init__(self, steps, seed):
        super().__init__(steps)
        self.rng = random.Random(seed)

    def __call__(self, image):
        if get_worker_info() is not None:
            return super().__call__(image)
        # Torchvision's random transforms use the CPU RNG.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(self.rng.getrandbits(64))
            return super().__call__(image)


def build_transforms(stats, image_size, loader_seed, image_augmentation=ImageAugmentationConfig()):
    """Return separate training and evaluation transforms."""
    if image_size < 1:
        raise ValueError("image_size must be positive")

    preprocessing = []
    if image_size != NATIVE_IMAGE_SIZE:
        preprocessing.append(transforms.Resize((image_size, image_size), antialias=True))
    preprocessing.extend([transforms.ToTensor(), transforms.Normalize(stats.mean, stats.std)])

    settings = image_augmentation
    train_steps = [
        RandomCropAndFlip(loader_seed, settings.crop_padding, settings.horizontal_flip_probability)
    ]
    if settings.randaugment_num_ops:
        train_steps.append(
            transforms.RandAugment(
                num_ops=settings.randaugment_num_ops, magnitude=settings.randaugment_magnitude
            )
        )
    train_steps.extend(preprocessing)
    if settings.random_erasing_probability:
        train_steps.append(transforms.RandomErasing(p=settings.random_erasing_probability))

    if settings.randaugment_num_ops or settings.random_erasing_probability:
        train = _SeededCompose(train_steps, loader_seed)
    else:
        train = transforms.Compose(train_steps)
    evaluation = transforms.Compose(preprocessing)
    return train, evaluation
