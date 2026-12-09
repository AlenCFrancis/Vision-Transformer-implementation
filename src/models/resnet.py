"""Torchvision ResNet-18 with a CIFAR-resolution stem."""

from torch import Tensor, nn
from torchvision.models import resnet18


class ResNet18Cifar(nn.Module):
    """Classify images with a randomly initialized CIFAR-adapted ResNet-18."""

    def __init__(self, num_classes: int = 10, in_channels: int = 3, image_size: int = 32) -> None:
        super().__init__()
        for name, value in (("num_classes", num_classes), ("in_channels", in_channels), ("image_size", image_size)):
            if type(value) is not int or value <= 0:
                raise ValueError(name + " must be a positive integer.")

        self.image_size = image_size
        self.backbone = resnet18(weights=None)
        self.backbone.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(self.backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.backbone.maxpool = nn.Identity()
        self.fc = nn.Linear(self.backbone.fc.in_features, num_classes)
        self.backbone.fc = nn.Identity()

    def forward_features(self, images: Tensor) -> Tensor:
        """Return the flattened global-average-pooled representation of shape (B, 512)."""
        return self.backbone(images)

    def forward(self, images: Tensor) -> Tensor:
        """Return raw classification logits."""
        return self.fc(self.forward_features(images))
