"""Explicit patch extraction and linear embedding for Vision Transformer."""

from torch import Tensor, nn


class PatchEmbedding(nn.Module):
    """Project a raster-ordered sequence of flattened image patches."""

    def __init__(
        self,
        image_size: int | tuple[int, int] = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(image_size, int):
            image_size = (image_size, image_size)
        if (
            not isinstance(image_size, tuple)
            or len(image_size) != 2
            or any(type(size) is not int or size <= 0 for size in image_size)
        ):
            raise ValueError("image_size must be a positive integer or a pair of positive integers.")

        for name, value in (
            ("patch_size", patch_size),
            ("in_channels", in_channels),
            ("embed_dim", embed_dim),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(name + " must be a positive integer.")
        if not isinstance(bias, bool):
            raise ValueError("bias must be a boolean.")

        height, width = image_size
        if height % patch_size or width % patch_size:
            raise ValueError("Both dimensions of image_size must be divisible by patch_size.")

        self.image_size = image_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.num_patches = (height // patch_size) * (width // patch_size)
        self.patch_dim = patch_size**2 * in_channels
        self.projection = nn.Linear(self.patch_dim, embed_dim, bias=bias)

    def extract_patches(self, images: Tensor) -> Tensor:
        """Return patches of shape (B, N, P²C), with channels last within each patch."""
        if images.ndim != 4:
            raise ValueError("Expected a batched image tensor with shape (B, C, H, W).")
        batch_size, channels, height, width = images.shape
        if channels != self.in_channels:
            raise ValueError(
                "Expected " + str(self.in_channels) + " input channels, got " + str(channels) + "."
            )
        if (height, width) != self.image_size:
            raise ValueError(
                "Expected image size " + str(self.image_size) + ", got " + str((height, width)) + "."
            )

        size = self.patch_size
        patches = images.unfold(2, size, size).unfold(3, size, size)
        # Order axes as batch, patch row, patch column, pixel row, pixel column, channel.
        patches = patches.permute(0, 2, 3, 4, 5, 1)
        return patches.reshape(batch_size, self.num_patches, self.patch_dim)

    def forward(self, images: Tensor) -> Tensor:
        return self.projection(self.extract_patches(images))
