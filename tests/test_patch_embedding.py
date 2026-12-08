"""Offline tests for explicit ViT patch extraction and linear projection."""

import pytest
import torch

from src.models.patch_embedding import PatchEmbedding


@pytest.mark.parametrize(
    ("model_options", "input_shape", "patch_shape", "output_shape", "weights", "bias_parameters"),
    [
        ({}, (2, 3, 32, 32), (2, 64, 48), (2, 64, 192), 9216, 192),
        (
            {"image_size": 224, "patch_size": 16, "embed_dim": 768},
            (1, 3, 224, 224),
            (1, 196, 768),
            (1, 196, 768),
            589824,
            768,
        ),
    ],
    ids=["cifar", "vit-base-16"],
)
@pytest.mark.parametrize("bias", [True, False], ids=["with-bias", "without-bias"])
def test_shapes_and_parameter_count(
    model_options, input_shape, patch_shape, output_shape, weights, bias_parameters, bias
):
    options = model_options if bias else {**model_options, "bias": False}
    model = PatchEmbedding(**options)
    images = torch.zeros(input_shape)

    assert model.num_patches == patch_shape[1]
    assert model.patch_dim == patch_shape[2]
    assert model.extract_patches(images).shape == patch_shape
    embeddings = model(images)
    assert embeddings.shape == output_shape
    assert embeddings.device.type == "cpu"
    assert model.projection.weight.shape == (output_shape[-1], patch_shape[-1])
    assert (model.projection.bias is not None) == bias
    assert sum(parameter.numel() for parameter in model.parameters()) == (
        weights + (bias_parameters if bias else 0)
    )


@pytest.mark.parametrize(
    ("batch_size", "patch_size", "embed_dim", "num_patches", "patch_dim"),
    [(1, 2, 8, 256, 12), (3, 4, 16, 64, 48), (4, 8, 32, 16, 192), (0, 8, 32, 16, 192)],
)
def test_patch_sizes_and_embedding_dimensions(
    batch_size, patch_size, embed_dim, num_patches, patch_dim
):
    model = PatchEmbedding(patch_size=patch_size, embed_dim=embed_dim)
    images = torch.zeros(batch_size, 3, 32, 32)
    assert model.extract_patches(images).shape == (batch_size, num_patches, patch_dim)
    assert model(images).shape == (batch_size, num_patches, embed_dim)


def test_extract_patches_in_raster_order_with_channels_last():
    model = PatchEmbedding(image_size=(4, 6), patch_size=2, in_channels=2)
    images = torch.arange(48).reshape(1, 4, 6, 2).permute(0, 3, 1, 2)
    expected = torch.tensor([[
        [0, 1, 2, 3, 12, 13, 14, 15],
        [4, 5, 6, 7, 16, 17, 18, 19],
        [8, 9, 10, 11, 20, 21, 22, 23],
        [24, 25, 26, 27, 36, 37, 38, 39],
        [28, 29, 30, 31, 40, 41, 42, 43],
        [32, 33, 34, 35, 44, 45, 46, 47],
    ]])

    assert not images.is_contiguous()
    torch.testing.assert_close(model.extract_patches(images), expected)


def test_projection_uses_known_weights_and_bias():
    model = PatchEmbedding(image_size=(2, 4), patch_size=2, in_channels=1, embed_dim=2)
    with torch.no_grad():
        model.projection.weight.copy_(torch.tensor([[1., 0., 0., 0.], [1., 1., 1., 1.]]))
        model.projection.bias.copy_(torch.tensor([-1., 2.]))

    images = torch.arange(1., 9.).reshape(1, 1, 2, 4)
    torch.testing.assert_close(model(images), torch.tensor([[[0., 16.], [2., 24.]]]))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
        ),
    ],
)
def test_gradients_reach_input_and_projection(device):
    model = PatchEmbedding(image_size=4, patch_size=2, in_channels=1, embed_dim=2).to(device)
    with torch.no_grad():
        model.projection.weight.fill_(1)
    images = torch.ones(2, 1, 4, 4, device=device, requires_grad=True)

    embeddings = model(images)
    assert embeddings.shape == (2, 4, 2)
    assert embeddings.device.type == device
    embeddings.sum().backward()

    torch.testing.assert_close(images.grad, torch.full_like(images, 2))
    weights = model.projection.weight
    bias = model.projection.bias
    torch.testing.assert_close(weights.grad, torch.full_like(weights, 8))
    torch.testing.assert_close(bias.grad, torch.full_like(bias, 8))


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"image_size": 0}, "image_size"),
        ({"image_size": (32, 0)}, "image_size"),
        ({"image_size": (32, 32, 32)}, "image_size"),
        ({"image_size": (30, 32)}, "divisible by patch_size"),
        ({"image_size": (32, 30)}, "divisible by patch_size"),
        ({"patch_size": 0}, "patch_size"),
        ({"patch_size": True}, "patch_size"),
        ({"patch_size": 64}, "divisible by patch_size"),
        ({"in_channels": -1}, "in_channels"),
        ({"embed_dim": 2.5}, "embed_dim"),
        ({"bias": "yes"}, "bias"),
    ],
)
def test_invalid_configuration(options, error):
    with pytest.raises(ValueError, match=error):
        PatchEmbedding(**options)


@pytest.mark.parametrize(
    ("shape", "error"),
    [
        ((3, 32, 32), "batched image tensor"),
        ((1, 3, 32, 32, 1), "batched image tensor"),
        ((1, 1, 32, 32), "input channels"),
        ((1, 3, 31, 32), "image size"),
        ((1, 3, 32, 28), "image size"),
    ],
)
def test_invalid_input_shapes(shape, error):
    with pytest.raises(ValueError, match=error):
        PatchEmbedding()(torch.zeros(shape))
