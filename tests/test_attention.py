"""Offline tests for the explicit multi-head self-attention module."""

from math import exp, sqrt

import pytest
import torch
from torch import nn

from src.models.attention import MultiHeadSelfAttention


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize(
    ("options", "input_shape", "qkv_shape", "attention_shape", "parameters"),
    [
        ({}, (2, 65, 192), (2, 65, 576), (2, 3, 65, 65), 148224),
        (
            {"embed_dim": 768, "num_heads": 12},
            (1, 197, 768),
            (1, 197, 2304),
            (1, 12, 197, 197),
            2362368,
        ),
    ],
    ids=["cifar", "vit-base-16"],
)
def test_vit_shapes_and_default_parameter_counts(
    options, input_shape, qkv_shape, attention_shape, parameters
):
    layer = MultiHeadSelfAttention(**options)
    tokens = torch.zeros(input_shape)
    with torch.no_grad():
        assert layer.qkv(tokens).shape == qkv_shape
        output, weights = layer(tokens, return_attention=True)

    assert layer.head_dim == 64
    assert output.shape == input_shape
    assert weights.shape == attention_shape
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
    assert sum(parameter.numel() for parameter in layer.parameters()) == parameters


@pytest.mark.parametrize("qkv_bias", [True, False])
@pytest.mark.parametrize("proj_bias", [True, False])
def test_projection_bias_options(qkv_bias, proj_bias):
    embed_dim = 24
    layer = MultiHeadSelfAttention(
        embed_dim=embed_dim, num_heads=3, qkv_bias=qkv_bias, proj_bias=proj_bias
    )
    assert (layer.qkv.bias is not None) == qkv_bias
    assert (layer.projection.bias is not None) == proj_bias
    expected = 4 * embed_dim**2 + 3 * embed_dim * qkv_bias + embed_dim * proj_bias
    assert sum(parameter.numel() for parameter in layer.parameters()) == expected


def test_known_attention_and_output():
    layer = MultiHeadSelfAttention(embed_dim=2, num_heads=1, qkv_bias=False).double()
    with torch.no_grad():
        layer.qkv.weight.copy_(torch.eye(2).repeat(3, 1))
        layer.projection.weight.copy_(torch.tensor([[1.0, 2.0], [0.0, 1.0]]))
        layer.projection.bias.copy_(torch.tensor([0.5, -0.5]))
    tokens = torch.tensor([[[1.0, 0.0], [0.0, 2.0]]], dtype=torch.float64)
    output, weights = layer(tokens, return_attention=True)

    p = 1 / (1 + exp(-1 / sqrt(2)))
    r = 1 / (1 + exp(-4 / sqrt(2)))
    expected_weights = torch.tensor([[[[p, 1 - p], [1 - r, r]]]], dtype=torch.float64)
    expected_output = torch.tensor(
        [[
            [p + 4 * (1 - p) + 0.5, 2 * (1 - p) - 0.5],
            [1 - r + 4 * r + 0.5, 2 * r - 0.5],
        ]],
        dtype=torch.float64,
    )
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(output, expected_output)


@pytest.mark.parametrize(
    ("num_heads", "batch_size", "sequence_length"),
    [(1, 1, 1), (3, 2, 7), (6, 1, 11), (12, 3, 4)],
)
def test_matches_pytorch_reference(num_heads, batch_size, sequence_length):
    embed_dim = 24
    layer = MultiHeadSelfAttention(embed_dim=embed_dim, num_heads=num_heads).double()
    reference = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True).double()
    with torch.no_grad():
        reference.in_proj_weight.copy_(layer.qkv.weight)
        reference.in_proj_bias.copy_(layer.qkv.bias)
        reference.out_proj.load_state_dict(layer.projection.state_dict())
    tokens = torch.linspace(-1.0, 1.0, batch_size * sequence_length * embed_dim, dtype=torch.float64)
    tokens = tokens.reshape(batch_size, sequence_length, embed_dim)

    output, weights = layer(tokens, return_attention=True)
    expected_output, expected_weights = reference(
        tokens, tokens, tokens, need_weights=True, average_attn_weights=False
    )
    assert output.shape == tokens.shape
    assert weights.shape == (batch_size, num_heads, sequence_length, sequence_length)
    torch.testing.assert_close(output, expected_output)
    torch.testing.assert_close(weights, expected_weights)
    torch.testing.assert_close(layer(tokens), output)


@pytest.mark.parametrize(
    ("attn_dropout", "proj_dropout", "training_value"), [(1.0, 0.0, 1.0), (0.0, 1.0, 0.0)]
)
def test_dropout_and_pre_dropout_attention(attn_dropout, proj_dropout, training_value):
    layer = MultiHeadSelfAttention(
        embed_dim=4, num_heads=2, attn_dropout=attn_dropout, proj_dropout=proj_dropout
    )
    with torch.no_grad():
        layer.qkv.weight.zero_()
        layer.qkv.bias.zero_()
        layer.qkv.bias[8:].fill_(2)
        layer.projection.weight.copy_(torch.eye(4))
        layer.projection.bias.fill_(1)
    tokens = torch.zeros(1, 4, 4)

    layer.train()
    training_output, training_weights = layer(tokens, return_attention=True)
    layer.eval()
    eval_output, eval_weights = layer(tokens, return_attention=True)

    torch.testing.assert_close(training_output, torch.full_like(tokens, training_value))
    torch.testing.assert_close(eval_output, torch.full_like(tokens, 3.0))
    torch.testing.assert_close(training_weights, eval_weights)
    torch.testing.assert_close(training_weights, torch.full_like(training_weights, 0.25))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_gradients_through_projections(device):
    layer = MultiHeadSelfAttention(embed_dim=12, num_heads=3).to(device)
    tokens = torch.randn(2, 5, 12, device=device, requires_grad=True)
    output = layer(tokens)
    assert output.device.type == device
    output.square().mean().backward()

    gradients = [tokens.grad, *(parameter.grad for parameter in layer.parameters())]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)
    assert all(torch.count_nonzero(part) > 0 for part in layer.qkv.weight.grad.chunk(3))
    assert torch.count_nonzero(layer.projection.weight.grad) > 0


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.bfloat16), pytest.param("cuda", torch.float16, marks=requires_cuda)],
)
def test_mixed_precision_forward_and_backward(device, dtype):
    layer = MultiHeadSelfAttention(embed_dim=12, num_heads=3).to(device)
    tokens = torch.randn(2, 5, 12, device=device, requires_grad=True)
    with torch.autocast(device_type=device, dtype=dtype):
        output, weights = layer(tokens, return_attention=True)
        loss = output.float().square().mean()

    assert output.dtype == dtype
    assert weights.dtype == torch.float32
    assert torch.isfinite(output).all()
    torch.testing.assert_close(weights.sum(dim=-1), torch.ones_like(weights[..., 0]))
    loss.backward()
    gradients = [tokens.grad, *(parameter.grad for parameter in layer.parameters())]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)


def test_float16_attention_keeps_large_scores_finite():
    layer = MultiHeadSelfAttention(embed_dim=2, num_heads=1, qkv_bias=False, proj_bias=False)
    with torch.no_grad():
        layer.qkv.weight.copy_(torch.eye(2).repeat(3, 1))
        layer.projection.weight.copy_(torch.eye(2))
    tokens = torch.tensor([[[600.0, 0.0], [0.0, 600.0]]])
    with torch.autocast(device_type="cpu", dtype=torch.float16):
        output, weights = layer(tokens, return_attention=True)

    torch.testing.assert_close(output, tokens.half())
    torch.testing.assert_close(weights, torch.eye(2).reshape(1, 1, 2, 2))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"embed_dim": 0}, "embed_dim"),
        ({"num_heads": 0}, "num_heads"),
        ({"num_heads": True}, "num_heads"),
        ({"embed_dim": 12, "num_heads": 5}, "divisible by num_heads"),
        ({"qkv_bias": "yes"}, "qkv_bias"),
        ({"proj_bias": 1}, "proj_bias"),
        ({"attn_dropout": -0.1}, "attn_dropout"),
        ({"proj_dropout": 1.1}, "proj_dropout"),
        ({"attn_dropout": float("nan")}, "attn_dropout"),
    ],
)
def test_invalid_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        MultiHeadSelfAttention(**options)


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((65, 192), "token tensor"),
        ((1, 1, 65, 192), "token tensor"),
        ((1, 65, 191), "embedding dimension"),
        ((1, 0, 192), "at least one token"),
    ],
)
def test_invalid_input_shapes(shape, message):
    with pytest.raises(ValueError, match=message):
        MultiHeadSelfAttention()(torch.zeros(shape))
