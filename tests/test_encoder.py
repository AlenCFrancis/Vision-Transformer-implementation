"""Offline tests for the ViT Transformer encoder."""

from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.models.attention import MultiHeadSelfAttention
from src.models.encoder import MLP, TransformerEncoder, TransformerEncoderBlock


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


@pytest.mark.parametrize(("hidden_dim", "expected_width"), [(None, 48), (20, 20)])
def test_mlp_shape_and_tokenwise_gelu(hidden_dim, expected_width):
    mlp = MLP(embed_dim=12, hidden_dim=hidden_dim)
    tokens = torch.randn(2, 5, 12)
    with torch.no_grad():
        hidden = mlp.fc1(tokens)
        output = mlp(tokens)
        single_token_output = mlp(tokens[0, 0])

    assert hidden.shape == (2, 5, expected_width)
    assert output.shape == tokens.shape
    torch.testing.assert_close(output, mlp.fc2(F.gelu(hidden)))
    torch.testing.assert_close(single_token_output, output[0, 0])


@pytest.mark.parametrize("shape", [(1, 1, 12), (3, 7, 12)])
def test_block_preserves_batch_and_sequence_dimensions(shape):
    block = TransformerEncoderBlock(embed_dim=12, num_heads=3)
    assert block(torch.zeros(shape)).shape == shape


def test_block_matches_pre_norm_equations():
    eps = 1e-4
    block = TransformerEncoderBlock(embed_dim=12, num_heads=3, mlp_dim=20, norm_eps=eps).double()
    tokens = torch.linspace(-3, 5, 48, dtype=torch.float64).reshape(2, 2, 12)
    with torch.no_grad():
        block.norm1.weight.fill_(0.5)
        block.norm2.bias.fill_(1.5)
        normalized_first = F.layer_norm(tokens, (12,), block.norm1.weight, block.norm1.bias, eps)
        after_attention = tokens + block.attention(normalized_first)
        normalized_second = F.layer_norm(
            after_attention, (12,), block.norm2.weight, block.norm2.bias, eps
        )
        expected = after_attention + block.mlp(normalized_second)

        torch.testing.assert_close(block(tokens), expected)

    assert block.norm1 is not block.norm2
    assert block.norm1.eps == block.norm2.eps == eps
    assert isinstance(block.attention, MultiHeadSelfAttention)


@pytest.mark.parametrize(("attention_bias", "mlp_bias"), [(0, 0), (2, 0), (0, -3), (2, -3)])
def test_block_residuals_with_controlled_weights(attention_bias, mlp_bias):
    block = TransformerEncoderBlock(embed_dim=12, num_heads=3)
    tokens = torch.arange(24, dtype=torch.float32).reshape(1, 2, 12)
    with torch.no_grad():
        for parameter in block.parameters():
            parameter.zero_()
        block.attention.projection.bias.fill_(attention_bias)
        block.mlp.fc2.bias.fill_(mlp_bias)

        torch.testing.assert_close(block(tokens), tokens + attention_bias + mlp_bias)


@pytest.mark.parametrize("depth", [1, 3])
def test_encoder_registers_independent_blocks(depth):
    encoder = TransformerEncoder(
        depth=depth, embed_dim=12, num_heads=2, mlp_dim=18, qkv_bias=False, norm_eps=1e-5
    )
    assert isinstance(encoder.blocks, nn.ModuleList)
    assert len(encoder.blocks) == depth
    parameters = []
    for block in encoder.blocks:
        parameters.extend(block.parameters())
        assert block.attention.num_heads == 2
        assert block.attention.qkv.bias is None
        assert block.mlp.fc1.out_features == 18
        assert block.norm1.eps == block.norm2.eps == 1e-5
    assert len({parameter.data_ptr() for parameter in parameters}) == len(parameters)
    assert list(encoder.parameters()) == parameters


@pytest.mark.parametrize(
    ("options", "shape", "depth", "heads", "mlp_dim", "mlp_count", "block_count", "encoder_count"),
    [
        ({}, (2, 65, 192), 6, 3, 768, 295_872, 444_864, 2_669_184),
        (
            {"depth": 12, "embed_dim": 768, "num_heads": 12, "mlp_dim": 3072},
            (1, 197, 768),
            12, 12, 3072, 4_722_432, 7_087_872, 85_054_464,
        ),
    ],
    ids=["cifar", "vit-base-16"],
)
def test_vit_shapes_and_parameter_counts(
    options, shape, depth, heads, mlp_dim, mlp_count, block_count, encoder_count
):
    encoder = TransformerEncoder(**options).eval()
    block = encoder.blocks[0]
    batch_size, sequence_length, _ = shape
    with torch.inference_mode():
        output, attention_matrices = encoder(torch.randn(shape), return_attention=True)

    assert block.attention.head_dim == 64
    assert block.mlp.fc1.out_features == mlp_dim
    assert output.shape == shape
    assert len(attention_matrices) == depth
    assert all(weights.shape == (batch_size, heads, sequence_length, sequence_length)
               for weights in attention_matrices)
    assert sum(parameter.numel() for parameter in block.mlp.parameters()) == mlp_count
    assert sum(parameter.numel() for parameter in block.parameters()) == block_count
    assert sum(parameter.numel() for parameter in encoder.parameters()) == encoder_count


def test_mlp_hidden_and_output_dropout_in_training_and_eval():
    mlp = MLP(embed_dim=2, hidden_dim=4, dropout=1.0, output_dropout=0.0)
    with torch.no_grad():
        mlp.fc1.weight.zero_()
        mlp.fc1.bias.fill_(1)
        mlp.fc2.weight.fill_(1)
        mlp.fc2.bias.fill_(1)
    tokens = torch.zeros(1, 3, 2)

    torch.testing.assert_close(mlp(tokens), torch.ones_like(tokens))
    mlp.eval()
    expected = torch.ones_like(tokens) * (1 + 4 * F.gelu(torch.tensor(1.0)))
    torch.testing.assert_close(mlp(tokens), expected)

    output_dropout = MLP(embed_dim=2, hidden_dim=4, dropout=0.0, output_dropout=1.0)
    output_dropout.load_state_dict(mlp.state_dict())
    torch.testing.assert_close(output_dropout(tokens), torch.zeros_like(tokens))
    output_dropout.eval()
    torch.testing.assert_close(output_dropout(tokens), expected)


def test_block_returns_normalized_attention_before_dropout():
    block = TransformerEncoderBlock(
        embed_dim=4, num_heads=2, attn_dropout=1.0, mlp_dropout=1.0, proj_dropout=1.0
    )
    tokens = torch.randn(2, 3, 4)
    with torch.no_grad():
        training_output, training_weights = block(tokens, return_attention=True)
        block.eval()
        eval_output, eval_weights = block(tokens, return_attention=True)
        _, expected_weights = block.attention(block.norm1(tokens), return_attention=True)

    assert block.attention.attn_dropout.p == block.attention.proj_dropout.p == 1.0
    assert block.mlp.hidden_dropout.p == block.mlp.output_dropout.p == 1.0
    assert training_weights.shape == (2, 2, 3, 3)
    torch.testing.assert_close(training_output, tokens)
    assert not torch.allclose(eval_output, training_output)
    torch.testing.assert_close(training_weights, expected_weights)
    torch.testing.assert_close(eval_weights, expected_weights)
    torch.testing.assert_close(eval_weights.sum(-1), torch.ones_like(eval_weights[..., 0]))


def test_encoder_returns_attention_in_layer_order_only_when_requested():
    encoder = TransformerEncoder(depth=3, embed_dim=12, num_heads=3)
    tokens = torch.randn(2, 5, 12)
    with torch.no_grad():
        output, attention_matrices = encoder(tokens, return_attention=True)
        assert len(attention_matrices) == len(encoder.blocks)
        expected = tokens
        for block, weights in zip(encoder.blocks, attention_matrices):
            expected, block_weights = block(expected, return_attention=True)
            assert weights.shape == (2, 3, 5, 5)
            torch.testing.assert_close(weights, block_weights)
            torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        torch.testing.assert_close(output, expected)

        attention = encoder.blocks[0].attention
        with patch.object(attention, "forward", wraps=attention.forward) as forward:
            torch.testing.assert_close(encoder(tokens), output)
        assert forward.call_count == 1
        assert len(forward.call_args.args) == 1
        assert forward.call_args.kwargs == {}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=requires_cuda)])
def test_encoder_backpropagates_to_tokens_and_all_parameters(device):
    encoder = TransformerEncoder(depth=2, embed_dim=12, num_heads=3).to(device)
    tokens = torch.randn(2, 5, 12, device=device, requires_grad=True)
    output = encoder(tokens)
    assert output.device.type == device
    output.square().mean().backward()

    gradients = [tokens.grad, *(parameter.grad for parameter in encoder.parameters())]
    for gradient in gradients:
        assert gradient is not None and torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) > 0


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.bfloat16), pytest.param("cuda", torch.float16, marks=requires_cuda)],
)
def test_mixed_precision_with_large_attention_logits(device, dtype):
    encoder = TransformerEncoder(depth=2, embed_dim=12, num_heads=3).to(device)
    with torch.no_grad():
        for block in encoder.blocks:
            block.attention.qkv.weight[:24].mul_(2048)
    tokens = torch.randn(2, 5, 12, device=device, requires_grad=True)
    with torch.autocast(device_type=device, dtype=dtype):
        output, attention_matrices = encoder(tokens, return_attention=True)
        loss = output.float().square().mean()
    loss.backward()

    assert torch.isfinite(output).all()
    for weights in attention_matrices:
        assert weights.dtype == torch.float32
        assert torch.isfinite(weights).all()
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
    gradients = [tokens.grad, *(parameter.grad for parameter in encoder.parameters())]
    assert all(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"embed_dim": True}, "embed_dim"),
        ({"hidden_dim": 0}, "hidden_dim"),
        ({"hidden_dim": 4.0}, "hidden_dim"),
        ({"dropout": -0.1}, "dropout"),
        ({"output_dropout": 1.1}, "output_dropout"),
    ],
)
def test_invalid_mlp_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        MLP(**options)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"embed_dim": 0}, "embed_dim"),
        ({"num_heads": 0}, "num_heads"),
        ({"embed_dim": 10}, "divisible"),
        ({"mlp_dim": -1}, "hidden_dim"),
        ({"qkv_bias": 1}, "qkv_bias"),
        ({"attn_dropout": -0.1}, "attn_dropout"),
        ({"mlp_dropout": float("nan")}, "dropout"),
        ({"proj_dropout": 2.0}, "proj_dropout"),
        ({"norm_eps": 0}, "norm_eps"),
        ({"norm_eps": float("inf")}, "norm_eps"),
        ({"norm_eps": True}, "norm_eps"),
    ],
)
def test_invalid_block_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        TransformerEncoderBlock(**options)


@pytest.mark.parametrize("depth", [0, -1, 2.5, True])
def test_invalid_encoder_depth(depth):
    with pytest.raises(ValueError, match="depth"):
        TransformerEncoder(depth=depth)
