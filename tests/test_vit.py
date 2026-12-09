"""Offline end-to-end tests for the Vision Transformer classifier."""

from unittest.mock import patch

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.models.encoder import TransformerEncoder
from src.models.patch_embedding import PatchEmbedding
from src.models.vit import VisionTransformer


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def small_vit(**overrides):
    options = {"image_size": (8, 12), "patch_size": 4, "embed_dim": 12, "depth": 2}
    options.update(overrides)
    return VisionTransformer(**options)


@pytest.mark.parametrize(
    ("options", "classes", "expected_count"),
    [({}, 10, 2_730_634), ({"num_classes": 100}, 100, 2_748_004)],
)
def test_cifar_forward_and_parameter_counts(options, classes, expected_count):
    model = VisionTransformer(**options).eval()
    images = torch.randn(2, 3, 32, 32)
    with torch.inference_mode():
        features = model.forward_features(images)
        logits, attention = model(images, return_attention=True)

    assert isinstance(model.patch_embedding, PatchEmbedding)
    assert isinstance(model.encoder, TransformerEncoder)
    assert model.patch_embedding.num_patches == 64
    assert model.cls_token.shape == (1, 1, 192)
    assert model.pos_embed.shape == (1, 65, 192)
    assert features.shape == (2, 192)
    assert logits.shape == (2, classes)
    assert len(attention) == 6
    assert all(weights.shape == (2, 3, 65, 65) for weights in attention)
    assert sum(parameter.numel() for parameter in model.parameters()) == expected_count


def test_vit_base_16_forward_and_parameter_count():
    model = VisionTransformer(
        image_size=224, patch_size=16, num_classes=1000, embed_dim=768,
        depth=12, num_heads=12, mlp_dim=3072,
    ).eval()
    with torch.inference_mode():
        logits, attention = model(torch.zeros(1, 3, 224, 224), return_attention=True)

    assert model.patch_embedding.num_patches == 196
    assert model.pos_embed.shape == (1, 197, 768)
    assert model.encoder.blocks[0].attention.head_dim == 64
    assert model.head[0].in_features == 768
    assert logits.shape == (1, 1000)
    assert torch.isfinite(logits).all()
    assert len(attention) == 12
    assert all(weights.shape == (1, 12, 197, 197) for weights in attention)
    assert sum(parameter.numel() for parameter in model.parameters()) == 87_158_248


def test_cls_token_expands_and_1d_positions_are_added_to_every_batch_item():
    model = small_vit().eval()
    with torch.no_grad():
        model.cls_token.copy_(torch.arange(12))
        model.pos_embed.copy_(torch.arange(84).reshape(1, 7, 12))
        images = torch.randn(3, 3, 8, 12)
        patches = model.patch_embedding(images)
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as forward:
            model(images)

    (tokens,) = forward.call_args.args
    assert tokens.shape == (3, 7, 12)
    expected_cls = (model.cls_token + model.pos_embed[:, :1]).expand(3, -1, -1)
    torch.testing.assert_close(tokens[:, :1], expected_cls)
    torch.testing.assert_close(tokens[:, 1:], patches + model.pos_embed[:, 1:])


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_2d_positions_follow_patch_raster_order(pooling):
    model = small_vit(pooling=pooling, position_embedding="learnable_2d").eval()
    rows = torch.arange(12, dtype=torch.float32).reshape(2, 6)
    columns = torch.arange(18, dtype=torch.float32).reshape(3, 6) + 20
    with torch.no_grad():
        model.row_embed.copy_(rows)
        model.column_embed.copy_(columns)
        model.patch_embedding.projection.weight.zero_()
        if pooling == "cls":
            model.cls_pos_embed.fill_(-1)
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as forward:
            model(torch.zeros(1, 3, 8, 12))

    expected = [torch.cat((row, column)) for row in rows for column in columns]
    if pooling == "cls":
        expected.insert(0, torch.full((12,), -1.0))
    (tokens,) = forward.call_args.args
    torch.testing.assert_close(tokens, torch.stack(expected).unsqueeze(0))


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_pooling_precedes_final_normalization(pooling):
    model = small_vit(pooling=pooling, position_embedding="none")
    extra_token = int(pooling == "cls")
    encoded = torch.arange(12, dtype=torch.float32).repeat(2, 6 + extra_token, 1)
    encoded[:, 0] = encoded[:, 0].flip(-1) * 10
    images = torch.zeros(2, 3, 8, 12)
    with patch.object(model.encoder, "forward", return_value=encoded) as forward:
        features = model.forward_features(images)

    (tokens,) = forward.call_args.args
    torch.testing.assert_close(tokens[:, extra_token:], model.patch_embedding(images))
    pooled = encoded[:, 0] if pooling == "cls" else encoded.mean(dim=1)
    expected = F.layer_norm(pooled, (12,), eps=model.norm.eps)
    torch.testing.assert_close(features, expected)


@pytest.mark.parametrize("pooling", ["cls", "mean"])
@pytest.mark.parametrize("position_embedding", ["learnable_1d", "learnable_2d", "none"])
def test_position_parameters_and_end_to_end_gradients(pooling, position_embedding):
    model = small_vit(pooling=pooling, position_embedding=position_embedding)
    parameters = dict(model.named_parameters())
    expected = {}
    if pooling == "cls":
        expected["cls_token"] = (1, 1, 12)
    if position_embedding == "learnable_1d":
        expected["pos_embed"] = (1, 6 + int(pooling == "cls"), 12)
    elif position_embedding == "learnable_2d":
        expected.update(row_embed=(2, 6), column_embed=(3, 6))
        if pooling == "cls":
            expected["cls_pos_embed"] = (1, 1, 12)
    token_parameters = {name: value.shape for name, value in parameters.items() if "." not in name}
    assert token_parameters == expected

    images = torch.randn(2, 3, 8, 12, requires_grad=True)
    F.cross_entropy(model(images), torch.tensor([1, 7])).backward()

    for parameter in (images, *parameters.values()):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert torch.count_nonzero(parameter.grad) > 0


@pytest.mark.parametrize("head_type", ["linear", "mlp"])
def test_head_returns_raw_logits(head_type):
    options = {"head_hidden_dim": 7} if head_type == "mlp" else {}
    model = small_vit(head_type=head_type, num_classes=100, **options).eval()
    images = torch.randn(2, 3, 8, 12)
    with torch.inference_mode():
        features = model.forward_features(images)
        if head_type == "mlp":
            first, activation, last = model.head
            assert isinstance(activation, nn.Tanh)
            assert first.out_features == last.in_features == 7
            hidden = F.linear(features, first.weight, first.bias).tanh()
            expected = F.linear(hidden, last.weight, last.bias)
        else:
            assert isinstance(model.head, nn.Linear)
            expected = F.linear(features, model.head.weight, model.head.bias)
        logits = model(images)

    assert logits.shape == (2, 100)
    torch.testing.assert_close(logits, expected)


@pytest.mark.parametrize("pooling", ["cls", "mean"])
def test_attention_is_layer_ordered_and_opt_in(pooling):
    model = small_vit(pooling=pooling, position_embedding="learnable_2d").eval()
    images = torch.randn(2, 3, 8, 12)
    sequence_length = 6 + int(pooling == "cls")
    with torch.inference_mode():
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as forward:
            features, attention = model.forward_features(images, return_attention=True)
        tokens = forward.call_args.args[0]
        logits, logit_attention = model(images, return_attention=True)
        assert len(attention) == len(logit_attention) == len(model.encoder.blocks)
        for block, feature_weights, logit_weights in zip(model.encoder.blocks, attention, logit_attention):
            tokens, expected = block(tokens, return_attention=True)
            assert feature_weights.shape == (2, 3, sequence_length, sequence_length)
            torch.testing.assert_close(feature_weights, expected)
            torch.testing.assert_close(logit_weights, expected)
            torch.testing.assert_close(expected.sum(dim=-1), torch.ones_like(expected[..., 0]))
        torch.testing.assert_close(logits, model.head(features))

        attention_module = model.encoder.blocks[0].attention
        with patch.object(attention_module, "forward", wraps=attention_module.forward) as forward:
            torch.testing.assert_close(model(images), logits)
        assert len(forward.call_args.args) == 1
        assert forward.call_args.kwargs == {}


@pytest.mark.parametrize("position_embedding", ["learnable_1d", "learnable_2d"])
def test_weight_initialization(position_embedding):
    model = small_vit(position_embedding=position_embedding)
    assert torch.count_nonzero(model.cls_token) == 0
    for name, parameter in model.named_parameters():
        if "embed" in name and "." not in name:
            assert torch.count_nonzero(parameter) > 0
            assert parameter.abs().max() <= 0.04
    for module in model.modules():
        if isinstance(module, nn.Linear):
            assert torch.count_nonzero(module.weight) > 0
            assert module.weight.abs().max() <= 0.04
            assert torch.count_nonzero(module.bias) == 0
        elif isinstance(module, nn.LayerNorm):
            torch.testing.assert_close(module.weight, torch.ones_like(module.weight))
            assert torch.count_nonzero(module.bias) == 0
    first, second = model.encoder.blocks
    assert not torch.equal(first.attention.qkv.weight, second.attention.qkv.weight)


def test_dropout_and_encoder_configuration():
    model = small_vit(dropout=0.25, attn_dropout=0.1, mlp_dropout=0.2, qkv_bias=False, norm_eps=1e-4)
    block = model.encoder.blocks[0]
    assert model.embedding_dropout.p == 0.25
    assert block.attention.proj_dropout.p == 0.25
    assert block.attention.attn_dropout.p == 0.1
    assert block.attention.qkv.bias is None
    assert block.mlp.hidden_dropout.p == block.mlp.output_dropout.p == 0.2
    assert model.norm.eps == block.norm1.eps == block.norm2.eps == 1e-4


@pytest.mark.parametrize(
    ("device", "dtype"),
    [("cpu", torch.bfloat16), pytest.param("cuda", torch.float16, marks=requires_cuda)],
)
def test_mixed_precision_forward_and_backward(device, dtype):
    model = small_vit(position_embedding="learnable_2d").to(device)
    images = torch.randn(2, 3, 8, 12, device=device, requires_grad=True)
    with torch.autocast(device_type=device, dtype=dtype):
        with patch.object(model.encoder, "forward", wraps=model.encoder.forward) as forward:
            logits, attention = model(images, return_attention=True)
        loss = F.cross_entropy(logits, torch.tensor([2, 5], device=device))
    loss.backward()

    assert forward.call_args.args[0].dtype == dtype
    assert logits.dtype == dtype
    assert logits.device.type == device
    assert torch.isfinite(logits).all()
    assert all(weights.dtype == torch.float32 and torch.isfinite(weights).all() for weights in attention)
    for parameter in (images, *model.parameters()):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"pooling": "max"}, "pooling"),
        ({"position_embedding": "relative"}, "position_embedding"),
        ({"embed_dim": 9, "position_embedding": "learnable_2d"}, "even embed_dim"),
        ({"head_type": "gelu"}, "head_type"),
        ({"head_hidden_dim": 0}, "head_hidden_dim"),
        ({"num_classes": True}, "num_classes"),
        ({"dropout": float("nan")}, "dropout"),
        ({"image_size": (8, 13)}, "divisible by patch_size"),
        ({"in_channels": 0}, "in_channels"),
        ({"depth": 0}, "depth"),
        ({"num_heads": 5}, "divisible by num_heads"),
        ({"mlp_dim": -1}, "hidden_dim"),
        ({"norm_eps": 0}, "norm_eps"),
    ],
)
def test_invalid_configuration(options, message):
    with pytest.raises(ValueError, match=message):
        small_vit(**options)


def test_input_image_size_must_match_configuration():
    model = small_vit()
    with pytest.raises(ValueError, match="Expected image size"):
        model(torch.zeros(1, 3, 8, 16))
