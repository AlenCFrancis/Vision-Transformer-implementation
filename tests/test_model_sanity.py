"""Lightweight verification of the end-to-end sanity checks."""

import json

import pytest
import torch
from torch import nn

from scripts import check_sanity
from src.models.factory import build_model, load_model_config


@pytest.fixture
def config():
    return load_model_config({"image_size": 8, "embed_dim": 24, "depth": 2})


@pytest.mark.parametrize(
    ("preset", "classes", "expected"),
    [("vit_custom", 10, 2_730_634), ("vit_custom", 100, 2_748_004), ("vit_base", 1000, 87_158_248)],
)
def test_paper_parameter_arithmetic_matches_model(preset, classes, expected):
    config = load_model_config(preset, num_classes=classes)
    with torch.device("meta"):
        model = build_model(config)
    assert sum(check_sanity.expected_parameter_counts(config).values()) == expected
    assert sum(parameter.numel() for parameter in model.parameters()) == expected


@pytest.mark.parametrize("dtype", [None, torch.bfloat16], ids=["float32", "bfloat16"])
def test_finite_forward_backward_and_attention(dtype, config):
    device = torch.device("cpu")
    if dtype is not None and (reason := check_sanity.autocast_skip_reason(device, dtype)):
        pytest.skip(reason)
    torch.manual_seed(42)
    model = build_model(config)
    images, labels = check_sanity.synthetic_batch(config, 2, 42, device)
    forward = check_sanity.check_forward(model, images, labels, config, dtype)
    assert forward["passed"]
    assert forward["actual_shapes"]["patch_embeddings"] == [2, 4, 24]
    assert forward["actual_shapes"]["encoder_input"] == [2, 5, 24]
    assert forward["actual_shapes"]["encoder_output"] == [2, 5, 24]
    assert forward["actual_shapes"]["image_representation"] == [2, 24]
    assert forward["actual_shapes"]["logits"] == [2, 10]
    assert forward["attention_shapes"] == [[2, 3, 5, 5]] * 2
    assert forward["attention_row_sum_max_error"] <= 1e-6
    assert forward["deterministic_logits"]
    assert forward["logit_dtype"] == str(dtype or torch.float32)
    assert not model.encoder._forward_hooks and not model.encoder._forward_pre_hooks
    assert not model.patch_embedding._forward_hooks and not model.head._forward_pre_hooks

    head_before = model.head[-1].weight.detach().clone()
    gradients = check_sanity.check_gradients(model, images, labels, dtype, update=True)
    assert gradients["passed"]
    assert not gradients["disconnected"] and not gradients["nonfinite_gradients"]
    assert set(gradients["gradient_norms"]) == {name for name, _ in model.named_parameters()}
    assert gradients["updated_parameter_tensors"] > 0
    assert not torch.equal(model.head[-1].weight, head_before)
    for name in ("cls_token", "pos_embed", "encoder.blocks.0.attention.qkv.weight", "encoder.blocks.0.mlp.fc1.weight"):
        assert gradients["gradient_norms"][name] > 0


def test_optional_parameters_and_disconnected_trainable_parameters(config):
    config = load_model_config(config, pooling="mean", position_embedding="none", head_type="linear", qkv_bias=False)
    model = build_model(config)
    assert sum(check_sanity.expected_parameter_counts(config).values()) == sum(
        parameter.numel() for parameter in model.parameters()
    )
    model.register_parameter("unused", nn.Parameter(torch.zeros(1)))
    model.norm.bias.requires_grad_(False)
    images, labels = check_sanity.synthetic_batch(config, 2, 42, torch.device("cpu"))
    gradients = check_sanity.check_gradients(model, images, labels, update=True)
    assert not gradients["passed"]
    assert gradients["disconnected"] == ["unused"]
    assert gradients["updated_parameter_tensors"] == 0
    assert "cls_token" in gradients["absent_optional_parameters"]
    assert "pos_embed" in gradients["absent_optional_parameters"]
    assert "norm.bias" not in gradients["gradient_norms"]


def test_cli_writes_forward_only_summary_and_skips_unavailable_cuda(tmp_path, monkeypatch):
    source = tmp_path / "tiny.yaml"
    source.write_text("image_size: 8\nembed_dim: 24\ndepth: 1\n", encoding="utf-8")
    output = tmp_path / "report" / "sanity.json"
    arguments = ["--model", str(source), "--batch-size", "1", "--forward-only", "--output", str(output)]
    assert check_sanity.main([*arguments, "--device", "cpu"]) == 0
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["status"] == "passed"
    assert summary["parameter_counts"]["device"] == "cpu"
    assert summary["precision"]["float32"]["forward"]["passed"]
    assert "overfit" not in summary

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert check_sanity.main([*arguments, "--device", "cuda"]) == 0
    summary = json.loads(output.read_text(encoding="utf-8"))
    assert summary["status"] == "skipped"
    assert summary["parameter_counts"]["device"] == "meta"
    assert summary["execution_skipped"] == "CUDA unavailable"
