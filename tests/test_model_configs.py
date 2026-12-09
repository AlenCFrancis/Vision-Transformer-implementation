"""Offline tests for ViT presets, the model factory, and the verification command."""

from pathlib import Path

from PIL import Image
import pytest
import torch
from torch import nn
import yaml

from scripts.check_model import main as check_model
from src.data.dataloaders import load_data_config
from src.data.transforms import ChannelStats, build_transforms
from src.models.factory import build_model, export_model_config, load_model_config
from src.models.vit import VisionTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("preset", "image_size", "patch_size", "embed_dim", "depth", "heads", "mlp_dim", "head", "count"),
    [
        ("vit_custom", 32, 4, 192, 6, 3, 768, "mlp", 2_730_634),
        ("deit_tiny", 224, 16, 192, 12, 3, 768, "linear", 5_717_416),
        ("deit_small", 224, 16, 384, 12, 6, 1536, "linear", 22_050_664),
        ("vit_base", 224, 16, 768, 12, 12, 3072, "mlp", 87_158_248),
        ("vit_large", 224, 16, 1024, 24, 16, 4096, "mlp", 305_376_232),
    ],
)
def test_preset_dimensions_and_parameter_counts_without_weight_storage(
    preset, image_size, patch_size, embed_dim, depth, heads, mlp_dim, head, count
):
    config = load_model_config(preset)
    assert config["image_size"] == image_size
    assert config["patch_size"] == patch_size
    assert config["embed_dim"] == embed_dim
    assert config["depth"] == depth
    assert config["num_heads"] == heads
    assert config["mlp_dim"] == mlp_dim
    assert config["head_type"] == head
    assert config["in_channels"] == 3
    assert config["num_classes"] == (10 if preset == "vit_custom" else 1000)
    assert config["pooling"] == "cls"
    assert config["position_embedding"] == "learnable_1d"

    with torch.device("meta"):
        model = build_model(preset)
    assert len(model.encoder.blocks) == depth
    assert model.encoder.blocks[0].attention.head_dim == 64
    assert model.encoder.blocks[0].mlp.fc1.out_features == mlp_dim
    assert isinstance(model.head, nn.Linear if head == "linear" else nn.Sequential)
    assert all(parameter.is_meta for parameter in model.parameters())
    assert sum(parameter.numel() for parameter in model.parameters()) == count


@pytest.mark.parametrize(("classes", "count"), [(10, 2_730_634), (100, 2_748_004)])
def test_default_cifar_model_build_and_class_overrides(classes, count, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert load_model_config() == load_model_config("vit_custom")
    model = build_model(num_classes=classes).eval()
    with torch.inference_mode():
        output = model(torch.zeros(1, 3, 32, 32))
    assert isinstance(model, VisionTransformer)
    assert output.shape == (1, classes)
    assert sum(parameter.numel() for parameter in model.parameters()) == count


def test_builds_are_independent_and_overrides_leave_the_source_intact():
    base = load_model_config("vit_custom", depth=1)
    first = build_model(base, num_classes=100)
    second = build_model(base)
    first_weight = first.patch_embedding.projection.weight
    second_weight = second.patch_embedding.projection.weight
    original_second_weight = second_weight.detach().clone()
    assert first_weight.data_ptr() != second_weight.data_ptr()
    with torch.no_grad():
        first_weight.fill_(1.0)
    torch.testing.assert_close(second_weight, original_second_weight)
    assert base["num_classes"] == 10
    assert load_model_config("vit_custom")["depth"] == 6
    assert first.head[-1].out_features == 100
    assert second.head[-1].out_features == 10


@pytest.mark.parametrize(
    ("patch_size", "depth", "heads", "pooling", "position_embedding", "head_type"),
    [
        (2, 4, 3, "cls", "learnable_1d", "mlp"),
        (4, 6, 6, "mean", "learnable_2d", "linear"),
        (8, 8, 12, "cls", "none", "linear"),
    ],
)
def test_ablation_overrides(patch_size, depth, heads, pooling, position_embedding, head_type):
    with torch.device("meta"):
        model = build_model(
            "vit_custom", patch_size=patch_size, depth=depth, num_heads=heads, pooling=pooling,
            position_embedding=position_embedding, head_type=head_type, head_hidden_dim=32,
        )

    num_patches = (32 // patch_size) ** 2
    assert model.patch_embedding.num_patches == num_patches
    assert len(model.encoder.blocks) == depth
    assert model.encoder.blocks[0].attention.num_heads == heads
    assert (model.cls_token is not None) == (pooling == "cls")
    if position_embedding == "learnable_1d":
        assert model.pos_embed.shape == (1, num_patches + 1, 192)
        assert model.head[0].out_features == 32
    elif position_embedding == "learnable_2d":
        assert model.row_embed.shape == model.column_embed.shape == (32 // patch_size, 96)
    else:
        assert model.pos_embed is None and model.row_embed is None and model.column_embed is None
    if head_type == "linear":
        assert isinstance(model.head, nn.Linear)


def test_explicit_yaml_and_export_round_trip(tmp_path):
    source = tmp_path / "rectangular.yml"
    source.write_text("image_size: [16, 24]\npatch_size: 8\nhead_type: linear\n", encoding="utf-8")
    config = load_model_config(str(source), num_classes=100, depth=1)
    assert config["image_size"] == (16, 24)
    assert config["embed_dim"] == 192
    assert load_model_config(source)["num_classes"] == 10

    destination = tmp_path / "resolved.yaml"
    export_model_config(config, destination, qkv_bias=False, proj_dropout=0.1)
    exported = yaml.safe_load(destination.read_text(encoding="utf-8"))
    assert exported["image_size"] == [16, 24]
    assert load_model_config(destination) == {**config, "qkv_bias": False, "proj_dropout": 0.1}
    assert config["qkv_bias"] is True
    assert config["proj_dropout"] is None
    model = build_model(destination)
    assert model.patch_embedding.num_patches == 6
    assert model.encoder.blocks[0].attention.qkv.bias is None
    assert model.encoder.blocks[0].attention.proj_dropout.p == 0.1
    with torch.inference_mode():
        assert model.eval()(torch.zeros(1, 3, 16, 24)).shape == (1, 100)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"imag_size": 32}, "Unknown model configuration fields.*imag_size"),
        ({"patch_size": 3}, "divisible by patch_size"),
        ({"num_heads": 5}, "divisible by num_heads"),
        ({"depth": 0}, "depth"),
        ({"num_classes": 0}, "num_classes"),
        ({"pooling": "max"}, "pooling"),
        ({"position_embedding": "relative"}, "position_embedding"),
        ({"embed_dim": 9, "position_embedding": "learnable_2d"}, "even embed_dim"),
        ({"head_type": "unknown"}, "head_type"),
        ({"attn_dropout": 2.0}, "attn_dropout"),
        ({"qkv_bias": "true"}, "qkv_bias"),
    ],
)
def test_invalid_overrides_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        load_model_config("vit_custom", **overrides)
    with pytest.raises(ValueError, match=message):
        build_model("vit_custom", **overrides)


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        ("", "must be a mapping"),
        ("- image_size\n- patch_size\n", "must be a mapping"),
        ("projection_bias: false\n", "Unknown model configuration fields.*projection_bias"),
        ("image_size: [32, 30]\n", "divisible by patch_size"),
        ("image_size: [\n", "Invalid model configuration YAML"),
        ("image_size: !!python/tuple [32, 32]\n", "Invalid model configuration YAML"),
    ],
)
def test_invalid_yaml_configs_are_rejected(tmp_path, contents, message):
    source = tmp_path / "bad.yaml"
    source.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_model_config(source)


def test_unknown_preset_and_missing_yaml_path(tmp_path):
    with pytest.raises(ValueError, match="Unknown model preset.*vit_custom"):
        load_model_config("missing_preset")
    with pytest.raises(FileNotFoundError):
        load_model_config(tmp_path / "missing.yaml")


def test_custom_preset_accepts_the_data_pipelines_configured_image_shape():
    data = load_data_config(PROJECT_ROOT / "configs" / "data.yaml")
    stats = ChannelStats(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0))
    _, evaluation = build_transforms(stats, data.image_size, data.loader_seed)
    image = evaluation(Image.new("RGB", (32, 32))).unsqueeze(0)
    model = build_model("vit_custom", depth=1).eval()

    assert image.shape == (1, 3, data.image_size, data.image_size)
    assert model.patch_embedding.image_size == (data.image_size, data.image_size)
    with torch.inference_mode():
        assert model(image).shape == (1, 10)


def test_check_model_reports_a_cpu_forward(capsys):
    check_model(["--model", "vit_custom", "--num-classes", "100", "--forward"])
    output = capsys.readouterr().out
    assert "Model configuration: vit_custom" in output
    assert "Trainable parameters: 2,748,004" in output
    assert "Total parameters: 2,748,004" in output
    assert "Input image shape: (1, 3, 32, 32)" in output
    assert "Number of patches: 64" in output
    assert "Number of tokens: 65" in output
    assert "Embedding dimension: 192" in output
    assert "Head dimension: 64" in output
    assert "Expected output shape: (1, 100)" in output
    assert "Actual output shape: (1, 100)" in output
    assert "Device: cpu" in output


@pytest.mark.parametrize(
    ("args", "expected_count", "classes"),
    [(["--model", "vit_large"], "305,376,232", 1000), (["--no-forward"], "2,730,634", 10)],
)
def test_check_model_skips_forward_and_uses_meta(args, expected_count, classes, capsys):
    check_model(args)
    output = capsys.readouterr().out
    assert "Total parameters: " + expected_count in output
    assert "Expected output shape: " + str((1, classes)) in output
    assert "Device: meta" in output
    assert "Actual output shape: forward pass skipped" in output
