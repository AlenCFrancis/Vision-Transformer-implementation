"""Offline tests for the CIFAR-adapted torchvision ResNet-18 baseline."""

from unittest.mock import patch

import pytest
import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.models.resnet import BasicBlock

from scripts import check_model, check_sanity
from src.models.factory import build_model, export_model_config, load_model_config
from src.models.resnet import ResNet18Cifar


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def test_cifar_stem_and_torchvision_residual_stages():
    with patch("src.models.resnet.resnet18", wraps=resnet18) as constructor, torch.device("meta"):
        model = ResNet18Cifar()
    constructor.assert_called_once_with(weights=None)
    backbone = model.backbone
    stem = backbone.conv1
    assert (stem.in_channels, stem.out_channels) == (3, 64)
    assert stem.kernel_size == (3, 3)
    assert stem.stride == stem.padding == (1, 1)
    assert stem.bias is None
    assert isinstance(backbone.maxpool, nn.Identity)
    assert isinstance(backbone.bn1, nn.BatchNorm2d)
    assert isinstance(backbone.relu, nn.ReLU)
    assert isinstance(backbone.avgpool, nn.AdaptiveAvgPool2d)
    stages = (backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4)
    assert [len(stage) for stage in stages] == [2, 2, 2, 2]
    assert all(isinstance(block, BasicBlock) for stage in stages for block in stage)


@pytest.mark.parametrize(("classes", "parameters"), [(10, 11_173_962), (100, 11_220_132)])
def test_cifar_shapes_logits_and_parameter_counts(classes, parameters):
    config = load_model_config("resnet18_cifar", num_classes=classes)
    model = build_model(config).eval()
    images, labels = check_sanity.synthetic_batch(config, 1, 42, torch.device("cpu"))
    report = check_sanity.check_forward(model, images, labels, config)
    assert report["passed"]
    assert report["actual_shapes"] == {
        "input": [1, 3, 32, 32],
        "stem_conv": [1, 64, 32, 32],
        "stage_1": [1, 64, 32, 32],
        "stage_2": [1, 128, 16, 16],
        "stage_3": [1, 256, 8, 8],
        "stage_4": [1, 512, 4, 4],
        "global_average_pool": [1, 512, 1, 1],
        "image_representation": [1, 512],
        "logits": [1, classes],
    }
    assert "attention_shapes" not in report
    assert not model.backbone.conv1._forward_hooks and not model.fc._forward_pre_hooks
    assert sum(check_sanity.expected_parameter_counts(config).values()) == parameters
    assert sum(parameter.numel() for parameter in model.parameters()) == parameters
    assert sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad) == parameters
    assert "backbone.bn1.running_mean" in dict(model.named_buffers())
    assert "backbone.bn1.running_mean" not in dict(model.named_parameters())
    with torch.inference_mode():
        features = model.forward_features(images)
        assert features.shape == (1, 512)
        torch.testing.assert_close(model(images), model.fc(features))


def test_custom_channels_and_attention_arguments():
    model = build_model("resnet18_cifar", in_channels=1, num_classes=5).eval()
    images = torch.zeros(1, 1, 32, 32)
    with torch.inference_mode():
        assert model(images).shape == (1, 5)
    assert model.backbone.conv1.in_channels == 1
    for method in (model, model.forward_features):
        with pytest.raises(TypeError, match="return_attention"):
            method(images, return_attention=True)


def test_batch_norm_updates_in_training_and_is_fixed_in_eval():
    model = ResNet18Cifar()
    images = torch.randn(2, 3, 32, 32) + 1
    norm = model.backbone.bn1
    original_mean = norm.running_mean.clone()
    with torch.no_grad():
        model(images)
        training_mean = norm.running_mean.clone()
        training_var = norm.running_var.clone()
        assert norm.num_batches_tracked.item() == 1
        assert not torch.equal(training_mean, original_mean)

        model.eval()
        first = model(images)
        second = model(images)
    assert torch.equal(first, second)
    assert torch.equal(norm.running_mean, training_mean)
    assert torch.equal(norm.running_var, training_var)
    assert norm.num_batches_tracked.item() == 1


@pytest.mark.parametrize(
    ("device_name", "dtype"),
    [
        ("cpu", None),
        ("cpu", torch.bfloat16),
        pytest.param("cuda", None, marks=requires_cuda),
        pytest.param("cuda", torch.float16, marks=requires_cuda),
    ],
)
def test_finite_gradients_and_optimizer_updates(device_name, dtype):
    device = torch.device(device_name)
    if dtype is not None and (reason := check_sanity.autocast_skip_reason(device, dtype)):
        pytest.skip(reason)
    torch.manual_seed(42)
    config = load_model_config("resnet18_cifar")
    model = build_model(config).to(device)
    images, labels = check_sanity.synthetic_batch(config, 2, 42, device)
    before = model.fc.weight.detach().clone()
    report = check_sanity.check_gradients(model, images, labels, dtype, update=True)
    assert report["passed"]
    assert report["logit_dtype"] == str(dtype or torch.float32)
    assert not report["disconnected"] and not report["nonfinite_gradients"]
    assert report["updated_parameter_tensors"] > 0
    assert not torch.equal(model.fc.weight, before)
    norms = report["gradient_norms"]
    assert norms["backbone.conv1.weight"] > 0
    for number in range(1, 5):
        assert norms["backbone.layer" + str(number) + ".0.conv1.weight"] > 0


def test_factory_export_reload_and_model_inspection(tmp_path, capsys):
    output = tmp_path / "resnet.yaml"
    export_model_config("resnet18_cifar", output, num_classes=100)
    config = load_model_config(output)
    assert config == {"architecture": "resnet18", "image_size": 32, "in_channels": 3, "num_classes": 100}
    assert load_model_config("resnet18_cifar")["num_classes"] == 10
    assert "architecture" not in load_model_config("vit_custom")
    with torch.device("meta"):
        assert isinstance(build_model(output), ResNet18Cifar)
    check_model.main(["--model", str(output), "--no-forward"])
    report = capsys.readouterr().out
    assert "Architecture: resnet18" in report
    assert "Trainable parameters: 11,220,132" in report
    assert "Residual stage blocks: [2, 2, 2, 2]" in report
    assert "Feature dimension: 512" in report
    assert "Expected output shape: (1, 100)" in report
    assert "Number of tokens" not in report


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"architecture": "unknown"}, "Unknown model architecture"),
        ({"num_heads": 3}, "resnet18.*num_heads"),
        ({"return_attention": True}, "resnet18.*return_attention"),
        ({"num_classes": 0}, "num_classes"),
        ({"in_channels": True}, "in_channels"),
        ({"image_size": 0}, "image_size"),
    ],
)
def test_resnet_configuration_validation(overrides, message):
    with pytest.raises(ValueError, match=message):
        load_model_config("resnet18_cifar", **overrides)
    with pytest.raises(ValueError, match=message):
        build_model("resnet18_cifar", **overrides)
