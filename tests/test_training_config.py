"""Verify that Phase 5.1 settings feed the existing model and data APIs."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from src import training
from src.data.dataloaders import load_data_config
from src.models.factory import build_model, load_model_config
from src.models.resnet import ResNet18Cifar
from src.models.vit import VisionTransformer


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_default_training_settings():
    config = training.load_training_config()

    assert config["model"]["preset"] == "vit_custom"
    assert config["dataset"]["name"] == "cifar10"
    assert config["training"] == {"mode": "full", "epochs": 100, "pilot_epochs": 10, "batch_size": 128}
    assert config["optimizer"] == {"name": "adamw", "learning_rate": 0.0005, "weight_decay": 0.05}
    assert config["scheduler"] == {"name": "cosine", "warmup_epochs": 5}
    assert config["augmentation"] == {
        "crop_padding": 4,
        "horizontal_flip_probability": 0.5,
        "randaugment_num_ops": 2,
        "randaugment_magnitude": 9,
        "random_erasing_probability": 0.25,
        "mixup_alpha": 0.8,
        "cutmix_alpha": 1.0,
        "mix_probability": 1.0,
        "mix_switch_probability": 0.5,
    }
    assert config["regularization"] == {"label_smoothing": 0.1, "stochastic_depth": 0.1}
    assert config["reproducibility"]["seed"] == 42
    assert config["reproducibility"]["experiment_seeds"] == [42, 123, 2026]
    assert config["runtime"] == {"device": "auto", "mixed_precision": "auto"}
    assert training.load_training_config()["experiment"]["run_id"] != config["experiment"]["run_id"]


def test_file_and_programmatic_overrides_preserve_other_settings(tmp_path):
    source = tmp_path / "ablation.yaml"
    source.write_text(
        "model:\n  overrides: {patch_size: 8}\noptimizer: {learning_rate: 0.001}\n"
        "training: {batch_size: 32}\nreproducibility: {seed: 123}\n",
        encoding="utf-8",
    )
    overrides = {"model": {"overrides": {"pooling": "mean"}}, "optimizer": {"weight_decay": 0}}
    config = training.load_training_config(source, overrides=overrides)

    assert config["optimizer"] == {"name": "adamw", "learning_rate": 0.001, "weight_decay": 0}
    assert config["model"]["overrides"] == {"pooling": "mean", "patch_size": 8}
    data = training.resolve_data_config(config)
    assert (data.batch_size, data.loader_seed, data.split_seed) == (32, 123, 42)
    config["model"]["overrides"]["pooling"] = "cls"
    assert overrides["model"]["overrides"]["pooling"] == "mean"


@pytest.mark.parametrize("mode, expected", [("pilot", 10), ("full", 100)])
def test_selected_epoch_budget(mode, expected):
    config = training.load_training_config({"training": {"mode": mode}})
    assert training.effective_epochs(config) == expected


def test_custom_pilot_budget_can_use_zero_warmup():
    config = training.load_training_config({
        "training": {"mode": "pilot", "pilot_epochs": 1, "epochs": 12},
        "optimizer": {"name": "sgd"},
        "scheduler": {"name": "constant", "warmup_epochs": 0},
    })
    assert training.effective_epochs(config) == 1
    assert config["training"]["epochs"] == 12


@pytest.mark.parametrize("preset, model_type", [
    ("vit_custom", VisionTransformer), ("vit_base", VisionTransformer),
    ("vit_large", VisionTransformer), ("deit_tiny", VisionTransformer),
    ("deit_small", VisionTransformer), ("resnet18_cifar", ResNet18Cifar),
])
@pytest.mark.parametrize("dataset, classes", [("cifar10", 10), ("cifar100", 100)])
def test_all_presets_use_cifar_channels_size_and_class_count(preset, model_type, dataset, classes):
    config = training.load_training_config({"model": {"preset": preset}, "dataset": {"name": dataset}})
    args = training.resolve_model_config(config)
    with torch.device("meta"):
        model = build_model(args)

    assert isinstance(model, model_type)
    if model_type is ResNet18Cifar:
        assert model.image_size == 32
        assert model.backbone.conv1.in_channels == 3
        assert model.fc.out_features == classes
        assert "stochastic_depth" not in config["regularization"]
    else:
        assert model.patch_embedding.image_size == (32, 32)
        assert model.patch_embedding.in_channels == 3
        classifier = model.head[-1] if isinstance(model.head, torch.nn.Sequential) else model.head
        assert classifier.out_features == classes
        assert config["regularization"]["stochastic_depth"] == 0.1
    assert "stochastic_depth" not in args


def test_vit_image_size_and_stochastic_depth_can_be_overridden():
    config = training.load_training_config({
        "model": {"preset": "vit_base", "overrides": {"image_size": (224, 224)}},
        "dataset": {"image_size": 224},
        "regularization": {"stochastic_depth": 0.2},
    })
    assert training.resolve_model_config(config)["image_size"] == (224, 224)
    assert training.resolve_data_config(config).image_size == 224
    assert config["regularization"]["stochastic_depth"] == 0.2


@pytest.mark.parametrize("settings, field", [
    ({"optimizer": {"learning_rate": 0}}, "optimizer.learning_rate"),
    ({"optimizer": {"learning_rate": float("nan")}}, "optimizer.learning_rate"),
    ({"optimizer": {"weight_decay": -0.05}}, "optimizer.weight_decay"),
    ({"optimizer": {"weight_decay": float("inf")}}, "optimizer.weight_decay"),
    ({"optimizer": {"name": "other"}}, "optimizer.name"),
    ({"training": {"batch_size": True}}, "training.batch_size"),
    ({"training": {"batch_size": 0}}, "training.batch_size"),
    ({"training": {"epochs": -1}}, "training.epochs"),
    ({"training": {"pilot_epochs": 0}}, "training.pilot_epochs"),
    ({"training": {"mode": "test"}}, "training.mode"),
    ({"scheduler": {"name": "unknown"}}, "scheduler.name"),
    ({"scheduler": {"warmup_epochs": -1}}, "scheduler.warmup_epochs"),
    ({"scheduler": {"warmup_epochs": 100}}, "scheduler.warmup_epochs"),
    ({"training": {"mode": "pilot"}, "scheduler": {"warmup_epochs": 10}}, "scheduler.warmup_epochs"),
    ({"regularization": {"label_smoothing": 1.1}}, "regularization.label_smoothing"),
    ({"regularization": {"stochastic_depth": -0.1}}, "regularization.stochastic_depth"),
    ({"augmentation": {"random_erasing_probability": 1.5}}, "augmentation.random_erasing_probability"),
    ({"augmentation": {"mixup_alpha": -0.1}}, "augmentation.mixup_alpha"),
    ({"augmentation": {"cutmix_alpha": -0.1}}, "augmentation.cutmix_alpha"),
    ({"dataset": {"name": "imagenet"}}, "dataset.name"),
    ({"dataset": {"image_size": 0}}, "dataset.image_size"),
    ({"dataset": {"download": "false"}}, "dataset.download"),
    ({"dataset": {"num_workers": -1}}, "dataset.num_workers"),
    ({"dataset": {"root": ""}}, "dataset.root"),
    ({"model": {"preset": "unknown"}}, "model.preset"),
    ({"model": {"overrides": {"architecture": "resnet18"}}}, "model.overrides.architecture"),
    ({"model": {"overrides": {"num_classes": 100}}}, "model.overrides.num_classes"),
    ({"model": {"overrides": {"in_channels": 1}}}, "model.overrides.in_channels"),
    ({"model": {"overrides": {"image_size": [32, 64]}}}, "model.overrides.image_size"),
    ({"model": {"preset": "vit_base"}, "dataset": {"image_size": 30}}, "divisible by patch_size"),
    ({"model": {"preset": "resnet18_cifar", "overrides": {"num_heads": 3}}}, "num_heads"),
    ({"model": {"preset": "resnet18_cifar"}, "regularization": {"stochastic_depth": 0}}, "stochastic_depth"),
    ({"runtime": {"device": "cuda:-1"}}, "runtime.device"),
    ({"runtime": {"device": "mps"}}, "runtime.device"),
    ({"runtime": {"device": "cpu", "mixed_precision": True}}, "runtime.mixed_precision"),
    ({"runtime": {"mixed_precision": "enabled"}}, "runtime.mixed_precision"),
    ({"reproducibility": {"seed": -1}}, "reproducibility.seed"),
    ({"reproducibility": {"split_seed": 2**32}}, "reproducibility.split_seed"),
    ({"reproducibility": {"experiment_seeds": [42, 42]}}, "reproducibility.experiment_seeds"),
    ({"reproducibility": {"experiment_seeds": []}}, "reproducibility.experiment_seeds"),
    ({"experiment": {"name": "CON"}}, "experiment.name"),
    ({"experiment": {"run_id": "../relative"}}, "experiment.run_id"),
    ({"checkpoint": {"resume_path": 5}}, "checkpoint.resume_path"),
    ({"scheduler": {"warmup": 5}}, "scheduler.warmup"),
    ({"model": None}, "model"),
    ({"augmentations": {}}, "augmentations"),
])
def test_invalid_configuration_names_the_field(settings, field):
    with pytest.raises(ValueError) as error:
        training.load_training_config(settings)
    assert field in str(error.value)


@pytest.mark.parametrize("contents, message", [("[", "YAML"), ("- invalid", "mapping")])
def test_invalid_yaml_identifies_the_source(tmp_path, contents, message):
    path = tmp_path / "invalid.yaml"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError) as error:
        training.load_training_config(path)
    assert str(path) in str(error.value)
    assert message in str(error.value)


def test_runtime_auto_and_explicit_cuda_on_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert training.resolve_runtime(training.load_training_config()) == (torch.device("cpu"), False)

    cuda = training.load_training_config({"runtime": {"device": "cuda:0", "mixed_precision": False}})
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        training.resolve_runtime(cuda)

    required_amp = training.load_training_config({"runtime": {"mixed_precision": True}})
    with pytest.raises(ValueError, match="mixed_precision"):
        training.resolve_runtime(required_amp)


def test_cuda_amp_resolution_without_allocating_tensors(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.amp.autocast_mode, "is_autocast_available", lambda device: device == "cuda")

    assert training.resolve_runtime(training.load_training_config()) == (torch.device("cuda"), True)
    cuda = training.load_training_config({"runtime": {"device": "cuda:1", "mixed_precision": False}})
    assert training.resolve_runtime(cuda) == (torch.device("cuda:1"), False)
    invalid = training.load_training_config({"runtime": {"device": "cuda:2"}})
    with pytest.raises(ValueError, match="cuda:2"):
        training.resolve_runtime(invalid)

    monkeypatch.setattr(torch.amp.autocast_mode, "is_autocast_available", lambda device: False)
    assert training.resolve_runtime(training.load_training_config()) == (torch.device("cuda"), False)


@pytest.mark.parametrize("preset", ["vit_custom", "resnet18_cifar"])
def test_yaml_round_trip_preserves_resolved_settings_and_run_id(tmp_path, preset):
    example = CONFIGS / "training" / (preset + ".yaml")
    config = training.load_training_config(example, overrides={"checkpoint": {"resume_path": "prior/last.pt"}})
    destination = tmp_path / "run.yaml"
    training.export_training_config(config, destination)

    document = yaml.safe_load(destination.read_text(encoding="utf-8"))
    assert document == config == training.load_training_config(destination)
    assert config["model"]["preset"] == preset


def test_paths_use_caller_supplied_project_root_and_keep_absolute_paths(tmp_path):
    base = tmp_path / "Drive Project"
    absolute_checkpoint = tmp_path / "checkpoints by team"
    config = training.load_training_config({
        "experiment": {"name": "paired", "run_id": "seed-2026", "output_dir": "metrics"},
        "dataset": {"root": "datasets"},
        "checkpoint": {"directory": str(absolute_checkpoint), "resume_path": "old/last.pt"},
        "logging": {"directory": "run logs"},
    })
    paths = training.resolve_paths(config, base_dir=base)

    assert paths == {
        "output_dir": base / "metrics" / "paired" / "seed-2026",
        "checkpoint_dir": absolute_checkpoint / "paired" / "seed-2026",
        "logging_dir": base / "run logs" / "paired" / "seed-2026",
        "resume_path": base / "old" / "last.pt",
    }
    assert training.resolve_data_config(config, base_dir=base).root == base / "datasets"
    assert not base.exists()
    assert not absolute_checkpoint.exists()


def test_default_config_interoperates_with_existing_cifar_and_model_presets():
    config = training.load_training_config()

    legacy = load_data_config(CONFIGS / "data.yaml")
    resolved = training.resolve_data_config(config)
    assert replace(resolved, image_augmentation=legacy.image_augmentation) == legacy
    assert resolved.image_augmentation.randaugment_num_ops == 2
    assert resolved.image_augmentation.random_erasing_probability == 0.25
    assert training.resolve_model_config(config) == load_model_config("vit_custom")
    assert load_model_config("deit_tiny")["num_classes"] == 1000
    assert load_model_config("deit_tiny")["image_size"] == 224


@pytest.mark.parametrize(("field", "value"), [
    ("crop_padding", -1),
    ("horizontal_flip_probability", 1.1),
    ("randaugment_num_ops", 2.5),
    ("randaugment_magnitude", 31),
    ("mix_probability", -0.1),
    ("mix_switch_probability", True),
])
def test_invalid_augmentation_settings_report_the_field(field, value):
    with pytest.raises(ValueError, match=r"augmentation\." + field + r" must"):
        training.load_training_config({"augmentation": {field: value}})
