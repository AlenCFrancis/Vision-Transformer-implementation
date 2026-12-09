"""Load, validate, export, and build ViT and ResNet model configurations."""

from collections.abc import Mapping
from inspect import signature
from pathlib import Path
from typing import Any

import torch
import yaml

from .resnet import ResNet18Cifar
from .vit import VisionTransformer


DEFAULT_PRESET = "vit_custom"
PRESET_DIRECTORY = Path(__file__).resolve().parents[2] / "configs" / "models"
MODEL_TYPES = {"vit": VisionTransformer, "resnet18": ResNet18Cifar}
MODEL_SIGNATURES = {name: signature(model_type) for name, model_type in MODEL_TYPES.items()}
ModelConfigSource = str | Path | Mapping[str, Any]


def _read_model_config(source: str | Path) -> dict[str, Any]:
    path = Path(source)
    if isinstance(source, str) and path.name == source and not path.suffix:
        path = PRESET_DIRECTORY / (source + ".yaml")
        if not path.is_file():
            presets = ", ".join(sorted(preset.stem for preset in PRESET_DIRECTORY.glob("*.yaml")))
            raise ValueError("Unknown model preset " + repr(source) + ". Available presets: " + presets)

    try:
        with path.open(encoding="utf-8") as config_file:
            settings = yaml.safe_load(config_file)
    except yaml.YAMLError as error:
        raise ValueError("Invalid model configuration YAML in " + str(path)) from error
    if not isinstance(settings, dict):
        raise ValueError("Model configuration must be a mapping in " + str(path))
    return settings


def _resolve_model_config(
    source: ModelConfigSource, overrides: dict[str, Any]
) -> dict[str, Any]:
    settings = source if isinstance(source, Mapping) else _read_model_config(source)
    merged = {**settings, **overrides}
    explicit_architecture = "architecture" in merged
    architecture = merged.pop("architecture", "vit")
    if not isinstance(architecture, str) or architecture not in MODEL_TYPES:
        raise ValueError("Unknown model architecture " + repr(architecture) + ". Choose 'vit' or 'resnet18'.")
    model_signature = MODEL_SIGNATURES[architecture]
    unknown = merged.keys() - model_signature.parameters.keys()
    if unknown:
        fields = ", ".join(sorted(map(str, unknown)))
        raise ValueError("Unknown model configuration fields for " + architecture + ": " + fields)

    arguments = model_signature.bind(**merged)
    arguments.apply_defaults()
    resolved = arguments.arguments
    if architecture == "vit" and isinstance(resolved["image_size"], list):
        resolved["image_size"] = tuple(resolved["image_size"])
    if explicit_architecture:
        return {"architecture": architecture, **resolved}
    return resolved


def _build_resolved(config: dict[str, Any]) -> VisionTransformer | ResNet18Cifar:
    parameters = config.copy()
    architecture = parameters.pop("architecture", "vit")
    return MODEL_TYPES[architecture](**parameters)


def load_model_config(source: ModelConfigSource = DEFAULT_PRESET, **overrides: Any) -> dict[str, Any]:
    """Resolve a preset name, YAML path, or mapping and validate it without allocating weights."""
    config = _resolve_model_config(source, overrides)
    with torch.device("meta"):
        _build_resolved(config)
    return config


def build_model(source: ModelConfigSource = DEFAULT_PRESET, **overrides: Any) -> VisionTransformer | ResNet18Cifar:
    """Build an independently initialized model from a preset, YAML path, or mapping."""
    return _build_resolved(_resolve_model_config(source, overrides))


def export_model_config(source: ModelConfigSource, path: str | Path, **overrides: Any) -> None:
    """Save the validated model settings, including constructor defaults, as YAML."""
    config = load_model_config(source, **overrides)
    with Path(path).open("w", encoding="utf-8") as config_file:
        yaml.safe_dump(config, config_file, sort_keys=False)
