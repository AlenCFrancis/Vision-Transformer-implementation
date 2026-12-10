"""Load and validate YAML settings for one CIFAR training experiment."""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
import re
from sys import float_info
from typing import Any
from uuid import uuid4

import torch
import yaml

from src.data.batch_augmentation import BatchAugmenter
from src.data.dataloaders import DataConfig
from src.data.transforms import ImageAugmentationConfig
from src.models.factory import load_model_config


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "training" / "defaults.yaml"
CIFAR_CLASSES = {"cifar10": 10, "cifar100": 100}
WINDOWS_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)
}
TrainingSettings = dict[str, dict[str, Any]]
TrainingConfigSource = str | Path | Mapping[str, Any]


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as file:
            settings = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid training configuration YAML in {path}: {error}") from error
    if not isinstance(settings, dict):
        raise ValueError(f"Training configuration in {path} must be a mapping.")
    return settings


def _merge_settings(config: TrainingSettings, updates: Mapping[str, Any]) -> None:
    """Merge sections and model overrides while catching misspelled fields."""
    if not isinstance(updates, Mapping):
        raise ValueError("Training configuration overrides must be a mapping.")
    for section, fields in updates.items():
        if section not in config:
            raise ValueError(f"Unknown training configuration section {section!r}.")
        if not isinstance(fields, Mapping):
            raise ValueError(f"{section} must be a mapping.")
        for field, value in fields.items():
            if field not in config[section]:
                raise ValueError(f"Unknown training configuration field {section}.{field}.")
            if (section, field) == ("model", "overrides"):
                if not isinstance(value, Mapping):
                    raise ValueError("model.overrides must be a mapping of model constructor fields.")
                config[section][field].update(deepcopy(dict(value)))
            else:
                config[section][field] = deepcopy(value)


def _choice(field: str, value: Any, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ValueError(f"{field} must be one of {', '.join(choices)}. Got {value!r}.")


def _integer(field: str, value: Any, *, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer greater than or equal to {minimum}. Got {value!r}.")


def _number(field: str, value: Any, *, positive: bool = False, probability: bool = False) -> None:
    if probability:
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"{field} must be a probability between 0 and 1. Got {value!r}.")
        return
    if type(value) not in (int, float) or not 0 <= value <= float_info.max or (positive and value == 0):
        bounds = "positive" if positive else "non-negative"
        raise ValueError(f"{field} must be a finite {bounds} number. Got {value!r}.")


def _seed(field: str, value: Any) -> None:
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"{field} must be an integer from 0 to {2**32 - 1}. Got {value!r}.")


def _path_string(field: str, value: Any) -> None:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{field} must be a non-empty path string without null characters.")


def _path_component(field: str, value: Any) -> None:
    if (
        not isinstance(value, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value) is None
        or value.upper() in WINDOWS_RESERVED_NAMES
    ):
        raise ValueError(f"{field} must be a portable name using letters, digits, underscores or hyphens.")


def effective_epochs(config: TrainingSettings) -> int:
    """Return the epoch budget for the selected training mode."""
    settings = config["training"]
    return settings["pilot_epochs"] if settings["mode"] == "pilot" else settings["epochs"]


def _validate_settings(config: TrainingSettings) -> None:
    experiment = config["experiment"]
    _path_component("experiment.name", experiment["name"])
    if experiment["run_id"] is not None:
        _path_component("experiment.run_id", experiment["run_id"])
    _path_string("experiment.output_dir", experiment["output_dir"])
    for section in ("checkpoint", "logging"):
        _path_string(section + ".directory", config[section]["directory"])
    if config["checkpoint"]["resume_path"] is not None:
        _path_string("checkpoint.resume_path", config["checkpoint"]["resume_path"])

    dataset = config["dataset"]
    _choice("dataset.name", dataset["name"], tuple(CIFAR_CLASSES))
    _path_string("dataset.root", dataset["root"])
    if type(dataset["download"]) is not bool:
        raise ValueError("dataset.download must be a boolean.")
    _integer("dataset.image_size", dataset["image_size"], minimum=1)
    _integer("dataset.num_workers", dataset["num_workers"], minimum=0)

    training = config["training"]
    _choice("training.mode", training["mode"], ("full", "pilot"))
    for field in ("batch_size", "epochs", "pilot_epochs"):
        _integer("training." + field, training[field], minimum=1)

    optimizer = config["optimizer"]
    _choice("optimizer.name", optimizer["name"], ("adamw", "adam", "sgd"))
    _number("optimizer.learning_rate", optimizer["learning_rate"], positive=True)
    _number("optimizer.weight_decay", optimizer["weight_decay"])
    scheduler = config["scheduler"]
    _choice("scheduler.name", scheduler["name"], ("cosine", "constant"))
    _integer("scheduler.warmup_epochs", scheduler["warmup_epochs"], minimum=0)
    epochs = effective_epochs(config)
    if scheduler["warmup_epochs"] >= epochs:
        raise ValueError(f"scheduler.warmup_epochs must be smaller than the {training['mode']} epoch budget ({epochs}).")

    augmentation = config["augmentation"]
    for field in ("crop_padding", "randaugment_num_ops", "randaugment_magnitude"):
        _integer("augmentation." + field, augmentation[field], minimum=0)
    if augmentation["randaugment_magnitude"] > 30:
        raise ValueError("augmentation.randaugment_magnitude must be between 0 and 30.")
    for field in ("mixup_alpha", "cutmix_alpha"):
        _number("augmentation." + field, augmentation[field])
    for field in (
        "horizontal_flip_probability", "random_erasing_probability",
        "mix_probability", "mix_switch_probability",
    ):
        _number("augmentation." + field, augmentation[field], probability=True)
    for field, value in config["regularization"].items():
        _number("regularization." + field, value, probability=True)

    reproducibility = config["reproducibility"]
    _seed("reproducibility.seed", reproducibility["seed"])
    _seed("reproducibility.split_seed", reproducibility["split_seed"])
    if reproducibility["loader_seed"] is not None:
        _seed("reproducibility.loader_seed", reproducibility["loader_seed"])
    seeds = reproducibility["experiment_seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("reproducibility.experiment_seeds must be a non-empty list of seeds.")
    for index, seed in enumerate(seeds):
        _seed(f"reproducibility.experiment_seeds[{index}]", seed)
    if len(seeds) != len(set(seeds)):
        raise ValueError("reproducibility.experiment_seeds must contain distinct seeds.")

    device = config["runtime"]["device"]
    precision = config["runtime"]["mixed_precision"]
    if not isinstance(device, str) or re.fullmatch(r"auto|cpu|cuda(?::(?:0|[1-9][0-9]*))?", device) is None:
        raise ValueError("runtime.device must be 'auto', 'cpu', 'cuda', or 'cuda:<non-negative device index>'.")
    if type(precision) is not bool and precision != "auto":
        raise ValueError("runtime.mixed_precision must be 'auto', true, or false.")
    if device == "cpu" and precision is True:
        raise ValueError("runtime.mixed_precision requires CUDA when set to true.")


def resolve_model_config(config: TrainingSettings) -> dict[str, Any]:
    """Return validated constructor arguments accepted by the existing model factory."""
    preset = config["model"]["preset"]
    if not isinstance(preset, str) or re.fullmatch(r"[a-z0-9][a-z0-9_-]*", preset) is None:
        raise ValueError("model.preset must be a preset name from configs/models.")
    overrides = config["model"]["overrides"]
    if "architecture" in overrides:
        raise ValueError("model.overrides.architecture is fixed by model.preset.")
    image_size = config["dataset"]["image_size"]
    expected = {"image_size": image_size, "in_channels": 3, "num_classes": CIFAR_CLASSES[config["dataset"]["name"]]}
    try:
        model = load_model_config(preset, **{**expected, **overrides})
    except (ValueError, TypeError) as error:
        raise ValueError(f"Invalid model.preset or model.overrides for {preset!r}: {error}") from error
    for field, value in expected.items():
        actual = model[field]
        if actual != value and not (field == "image_size" and actual == (value, value)):
            raise ValueError(f"model.overrides.{field} must match the CIFAR configuration ({value}). Got {actual!r}.")
    return model


def load_training_config(
    source: TrainingConfigSource | None = None, *, overrides: Mapping[str, Any] | None = None
) -> TrainingSettings:
    """Load the shared defaults, then apply a YAML file or mapping and optional overrides."""
    config = _read_yaml(DEFAULT_CONFIG_PATH)
    if source is None:
        settings = {}
    elif isinstance(source, Mapping):
        settings = source
    else:
        settings = _read_yaml(Path(source))
    _merge_settings(config, settings)
    if overrides is not None:
        _merge_settings(config, overrides)
    _validate_settings(config)
    model = resolve_model_config(config)
    if model.get("architecture") == "resnet18":
        if any("stochastic_depth" in layer.get("regularization", {}) for layer in (settings, overrides or {})):
            raise ValueError("regularization.stochastic_depth is only supported by ViT presets.")
        config["regularization"].pop("stochastic_depth")
    model_overrides = config["model"]["overrides"]
    if isinstance(model_overrides.get("image_size"), tuple):
        model_overrides["image_size"] = list(model_overrides["image_size"])
    if config["experiment"]["run_id"] is None:
        config["experiment"]["run_id"] = (
            f"{config['model']['preset']}_{config['dataset']['name']}_"
            f"seed{config['reproducibility']['seed']}_{uuid4().hex}"
        )
    return config


def export_training_config(source: TrainingConfigSource, path: str | Path) -> None:
    """Save a validated experiment configuration and its run identifier as YAML."""
    config = load_training_config(source)
    with Path(path).open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False)


def resolve_data_config(config: TrainingSettings, *, base_dir: str | Path = ".") -> DataConfig:
    """Adapt validated experiment settings to the existing DataLoader interface."""
    dataset = config["dataset"]
    augmentation = config["augmentation"]
    reproducibility = config["reproducibility"]
    loader_seed = reproducibility["loader_seed"]
    return DataConfig(
        dataset=dataset["name"],
        root=Path(base_dir).expanduser() / Path(dataset["root"]).expanduser(),
        download=dataset["download"],
        split_seed=reproducibility["split_seed"],
        loader_seed=reproducibility["seed"] if loader_seed is None else loader_seed,
        image_size=dataset["image_size"],
        batch_size=config["training"]["batch_size"],
        num_workers=dataset["num_workers"],
        image_augmentation=ImageAugmentationConfig(
            crop_padding=augmentation["crop_padding"],
            horizontal_flip_probability=augmentation["horizontal_flip_probability"],
            randaugment_num_ops=augmentation["randaugment_num_ops"],
            randaugment_magnitude=augmentation["randaugment_magnitude"],
            random_erasing_probability=augmentation["random_erasing_probability"],
        ),
    )


def resolve_batch_augmentation(config: TrainingSettings) -> BatchAugmenter:
    """Create a batch augmenter with its own experiment-seeded random stream."""
    settings = config["augmentation"]
    return BatchAugmenter(
        num_classes=CIFAR_CLASSES[config["dataset"]["name"]],
        mixup_alpha=settings["mixup_alpha"],
        cutmix_alpha=settings["cutmix_alpha"],
        probability=settings["mix_probability"],
        switch_probability=settings["mix_switch_probability"],
        seed=config["reproducibility"]["seed"],
    )


def resolve_paths(config: TrainingSettings, *, base_dir: str | Path = ".") -> dict[str, Path | None]:
    """Resolve run directories and the optional resume path without touching the filesystem."""
    base = Path(base_dir).expanduser()
    experiment = config["experiment"]
    run = Path(experiment["name"]) / experiment["run_id"]
    resume = config["checkpoint"]["resume_path"]
    return {
        "output_dir": base / Path(experiment["output_dir"]).expanduser() / run,
        "checkpoint_dir": base / Path(config["checkpoint"]["directory"]).expanduser() / run,
        "logging_dir": base / Path(config["logging"]["directory"]).expanduser() / run,
        "resume_path": None if resume is None else base / Path(resume).expanduser(),
    }


def resolve_runtime(config: TrainingSettings) -> tuple[torch.device, bool]:
    """Return the device and CUDA AMP flag for the current host."""
    device = config["runtime"]["device"]
    precision = config["runtime"]["mixed_precision"]
    cuda_available = device != "cpu" and torch.cuda.is_available()
    if device == "auto":
        device = "cuda" if cuda_available else "cpu"
    if device.startswith("cuda"):
        if not cuda_available:
            raise ValueError(f"runtime.device requests {device!r}, but CUDA is unavailable.")
        _, _, index = device.partition(":")
        if index and int(index) >= torch.cuda.device_count():
            raise ValueError(f"runtime.device {device!r} is outside the visible CUDA device range.")
    amp_available = device.startswith("cuda") and torch.amp.autocast_mode.is_autocast_available("cuda")
    if precision is True and not amp_available:
        raise ValueError("runtime.mixed_precision requires a CUDA device with autocast support.")
    return torch.device(device), precision is not False and amp_available
