# Experiment configurations

| Location | Use |
| --- | --- |
| [`training/defaults.yaml`](training/defaults.yaml) | Shared experiment defaults |
| [`training/vit_custom.yaml`](training/vit_custom.yaml) | ViT-Custom/4 experiment example |
| [`training/resnet18_cifar.yaml`](training/resnet18_cifar.yaml) | ResNet-18 experiment example |
| [`models/`](models/) | Phase 4 model factory presets |
| [`data.yaml`](data.yaml) | Phase 4 standalone CIFAR checks |

Copy a training example to a new YAML file and edit the fields for that experiment. `load_training_config` applies the shared defaults, then the supplied YAML file or Python mapping, then the optional `overrides` mapping. Sections merge field by field. `model.overrides` also merges field by field. Export the loaded mapping to record the exact training settings and generated run ID.

## Settings and defaults

| Section | Settings and purpose |
| --- | --- |
| `experiment` | `name: cifar_baseline` groups runs. `run_id: null` generates a unique ID for a fresh load. `output_dir: results` holds experiment outputs. |
| `model` | `preset: vit_custom` selects a file in `models/`. `overrides: {}` accepts existing constructor fields, such as a ViT patch size or pooling method. |
| `dataset` | `name: cifar10` or `cifar100` selects the dataset and class count. `root: data`, `image_size: 32`, `download: false`, and `num_workers: 0` control the existing CIFAR pipeline. |
| `training` | `mode: full` selects `epochs: 100`. Set `mode: pilot` to use `pilot_epochs: 10` for a short experiment. `batch_size: 128` sets examples per batch in either mode. |
| `optimizer` | `name: adamw` selects decoupled weight decay. The base `learning_rate: 0.0005` sets the update scale and `weight_decay: 0.05` controls weight regularization. Other accepted names are `adam` and `sgd`. |
| `scheduler` | `name: cosine` selects cosine learning-rate decay following `warmup_epochs: 5`. Set `name: constant` to keep the base learning rate after warmup. `warmup_epochs: 0` disables warmup. Warmup must be shorter than the selected epoch budget. |
| `augmentation` | See the image and batch settings below. |
| `regularization` | `label_smoothing: 0.1` softens hard targets. `stochastic_depth: 0.1` is the ViT-only drop-path probability. Zero disables the respective regularizer. Omit `stochastic_depth` from ResNet-18 files. |
| `reproducibility` | `seed: 42` identifies the run and seeds batch augmentation. `experiment_seeds: [42, 123, 2026]` is the seed list for repeated runs. `split_seed: 42` fixes the CIFAR partition across models and runs. `loader_seed: null` follows the run seed for shuffle order and image augmentation. An explicit loader seed fixes those sequences for a given worker count. |
| `checkpoint` | `directory: checkpoints` holds run checkpoints. Set `resume_path` to a previous checkpoint file. The default `null` represents a fresh run. |
| `logging` | `directory: logs` holds run logs. |
| `runtime` | `device: auto` selects CUDA when available and CPU otherwise. `cpu`, `cuda`, and `cuda:<index>` select a device explicitly. `mixed_precision: auto` enables AMP on CUDA with PyTorch autocast support. `false` disables AMP, and `true` requires CUDA autocast support. |

All six model presets work with both CIFAR datasets. The training configuration uses RGB input, the dataset's square image size, and its class count for every model. ViT image size must be divisible by patch size. Set `dataset.image_size: 224` if the experiment calls for 224 × 224 inputs. Keep image size, split seed, run seeds, batch size, and epoch budget aligned for comparisons. The standalone model presets retain their original image sizes and class counts.

Configuration validation requires positive batch size, epoch counts, and learning rate, non-negative weight decay and augmentation alpha values, and probabilities from `0` through `1`. Seeds are unsigned 32-bit integers. Invalid values and unknown fields report the relevant setting. CUDA availability and visible CUDA device indices are checked by `resolve_runtime` on the current host.

### Augmentation

| Setting | Default | Effect |
| --- | ---: | --- |
| `crop_padding` | 4 | Zero padding in pixels for the random native CIFAR crop. Zero disables cropping. |
| `horizontal_flip_probability` | 0.5 | Chance of flipping a training image. |
| `randaugment_num_ops` | 2 | Torchvision operations per image. Zero disables RandAugment. |
| `randaugment_magnitude` | 9 | Integer torchvision magnitude index from 0 through 30. |
| `random_erasing_probability` | 0.25 | Chance of erasing a region after normalization. The fill is zero in normalized coordinates. |
| `mixup_alpha` | 0.8 | Symmetric Beta parameter for Mixup. Zero disables Mixup. |
| `cutmix_alpha` | 1.0 | Symmetric Beta parameter for CutMix. Zero disables CutMix. |
| `mix_probability` | 1.0 | Chance of applying a batch augmentation when one is enabled and the batch has at least two examples. |
| `mix_switch_probability` | 0.5 | Chance of choosing CutMix when both techniques are enabled and augmentation was selected. |

`resolve_data_config` applies image-level settings to the training loader. For the batch stage, call `resolve_batch_augmentation` with the same training configuration. Normalization statistics are estimated separately for each dataset and split seed using only the selected training images. Older training YAML files receive the shared defaults when loaded. With the default crop and flip settings, setting both `randaugment_num_ops` and `random_erasing_probability` to zero reproduces the standalone image pipeline.

## Load and customize an experiment

Use Python from the repository root on Windows or in the cloned Colab checkout. The examples below configure paired CIFAR-100 pilot runs.

```python
from src.training import (
    effective_epochs, export_training_config, load_training_config,
    resolve_data_config, resolve_model_config, resolve_paths, resolve_runtime,
)

paired = {
    "dataset": {"name": "cifar100"},
    "training": {"mode": "pilot"},
    "reproducibility": {"seed": 123},
}
vit = load_training_config("configs/training/vit_custom.yaml", overrides=paired)
resnet = load_training_config("configs/training/resnet18_cifar.yaml", overrides=paired)

print(effective_epochs(vit), resolve_runtime(vit))
model_args = resolve_model_config(vit)   # Pass to src.models.factory.build_model
data_config = resolve_data_config(vit)   # Pass to src.data.dataloaders.create_dataloaders
paths = resolve_paths(vit)
paths["output_dir"].mkdir(parents=True, exist_ok=True)
export_training_config(vit, paths["output_dir"] / "training.yaml")
```

For a new full run, switch the example's override to `mode: full`. To tune one model independently, set the relevant sections in its YAML file. For a shorter pilot, set `pilot_epochs` and adjust `scheduler.warmup_epochs` together. For additional ViT variants, copy the ViT example and set `model.preset` to `vit_base`, `vit_large`, `deit_tiny`, or `deit_small`.

An experiment name and explicit run ID can use ASCII letters, digits, underscores, and hyphens and must start with a letter or digit. Use a fresh run ID for each new run. To configure a resume, reload the previous run's exported YAML and set `checkpoint.resume_path` as an override. Preserve the repository revision alongside exported YAML because model constructor settings come from the selected preset and its overrides. To archive the complete architecture settings separately, call the existing `export_model_config` with `resolve_model_config(config)`.

## Windows and Colab paths

Relative dataset and artifact paths resolve against the working directory by default. Supply `base_dir` to `resolve_data_config` and `resolve_paths` to use a different root. Absolute paths on the current host can be supplied for individual directories. Each output, checkpoint, and log directory gets an `<experiment.name>/<run_id>` suffix. A relative `checkpoint.resume_path` resolves directly against `base_dir`, so it can point to a different run. The resolution helpers calculate paths without creating directories or opening datasets or checkpoints.

In Colab, mount Drive with the [environment notebook](../notebooks/00_environment_check.ipynb). Use its `drive_root` as `base_dir` and choose the notebook's `datasets` directory for CIFAR.

```python
config = load_training_config(
    "configs/training/vit_custom.yaml",
    overrides={"dataset": {"root": "datasets"}},
)
data_config = resolve_data_config(config, base_dir=drive_root)
paths = resolve_paths(config, base_dir=drive_root)
```
