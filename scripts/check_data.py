"""Inspect CIFAR splits, tensor shapes, and labeled sample images."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

from src.data.dataloaders import create_dataloaders, load_data_config


def save_sample_grid(images, labels, dataset, output):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    sample_count = min(len(images), 8)
    samples = dataset.stats.denormalize(images[:sample_count]).clamp(0, 1)
    figure, axes = plt.subplots(2, 4, figsize=(8, 4), layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, label in zip(axes.flat, samples, labels.tolist()):
        axis.imshow(image.permute(1, 2, 0).numpy())
        axis.set_title(dataset.classes[label])

    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=120)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--environment", choices=("local", "colab"), default="local")
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"))
    parser.add_argument("--root", type=Path, help="Override the configured dataset directory.")
    parser.add_argument(
        "--download", action="store_true", default=None, help="Download missing CIFAR files."
    )
    parser.add_argument("--output", type=Path, help="Destination PNG for validation samples.")
    args = parser.parse_args(argv)

    config = load_data_config(args.config, environment=args.environment)
    overrides = {"dataset": args.dataset, "root": args.root, "download": args.download}
    config = replace(config, **{key: value for key, value in overrides.items() if value is not None})
    loaders = create_dataloaders(config)
    classes = loaders["train"].dataset.classes

    print("Dataset: " + config.dataset.upper().replace("CIFAR", "CIFAR-"))
    print("Number of classes: " + str(len(classes)))
    for split, loader in loaders.items():
        print("\n" + split.capitalize() + " size: " + str(len(loader.dataset)))
        counts = Counter(loader.dataset.targets)
        distribution = {name: counts[index] for index, name in enumerate(classes)}
        print("Class distribution: " + str(distribution))
        images, labels = next(iter(loader))
        print("Image shape: " + str(list(images[0].shape)))
        print("Label shape: " + str(list(labels[0].shape)))
        print("Image batch shape: " + str(list(images.shape)))
        print("Label batch shape: " + str(list(labels.shape)))
        if split == "validation":
            output = args.output or Path("results") / (config.dataset + "_samples.png")
            save_sample_grid(images, labels, loader.dataset, output)
            print("Labeled validation samples: " + str(output))


if __name__ == "__main__":
    main()
