"""Inspect a model preset or YAML configuration and optionally run a synthetic forward pass."""

import argparse

import torch
import yaml

from src.models.factory import DEFAULT_PRESET, build_model, load_model_config


DEFAULT_FORWARD_PARAMETER_LIMIT = 100_000_000


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_PRESET, help="Preset name or path to a model YAML file.")
    parser.add_argument("--num-classes", type=int, help="Override the number of output classes.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Forward-pass device.")
    parser.add_argument(
        "--forward", action=argparse.BooleanOptionalAction, default=None,
        help="Run or skip the forward pass. Defaults to running models up to 100 million parameters.",
    )
    args = parser.parse_args(argv)

    overrides = {} if args.num_classes is None else {"num_classes": args.num_classes}
    try:
        config = load_model_config(args.model, **overrides)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    with torch.device("meta"):
        model = build_model(config)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    architecture = config.get("architecture", "vit")
    size = config["image_size"]
    height, width = (size, size) if isinstance(size, int) else size
    image_shape = (1, config["in_channels"], height, width)
    expected_shape = (1, config["num_classes"])

    run_forward = args.forward
    if run_forward is None:
        run_forward = total_parameters <= DEFAULT_FORWARD_PARAMETER_LIMIT
    if run_forward and args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Select --device cpu or use --no-forward.")

    print("Model configuration: " + args.model)
    print("Architecture: " + architecture)
    print(yaml.safe_dump(config, sort_keys=False).rstrip())
    print("Trainable parameters: " + format(trainable_parameters, ","))
    print("Total parameters: " + format(total_parameters, ","))
    print("Input image shape: " + str(image_shape))
    if architecture == "resnet18":
        backbone = model.backbone
        print("Stem kernel: " + str(backbone.conv1.kernel_size))
        print("Stem stride: " + str(backbone.conv1.stride))
        print("Stem padding: " + str(backbone.conv1.padding))
        print("Stem max pool: " + backbone.maxpool.__class__.__name__)
        stages = (backbone.layer1, backbone.layer2, backbone.layer3, backbone.layer4)
        print("Residual stage blocks: " + str([len(stage) for stage in stages]))
        print("Feature dimension: " + str(model.fc.in_features))
    else:
        num_patches = model.patch_embedding.num_patches
        attention = model.encoder.blocks[0].attention
        print("Number of patches: " + str(num_patches))
        print("Number of tokens: " + str(num_patches + int(model.cls_token is not None)))
        print("Embedding dimension: " + str(attention.embed_dim))
        print("Head dimension: " + str(attention.head_dim))
    print("Expected output shape: " + str(expected_shape))
    if run_forward:
        print("Device: " + args.device)
        with torch.device(args.device), torch.inference_mode():
            logits = build_model(config).eval()(torch.zeros(image_shape))
        actual_shape = tuple(logits.shape)
        print("Actual output shape: " + str(actual_shape))
        if actual_shape != expected_shape:
            raise RuntimeError("Model output shape did not match the configured number of classes.")
    else:
        print("Device: meta (parameter and shape inspection)")
        print("Actual output shape: forward pass skipped")


if __name__ == "__main__":
    main()
