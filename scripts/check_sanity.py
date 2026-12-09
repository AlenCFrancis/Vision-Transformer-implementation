"""Verify model shapes, numerics, gradients, and optional fixed-batch memorization."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import nn

from scripts.check_model import DEFAULT_FORWARD_PARAMETER_LIMIT
from src.models.factory import DEFAULT_PRESET, build_model, load_model_config
from src.models.resnet import ResNet18Cifar


def expected_shapes(config, batch_size):
    size = config["image_size"]
    height, width = (size, size) if isinstance(size, int) else size
    images = [batch_size, config["in_channels"], height, width]
    logits = [batch_size, config["num_classes"]]
    if config.get("architecture") == "resnet18":
        shapes = {"input": images, "stem_conv": [batch_size, 64, height, width]}
        for index, channels in enumerate((64, 128, 256, 512), start=1):
            if index > 1:
                height, width = (height + 1) // 2, (width + 1) // 2
            shapes["stage_" + str(index)] = [batch_size, channels, height, width]
        shapes["global_average_pool"] = [batch_size, 512, 1, 1]
        shapes["image_representation"] = [batch_size, 512]
        shapes["logits"] = logits
        return shapes

    patch_size = config["patch_size"]
    patches = (height // patch_size) * (width // patch_size)
    tokens = patches + int(config["pooling"] == "cls")
    embed_dim = config["embed_dim"]
    return {
        "input": images,
        "patch_embeddings": [batch_size, patches, embed_dim],
        "encoder_input": [batch_size, tokens, embed_dim],
        "encoder_output": [batch_size, tokens, embed_dim],
        "image_representation": [batch_size, embed_dim],
        "logits": logits,
    }


def expected_parameter_counts(config):
    """Count weights and biases from dimensions independently of the model's tensors."""
    if config.get("architecture") == "resnet18":
        counts = {"stem": 3**2 * config["in_channels"] * 64 + 2 * 64}
        in_channels = 64
        for index, out_channels in enumerate((64, 128, 256, 512), start=1):
            # A stage has four 3x3 convolutions with BN and a projection on channel changes.
            count = 3**2 * (in_channels * out_channels + 3 * out_channels**2) + 8 * out_channels
            if in_channels != out_channels:
                count += in_channels * out_channels + 2 * out_channels
            counts["stage_" + str(index)] = count
            in_channels = out_channels
        counts["classifier"] = (512 + 1) * config["num_classes"]
        return counts

    shapes = expected_shapes(config, 1)
    dim = config["embed_dim"]
    mlp = config["mlp_dim"] or 4 * dim
    patch = config["patch_size"]
    classes = config["num_classes"]
    cls = dim if config["pooling"] == "cls" else 0
    positions = 0
    if config["position_embedding"] == "learnable_1d":
        positions = shapes["encoder_input"][1] * dim
    elif config["position_embedding"] == "learnable_2d":
        height, width = shapes["input"][-2:]
        positions = (height // patch + width // patch) * (dim // 2) + cls

    attention = 4 * dim**2 + dim + (3 * dim if config["qkv_bias"] else 0)
    encoder_mlp = (dim + 1) * mlp + (mlp + 1) * dim
    if config["head_type"] == "mlp":
        hidden = config["head_hidden_dim"] or dim
        head = (dim + 1) * hidden + (hidden + 1) * classes
    else:
        head = (dim + 1) * classes
    return {
        "patch_projection": (patch**2 * config["in_channels"] + 1) * dim,
        "cls": cls,
        "positions": positions,
        "encoder_attention": config["depth"] * attention,
        "encoder_mlp": config["depth"] * encoder_mlp,
        "encoder_norms": config["depth"] * 4 * dim,
        "final_norm": 2 * dim,
        "classifier": head,
    }


def synthetic_batch(config, batch_size, seed, device):
    generator = torch.Generator().manual_seed(seed)
    images = torch.randn(expected_shapes(config, batch_size)["input"], generator=generator)
    labels = torch.randperm(batch_size, generator=generator) % config["num_classes"]
    return images.to(device), labels.to(device)


def trace_forward(model, images):
    shapes = {"input": list(images.shape)}

    def capture(name, index):
        def hook(*args):
            value = args[index]
            shapes[name] = list((value[0] if isinstance(value, tuple) else value).shape)

        return hook

    is_resnet = isinstance(model, ResNet18Cifar)
    if is_resnet:
        backbone = model.backbone
        modules = {
            "stem_conv": backbone.conv1, "stage_1": backbone.layer1, "stage_2": backbone.layer2,
            "stage_3": backbone.layer3, "stage_4": backbone.layer4, "global_average_pool": backbone.avgpool,
        }
        hooks = [module.register_forward_hook(capture(name, 2)) for name, module in modules.items()]
        hooks.append(model.fc.register_forward_pre_hook(capture("image_representation", 1)))
    else:
        hooks = [
            model.patch_embedding.register_forward_hook(capture("patch_embeddings", 2)),
            model.encoder.register_forward_pre_hook(capture("encoder_input", 1)),
            model.encoder.register_forward_hook(capture("encoder_output", 2)),
            model.head.register_forward_pre_hook(capture("image_representation", 1)),
        ]
    try:
        if is_resnet:
            logits, weights = model(images), None
        else:
            logits, weights = model(images, return_attention=True)
    finally:
        for hook in hooks:
            hook.remove()
    shapes["logits"] = list(logits.shape)
    return logits, weights, shapes


def check_forward(model, images, labels, config, dtype=None):
    model.eval()
    with torch.inference_mode(), torch.autocast(images.device.type, dtype=dtype, enabled=dtype is not None):
        logits, attention, actual_shapes = trace_forward(model, images)
        repeated = model(images)
        loss = nn.CrossEntropyLoss()(logits, labels).item()

    shapes = expected_shapes(config, images.shape[0])
    checks = {
        "shapes_match": actual_shapes == shapes,
        "finite_logits_and_loss": bool(torch.isfinite(logits).all()) and math.isfinite(loss),
        "deterministic_logits": torch.equal(logits, repeated),
    }
    details = {
        "logit_dtype": str(logits.dtype),
        "loss": loss if math.isfinite(loss) else None,
        "expected_shapes": shapes,
        "actual_shapes": actual_shapes,
    }
    if attention is not None:
        tokens = shapes["encoder_input"][1]
        attention_shape = [images.shape[0], config["num_heads"], tokens, tokens]
        attention_shapes = [list(weights.shape) for weights in attention]
        errors = [(weights.sum(dim=-1) - 1).abs().max().item() for weights in attention]
        checks.update(
            attention_shapes_match=attention_shapes == [attention_shape] * config["depth"],
            attention_finite_and_nonnegative=all(
                bool(torch.isfinite(weights).all() & (weights >= 0).all()) for weights in attention
            ),
            attention_rows_normalized=bool(errors) and all(error <= 1e-6 for error in errors),
        )
        details["attention_shapes"] = attention_shapes
        details["attention_row_sum_max_error"] = max(errors) if errors and all(map(math.isfinite, errors)) else None
    return {"passed": all(checks.values()), **checks, **details}


def check_gradients(model, images, labels, dtype=None, *, update=False):
    model.train()
    model.zero_grad(set_to_none=True)
    parameters = {name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad}
    scale_loss = dtype == torch.float16 and images.device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", init_scale=1024, enabled=scale_loss)
    optimizer = torch.optim.SGD(parameters.values(), lr=0.001) if update or scale_loss else None
    with torch.autocast(images.device.type, dtype=dtype, enabled=dtype is not None):
        logits = model(images)
        loss = nn.CrossEntropyLoss()(logits, labels)
    scaler.scale(loss).backward()
    if scale_loss:
        scaler.unscale_(optimizer)

    norms = {}
    disconnected = []
    nonfinite = []
    for name, parameter in parameters.items():
        if parameter.grad is None:
            disconnected.append(name)
            continue
        norm = torch.linalg.vector_norm(parameter.grad.detach().float()).item()
        norms[name] = norm if math.isfinite(norm) else None
        if not math.isfinite(norm):
            nonfinite.append(name)

    loss_value = loss.item()
    passed = bool(torch.isfinite(logits).all()) and math.isfinite(loss_value) and not disconnected and not nonfinite
    updated = []
    if update and passed:
        before = {name: parameter.detach().clone() for name, parameter in parameters.items()}
        scaler.step(optimizer)
        updated = [name for name, parameter in parameters.items() if not torch.equal(parameter.detach(), before[name])]
    model.zero_grad(set_to_none=True)
    norm_values = [norm for norm in norms.values() if norm is not None]
    return {
        "passed": passed and (bool(updated) or not update),
        "logit_dtype": str(logits.dtype),
        "loss": loss_value if math.isfinite(loss_value) else None,
        "gradient_l2_norm": math.hypot(*norm_values) if not nonfinite else None,
        "gradient_norms": norms,
        "disconnected": disconnected,
        "nonfinite_gradients": nonfinite,
        "zero_gradient_norms": [name for name, norm in norms.items() if norm == 0],
        "absent_optional_parameters": [
            name for name in ("cls_token", "pos_embed", "row_embed", "column_embed", "cls_pos_embed")
            if hasattr(model, name) and getattr(model, name) is None
        ],
        "updated_parameter_tensors": len(updated) if update else None,
    }


def autocast_skip_reason(device, dtype):
    """Probe autocast separately so failures in the actual model remain visible."""
    try:
        layer = nn.Linear(8, 8, device=device)
        with torch.autocast(device.type, dtype=dtype):
            output = layer(torch.ones(1, 8, device=device))
        if output.dtype != dtype:
            return "Autocast did not produce " + str(dtype)
        output.float().sum().backward()
    except (RuntimeError, NotImplementedError) as error:
        return str(error)
    return None


def overfit_batch(config, batch_size, max_steps, seed, device):
    torch.manual_seed(seed)
    is_resnet = config.get("architecture") == "resnet18"
    overrides = {} if is_resnet else {"dropout": 0.0, "attn_dropout": 0.0, "mlp_dropout": 0.0, "proj_dropout": 0.0}
    model = build_model(config, **overrides).to(device)
    images, labels = synthetic_batch(config, batch_size, seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()
    history = []
    reached_target = False
    for step in range(max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        evaluation = {}
        eval_valid = eval_reached_target = True
        if is_resnet:
            # Evaluate the running statistics from completed updates before the next training forward.
            model.eval()
            with torch.inference_mode():
                eval_logits = model(images)
                eval_loss = criterion(eval_logits, labels).item()
                eval_accuracy = (eval_logits.argmax(dim=1) == labels).float().mean().item()
            eval_valid = math.isfinite(eval_loss) and bool(torch.isfinite(eval_logits).all())
            eval_reached_target = eval_valid and eval_accuracy == 1.0 and eval_loss < 0.1
            evaluation = {"eval_loss": eval_loss if eval_valid else None, "eval_accuracy": eval_accuracy}
            model.train()
        logits = model(images)
        loss = criterion(logits, labels)
        value = loss.item()
        accuracy = (logits.argmax(dim=1) == labels).float().mean().item()
        finite = math.isfinite(value) and bool(torch.isfinite(logits).all())
        history.append({"step": step, "loss": value if finite else None, "accuracy": accuracy, **evaluation})
        reached_target = finite and accuracy == 1.0 and value < 0.1 and eval_reached_target
        if reached_target or not finite or not eval_valid or step == max_steps:
            break
        loss.backward()
        optimizer.step()

    summary = {
        "passed": reached_target,
        "seed": seed,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "target_accuracy": 1.0,
        "target_loss_below": 0.1,
        "initial_loss": history[0]["loss"],
        "final_loss": history[-1]["loss"],
        "final_accuracy": history[-1]["accuracy"],
        "optimization_steps": history[-1]["step"],
    }
    if is_resnet:
        summary.update(initial_eval_loss=history[0]["eval_loss"], final_eval_loss=history[-1]["eval_loss"],
                       final_eval_accuracy=history[-1]["eval_accuracy"])
    return summary, history


def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_PRESET, help="Preset or YAML configuration path.")
    parser.add_argument("--num-classes", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--overfit", action="store_true", help="Run the separate fixed-batch diagnostic.")
    parser.add_argument("--forward-only", action="store_true", help="Check float32 inference only.")
    parser.add_argument("--output", type=Path, help="JSON summary path.")
    parser.add_argument("--history-output", type=Path, help="JSON overfit loss history path.")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.max_steps < 1:
        parser.error("--batch-size and --max-steps must be positive.")
    if args.overfit and args.forward_only:
        parser.error("--overfit requires gradient checks. Omit --forward-only.")
    overrides = {} if args.num_classes is None else {"num_classes": args.num_classes}
    try:
        config = load_model_config(args.model, **overrides)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    cuda_available = torch.cuda.is_available()
    selected_device = ("cuda" if cuda_available else "cpu") if args.device == "auto" else args.device
    device = torch.device(selected_device)
    output = args.output or Path("results") / (Path(args.model).stem + "_sanity_" + device.type + ".json")
    history_output = args.history_output or output.with_name(output.stem + "_history.json")
    if args.overfit and history_output.resolve() == output.resolve():
        parser.error("Use distinct paths for the summary and overfit history.")

    breakdown = expected_parameter_counts(config)
    with torch.device("meta"):
        metadata = build_model(config)
    actual_count = sum(parameter.numel() for parameter in metadata.parameters())
    trainable_count = sum(parameter.numel() for parameter in metadata.parameters() if parameter.requires_grad)
    count_device = "meta"
    expected_count = sum(breakdown.values())
    result = {
        "model": args.model,
        "config": config,
        "device": device.type,
        "cuda_available": cuda_available,
        "cpu_threads": torch.get_num_threads(),
        "seed": args.seed,
        "batch_size": args.batch_size,
        "precision": {},
    }
    passed = True
    if device.type == "cuda" and not cuda_available:
        result["execution_skipped"] = "CUDA unavailable"
    elif actual_count > DEFAULT_FORWARD_PARAMETER_LIMIT:
        result["execution_skipped"] = "Model exceeds the existing 100-million-parameter verification limit"
    else:
        torch.manual_seed(args.seed)
        model = build_model(config).to(device)
        actual_count = sum(parameter.numel() for parameter in model.parameters())
        trainable_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        count_device = device.type
        images, labels = synthetic_batch(config, args.batch_size, args.seed, device)
        precision = result["precision"]
        precision["float32"] = {"forward": check_forward(model, images, labels, config)}
        passed &= precision["float32"]["forward"]["passed"]
        if not args.forward_only:
            gradients = check_gradients(model, images, labels, update=True)
            precision["float32"]["gradients"] = gradients
            passed &= gradients["passed"]
            dtype = torch.bfloat16 if device.type == "cpu" else torch.float16
            name = str(dtype).removeprefix("torch.")
            reason = autocast_skip_reason(device, dtype)
            if reason is not None:
                precision[name] = {"skipped": reason}
            else:
                forward = check_forward(model, images, labels, config, dtype)
                gradients = check_gradients(model, images, labels, dtype)
                precision[name] = {"forward": forward, "gradients": gradients}
                passed &= forward["passed"] and gradients["passed"]
        del model
        if args.overfit:
            overfit, history = overfit_batch(config, args.batch_size, args.max_steps, args.seed, device)
            write_json(history_output, history)
            result["overfit"] = {**overfit, "history_path": str(history_output)}
            passed &= overfit["passed"]

    result["parameter_counts"] = {
        "expected_by_component": breakdown,
        "expected": expected_count,
        "actual": actual_count,
        "trainable": trainable_count,
        "device": count_device,
        "match": actual_count == expected_count,
    }
    passed &= result["parameter_counts"]["match"]
    result["status"] = "failed" if not passed else ("skipped" if "execution_skipped" in result else "passed")
    write_json(output, result)
    print("Sanity checks: " + result["status"] + " (" + device.type + ")")
    if "execution_skipped" in result:
        print("Execution skipped: " + result["execution_skipped"])
    print("Expected / actual parameters: " + str(expected_count) + " / " + str(actual_count))
    print("Trainable parameters: " + str(trainable_count))
    for precision_name, checks in result["precision"].items():
        status = "skipped: " + checks["skipped"] if "skipped" in checks else "loss " + str(checks["forward"]["loss"])
        print(precision_name + ": " + status)
        if "gradients" in checks:
            gradients = checks["gradients"]
            print("  Gradient L2 norm: " + str(gradients["gradient_l2_norm"]) +
                  ", disconnected: " + str(gradients["disconnected"]))
    if "overfit" in result:
        print("Overfit loss: " + str(overfit["initial_loss"]) + " -> " + str(overfit["final_loss"]) +
              ", accuracy: " + str(overfit["final_accuracy"]) + ", steps: " + str(overfit["optimization_steps"]))
        if "final_eval_loss" in overfit:
            print("Overfit eval loss: " + str(overfit["initial_eval_loss"]) + " -> " + str(overfit["final_eval_loss"]) +
                  ", accuracy: " + str(overfit["final_eval_accuracy"]))
        print("Loss history: " + str(history_output))
    print("Summary: " + str(output))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
