"""Smoke tests for the project layout and Python environment."""

import importlib
from pathlib import Path

import pytest

from scripts.check_environment import REQUIRED_PACKAGES


@pytest.mark.parametrize("module_name", REQUIRED_PACKAGES.values())
def test_required_package_imports(module_name):
    importlib.import_module(module_name)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_tensor_creation_and_matrix_multiplication(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")

    left = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    right = torch.tensor([[2.0], [3.0]], device=device)
    result = left @ right

    assert result.device.type == device
    assert result.cpu().tolist() == [[8.0], [18.0]]


def test_source_package_imports():
    modules = ("src", "src.models", "src.data", "src.training", "src.evaluation", "src.utils")
    for module_name in modules:
        importlib.import_module(module_name)


def test_required_project_directories():
    project_root = Path(__file__).resolve().parents[1]
    required_directories = (
        "configs",
        "src/models",
        "src/data",
        "src/training",
        "src/evaluation",
        "src/utils",
        "experiments/ablations",
        "experiments/data_efficiency",
        "experiments/visualization",
        "notebooks",
        "tests",
        "scripts",
        "results",
        "checkpoints",
        "demo",
        "report",
        "docs",
    )
    for directory in required_directories:
        assert (project_root / directory).is_dir(), directory
