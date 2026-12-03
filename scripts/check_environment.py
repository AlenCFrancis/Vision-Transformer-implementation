"""Report installed requirements and verify basic PyTorch execution."""

import importlib
from importlib.metadata import version
import platform


REQUIRED_PACKAGES = {
    "torch": "torch",
    "torchvision": "torchvision",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "scikit-learn": "sklearn",
    "tqdm": "tqdm",
    "PyYAML": "yaml",
    "pytest": "pytest",
}


def main():
    print("Python Version: " + platform.python_version())
    imported = {}
    for package_name, module_name in REQUIRED_PACKAGES.items():
        label = {"torch": "PyTorch", "torchvision": "Torchvision"}.get(
            package_name, package_name
        )
        try:
            package_version = version(package_name)
            print(label + " Version: " + package_version)
            imported[package_name] = importlib.import_module(module_name)
        except Exception as error:
            print(label + " check failed: " + str(error))

    torch = imported.get("torch")
    if torch is None:
        print("Install PyTorch to run the CUDA and tensor checks.")
        return 1

    try:
        cuda_available = torch.cuda.is_available()
        print("CUDA Available: " + str(cuda_available))
        device = torch.device("cuda" if cuda_available else "cpu")
        print("Selected Device: " + str(device))
        if cuda_available:
            gpu = torch.cuda.get_device_properties(device)
            print("GPU Name: " + gpu.name)
            print("GPU Memory (GiB): " + format(gpu.total_memory / 1024**3, ".2f"))

        matrix = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
        result = matrix @ matrix
        expected = torch.tensor([[7.0, 10.0], [15.0, 22.0]], device=device)
        if not torch.equal(result, expected):
            print("Tensor Check: matrix multiplication produced an unexpected result.")
            return 1
        print("Tensor Check: passed (" + str(result.device) + ")")
    except Exception as error:
        print("PyTorch execution failed: " + str(error))
        return 1

    all_available = len(imported) == len(REQUIRED_PACKAGES)
    print("Required Package Imports: " + ("passed" if all_available else "failed"))
    return 0 if all_available else 1


if __name__ == "__main__":
    raise SystemExit(main())
