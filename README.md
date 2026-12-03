# Vision Transformer implementation

A small-scale PyTorch reproduction of the original Vision Transformer (ViT) architecture for CIFAR-10 and CIFAR-100. The project follows Section 3.1 of the ViT paper and will adapt training methods from Section 6 of DeiT. The original large-scale pre-training results are outside the scope of this reproduction.

Planned work includes a from-scratch ViT, a ResNet-18 baseline, architectural ablations, data-efficiency experiments, attention and position-embedding analysis, and repeated runs across seeds. Phase 3 provides the project skeleton and environment checks. Model, data, training, and evaluation code are reserved for later phases.

## Stack and layout

Python, PyTorch, torchvision, NumPy, pandas, matplotlib, scikit-learn, tqdm, PyYAML, and pytest. Use VS Code for local development, GitHub for source code, Colab for GPU execution, and Google Drive for persistent experiment outputs.

| Path | Purpose |
| --- | --- |
| `configs/` | Experiment configuration files |
| `src/` | Model, data, training, evaluation, and utility packages |
| `experiments/` | Ablations, data-efficiency experiments, and visualization |
| `notebooks/` | Colab environment check |
| `scripts/`, `tests/` | Environment diagnostics and smoke tests |
| `results/`, `checkpoints/` | Local output directories ignored by Git |
| `demo/`, `report/`, `docs/` | Demo and report directories, and the research log |

## Local setup on Windows

Open this repository in VS Code and select `.venv\Scripts\python.exe` via **Python: Select Interpreter**. From a PowerShell terminal at the repository root, create the environment if needed and install the CPU build first.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/check_environment.py
.\.venv\Scripts\python.exe -m pytest -q
```

For local CUDA, choose a matching Windows build of `torch` and `torchvision` and substitute its installation command for the CPU command in a fresh virtual environment. The tests skip CUDA when unavailable. See the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

The [research log](docs/research_log.md) records the exact versions and verification results from this machine.

## GitHub and Colab

1. Review, commit, and push the Phase 3 files to GitHub when you are ready to make them available to Colab.
2. Open [`notebooks/00_environment_check.ipynb`](notebooks/00_environment_check.ipynb) from GitHub in Colab, or upload the local notebook to Colab. Select a GPU through **Runtime → Change runtime type** to check CUDA.
3. Run the cells in order. The clone cell defaults to this repository's configured GitHub URL. Set `VIT_REPOSITORY_URL` or `VIT_CHECKOUT_DIR` before the clone cell to use a different repository or checkout location. A private repository requires GitHub access from the runtime.
4. After pushing further changes, set `pull_latest = True` and rerun the pull cell in the existing Colab session. It uses `git pull --ff-only`. A fresh Colab runtime can clone again.
5. Authorize the Drive mount when prompted and run the remaining environment and storage checks. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

## Google Drive storage

The notebook uses `MyDrive/ViT_Project/` with five directories.

| Directory | Contents |
| --- | --- |
| `checkpoints/` | Model checkpoints |
| `results/` | Metrics and experiment summaries |
| `logs/` | Run logs |
| `figures/` | Plots and visualizations |
| `environment/` | Environment records |

Set `VIT_DRIVE_MOUNT` to change the Colab mount point or `VIT_DRIVE_ROOT` to change the project directory. Keep generated checkpoints and large results in Drive. Use `{model}_{dataset}_{experiment}_{seed}_{timestamp}` for related artifacts, for example `vit_cifar10_baseline_seed42_20261203`. Use UTC and include the time as `YYYYMMDDTHHMMSSZ` when running the same experiment and seed more than once on a date.

## Research references

- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, Section 3.1. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Touvron et al., *Training data-efficient image transformers & distillation through attention*, Section 6. [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)
