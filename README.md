# Vision Transformer implementation

A small-scale PyTorch reproduction of the original Vision Transformer (ViT) architecture for CIFAR-10 and CIFAR-100. The project follows Section 3.1 of the ViT paper and will adapt training methods from Section 6 of DeiT. The original large-scale pre-training results are outside the scope of this reproduction.

Planned work includes a from-scratch ViT, a ResNet-18 baseline, architectural ablations, data-efficiency experiments, attention and position-embedding analysis, and repeated runs across seeds. The current implementation includes project setup, the CIFAR data pipeline, ViT patch embedding, and multi-head self-attention.

## Stack and layout

Python, PyTorch, torchvision, NumPy, pandas, matplotlib, scikit-learn, tqdm, PyYAML, and pytest. Use VS Code for local development, GitHub for source code, Colab for GPU execution, and Google Drive for persistent experiment outputs.

| Path | Purpose |
| --- | --- |
| `configs/` | Experiment configuration files |
| `src/` | Model, data, training, evaluation, and utility packages |
| `experiments/` | Ablations, data-efficiency experiments, and visualization |
| `notebooks/` | Colab environment check |
| `scripts/`, `tests/` | Environment and data checks, plus offline tests |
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

## CIFAR data pipeline

CIFAR-10 and CIFAR-100 each use a stratified 45,000-image training split and a 5,000-image validation split drawn from the original training set. The original 10,000-image test set is preserved. Use the same `split_seed` (default 42) for both models and across model training seeds. The separate `loader_seed` controls training order and augmentation. Reproduce those sequences with the same loader settings, including the worker count. [CIFAR dataset reference](https://www.cs.toronto.edu/~kriz/cifar.html)

Images are RGB at 32 × 32 by default. Training uses a random crop with four pixels of padding and a random horizontal flip. Validation and test use deterministic preprocessing. All splits use channel means and standard deviations calculated from the selected training images. Setting `image_size` resizes images after cropping and flipping where applicable. Mixup, CutMix, RandAugment, and Random Erasing are reserved for Phase 5.

Edit [`configs/data.yaml`](configs/data.yaml) to select the dataset, roots, seeds, image size, batch size, or worker count. The defaults are 128 images per batch and zero workers. Only training batches shuffle. The loaders enable pinned memory when CUDA is available.

From Python, call `load_data_config` and `create_dataloaders` from `src.data.dataloaders`. The loaders are returned under the keys `train`, `validation`, and `test`.

From the repository root in Windows PowerShell, run the offline tests or verify CIFAR files you already have under `data/`. The verification command prints split sizes, class counts, and tensor shapes, and saves a grid of denormalized validation images with class labels under `results/`.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_data.py
.\.venv\Scripts\python.exe -m scripts.check_data --dataset cifar10
```

Use `--root` to choose a different dataset directory. Downloads are opt-in through `--download` or the YAML configuration.

## ViT patch embedding

`PatchEmbedding` maps an image batch of shape `(B, C, H, W)` to `(B, N, D)`. With non-overlapping square patches of side $P$, the patch count is $N = (H/P)(W/P)$ and each flattened patch has $P^2C$ entries. The trainable matrix $E$ has shape $(P^2C) \times D$. The module applies the same projection $x_p E$ to every patch, with an optional bias of length $D$. This implements the patch projection term in Equation 1. [ViT, Section 3.1](https://arxiv.org/html/2010.11929#S3.SS1)

Two `Tensor.unfold` calls extract patches. The module visits patch rows top to bottom and columns left to right, then flattens each patch in pixel row, pixel column, channel order. `nn.Linear` stores the projection weights in shape `(D, P²C)`. The module exposes `num_patches`, `patch_dim`, and `extract_patches(images)`. Set `image_size` to an integer for square images or an `(H, W)` tuple for rectangular images. Both dimensions must be divisible by `patch_size`.

| Configuration | Input | Flattened patches | Embeddings | Parameters with bias | Parameters without bias |
| --- | --- | --- | --- | ---: | ---: |
| CIFAR defaults, patch size 4 | `(B, 3, 32, 32)` | `(B, 64, 48)` | `(B, 64, 192)` | 9,408 | 9,216 |
| ViT-Base/16, patch size 16 | `(B, 3, 224, 224)` | `(B, 196, 768)` | `(B, 196, 768)` | 590,592 | 589,824 |

Run the patch embedding tests with synthetic tensors from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_patch_embedding.py
```

The Windows CPU run reported 27 passed and 1 skipped. The skipped case requires CUDA.

## ViT multi-head self-attention

`MultiHeadSelfAttention` accepts tokens of shape `(B, N, D)` for any positive sequence length $N$. A single linear layer projects the tokens to `(B, N, 3D)` and splits them into queries, keys, and values with $h$ heads of width $d_h = D/h$. It computes $A = \mathrm{softmax}(QK^\top / \sqrt{d_h})$ across the key tokens, then computes $AV$ for each head. Concatenation restores the width $D$ before the final linear projection. This follows Equations 5–8. [ViT, Appendix A](https://arxiv.org/html/2010.11929v2#A1)

| Operation | CIFAR, 3 heads | ViT-Base/16, 12 heads |
| --- | --- | --- |
| Input, concatenated heads, and projected output | `(B, 65, 192)` | `(B, 197, 768)` |
| Combined QKV | `(B, 65, 576)` | `(B, 197, 2304)` |
| Individual Q, K, V and head outputs | `(B, 3, 65, 64)` | `(B, 12, 197, 64)` |
| Scores and attention weights | `(B, 3, 65, 65)` | `(B, 12, 197, 197)` |

The QKV and output projections contain $4D^2$ weights in total. The optional QKV and output biases add $3D$ and $D$ parameters, respectively.

| Configuration | Weights only | Parameters with both biases |
| --- | ---: | ---: |
| CIFAR | 147,456 | 148,224 |
| ViT-Base/16 | 2,359,296 | 2,362,368 |

By default, the layer returns only the projected output. Pass `return_attention=True` to get one normalized attention matrix per head, before attention dropout. When Q and K are float16 or bfloat16, logits and softmax are computed in float32. The returned weights keep that precision, and the value aggregation uses the value tensor's dtype.

```python
import torch
from src.models.attention import MultiHeadSelfAttention

layer = MultiHeadSelfAttention()
tokens = torch.randn(2, 65, 192)
output, weights = layer(tokens, return_attention=True)
```

Run the attention tests with synthetic tensors from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_attention.py
```

The Windows CPU run reported 29 passed and 2 skipped. The skips cover CUDA forward and backward execution in standard and mixed precision.

## GitHub and Colab

1. Review, commit, and push the project changes you want to use in Colab to GitHub.
2. Open [`notebooks/00_environment_check.ipynb`](notebooks/00_environment_check.ipynb) from GitHub in Colab, or upload the local notebook to Colab. Select a GPU through **Runtime → Change runtime type** to check CUDA.
3. Run the cells in order. The clone cell defaults to this repository's configured GitHub URL. Set `VIT_REPOSITORY_URL` or `VIT_CHECKOUT_DIR` before the clone cell to use a different repository or checkout location. A private repository requires GitHub access from the runtime.
4. After pushing further changes, set `pull_latest = True` and rerun the pull cell in the existing Colab session. It uses `git pull --ff-only`. A fresh Colab runtime can clone again.
5. Authorize the Drive mount when prompted and run the remaining environment and storage checks. See the [Colab FAQ](https://research.google.com/colaboratory/faq.html).

After syncing the Phase 4.1 changes and mounting Drive, run these commands from the cloned repository in Colab. The downloads use `/content/drive/MyDrive/ViT_Project/datasets/` and reuse existing valid CIFAR files.

```python
!python -m scripts.check_data --environment colab --dataset cifar10 --download
!python -m scripts.check_data --environment colab --dataset cifar100 --download

from IPython.display import Image, display

display(Image(filename="results/cifar10_samples.png"))
display(Image(filename="results/cifar100_samples.png"))
```

## Google Drive storage

The notebook uses `MyDrive/ViT_Project/` for experiment storage. The CIFAR verification script creates `datasets/` there on the first Colab download.

| Directory | Contents |
| --- | --- |
| `checkpoints/` | Model checkpoints |
| `results/` | Metrics and experiment summaries |
| `logs/` | Run logs |
| `figures/` | Plots and visualizations |
| `environment/` | Environment records |
| `datasets/` | CIFAR archives and extracted dataset files |

Set `VIT_DRIVE_MOUNT` to change the Colab mount point or `VIT_DRIVE_ROOT` to change the project directory. Keep generated checkpoints and large results in Drive. Use `{model}_{dataset}_{experiment}_{seed}_{timestamp}` for related artifacts, for example `vit_cifar10_baseline_seed42_20261203`. Use UTC and include the time as `YYYYMMDDTHHMMSSZ` when running the same experiment and seed more than once on a date.

## Research references

- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, Section 3.1. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Touvron et al., *Training data-efficient image transformers & distillation through attention*, Section 6. [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)
