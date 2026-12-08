# Research log

## Date

2026-12-03

## Phase

Phase 3 — Project setup and environment configuration.

## Objective

Set up the repository for local development, Colab execution, and persistent experiment storage on Google Drive.

## Work completed

- Inspected the workspace and Git configuration. Used the existing `Vision-Transformer-implementation` checkout as the project root.
- Created the package scaffold, model placeholders, experiment directories, `.gitignore`, and Windows and Colab setup instructions.
- Created an isolated `.venv`, installed the required packages, and added an environment diagnostic and pytest smoke tests.
- Created a Colab notebook for GPU checks, checkout updates, missing dependencies, and Google Drive storage verification.

## Observations

The Windows host has 64-bit Python 3.14.6. The existing system interpreter could import NumPy 2.5.2, matplotlib 3.11.2, tqdm 4.70.1, PyYAML 6.0.3, and pytest 9.1.1. PyTorch, torchvision, pandas, and scikit-learn were absent from that interpreter.

The following packages were verified in `.venv` using Python 3.14.6.

| Package | Version |
| --- | --- |
| torch | `2.15.0+cpu` |
| torchvision | `0.29.2+cpu` |
| numpy | `2.5.4` |
| pandas | `3.1.2` |
| matplotlib | `3.11.2` |
| scikit-learn | `1.9.1` |
| tqdm | `4.70.1` |
| PyYAML | `6.0.4` |
| pytest | `9.2.0` |

- The environment script passed all package imports and CPU matrix multiplication. It selected `cpu` and reported CUDA unavailable.
- `python -m pip check` found no broken requirements. A native torchvision CPU operation also passed.
- `python -m pytest -q -rs` reported 12 passed and 1 skipped. The skipped test requires CUDA.
- The notebook parsed as JSON and all 10 code cells compiled. Its CPU environment check and temporary storage read/write passed locally. Git clone, pull, Drive mount, and missing-package installation were checked with mocked calls.

## Problems encountered

The restricted shell could not connect to the PyTorch wheel index. CUDA and live Colab and Google Drive access require a Colab session with the relevant runtime and authorization.

## Solutions

Downloaded the official CPU wheels and remaining dependencies through approved network access, with installation confined to `.venv`. The Colab notebook uses the runtime-provided PyTorch build and installs only missing dependencies.

## Next steps

Review and publish the Phase 3 files, then run the notebook in Colab to verify CUDA and Drive access. Start the architecture implementation after Phase 3 review.

## 2026-12-08 — Phase 4.1 data pipeline

### Objective

Prepare reproducible CIFAR-10 and CIFAR-100 inputs for the ViT and ResNet-18 experiments.

### Work completed

Added torchvision dataset loading, a stratified 45,000/5,000 split with seed 42, and loaders for training, validation, and the original 10,000-image test set. The split seed and loader seed are independent. The training phase uses augmented 32 × 32 images by default. Normalization statistics come from training pixels only and are reused for validation, testing, and denormalizing the verification grid. Dataset roots are configurable, with `data/` locally and `/content/drive/MyDrive/ViT_Project/datasets/` in Colab.

### Verification

`python -m pytest -q -rs` returned 23 passed and 1 skipped in 45.92 seconds on Windows. The 11 data tests used synthetic images and labels and covered full-size split membership, CPU batches, deterministic evaluation, zero-worker and one-worker reproducibility, and PNG output. The skipped Phase 3 environment test requires CUDA.

### Problems and solutions

The first run exposed a list-versus-tuple comparison in the split tests and a Matplotlib warning when converting tensors. The tests now compare the returned split structure directly, and the plotter passes NumPy arrays to Matplotlib.

### Next steps

Sync the changes to Colab, mount Drive, and run the verification script with both full datasets. The local run used synthetic data exclusively.

## 2026-12-08 — Phase 4.2 patch embedding

### Implementation

`PatchEmbedding` extracts non-overlapping $P \times P$ patches from a batch of shape `(B, C, H, W)`. The grid contains $N = (H/P)(W/P)$ patches. Two `Tensor.unfold` calls and a permutation put patches in raster order, with channels last within each pixel. The resulting `(B, N, P²C)` tensor is projected to `(B, N, D)` by a shared `nn.Linear` layer. Its weight corresponds to the transpose of $E \in \mathbb{R}^{(P^2 C) \times D}$, and its bias is optional. [ViT, Section 3.1, Equation 1](https://arxiv.org/html/2010.11929#S3.SS1)

### Shape and parameter checks

| Configuration | Synthetic input | Flattened patches | Embeddings | Weights | Bias | Total |
| --- | --- | --- | --- | ---: | ---: | ---: |
| CIFAR defaults | `(2, 3, 32, 32)` | `(2, 64, 48)` | `(2, 64, 192)` | 9,216 | 192 | 9,408 |
| ViT-Base/16 | `(1, 3, 224, 224)` | `(1, 196, 768)` | `(1, 196, 768)` | 589,824 | 768 | 590,592 |

### Test results

- The patch embedding suite reported 27 passed and 1 skipped in 5.22 seconds. It checked raster order, known projection values, bias settings, gradients, and invalid shapes and configurations on the local CPU.
- The full suite reported 50 passed and 2 skipped in 41.20 seconds. Both skipped tests require CUDA, which was unavailable in the local environment.

## 2026-12-09 — Phase 4.3 multi-head self-attention

### Implementation

`MultiHeadSelfAttention` projects `(B, N, D)` tokens through a combined QKV layer. For each head of width $d_h = D/h$, it computes $A = \mathrm{softmax}(QK^\top / \sqrt{d_h})$ over keys and uses $AV$ to gather values. It concatenates the head outputs and applies a shared output projection. Logits and softmax use float32 when Q and K are float16 or bfloat16. [ViT, Appendix A, Equations 5–8](https://arxiv.org/html/2010.11929v2#A1)

`layer(tokens, return_attention=True)` returns the projected tokens and normalized weights of shape `(B, h, N, N)` before attention dropout. The layer returns the projected tokens alone by default.

### Shape and parameter checks

| Configuration | Input and output | Combined QKV | Attention weights | Weights only | Parameters with both biases |
| --- | --- | --- | --- | ---: | ---: |
| CIFAR, 3 heads | `(2, 65, 192)` | `(2, 65, 576)` | `(2, 3, 65, 65)` | 147,456 | 148,224 |
| ViT-Base/16, 12 heads | `(1, 197, 768)` | `(1, 197, 2304)` | `(1, 12, 197, 197)` | 2,359,296 | 2,362,368 |

Both configurations used 64 features per head. A CPU operator trace confirmed the attention matmul and softmax shapes and the width of the input to the output projection.

### Test results

- The attention suite reported 29 passed and 2 skipped in 6.32 seconds. Synthetic tests checked handwritten attention values, agreement with PyTorch's reference, projection gradients, dropout, validation, bfloat16 backward execution, and large float16 logits.
- The full suite reported 79 passed and 4 skipped in 38.26 seconds. The skipped cases require CUDA.
