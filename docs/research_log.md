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

## 2026-12-09 — Phase 4.4 Transformer encoder

### Implementation

Each block uses independent LayerNorm modules for attention and the MLP. The attention result is added to the input, and the MLP result is added to that updated sequence. [ViT, Section 3.1, Equations 2 and 3](https://arxiv.org/html/2010.11929#S3.SS1)

$$
z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1} \tag{2}
$$

$$
z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell \tag{3}
$$

The MLP applies `Linear`, GELU, dropout, `Linear`, and output dropout to each token independently. Its hidden width defaults to four times the embedding width. The encoder registers independent blocks in an `nn.ModuleList` and applies them sequentially. Phase 4.5 will handle the classification-token normalization in Equation 4.

`block(tokens, return_attention=True)` returns the block output and one normalized attention tensor of shape `(B, h, N, N)` before dropout. `encoder(tokens, return_attention=True)` returns the final token sequence and one such tensor per layer in forward order. By default the stack returns only the encoded sequence and collects no attention matrices.

### Shape and parameter checks

| Configuration | Depth | Synthetic input and output | MLP hidden | Attention per layer | MLP parameters | Block parameters | Encoder parameters |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| CIFAR defaults | 6 | `(2, 65, 192)` | `(2, 65, 768)` | `(2, 3, 65, 65)` | 295,872 | 444,864 | 2,669,184 |
| ViT-Base/16 | 12 | `(1, 197, 768)` | `(1, 197, 3072)` | `(1, 12, 197, 197)` | 4,722,432 | 7,087,872 | 85,054,464 |

The synthetic forwards used 64 features per head in both configurations. The counts include attention and MLP weights and biases and both LayerNorm affine pairs. For embedding width $D$ and MLP hidden width $M$, the per-block total is $4D^2 + 2DM + 9D + M$ with QKV bias enabled.

### Test results

- `python -m pytest -q -rs tests/test_encoder.py` reported 38 passed and 2 skipped in 12.97 seconds in the existing Windows virtual environment. The synthetic tests covered both ViT configurations, pre-normalization, controlled residuals, parameter independence and counts, dropout, attention extraction, validation, and CPU bfloat16 forward and backward execution with large attention logits.
- `python -m pytest -q -rs` reported 117 passed and 6 skipped in 77.06 seconds. All skips require CUDA, including the encoder's standard-precision gradients and float16 autocast tests.

## 2026-12-09 — Phase 4.5 Vision Transformer classifier

### Implementation

The classifier reuses `PatchEmbedding` and `TransformerEncoder`. By default, it expands the learned CLS token across the batch, prepends it to the patch embeddings, and adds a learned 1D absolute position table (Equation 1). The encoder applies the pre-normalized attention and MLP residual updates (Equations 2 and 3). A final LayerNorm normalizes the encoded CLS vector (Equation 4) before a `Linear → Tanh → Linear` head produces raw logits. The head hidden width defaults to the embedding width. [ViT, Section 3.1](https://arxiv.org/pdf/2010.11929#page=4)

Mean pooling averages the encoded patch tokens before final LayerNorm and uses a sequence of patches alone. The position ablations support omitting positions or concatenating learned row and column vectors of width $D/2$ in raster order. The latter has a separate learned position for the CLS token when CLS pooling is selected. A single linear classification layer is also available. [ViT, Appendix D.4](https://arxiv.org/pdf/2010.11929#page=17)

`model(images)` returns logits, and `model.forward_features(images)` returns normalized features. Each accepts `return_attention=True` to also return one normalized `(B, h, T, T)` tensor per encoder layer, in layer order, before attention dropout. Here $T$ counts all tokens passed to the encoder.

Linear weights and position embeddings use a truncated normal with zero mean, `std=0.02`, and bounds `[-0.04, 0.04]`. Linear biases and CLS start at zero, and LayerNorm uses unit scales and zero biases. Encoder blocks draw their weights independently. This is the implementation's initialization strategy.

### Shape and parameter checks

| Configuration | Images | Patch tokens | Encoder tokens | Features | Logits | Attention per layer |
| --- | --- | --- | --- | --- | --- | --- |
| CIFAR-10, 6 layers | `(2, 3, 32, 32)` | `(2, 64, 192)` | `(2, 65, 192)` | `(2, 192)` | `(2, 10)` | `(2, 3, 65, 65)` |
| CIFAR-100, 6 layers | `(2, 3, 32, 32)` | `(2, 64, 192)` | `(2, 65, 192)` | `(2, 192)` | `(2, 100)` | `(2, 3, 65, 65)` |
| ViT-Base/16, 12 layers | `(1, 3, 224, 224)` | `(1, 196, 768)` | `(1, 197, 768)` | `(1, 768)` | `(1, 1000)` | `(1, 12, 197, 197)` |

| Configuration | Patch projection | CLS and 1D positions | Encoder | Final LayerNorm | MLP head | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIFAR-10 | 9,408 | 12,672 | 2,669,184 | 384 | 38,986 | 2,730,634 |
| CIFAR-100 | 9,408 | 12,672 | 2,669,184 | 384 | 56,356 | 2,748,004 |
| ViT-Base/16 | 590,592 | 152,064 | 85,054,464 | 1,536 | 1,359,592 | 87,158,248 |

### Test results

- `python -m pytest -q -rs tests/test_vit.py` reported 36 passed and 1 skipped in 31.01 seconds in the existing Windows virtual environment. The synthetic tests covered both pooling modes, all position modes, both classification heads, gradients, attention extraction, initialization, validation, and CPU bfloat16 autocast. ViT-Base/16 ran with a single image under inference mode. The CUDA float16 autocast case was skipped.
- `python -m pytest -q -rs` reported 153 passed and 7 skipped in 95.59 seconds. All skipped cases require CUDA.

## 2026-12-09 — Phase 4.6 model configurations

### Implementation

Added five YAML presets for the existing `VisionTransformer`. ViT-Custom/4 is the default CIFAR model. The other presets use 224 × 224 inputs and 1,000 classes. The two DeiT-inspired presets use linear heads, while the custom and original ViT presets use MLP heads. [ViT, Section 4.1 and Table 1](https://arxiv.org/pdf/2010.11929#page=5) · [DeiT, Section 5.1 and Table 1](https://arxiv.org/pdf/2012.12877#page=9)

`load_model_config` reads preset names or explicit YAML paths with `yaml.safe_load` and also accepts mappings. It applies keyword overrides to a fresh mapping, rejects unknown keys, and uses the existing constructor on `meta` to validate the resolved configuration without allocating parameter storage. `build_model` uses the same resolution and creates an independent instance. `export_model_config` writes the resolved settings for reproducible reloads.

```python
from src.models.factory import build_model, export_model_config, load_model_config

cifar100 = build_model("vit_custom", num_classes=100)
config = load_model_config("vit_custom", patch_size=8, pooling="mean", position_embedding="none")
export_model_config(config, "model_config.yaml")
```

### Preset verification

| Preset | Image / patch size | Embedding / depth / heads | Encoder MLP | Classes | Head | Total parameters |
| --- | --- | --- | ---: | ---: | --- | ---: |
| ViT-Custom/4 | 32 / 4 | 192 / 6 / 3 | 768 | 10 | MLP | 2,730,634 |
| DeiT-Tiny/16 | 224 / 16 | 192 / 12 / 3 | 768 | 1,000 | Linear | 5,717,416 |
| DeiT-Small/16 | 224 / 16 | 384 / 12 / 6 | 1,536 | 1,000 | Linear | 22,050,664 |
| ViT-Base/16 | 224 / 16 | 768 / 12 / 12 | 3,072 | 1,000 | MLP | 87,158,248 |
| ViT-Large/16 | 224 / 16 | 1,024 / 24 / 16 | 4,096 | 1,000 | MLP | 305,376,232 |

The CLI uses model properties to report exact parameter counts and shapes. It runs a synthetic CPU forward by default for models up to 100 million parameters. ViT-Large/16 was verified on `meta`, yielding 196 patches, 197 tokens, 64 features per head, and expected logits of shape `(1, 1000)`.

`python -m scripts.check_model --model vit_custom --num-classes 10` ran on CPU. It reported 2,730,634 trainable and total parameters, one `(1, 3, 32, 32)` input batch, 64 patches, 65 tokens, an embedding width of 192, and a head width of 64. The expected and actual logits had shape `(1, 10)`.

### Test results

- `python -m pytest -q -rs tests/test_model_configs.py` reported 34 passed in 24.94 seconds in the existing Windows virtual environment. Tests verified all five dimensions and exact parameter counts, fresh model weights, CIFAR class overrides, architecture overrides, configuration validation, YAML round-tripping, and the CIFAR data transform's output shape.
- `python -m pytest -q -rs` reported 187 passed and 7 skipped in 92.06 seconds. All skipped cases require CUDA.

## 2026-12-09 — Phase 4.7 Vision Transformer sanity checks

### Architecture audit

The Phase 4.6 factory and five presets were present before verification. The audit traced the model code and used the existing component tests for known-weight patch projection, attention reference agreement, pre-normalization and controlled residuals, CLS placement, GELU, final LayerNorm, and raw logits.

| Paper reference | Verified implementation |
| --- | --- |
| Section 3.1, Equation 1 | Non-overlapping patches in raster order, shared linear projection, expanded CLS prepended to the patches, and element-wise learned absolute 1D positions |
| Appendix A, Equations 5–8 | Combined QKV projection split into heads, scores scaled by the inverse square root of head width, softmax over keys, weighted values, and an output projection |
| Section 3.1, Equations 2–3 | LayerNorm before attention and before the two-layer GELU MLP, each followed by a residual addition |
| Section 3.1, Equation 4 | The encoded CLS vector passes through final LayerNorm and the MLP head produces raw logits |

ViT-Custom/4 uses CIFAR-specific image and patch sizes and a smaller width and depth. The implementation uses explicit linear biases and local initialization and dropout conventions. The low-precision attention path computes scores and softmax in float32. Mean pooling, 2D or disabled positions, and a linear head are selectable alternatives to the default audited path. The model takes the configured image size as fixed. [ViT, Section 3.1](https://arxiv.org/pdf/2010.11929#page=4) · [ViT, Appendix A](https://arxiv.org/pdf/2010.11929#page=13)

### Shapes and parameters

Temporary forward hooks captured patch embeddings, encoder input and output, and the normalized head input. The script removed the hooks after reading shapes. Each expected parameter total was derived from the dimensions and bias sizes of the projection, tokens and positions, encoder attention and MLP, both encoder LayerNorms, final LayerNorm, and classifier.

| Configuration | Images | Patch embeddings | Encoder input and output | Features | Logits | Expected and actual parameters |
| --- | --- | --- | --- | --- | --- | ---: |
| ViT-Custom, 10 classes | `(8, 3, 32, 32)` | `(8, 64, 192)` | `(8, 65, 192)` | `(8, 192)` | `(8, 10)` | 2,730,634 |
| ViT-Custom, 100 classes | `(1, 3, 32, 32)` | `(1, 64, 192)` | `(1, 65, 192)` | `(1, 192)` | `(1, 100)` | 2,748,004 |
| ViT-Base/16 | `(1, 3, 224, 224)` | `(1, 196, 768)` | `(1, 197, 768)` | `(1, 768)` | `(1, 1000)` | 87,158,248 |

### Gradients and numerical stability

The 10-class ViT-Custom backward pass used cross-entropy on integer labels. All 82 trainable tensors had finite, nonzero gradients in float32 and in bfloat16 autocast. The float32 SGD step updated all 82 tensors. The bfloat16 checks used the weights after the float32 update. Both precisions produced finite logits and loss, identical repeated evaluation logits, and finite nonnegative attention weights. The largest attention row-sum error was `2.38e-7`. The CIFAR-100 and ViT-Base/16 runs also passed those float32 forward checks. CUDA float32 and float16 autocast remain pending.

| Gradient L2 norm | Float32 | bfloat16 autocast |
| --- | ---: | ---: |
| Global | 2.292596 | 2.306775 |
| CLS token | 0.520894 | 0.524105 |
| 1D position table | 0.521989 | 0.525203 |
| First block QKV weights | 0.468491 | 0.473458 |
| First block MLP input weights | 0.680455 | 0.684788 |

### Fixed-batch diagnostic

Used ViT-Custom with seed 42, eight fixed Gaussian-noise images, and eight distinct integer class labels in a seeded order. AdamW used learning rate `0.001`, zero weight decay, and a 200-step cap. The run used cross-entropy and disabled dropout, augmentation, and label smoothing. It reached 100% accuracy in 23 steps, with loss dropping from **2.291191** to **0.089832**. The diagnostic saves a JSON summary and a separate loss history with an entry for step zero and each subsequent update.

The runs used `python -m scripts.check_sanity --model vit_custom --device cpu --overfit`, `python -m scripts.check_sanity --model vit_custom --num-classes 100 --device cpu --batch-size 1 --forward-only --output results/vit_custom_cifar100_sanity_cpu.json`, and `python -m scripts.check_sanity --model vit_base --device cpu --batch-size 1 --forward-only`. The CPU reports recorded two PyTorch threads.

### Test results

- `python -m pytest -q -rs tests/test_model_sanity.py` reported 7 passed in 13.22 seconds in the existing Windows virtual environment. The automated checks exclude the fixed-batch diagnostic.
- `python -m pytest -q -rs` reported 194 passed and 7 skipped in 98.34 seconds. All skips require CUDA.

## 2026-12-09 — Phase 4.8 CIFAR ResNet-18 baseline

### Implementation

Selected ResNet-18 as a standard convolutional residual baseline with an established torchvision implementation. The CIFAR stem uses a bias-free 3 × 3 convolution with stride 1 and padding 1, and replaces the initial max pool with `nn.Identity`. The model uses `weights=None` and retains the `[2, 2, 2, 2]` residual blocks, batch normalization, ReLU, and global average pooling. The wrapper uses torchvision's own forward path to produce the flattened features before a configurable linear classifier. [He et al., CVPR 2016](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

`build_model("resnet18_cifar", num_classes=100)` selects the ResNet architecture. Factory validation checks fields against the selected constructor, and exporting a resolved ResNet config preserves its architecture and overrides. Both verification commands work with `resnet18_cifar`, and `check_model` reports the stem, residual stage block counts, and feature dimension.

### Shape and parameter verification

| Stage | CPU-verified shape |
| --- | --- |
| Images | `(B, 3, 32, 32)` |
| Stem convolution | `(B, 64, 32, 32)` |
| Residual stage 1 | `(B, 64, 32, 32)` |
| Residual stage 2 | `(B, 128, 16, 16)` |
| Residual stage 3 | `(B, 256, 8, 8)` |
| Residual stage 4 | `(B, 512, 4, 4)` |
| Global average pool | `(B, 512, 1, 1)` |
| Flattened representation | `(B, 512)` |
| Logits | `(B, 10)` or `(B, 100)` |

| Configuration | Calculated total | Actual total | Trainable |
| --- | ---: | ---: | ---: |
| CIFAR-10 | 11,173,962 | 11,173,962 | 11,173,962 |
| CIFAR-100 | 11,220,132 | 11,220,132 | 11,220,132 |

The expected counts sum the convolution kernels, scale and bias for every batch normalization layer, projection shortcuts in stages 2–4, and a `(512 + 1) × num_classes` classifier. Running means, running variances, and batch counters are buffers.

### Gradients and numerical stability

The CPU run on eight synthetic images verified the stem, all residual stages, the 512-feature representation, and `(8, 10)` logits. The CIFAR-100 forward on one image returned `(1, 100)` logits. Evaluation returned identical logits on repeated inputs. Both float32 and bfloat16 autocast produced finite logits, loss, and nonzero gradients for all 62 trainable tensors. One float32 SGD step changed all 62 tensors. The global gradient L2 norms were 13.27153 in float32 and 12.64610 in bfloat16. The bfloat16 check ran after the float32 update. Tests confirmed that running statistics update in training mode and stay fixed during evaluation.

### Fixed-batch diagnostic

Used seed 42, the same eight fixed synthetic images and labels as the ViT diagnostic, AdamW with learning rate `0.001` and zero weight decay, and a maximum of 200 updates. Cross-entropy used integer labels. Both modes reached 100% accuracy and loss below 0.1 in six updates. Evaluation used the running statistics from completed updates and was checked before the next training forward.

| Mode | Initial cross-entropy | Final cross-entropy | Final accuracy |
| --- | ---: | ---: | ---: |
| Training | 2.320919 | 0.001005 | 100% |
| Evaluation | 2.307986 | 0.098739 | 100% |

The CPU command was `python -m scripts.check_sanity --model resnet18_cifar --device cpu --overfit`. The summary and seven loss-history entries, including step zero, were saved under `results/`.

### Test results

- `python -m pytest -q -rs tests/test_resnet.py` reported 14 passed and 2 skipped in 26.97 seconds in the existing Windows virtual environment. CUDA float32 and float16 autocast verification in Colab remains pending.
- `python -m pytest -q -rs` reported 208 passed and 9 skipped in 117.68 seconds. All skipped cases require CUDA.

### Comparison protocol

Use the same training, validation, and test splits, input resolution, data-efficiency subsets, and experiment seeds for both architectures. Train both from random initialization with comparable budgets. Justify architecture-specific hyperparameters individually and report computational cost, parameter counts, and training time alongside accuracy. The architectures are not parameter-matched. ResNet-18 has 11,173,962 CIFAR-10 parameters and the custom ViT has 2,730,634.

## 2026-12-10 — Phase 5.1 training configuration

Added shared YAML defaults and separate ViT-Custom and ResNet-18 examples under `configs/training/`. The loader validates both CIFAR datasets against the six existing model presets. It derives RGB channels, image size, and class count from the dataset settings and delegates constructor validation to the Phase 4 factory. ViT presets receive a configurable stochastic depth setting. The loader rejects that field for ResNet-18.

Full and pilot modes select 100 and 10 epochs by default. Warmup is checked against the selected epoch budget. Paired runs can keep split seed 42 while varying the run and loader seed over 42, 123, and 2026. Generated run IDs distinguish repeated runs at the same seed. The path helpers calculate run-specific output, checkpoint, and logging directories under a local working directory or a supplied Drive root.

The offline synthetic smoke check configured CIFAR-100 pilots for ViT-Custom and ResNet-18, confirmed `(1, 100)` CPU logits for both, and round-tripped both run configurations through YAML. Used a temporary directory to verify Drive-style path resolution. CUDA and an actual Colab Drive mount were unavailable in this verification environment.

The Windows CPU baseline reported 208 passed and 9 skipped. The complete suite with Phase 5.1 reported **280 passed, 0 failed, and 9 skipped** in 142.44 seconds with `python -m pytest -q -rs`. The 72 new cases cover YAML defaults and overrides, validation, all model and dataset pairs, runtime policy, pilot and full budgets, portable paths, serialization, and Phase 4 compatibility. All nine skips require CUDA.

## 2026-12-10 — Phase 5.2 data augmentation

The Phase 5.1 training configuration now controls native CIFAR crop padding and flip probability, RandAugment, and Random Erasing. RandAugment runs before tensor conversion and Random Erasing runs after training-split normalization. The same split seed continues to select the same data, and the loader seed fixes image augmentation for a given worker count. Synthetic checks compared the validation and test tensors against standalone loaders and reproduced the standalone training tensors with the two added transforms disabled.

The batch augmenter uses a separate experiment-seeded stream. Mixup blends a random cycle of partners with one Beta coefficient. CutMix shares a rectangle across the batch and weights targets using the clipped area. A rectangle that rounds to zero preserves the targets. A synthetic `(2, 3, 32, 32)` batch became float32 targets of shape `(2, 10)` for CIFAR-10 and `(2, 100)` for CIFAR-100. Both target rows summed to one in each check.

The full Windows suite reported **309 passed and 9 skipped** in 112.61 seconds with `python -m pytest -q -rs`. The added tests covered legacy loader behavior, deterministic training images with zero and one worker, configuration validation, batch blending and target integrity, and synthetic forward passes through ViT-Custom and ResNet-18. All nine skips require CUDA. The batch target interface is ready for Phase 5.3 loss integration, where label smoothing can be handled once.
