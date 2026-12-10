# Vision Transformer implementation

A small-scale PyTorch reproduction of the original Vision Transformer (ViT) architecture for CIFAR-10 and CIFAR-100. The project follows Section 3.1 of the ViT paper and will adapt training methods from Section 6 of DeiT. The original large-scale pre-training results are outside the scope of this reproduction.

The repository includes the CIFAR data pipeline, a configurable ViT classifier built from the project's patch embedding, multi-head self-attention, and Transformer encoder, and a CIFAR-adapted ResNet-18 baseline. Planned work includes architectural ablations, data-efficiency experiments, attention and position-embedding analysis, and repeated runs across seeds.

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

Images are RGB at 32 × 32 by default. Standalone training loaders use a random crop with four pixels of padding and a random horizontal flip. Validation and test use deterministic preprocessing. All splits use channel means and standard deviations calculated from the selected training images. Setting `image_size` resizes images before tensor conversion. The training experiment configuration adds the augmentation recipe below.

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

## ViT Transformer encoder

Each `TransformerEncoderBlock` applies a separate LayerNorm before each sublayer and adds the corresponding residual. For layers $\ell = 1, \dots, L$, Equations 2 and 3 of the ViT paper give the two updates. [ViT, Section 3.1](https://arxiv.org/html/2010.11929#S3.SS1)

$$
z'_\ell = \mathrm{MSA}(\mathrm{LN}(z_{\ell-1})) + z_{\ell-1} \tag{2}
$$

$$
z_\ell = \mathrm{MLP}(\mathrm{LN}(z'_\ell)) + z'_\ell \tag{3}
$$

The block reuses `MultiHeadSelfAttention`. Its MLP applies `Linear`, GELU, dropout, `Linear`, and output dropout independently to every token. The hidden width $M$ defaults to $4D$. The block's `mlp_dropout` controls both MLP dropout layers, and a standalone `MLP` can set `output_dropout` independently. `TransformerEncoder` runs independent blocks registered in an `nn.ModuleList` and returns the final block's token sequence. Phase 4.5 handles the classification-token normalization in Equation 4.

| Configuration | Depth | Input and output | MLP hidden | Attention per layer |
| --- | ---: | --- | --- | --- |
| CIFAR defaults | 6 | `(B, 65, 192)` | `(B, 65, 768)` | `(B, 3, 65, 65)` |
| ViT-Base/16 | 12 | `(B, 197, 768)` | `(B, 197, 3072)` | `(B, 12, 197, 197)` |

Both configurations have 64 features per head. The encoder also accepts other positive sequence lengths. With QKV bias enabled, each block contains $4D^2 + 4D$ attention parameters, $2DM + M + D$ MLP parameters, and $4D$ parameters across its two LayerNorms. Disabling QKV bias removes $3D$ parameters per block.

| Configuration | Attention per block | MLP per block | LayerNorms per block | Block total | Encoder total |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIFAR defaults | 148,224 | 295,872 | 768 | 444,864 | 2,669,184 |
| ViT-Base/16 | 2,362,368 | 4,722,432 | 3,072 | 7,087,872 | 85,054,464 |

By default, both modules return only encoded tokens. Pass `return_attention=True` to get a single `(B, h, N, N)` tensor from a block or a list of those tensors in layer order from the encoder. Each row sums to one over the key tokens before attention dropout. The encoder collects the matrices only when requested.

```python
import torch
from src.models.encoder import TransformerEncoder, TransformerEncoderBlock

tokens = torch.randn(2, 65, 192)
encoder = TransformerEncoder().eval()
block = TransformerEncoderBlock().eval()
with torch.inference_mode():
    block_output, weights = block(tokens, return_attention=True)
    encoded, layer_weights = encoder(tokens, return_attention=True)
```

Run the encoder tests and the full suite from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_encoder.py
.\.venv\Scripts\python.exe -m pytest -q -rs
```

The Windows CPU run reported 38 passed and 2 skipped for the encoder tests and 117 passed and 6 skipped for the full suite. All skipped cases require CUDA.

## Complete Vision Transformer

`VisionTransformer` maps `(B, C, H, W)` images to `(B, num_classes)` raw logits. The default `cls` pooling configuration prepends a learned `(1, 1, D)` token, expanded across the batch, to the projected patches and adds the learned 1D position table. The sequence follows Equation 1, the encoder applies Equations 2 and 3 above, and the final LayerNorm on the encoded CLS vector follows Equation 4. [ViT, Section 3.1](https://arxiv.org/pdf/2010.11929#page=4)

$$
z_0 = \operatorname{concat}(x_{\mathrm{cls}}, x_p^1 E, \ldots, x_p^N E) + E_{\mathrm{pos}} \tag{1}
$$

$$
y = \mathrm{LN}(z_L^0) \tag{4}
$$

- `pooling="mean"` sends only patch tokens through the encoder, averages their final representations, and applies LayerNorm to the average.
- `position_embedding="learnable_1d"` allocates `(1, T, D)` parameters, where $T$ is the number of encoder input tokens. `learnable_2d` uses separate `(H/P, D/2)` and `(W/P, D/2)` row and column tables for patch size $P$. It concatenates each row and column pair in raster order, requires even $D$, and uses a separate `(1, 1, D)` position for CLS pooling. `none` omits the position parameters. The constructor fixes the input image size, which can be square or rectangular. [ViT, Appendix D.4](https://arxiv.org/pdf/2010.11929#page=17)
- `head_type="mlp"` applies `Linear → Tanh → Linear` with `head_hidden_dim` defaulting to $D$. `head_type="linear"` applies one linear layer. Both return raw logits.
- `dropout` applies to the input embeddings and supplies the default for `mlp_dropout` and `proj_dropout`. Attention dropout is set independently through `attn_dropout`. All default to zero, and `norm_eps` defaults to `1e-6` for the encoder and final normalization.

Linear weights and position embeddings use a mean-zero truncated normal with `std=0.02` and bounds `[-0.04, 0.04]`. Linear biases and the initial CLS token are zero. LayerNorm scales are one and biases are zero. Encoder blocks draw their linear weights independently. These settings are initialization choices for this implementation.

| Configuration | Image and patch size | Depth / heads | Width / encoder MLP width | Patch tokens → encoder tokens | Features → logits | Total parameters |
| --- | --- | --- | --- | --- | --- | ---: |
| CIFAR-10 defaults | 32 / 4 | 6 / 3 | 192 / 768 | `(B, 64, 192)` → `(B, 65, 192)` | `(B, 192)` → `(B, 10)` | 2,730,634 |
| CIFAR-100 | 32 / 4 | 6 / 3 | 192 / 768 | `(B, 64, 192)` → `(B, 65, 192)` | `(B, 192)` → `(B, 100)` | 2,748,004 |
| ViT-Base/16 | 224 / 16 | 12 / 12 | 768 / 3072 | `(B, 196, 768)` → `(B, 197, 768)` | `(B, 768)` → `(B, 1000)` | 87,158,248 |

The totals use CLS pooling, 1D positions, QKV bias, and the MLP head. With $K$ output classes and head hidden width $H_c$, the MLP head contributes $(D+1)H_c + (H_c+1)K$ parameters. The linear head contributes $(D+1)K$.

`forward_features(images)` returns the normalized `(B, D)` features. Pass `return_attention=True` to either forward method to also get a list of normalized attention weights in encoder layer order. Each layer's tensor has shape `(B, h, T, T)` and contains all $h$ heads before attention dropout. The model collects attention matrices only when requested.

```python
import torch
from src.models.vit import VisionTransformer

images = torch.randn(2, 3, 32, 32)
model = VisionTransformer(num_classes=100).eval()
with torch.inference_mode():
    logits = model(images)
    features = model.forward_features(images)
    logits, attention = model(images, return_attention=True)

mean_model = VisionTransformer(pooling="mean", position_embedding="learnable_2d", head_type="linear")
vit_base = VisionTransformer(
    image_size=224, patch_size=16, num_classes=1000, embed_dim=768,
    depth=12, num_heads=12, mlp_dim=3072,
)
```

Run the classifier tests and the full suite from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_vit.py
.\.venv\Scripts\python.exe -m pytest -q -rs
```

The Windows CPU run reported 36 passed and 1 skipped for the classifier tests and 153 passed and 7 skipped for the full suite. All skipped cases require CUDA.

## Model configuration presets

The default preset, ViT-Custom/4, uses 32 × 32 CIFAR inputs and 10 classes. DeiT-Tiny/16 and DeiT-Small/16 use the published DeiT architecture sizes and a linear classifier. ViT-Base/16 and ViT-Large/16 use the original ViT architecture sizes and the MLP classification head. The four 224 × 224 presets default to 1,000 classes. All five presets use three input channels, CLS pooling, 1D absolute positions, and 64 features per head. [ViT, Section 4.1 and Table 1](https://arxiv.org/pdf/2010.11929#page=5) · [DeiT, Section 5.1 and Table 1](https://arxiv.org/pdf/2012.12877#page=9)

| Preset | Architecture | Image | Patch | Embedding | Depth | Heads | Encoder MLP | Head | Parameters |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `vit_custom` | ViT-Custom/4 | 32 | 4 | 192 | 6 | 3 | 768 | MLP | 2,730,634 |
| `deit_tiny` | DeiT-Tiny/16 | 224 | 16 | 192 | 12 | 3 | 768 | Linear | 5,717,416 |
| `deit_small` | DeiT-Small/16 | 224 | 16 | 384 | 12 | 6 | 1,536 | Linear | 22,050,664 |
| `vit_base` | ViT-Base/16 | 224 | 16 | 768 | 12 | 12 | 3,072 | MLP | 87,158,248 |
| `vit_large` | ViT-Large/16 | 224 | 16 | 1,024 | 24 | 16 | 4,096 | MLP | 305,376,232 |

The YAML files in `configs/models/` use the `VisionTransformer` constructor fields. `load_model_config` accepts a preset name, a YAML path, or a mapping, and validates the merged settings on PyTorch's `meta` device without allocating weight storage. `build_model` accepts the same inputs and creates a fresh model. Pass keyword overrides for experiments and save the resolved settings with `export_model_config`.

```python
from src.models.factory import build_model, export_model_config, load_model_config

cifar100 = build_model("vit_custom", num_classes=100)
config = load_model_config(
    "vit_custom", patch_size=8, depth=4, num_heads=6, pooling="mean",
    position_embedding="learnable_2d", head_type="linear",
)
export_model_config(config, "cifar_ablation.yaml")
model = build_model("cifar_ablation.yaml")
```

The default data pipeline in `configs/data.yaml` produces the 32 × 32 images used by `vit_custom`. Match `image_size` in the data configuration to the model preset when using the 224 × 224 variants. Use `[height, width]` in a model YAML file for a rectangular input. A `null` `head_hidden_dim` uses the embedding width. A `null` `mlp_dropout` or `proj_dropout` inherits `dropout`, and `qkv_bias` controls bias in the QKV projection.

The verification command reports the resolved configuration, parameter counts, token dimensions, device, and expected and actual logit shapes. It uses CPU for the synthetic forward by default. `--no-forward` reports counts and shapes on `meta`. Models above 100 million parameters use that mode by default and accept `--forward` to opt in to a real forward.

```powershell
.\.venv\Scripts\python.exe -m scripts.check_model --model vit_custom --num-classes 10
.\.venv\Scripts\python.exe -m scripts.check_model --model vit_large --no-forward
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_model_configs.py
```

The CIFAR-10 verification ran on CPU and returned `(1, 10)` logits for one image. The configuration suite reported 34 passed, and the full suite reported 187 passed and 7 skipped. All skipped cases require CUDA.

## Vision Transformer sanity checks

The architecture audit checked raster-order patch extraction and projection, the learned CLS token and 1D positions, scaled QKV attention, pre-normalized residual blocks with GELU, and final CLS normalization before the raw-logit head. ViT-Custom/4 adapts the image size, patch size, width, and depth for CIFAR. The implementation explicitly includes linear biases and defines its own initialization and dropout settings. Under autocast, the attention score and softmax computation use float32. The selectable pooling, position, and head variants are documented above. [ViT, Section 3.1](https://arxiv.org/pdf/2010.11929#page=4) · [ViT, Appendix A](https://arxiv.org/pdf/2010.11929#page=13)

The script compares parameter counts against formulas for each component and traces intermediate shapes with temporary hooks. It checks finite logits and cross-entropy, identical repeated evaluation logits, and finite, nonnegative attention weights with rows that sum to one. A separate backward pass reports each trainable tensor's gradient norm and checks that an SGD step changes parameters.

```powershell
.\.venv\Scripts\python.exe -m scripts.check_sanity --model vit_custom --device cpu
.\.venv\Scripts\python.exe -m scripts.check_sanity --model vit_custom --device cpu --overfit
.\.venv\Scripts\python.exe -m scripts.check_sanity --model vit_base --device cpu --batch-size 1 --forward-only
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_model_sanity.py
```

Use `--output` for the JSON summary and `--history-output` for the optional loss history. By default, both go under `results/`. The overfit diagnostic uses seed 42, a fixed synthetic batch of eight images with integer labels, and at most 200 AdamW steps at learning rate `0.001` and zero weight decay. Dropout, augmentation, and label smoothing are disabled. Use `--seed`, `--batch-size`, and `--max-steps` to set the diagnostic inputs.

| CPU verification | Parameter count | Patch embeddings | Encoder input and output | Normalized features | Logits |
| --- | ---: | --- | --- | --- | --- |
| ViT-Custom, 10 classes | 2,730,634 | `(8, 64, 192)` | `(8, 65, 192)` | `(8, 192)` | `(8, 10)` |
| ViT-Custom, 100 classes | 2,748,004 | `(1, 64, 192)` | `(1, 65, 192)` | `(1, 192)` | `(1, 100)` |
| ViT-Base/16, 1,000 classes | 87,158,248 | `(1, 196, 768)` | `(1, 197, 768)` | `(1, 768)` | `(1, 1000)` |

All counts matched the independent calculation. On the 10-class custom model, float32 and bfloat16 autocast produced finite gradients for all 82 trainable tensors. The global gradient L2 norms were 2.29260 and 2.30678, respectively. One float32 SGD step changed all 82 tensors. The maximum attention row-sum error was `2.38e-7` in the recorded runs.

The fixed-batch diagnostic reduced cross-entropy from **2.29119 to 0.08983** and reached **100% accuracy after 23 steps**. The CIFAR-100 and ViT-Base/16 runs used float32 inference for shape and stability checks. CUDA float32 and float16 autocast verification remain pending because CUDA was unavailable locally.

The focused sanity suite reported 7 passed, and the full suite reported 194 passed and 7 skipped. All skips require CUDA.

## CIFAR ResNet-18 baseline

ResNet-18 provides a standard convolutional residual baseline for evaluating the custom ViT on CIFAR. The baseline uses `torchvision.models.resnet18(weights=None)` with a bias-free 3 × 3 stem convolution, stride 1, padding 1, and identity max pooling. This keeps the 32 × 32 feature map through the first residual stage. The four torchvision stages contain `[2, 2, 2, 2]` basic blocks and retain batch normalization, ReLU, and adaptive global average pooling. `forward_features()` returns the flattened 512-dimensional representation, and the classifier returns raw logits. [He et al., CVPR 2016](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) · [Torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

```python
from src.models.factory import build_model

model = build_model("resnet18_cifar", num_classes=100)
logits = model(images)
features = model.forward_features(images)
```

The preset defaults to 10 classes and three input channels. Override `num_classes` or `in_channels` in the factory. ResNet configuration validation rejects ViT-only fields such as `num_heads` and `patch_size`. Passing `return_attention` to ResNet raises `TypeError`.

| Stage | CPU-verified shape |
| --- | --- |
| Images | `(B, 3, 32, 32)` |
| Stem convolution and residual stage 1 | `(B, 64, 32, 32)` |
| Residual stage 2 | `(B, 128, 16, 16)` |
| Residual stage 3 | `(B, 256, 8, 8)` |
| Residual stage 4 | `(B, 512, 4, 4)` |
| Global average pool | `(B, 512, 1, 1)` |
| Flattened representation | `(B, 512)` |
| Classification logits | `(B, 10)` or `(B, 100)` |

| Configuration | Total parameters | Trainable parameters |
| --- | ---: | ---: |
| CIFAR-10 | 11,173,962 | 11,173,962 |
| CIFAR-100 | 11,220,132 | 11,220,132 |

The counts matched a calculation from convolution kernels, batch normalization affine parameters, projection shortcuts, and the classifier. Batch normalization running statistics are buffers and are excluded from both counts.

```powershell
.\.venv\Scripts\python.exe -m scripts.check_model --model resnet18_cifar --num-classes 100
.\.venv\Scripts\python.exe -m scripts.check_sanity --model resnet18_cifar --device cpu --overfit
.\.venv\Scripts\python.exe -m pytest -q -rs tests/test_resnet.py
```

The sanity script checks shapes, deterministic evaluation, finite logits and gradients, and parameter updates. The optional overfit diagnostic uses the same eight synthetic images, seed 42, AdamW settings, and 200-update cap as the ViT diagnostic. It records training-mode and evaluation-mode loss and accuracy at each step. It stops when both modes reach 100% accuracy and cross-entropy below 0.1, with the evaluation pass using the batch normalization running statistics from completed updates.

On CPU, float32 and bfloat16 autocast both produced finite gradients for all 62 trainable tensors. The float32 SGD check changed all 62. The fixed-batch run reached 100% accuracy in both modes after six AdamW updates. Cross-entropy fell from 2.32092 to 0.00100 in training mode and from 2.30799 to 0.09874 in evaluation mode. The ResNet suite reported 14 passed and 2 skipped, and the full suite reported 208 passed and 9 skipped. All skips require CUDA, and CUDA float32 and float16 autocast verification in Colab remains pending.

For future model comparisons, use identical training, validation, and test splits, input resolution, data-efficiency subsets, and experiment seeds. Use comparable training budgets and train both models from random initialization. Justify architecture-specific hyperparameters on their merits. Report parameter counts, computational cost, and training time alongside accuracy. The custom ViT and ResNet-18 differ in parameter count. For CIFAR-10 they have 2,730,634 and 11,173,962 parameters, respectively.

## Training experiment configuration

Phase 5.1 adds shared YAML defaults, per-model experiment examples, and validation for all six presets on CIFAR-10 and CIFAR-100. The default recipe uses AdamW, a learning rate of `0.0005`, weight decay of `0.05`, batches of `128`, and cosine decay after `5` warmup epochs. Full runs use `100` epochs and pilot runs use `10`. The run seed defaults to `42`, with `42`, `123`, and `2026` configured for repeated experiments. See the parameter reference and examples for Windows and Colab. [Training configuration guide](configs/README.md)

The original ViT paper generally used Adam, batches of 4,096, and linear warmup and decay for large-scale supervised pretraining. Appendix B lists dataset-specific exceptions, including cosine decay for ImageNet training from scratch. It used momentum SGD for downstream fine-tuning, including CIFAR. [ViT, Section 4.1 and Appendix B](https://arxiv.org/html/2010.11929#S4.SS1)

Our provisional CIFAR recipe adapts DeiT's use of AdamW, strong augmentation, and stochastic depth in transformers. Its local batch size, epoch budgets, and seed protocol are project choices. DeiT's main experiments used ImageNet and typically trained for 300 epochs. Our experiments are an adaptation of these papers to CIFAR. [DeiT, Section 6](https://proceedings.mlr.press/v139/touvron21a/touvron21a.pdf#page=7)

## Phase 5.2 data augmentation

**Image pipeline.** Training uses padded native CIFAR random cropping for spatial variation, horizontal flipping, RandAugment for geometric and color variation, optional resize, tensor conversion, training-split normalization, then Random Erasing to simulate occlusion. Validation and test use optional resize, tensor conversion, and the same normalization. Standalone `configs/data.yaml` keeps its crop, flip, and normalization recipe. [Augmentation settings and defaults](configs/README.md#augmentation)

**Batch pipeline.** Mixup draws one $\lambda \sim \mathrm{Beta}(\alpha,\alpha)$ per batch and blends each image and target with a randomly paired sample using weights $\lambda$ and $1-\lambda$. CutMix draws from the same family, sizes a rectangle by $\sqrt{1-\lambda}$, and pastes each partner's pixels inside its clipped bounds. The partner target receives weight $A_{\mathrm{clipped}}/(HW)$, where $A_{\mathrm{clipped}}$ is the number of pixels actually replaced. Both operations form a random cycle of partners for batches of two or more samples. The controller picks at most one operation per batch. [Mixup paper](https://arxiv.org/abs/1710.09412) · [CutMix paper](https://arxiv.org/abs/1905.04899)

```python
from src.data.dataloaders import create_dataloaders
from src.training import load_training_config, resolve_batch_augmentation, resolve_data_config

settings = load_training_config("configs/training/vit_custom.yaml")
loaders = create_dataloaders(resolve_data_config(settings))
augment_batch = resolve_batch_augmentation(settings)
images, labels = next(iter(loaders["train"]))
images, targets = augment_batch(images, labels)
```

Construct the callable once to keep its experiment-seeded random stream across batches. Images stay `(B, 3, H, W)` with the same dtype and device. Integer labels of shape `(B,)` become float32 targets of shape `(B, 10)` or `(B, 100)` on the image device. Skipped batches, including a batch of one, produce one-hot targets for hard labels. The results can feed either ViT or CIFAR ResNet-18. Phase 5.3 owns label smoothing.

The CIFAR recipe uses native padded crop and torchvision’s fixed RandAugment magnitude index and erasing defaults. DeiT used ImageNet, timm-customized RandAugment and erasing, and repeated augmentation. The magnitude scales differ. This phase applies one set of image transforms per sampled image. [DeiT, Data-Augmentation and Table 9](https://arxiv.org/pdf/2012.12877#page=15)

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

Set `VIT_DRIVE_MOUNT` to change the Colab mount point or `VIT_DRIVE_ROOT` to change the project directory. Keep generated checkpoints and large results in Drive. Phase 5.1 groups run artifacts under `<experiment.name>/<run_id>`. For standalone diagnostic artifacts, use names such as `vit_cifar10_baseline_seed42_20261203`. Use UTC and include the time as `YYYYMMDDTHHMMSSZ` for repeated diagnostics on the same date.

## Research references

- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*, Section 3.1. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- Touvron et al., *Training data-efficient image transformers & distillation through attention*, Section 6. [arXiv:2012.12877](https://arxiv.org/abs/2012.12877)
