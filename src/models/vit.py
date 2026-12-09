"""Vision Transformer image classifier from ViT Section 3.1."""

import torch
from torch import Tensor, nn

from .encoder import TransformerEncoder
from .patch_embedding import PatchEmbedding


class VisionTransformer(nn.Module):
    """Classify fixed-size images with configurable position embeddings and pooling."""

    def __init__(
        self,
        image_size: int | tuple[int, int] = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 10,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 3,
        mlp_dim: int | None = None,
        pooling: str = "cls",
        position_embedding: str = "learnable_1d",
        head_type: str = "mlp",
        head_hidden_dim: int | None = None,
        dropout: float = 0.0,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        mlp_dropout: float | None = None,
        proj_dropout: float | None = None,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if pooling not in ("cls", "mean"):
            raise ValueError("pooling must be 'cls' or 'mean'.")
        if position_embedding not in ("learnable_1d", "learnable_2d", "none"):
            raise ValueError("position_embedding must be 'learnable_1d', 'learnable_2d' or 'none'.")
        if head_type not in ("mlp", "linear"):
            raise ValueError("head_type must be 'mlp' or 'linear'.")
        if type(num_classes) is not int or num_classes <= 0:
            raise ValueError("num_classes must be a positive integer.")
        if head_hidden_dim is not None and (type(head_hidden_dim) is not int or head_hidden_dim <= 0):
            raise ValueError("head_hidden_dim must be a positive integer.")
        if type(dropout) not in (int, float) or not 0.0 <= dropout <= 1.0:
            raise ValueError("dropout must be a probability between 0 and 1.")

        self.patch_embedding = PatchEmbedding(
            image_size=image_size, patch_size=patch_size, in_channels=in_channels, embed_dim=embed_dim
        )
        if position_embedding == "learnable_2d" and embed_dim % 2:
            raise ValueError("learnable_2d position embeddings require an even embed_dim.")

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if pooling == "cls" else None
        self.pos_embed = None
        self.row_embed = None
        self.column_embed = None
        self.cls_pos_embed = None
        if position_embedding == "learnable_1d":
            num_tokens = self.patch_embedding.num_patches + int(self.cls_token is not None)
            self.pos_embed = nn.Parameter(torch.empty(1, num_tokens, embed_dim))
        elif position_embedding == "learnable_2d":
            height, width = self.patch_embedding.image_size
            self.row_embed = nn.Parameter(torch.empty(height // patch_size, embed_dim // 2))
            self.column_embed = nn.Parameter(torch.empty(width // patch_size, embed_dim // 2))
            if self.cls_token is not None:
                self.cls_pos_embed = nn.Parameter(torch.empty(1, 1, embed_dim))

        self.embedding_dropout = nn.Dropout(dropout)
        self.encoder = TransformerEncoder(
            depth=depth,
            embed_dim=embed_dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            qkv_bias=qkv_bias,
            attn_dropout=attn_dropout,
            mlp_dropout=dropout if mlp_dropout is None else mlp_dropout,
            proj_dropout=dropout if proj_dropout is None else proj_dropout,
            norm_eps=norm_eps,
        )
        self.norm = nn.LayerNorm(embed_dim, eps=norm_eps)
        if head_type == "mlp":
            hidden_dim = embed_dim if head_hidden_dim is None else head_hidden_dim
            self.head = nn.Sequential(
                nn.Linear(embed_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, num_classes)
            )
        else:
            self.head = nn.Linear(embed_dim, num_classes)

        self.apply(self._initialize_module)
        for parameter in (self.pos_embed, self.row_embed, self.column_embed, self.cls_pos_embed):
            if parameter is not None:
                nn.init.trunc_normal_(parameter, std=0.02, a=-0.04, b=0.04)

    @staticmethod
    def _initialize_module(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02, a=-0.04, b=0.04)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _position_embeddings(self) -> Tensor | None:
        if self.row_embed is None or self.column_embed is None:
            return self.pos_embed

        # Concatenate each row and column pair in the patch projection's raster order.
        rows = self.row_embed[:, None, :].expand(-1, self.column_embed.shape[0], -1)
        columns = self.column_embed[None, :, :].expand(self.row_embed.shape[0], -1, -1)
        positions = torch.cat((rows, columns), dim=-1).flatten(0, 1).unsqueeze(0)
        if self.cls_pos_embed is not None:
            positions = torch.cat((self.cls_pos_embed, positions), dim=1)
        return positions

    def forward_features(
        self, images: Tensor, return_attention: bool = False
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Return normalized image features and optionally the layer-wise attention weights."""
        tokens = self.patch_embedding(images)
        if self.cls_token is not None:
            cls = self.cls_token.to(dtype=tokens.dtype).expand(tokens.shape[0], -1, -1)
            tokens = torch.cat((cls, tokens), dim=1)
        positions = self._position_embeddings()
        if positions is not None:
            tokens = tokens + positions.to(dtype=tokens.dtype)
        tokens = self.embedding_dropout(tokens)

        if return_attention:
            tokens, weights = self.encoder(tokens, return_attention=True)
        else:
            tokens = self.encoder(tokens)
        pooled = tokens[:, 0] if self.cls_token is not None else tokens.mean(dim=1)
        features = self.norm(pooled)
        if return_attention:
            return features, weights
        return features

    def forward(
        self, images: Tensor, return_attention: bool = False
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Return raw class logits and optionally the layer-wise attention weights."""
        if return_attention:
            features, weights = self.forward_features(images, return_attention=True)
            return self.head(features), weights
        return self.head(self.forward_features(images))
