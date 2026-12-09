"""Pre-normalized Transformer encoder from ViT Section 3.1."""

from torch import Tensor, nn

from .attention import MultiHeadSelfAttention


class MLP(nn.Module):
    """Apply the same two-layer feed-forward network to each token."""

    def __init__(
        self,
        embed_dim: int = 192,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
        output_dropout: float | None = None,
    ) -> None:
        super().__init__()
        if type(embed_dim) is not int or embed_dim <= 0:
            raise ValueError("embed_dim must be a positive integer.")
        if hidden_dim is None:
            hidden_dim = 4 * embed_dim
        if type(hidden_dim) is not int or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer.")
        if output_dropout is None:
            output_dropout = dropout
        for name, probability in (("dropout", dropout), ("output_dropout", output_dropout)):
            if type(probability) not in (float, int) or not 0.0 <= probability <= 1.0:
                raise ValueError(name + " must be a probability between 0 and 1.")

        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.activation = nn.GELU()
        self.hidden_dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, embed_dim)
        self.output_dropout = nn.Dropout(output_dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        hidden = self.hidden_dropout(self.activation(self.fc1(tokens)))
        return self.output_dropout(self.fc2(hidden))


class TransformerEncoderBlock(nn.Module):
    """Apply ViT Equations 2 and 3 to tokens of shape (B, N, D)."""

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        mlp_dim: int | None = None,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if type(norm_eps) not in (float, int) or not 0.0 < norm_eps < float("inf"):
            raise ValueError("norm_eps must be positive and finite.")

        self.attention = MultiHeadSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_dropout=attn_dropout,
            proj_dropout=proj_dropout,
        )
        self.norm1 = nn.LayerNorm(embed_dim, eps=norm_eps)
        self.mlp = MLP(embed_dim=embed_dim, hidden_dim=mlp_dim, dropout=mlp_dropout)
        self.norm2 = nn.LayerNorm(embed_dim, eps=norm_eps)

    def forward(self, tokens: Tensor, return_attention: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Return encoded tokens and optionally normalized per-head attention before dropout."""
        normalized = self.norm1(tokens)
        if return_attention:
            attention_output, weights = self.attention(normalized, return_attention=True)
        else:
            attention_output = self.attention(normalized)
        tokens = tokens + attention_output
        tokens = tokens + self.mlp(self.norm2(tokens))

        if return_attention:
            return tokens, weights
        return tokens


class TransformerEncoder(nn.Module):
    """Run a sequence of independently parameterized ViT encoder blocks."""

    def __init__(
        self,
        depth: int = 6,
        embed_dim: int = 192,
        num_heads: int = 3,
        mlp_dim: int | None = None,
        qkv_bias: bool = True,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if type(depth) is not int or depth <= 0:
            raise ValueError("depth must be a positive integer.")

        self.blocks = nn.ModuleList(
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                qkv_bias=qkv_bias,
                attn_dropout=attn_dropout,
                mlp_dropout=mlp_dropout,
                proj_dropout=proj_dropout,
                norm_eps=norm_eps,
            )
            for _ in range(depth)
        )

    def forward(
        self, tokens: Tensor, return_attention: bool = False
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        """Return encoded tokens and optionally a list of attention matrices in layer order."""
        if return_attention:
            attention_matrices = []
            for block in self.blocks:
                tokens, weights = block(tokens, return_attention=True)
                attention_matrices.append(weights)
            return tokens, attention_matrices

        for block in self.blocks:
            tokens = block(tokens)
        return tokens
