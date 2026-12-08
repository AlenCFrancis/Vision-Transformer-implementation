"""Multi-head self-attention as described in ViT Appendix A."""

import torch
from torch import Tensor, nn


class MultiHeadSelfAttention(nn.Module):
    """Apply self-attention to a batch of token sequences."""

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        qkv_bias: bool = True,
        proj_bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        for name, value in (("embed_dim", embed_dim), ("num_heads", num_heads)):
            if type(value) is not int or value <= 0:
                raise ValueError(name + " must be a positive integer.")
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads.")
        for name, bias in (("qkv_bias", qkv_bias), ("proj_bias", proj_bias)):
            if not isinstance(bias, bool):
                raise ValueError(name + " must be a boolean.")
        for name, probability in (("attn_dropout", attn_dropout), ("proj_dropout", proj_dropout)):
            if type(probability) not in (float, int) or not 0.0 <= probability <= 1.0:
                raise ValueError(name + " must be a probability between 0 and 1.")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_bias)
        self.projection = nn.Linear(embed_dim, embed_dim, bias=proj_bias)
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.proj_dropout = nn.Dropout(proj_dropout)

    def forward(self, tokens: Tensor, return_attention: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Return projected tokens and, optionally, per-head weights before dropout."""
        if tokens.ndim != 3:
            raise ValueError("Expected a token tensor with shape (B, N, D).")
        batch_size, sequence_length, embed_dim = tokens.shape
        if embed_dim != self.embed_dim:
            raise ValueError(
                "Expected embedding dimension " + str(self.embed_dim) + ", got " + str(embed_dim) + "."
            )
        if sequence_length == 0:
            raise ValueError("Expected at least one token in each sequence.")

        qkv = self.qkv(tokens).reshape(batch_size, sequence_length, 3, self.num_heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)

        # Compute logits in float32 for low-precision inputs to avoid float16 overflow.
        with torch.autocast(device_type=query.device.type, enabled=False):
            if query.dtype in (torch.float16, torch.bfloat16):
                query, key = query.float(), key.float()
            scores = (query @ key.transpose(-2, -1)) * self.scale
            weights = scores.softmax(dim=-1)

        heads = self.attn_dropout(weights).to(value.dtype) @ value
        combined = heads.transpose(1, 2).reshape(batch_size, sequence_length, self.embed_dim)
        output = self.proj_dropout(self.projection(combined))
        if return_attention:
            return output, weights
        return output
