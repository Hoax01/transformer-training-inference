"""Pre-norm Transformer LM assembled from the assignment's primitive layers."""

from __future__ import annotations

import torch
from torch import nn

from src.attention import GroupedQuerySelfAttention
from src.layers import Embedding, Linear, RMSNorm, SwiGLU


class TransformerBlock(nn.Module):
    """One pre-RMSNorm attention and SwiGLU block."""

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        d_ff: int,
        context_length: int,
        rope_theta: float,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(d_model, norm_eps, device=device, dtype=dtype)
        self.attention = GroupedQuerySelfAttention(
            d_model,
            n_q_heads,
            n_kv_heads,
            context_length,
            rope_theta,
            device=device,
            dtype=dtype,
        )
        self.ffn_norm = RMSNorm(d_model, norm_eps, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attention(
            self.attention_norm(x), token_positions=token_positions
        )
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TransformerLM(nn.Module):
    """Decoder-only language model with untied token and output matrices."""

    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        n_q_heads: int,
        n_kv_heads: int,
        d_ff: int,
        rope_theta: float,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if vocab_size <= 0 or context_length <= 0 or num_layers <= 0:
            raise ValueError("vocab_size, context_length, and num_layers must be positive")
        self.context_length = context_length
        self.token_embedding = Embedding(
            vocab_size, d_model, device=device, dtype=dtype
        )
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    d_model,
                    n_q_heads,
                    n_kv_heads,
                    d_ff,
                    context_length,
                    rope_theta,
                    norm_eps,
                    device=device,
                    dtype=dtype,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model, norm_eps, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(
        self,
        token_ids: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape (batch, sequence)")
        sequence_length = token_ids.shape[-1]
        if not 1 <= sequence_length <= self.context_length:
            raise ValueError("sequence length must be in [1, context_length]")
        x = self.token_embedding(token_ids)
        for block in self.blocks:
            x = block(x, token_positions=token_positions)
        return self.lm_head(self.final_norm(x))
