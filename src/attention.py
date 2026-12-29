"""Stable softmax and attention operations for the PA1 Transformer."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.layers import Linear
from src.rope import RotaryPositionalEmbedding


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Numerically stable softmax along ``dim``."""
    if x.numel() == 0:
        raise ValueError("softmax cannot normalize an empty dimension")
    shifted = x - x.amax(dim=dim, keepdim=True)
    exp_values = shifted.exp()
    return exp_values / exp_values.sum(dim=dim, keepdim=True)


def scaled_dot_product_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute scaled dot-product attention with optional True-means-allowed mask."""
    if queries.ndim < 2 or keys.ndim < 2 or values.ndim < 2:
        raise ValueError("queries, keys, and values must have sequence and feature dimensions")
    if queries.shape[-1] != keys.shape[-1]:
        raise ValueError("query and key feature dimensions must match")
    if keys.shape[-2] != values.shape[-2]:
        raise ValueError("key and value sequence dimensions must match")
    if keys.shape[-2] == 0:
        raise ValueError("attention requires at least one key")

    batch_shapes = [queries.shape[:-2], keys.shape[:-2], values.shape[:-2]]
    if mask is not None:
        if mask.dtype != torch.bool:
            raise TypeError("attention mask must have boolean dtype")
        if mask.ndim < 2:
            raise ValueError("attention mask must have query and key dimensions")
        if mask.shape[-2:] != (queries.shape[-2], keys.shape[-2]):
            raise ValueError("attention mask sequence dimensions do not match")
        batch_shapes.append(mask.shape[:-2])
    try:
        torch.broadcast_shapes(*batch_shapes)
    except RuntimeError as error:
        raise ValueError("leading batch dimensions must be broadcastable") from error

    scores = torch.einsum("...qd,...kd->...qk", queries, keys) / math.sqrt(
        queries.shape[-1]
    )
    if mask is not None:
        mask = mask.to(device=scores.device)
        try:
            expanded_mask = torch.broadcast_to(mask, scores.shape)
        except RuntimeError as error:
            raise ValueError("attention mask is not broadcastable to the scores") from error
        if not torch.all(expanded_mask.any(dim=-1)):
            raise ValueError("every query must have at least one unmasked key")
        scores = scores.masked_fill(~expanded_mask, -torch.inf)
    probabilities = softmax(scores, dim=-1)
    return torch.einsum("...qk,...kv->...qv", probabilities, values)


class GroupedQuerySelfAttention(nn.Module):
    """Causal RoPE self-attention supporting MHA, GQA, and MQA."""

    def __init__(
        self,
        d_model: int,
        n_q_heads: int,
        n_kv_heads: int,
        context_length: int,
        rope_theta: float,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_q_heads <= 0 or n_kv_heads <= 0:
            raise ValueError("model and head counts must be positive")
        if d_model % n_q_heads != 0:
            raise ValueError("d_model must be divisible by n_q_heads")
        if n_q_heads % n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads")
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_q_heads
        if self.head_dim % 2:
            raise ValueError("head_dim must be even for adjacent-pair RoPE")
        self.group_size = n_q_heads // n_kv_heads
        self.context_length = context_length

        self.q_proj = Linear(d_model, n_q_heads * self.head_dim, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, n_kv_heads * self.head_dim, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, n_kv_heads * self.head_dim, device=device, dtype=dtype)
        self.out_proj = Linear(n_q_heads * self.head_dim, d_model, device=device, dtype=dtype)
        self.rope = RotaryPositionalEmbedding(
            rope_theta, self.head_dim, context_length, device=device
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must have shape (batch, sequence, d_model)")
        batch_size, sequence_length, _ = x.shape
        if not 1 <= sequence_length <= self.context_length:
            raise ValueError("sequence length must be in [1, context_length]")
        if token_positions is None:
            token_positions = torch.arange(sequence_length, device=x.device)

        # [B,S,Hq,Dh] -> [B,Hkv,G,S,Dh]; the Hkv/G order is the
        # canonical query-head order (h * group_size + r).
        q = self.q_proj(x).reshape(
            batch_size, sequence_length, self.n_kv_heads, self.group_size, self.head_dim
        ).permute(0, 2, 3, 1, 4)
        k = self.k_proj(x).reshape(
            batch_size, sequence_length, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v_proj(x).reshape(
            batch_size, sequence_length, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        q = self.rope(q, token_positions)
        k = self.rope(k, token_positions)
        scores = torch.einsum("bhgqd,bhkd->bhgqk", q, k) / math.sqrt(self.head_dim)
        causal_mask = torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
            device=x.device,
        ).tril()
        probabilities = softmax(scores.masked_fill(~causal_mask, -torch.inf), dim=-1)
        grouped_output = torch.einsum("bhgqk,bhkd->bhgqd", probabilities, v)
        output = grouped_output.permute(0, 3, 1, 2, 4).reshape(
            batch_size, sequence_length, self.d_model
        )
        return self.out_proj(output)
