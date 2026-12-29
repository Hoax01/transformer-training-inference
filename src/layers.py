"""Low-level layers used by the PA1 Transformer."""

from __future__ import annotations

import math

import torch
from torch import nn


class Linear(nn.Module):
    """Bias-free linear map over the final tensor dimension."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, device=device, dtype=dtype)
        )
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0.0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected final input dimension {self.in_features}, got {x.shape[-1]}"
            )
        return x @ self.weight.transpose(-1, -2)


class Embedding(nn.Module):
    """Learned lookup table for integer token IDs."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError("num_embeddings and embedding_dim must be positive")
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        )
        nn.init.trunc_normal_(self.weight, mean=0.0, std=1.0, a=-3.0, b=3.0)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """Root-mean-square normalization with a learned gain and no bias."""

    def __init__(
        self,
        d_model: int,
        norm_eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if norm_eps < 0 or not math.isfinite(norm_eps):
            raise ValueError("norm_eps must be finite and nonnegative")
        self.d_model = d_model
        self.norm_eps = norm_eps
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d_model:
            raise ValueError(
                f"expected final input dimension {self.d_model}, got {x.shape[-1]}"
            )
        output_dtype = x.dtype
        if x.dtype in (torch.float16, torch.bfloat16):
            work = x.to(torch.float32)
        else:
            work = x
        rms_scale = torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + self.norm_eps)
        gain = self.weight.to(dtype=work.dtype)
        return (work * rms_scale * gain).to(dtype=output_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    """Sigmoid-weighted linear unit, SiLU(x) = x * sigmoid(x)."""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """Position-wise gated feed-forward network with bias-free projections."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError("d_model and d_ff must be positive")
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.up = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.down = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate(x)
        return self.down(silu(gate) * self.up(x))
