"""Adjacent-pair Rotary Position Embedding."""

from __future__ import annotations

import math

import torch
from torch import nn


_INTEGER_DTYPES = {
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
}


class RotaryPositionalEmbedding(nn.Module):
    """Apply position-dependent rotations to adjacent coordinates in each head."""

    def __init__(
        self,
        rope_theta: float,
        head_dim: int,
        context_length: int,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even integer")
        if context_length <= 0:
            raise ValueError("context_length must be positive")
        if rope_theta <= 0 or not math.isfinite(rope_theta):
            raise ValueError("rope_theta must be finite and positive")
        self.head_dim = head_dim
        self.context_length = context_length

        pair_indices = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inverse_frequencies = rope_theta ** (-pair_indices / head_dim)
        positions = torch.arange(context_length, dtype=torch.float32, device=device)
        angles = positions[:, None] * inverse_frequencies[None, :]
        self.register_buffer("cos_cached", angles.cos(), persistent=False)
        self.register_buffer("sin_cached", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError("x must have sequence and head_dim dimensions")
        if x.shape[-1] != self.head_dim:
            raise ValueError(
                f"head_dim mismatch: expected {self.head_dim}, got {x.shape[-1]}"
            )
        if token_positions.ndim < 1:
            raise ValueError("token_positions must have a sequence dimension")
        if token_positions.dtype not in _INTEGER_DTYPES:
            raise TypeError("token_positions must have an integer dtype")
        sequence_length = x.shape[-2]
        if token_positions.shape[-1] != sequence_length:
            raise ValueError("token_positions sequence length does not match x")

        input_batch_dims = x.ndim - 2
        position_batch_dims = token_positions.ndim - 1
        if position_batch_dims > input_batch_dims:
            raise ValueError("token_positions leading dimensions cannot broadcast to x")
        for position_size, input_size in zip(
            token_positions.shape[:-1], x.shape[:-2], strict=False
        ):
            if position_size not in (1, input_size):
                raise ValueError("token_positions leading dimensions cannot broadcast to x")

        positions = token_positions.to(device=self.cos_cached.device, dtype=torch.long)
        if positions.numel() and (
            torch.any(positions < 0) or torch.any(positions >= self.context_length)
        ):
            raise ValueError(
                f"token positions outside [0, {self.context_length})"
            )
        missing_batch_dims = input_batch_dims - position_batch_dims
        if missing_batch_dims:
            positions = positions.reshape(
                *positions.shape[:-1],
                *((1,) * missing_batch_dims),
                sequence_length,
            )
        cos = self.cos_cached[positions].to(device=x.device)
        sin = self.sin_cached[positions].to(device=x.device)

        original_dtype = x.dtype
        work = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
        even = work[..., 0::2]
        odd = work[..., 1::2]
        cos = cos.to(dtype=work.dtype)
        sin = sin.to(dtype=work.dtype)
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return rotated.flatten(-2).to(dtype=original_dtype)
