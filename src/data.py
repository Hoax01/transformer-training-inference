"""Memory-mapped TinyStories stream loading and next-token batching."""

from __future__ import annotations

import os
from numbers import Integral
from pathlib import Path

import numpy as np
import torch


def load_token_array(path: str | os.PathLike[str]) -> np.memmap:
    """Open a raw little-endian uint16 token stream without loading it all."""
    token_path = Path(path)
    if not token_path.is_file():
        raise FileNotFoundError(token_path)
    if token_path.stat().st_size % 2:
        raise ValueError("token stream has an odd byte length")
    return np.memmap(token_path, mode="r", dtype=np.dtype("<u2"))


def get_batch(
    dataset: np.ndarray,
    batch_size: int,
    sequence_length: int,
    device: str | torch.device,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample fixed-length next-token windows using the supplied RNG."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if (
        isinstance(sequence_length, bool)
        or not isinstance(sequence_length, Integral)
        or sequence_length <= 0
    ):
        raise ValueError("sequence_length must be a positive integer")
    batch_size = int(batch_size)
    sequence_length = int(sequence_length)
    if dataset.ndim != 1:
        raise ValueError("dataset must be a one-dimensional token stream")
    if len(dataset) < sequence_length + 1:
        raise ValueError("dataset must contain at least sequence_length + 1 tokens")

    starts = torch.randint(
        0,
        len(dataset) - sequence_length,
        (batch_size,),
        generator=generator,
        device=generator.device,
    ).tolist()
    windows = np.stack(
        [
            np.asarray(dataset[start : start + sequence_length + 1], dtype=np.int64)
            for start in starts
        ]
    )
    sampled = torch.from_numpy(windows)
    inputs = sampled[:, :-1].to(device=device, dtype=torch.long)
    targets = sampled[:, 1:].to(device=device, dtype=torch.long)
    return inputs, targets
