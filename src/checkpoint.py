"""Exact-resume checkpoint helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO

import torch
from torch import nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    next_step: int,
    train_generator: torch.Generator,
    val_generator: torch.Generator,
    out: str | os.PathLike[str] | BinaryIO,
) -> None:
    """Persist model, optimizer, next update index, and sampler RNG states."""
    if isinstance(next_step, bool) or not isinstance(next_step, int) or next_step < 0:
        raise ValueError("next_step must be a nonnegative integer")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "next_step": next_step,
            "train_generator": train_generator.get_state(),
            "val_generator": val_generator.get_state(),
        },
        out,
    )


def load_checkpoint(
    src: str | os.PathLike[str] | BinaryIO,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_generator: torch.Generator,
    val_generator: torch.Generator,
) -> int:
    """Restore all state needed to continue a checkpointed training run."""
    checkpoint = torch.load(src, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    train_generator.set_state(checkpoint["train_generator"])
    val_generator.set_state(checkpoint["val_generator"])
    next_step = checkpoint["next_step"]
    if isinstance(next_step, bool) or not isinstance(next_step, int) or next_step < 0:
        raise ValueError("checkpoint next_step must be a nonnegative integer")
    return next_step
