"""Training, validation, metrics, and final-artifact helpers for PA1."""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn

from src.checkpoint import load_checkpoint, save_checkpoint
from src.data import get_batch
from src.optim import cross_entropy, get_lr_cosine_schedule, gradient_clipping


def evaluate_validation(
    model: nn.Module,
    validation_tokens,
    *,
    batch_size: int,
    sequence_length: int,
    num_batches: int,
    device: str | torch.device,
    generator: torch.Generator,
) -> float:
    """Average CE over sampled validation batches and restore the prior mode."""
    if num_batches <= 0:
        raise ValueError("num_batches must be positive")
    was_training = model.training
    losses: list[float] = []
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(num_batches):
                x, y = get_batch(
                    validation_tokens,
                    batch_size,
                    sequence_length,
                    device,
                    generator,
                )
                losses.append(float(cross_entropy(model(x), y).item()))
    finally:
        model.train(was_training)
    return math.fsum(losses) / num_batches


def evaluate_standardized_validation(
    model: nn.Module,
    validation_tokens,
    device: str | torch.device,
) -> tuple[float, float]:
    """Run the assignment's fresh seed-42, 100-batch final evaluation."""
    generator = torch.Generator(device="cpu").manual_seed(42)
    mean_loss = evaluate_validation(
        model,
        validation_tokens,
        batch_size=16,
        sequence_length=256,
        num_batches=100,
        device=device,
        generator=generator,
    )
    return mean_loss, math.exp(mean_loss)


def export_final_model(model: nn.Module, path: str | os.PathLike[str]) -> None:
    """Write the required CPU FP16 model-only state dictionary."""
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != 19_272_192:
        raise ValueError(
            "final_model.pt requires the fixed 19,272,192-parameter architecture; "
            f"this model has {parameter_count:,} parameters"
        )
    state = {
        name: tensor.detach().cpu().to(torch.float16)
        if tensor.is_floating_point()
        else tensor.detach().cpu()
        for name, tensor in model.state_dict().items()
    }
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, out_path)


def train_model(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    train_tokens,
    validation_tokens,
    *,
    batch_size: int,
    sequence_length: int,
    gradient_accumulation_steps: int,
    num_steps: int,
    learning_rate_max: float,
    learning_rate_min: float,
    warmup_steps: int,
    cosine_steps: int,
    max_grad_norm: float,
    eval_interval: int,
    log_interval: int,
    checkpoint_interval: int,
    num_validation_batches: int,
    device: str | torch.device,
    train_generator: torch.Generator,
    val_generator: torch.Generator,
    checkpoint_path: str | os.PathLike[str] | None,
    resume_path: str | os.PathLike[str] | None = None,
    metrics_path: str | os.PathLike[str] | None = None,
) -> list[dict[str, Any]]:
    """Train by optimizer update, following PA1's accumulation/eval ordering."""
    for name, value in (
        ("batch_size", batch_size),
        ("sequence_length", sequence_length),
        ("gradient_accumulation_steps", gradient_accumulation_steps),
        ("num_steps", num_steps),
        ("eval_interval", eval_interval),
        ("log_interval", log_interval),
        ("checkpoint_interval", checkpoint_interval),
        ("num_validation_batches", num_validation_batches),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    model_context = getattr(model, "context_length", None)
    if model_context is not None and sequence_length > model_context:
        raise ValueError("sequence_length cannot exceed model.context_length")
    if cosine_steps <= warmup_steps:
        raise ValueError("cosine_steps must be greater than warmup_steps")

    next_step = 0
    if resume_path is not None:
        next_step = load_checkpoint(
            resume_path, model, optimizer, train_generator, val_generator
        )
    if next_step > num_steps:
        raise ValueError("checkpoint next_step exceeds num_steps")

    metrics: list[dict[str, Any]] = []
    csv_writer = None
    csv_file = None
    if metrics_path is not None:
        metrics_file = Path(metrics_path)
        metrics_file.parent.mkdir(parents=True, exist_ok=True)
        append_metrics = resume_path is not None
        needs_header = (
            not append_metrics
            or not metrics_file.exists()
            or metrics_file.stat().st_size == 0
        )
        csv_file = metrics_file.open(
            "a" if append_metrics else "w", newline="", encoding="utf-8"
        )
        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=(
                "completed_steps",
                "train_loss",
                "validation_loss",
                "learning_rate",
                "gradient_norm",
            ),
        )
        if needs_header:
            csv_writer.writeheader()

    try:
        for step in range(next_step, num_steps):
            model.train()
            learning_rate = get_lr_cosine_schedule(
                step,
                learning_rate_max,
                learning_rate_min,
                warmup_steps,
                cosine_steps,
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)

            accumulated_loss = 0.0
            for _ in range(gradient_accumulation_steps):
                x, y = get_batch(
                    train_tokens,
                    batch_size,
                    sequence_length,
                    device,
                    train_generator,
                )
                microbatch_loss = cross_entropy(model(x), y)
                (microbatch_loss / gradient_accumulation_steps).backward()
                accumulated_loss += float(microbatch_loss.detach().item())
            train_loss = accumulated_loss / gradient_accumulation_steps
            gradient_norm = gradient_clipping(model.parameters(), max_grad_norm)
            optimizer.step()

            completed_steps = step + 1
            final_step = completed_steps == num_steps
            should_validate = final_step or completed_steps % eval_interval == 0
            should_log = should_validate or completed_steps % log_interval == 0
            should_checkpoint = final_step or completed_steps % checkpoint_interval == 0

            validation_loss = None
            if should_validate:
                validation_loss = evaluate_validation(
                    model,
                    validation_tokens,
                    batch_size=batch_size,
                    sequence_length=sequence_length,
                    num_batches=num_validation_batches,
                    device=device,
                    generator=val_generator,
                )

            if should_log:
                record = {
                    "completed_steps": completed_steps,
                    "train_loss": train_loss,
                    "validation_loss": validation_loss,
                    "learning_rate": learning_rate,
                    "gradient_norm": gradient_norm,
                }
                metrics.append(record)
                validation_text = (
                    "" if validation_loss is None else f" val_loss={validation_loss:.6f}"
                )
                print(
                    f"step={completed_steps}/{num_steps} "
                    f"train_loss={train_loss:.6f}{validation_text} "
                    f"lr={learning_rate:.8g} grad_norm={gradient_norm:.6f}",
                    flush=True,
                )
                if csv_writer is not None:
                    csv_writer.writerow(record)
                    csv_file.flush()

            if should_checkpoint and checkpoint_path is not None:
                checkpoint_file = Path(checkpoint_path)
                checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
                save_checkpoint(
                    model,
                    optimizer,
                    completed_steps,
                    train_generator,
                    val_generator,
                    checkpoint_file,
                )
    finally:
        if csv_file is not None:
            csv_file.close()
    return metrics
