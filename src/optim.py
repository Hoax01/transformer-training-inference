"""Loss and optimization utilities for PA1."""

from __future__ import annotations

import math
from collections.abc import Iterable
from numbers import Integral

import torch
from torch import nn


def cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Stable mean negative log likelihood for integer class targets."""
    if logits.ndim < 1:
        raise ValueError("logits must have a vocabulary dimension")
    if targets.shape != logits.shape[:-1]:
        raise ValueError("targets shape must match the leading logits dimensions")
    if targets.dtype not in {
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    }:
        raise TypeError("targets must have an integer dtype")
    if targets.numel() == 0:
        raise ValueError("cross entropy requires at least one target")
    target_logits = logits.gather(-1, targets.to(torch.long).unsqueeze(-1)).squeeze(-1)
    return (torch.logsumexp(logits, dim=-1) - target_logits).mean()


def _validate_hyperparameters(
    lr: float, betas: tuple[float, float], eps: float, weight_decay: float
) -> tuple[float, tuple[float, float], float, float]:
    try:
        lr_value = float(lr)
        eps_value = float(eps)
        decay_value = float(weight_decay)
    except (TypeError, ValueError) as error:
        raise ValueError("lr, eps, and weight_decay must be real scalars") from error
    if not math.isfinite(lr_value) or lr_value < 0:
        raise ValueError("lr must be finite and nonnegative")
    if not math.isfinite(eps_value) or eps_value < 0:
        raise ValueError("eps must be finite and nonnegative")
    if not math.isfinite(decay_value) or decay_value < 0:
        raise ValueError("weight_decay must be finite and nonnegative")
    if not isinstance(betas, (tuple, list)) or len(betas) != 2:
        raise ValueError("betas must be a pair")
    beta_values = (float(betas[0]), float(betas[1]))
    if any(not math.isfinite(beta) or beta < 0 or beta >= 1 for beta in beta_values):
        raise ValueError("each beta must be in [0, 1)")
    return lr_value, beta_values, eps_value, decay_value


class AdamW(torch.optim.Optimizer):
    """AdamW with per-parameter update counts and decoupled weight decay."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        lr, betas, eps, weight_decay = _validate_hyperparameters(
            lr, betas, eps, weight_decay
        )
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            _validate_hyperparameters(
                group["lr"], group["betas"], group["eps"], group["weight_decay"]
            )

    def step(self, closure=None):
        validated_groups = [
            _validate_hyperparameters(
                group["lr"], group["betas"], group["eps"], group["weight_decay"]
            )
            for group in self.param_groups
        ]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        with torch.no_grad():
            for group, (lr, betas, eps, weight_decay) in zip(
                self.param_groups, validated_groups, strict=True
            ):
                beta1, beta2 = betas
                for parameter in group["params"]:
                    grad = parameter.grad
                    if grad is None:
                        continue
                    if grad.layout != torch.strided:
                        raise RuntimeError("AdamW does not support sparse gradients")

                    state = self.state[parameter]
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(parameter)
                        state["exp_avg_sq"] = torch.zeros_like(parameter)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    step = state["step"]
                    bias_correction1 = 1.0 - beta1**step
                    bias_correction2 = 1.0 - beta2**step
                    parameter.mul_(1.0 - lr * weight_decay)
                    numerator = exp_avg / bias_correction1
                    denominator = (exp_avg_sq / bias_correction2).sqrt().add_(eps)
                    parameter.addcdiv_(numerator, denominator, value=-lr)
        return loss


def get_lr_cosine_schedule(
    step: int,
    learning_rate_max: float,
    learning_rate_min: float,
    warmup_steps: int,
    cosine_steps: int,
) -> float:
    """Linear warmup followed by cosine decay and a fixed minimum-rate floor."""
    for name, value in (("step", step), ("warmup_steps", warmup_steps), ("cosine_steps", cosine_steps)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
    step = int(step)
    warmup_steps = int(warmup_steps)
    cosine_steps = int(cosine_steps)
    if step < 0:
        raise ValueError("step must be nonnegative")
    if warmup_steps < 0 or cosine_steps <= warmup_steps:
        raise ValueError("require 0 <= warmup_steps < cosine_steps")
    lr_max = float(learning_rate_max)
    lr_min = float(learning_rate_min)
    if not math.isfinite(lr_max) or not math.isfinite(lr_min):
        raise ValueError("learning rates must be finite")
    if lr_min < 0 or lr_min > lr_max:
        raise ValueError("require 0 <= learning_rate_min <= learning_rate_max")

    if warmup_steps > 0 and step < warmup_steps:
        return lr_max * step / warmup_steps
    if step > cosine_steps:
        return lr_min
    progress = (step - warmup_steps) / (cosine_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr_min + cosine * (lr_max - lr_min)


def gradient_clipping(
    parameters: Iterable[nn.Parameter], max_l2_norm: float
) -> float:
    """Clip available gradients by a single global L2 scale factor."""
    max_norm = float(max_l2_norm)
    if not math.isfinite(max_norm) or max_norm <= 0:
        raise ValueError("max_l2_norm must be finite and positive")
    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    if not gradients:
        return 0.0
    accumulation_dtype = (
        torch.float64
        if any(gradient.dtype == torch.float64 for gradient in gradients)
        else torch.float32
    )
    squared_norm = torch.zeros(
        (), device=gradients[0].device, dtype=accumulation_dtype
    )
    for gradient in gradients:
        squared_norm.add_(
            gradient.detach()
            .to(device=squared_norm.device, dtype=accumulation_dtype)
            .square()
            .sum()
        )
    total_norm = float(squared_norm.sqrt().item())
    if total_norm > max_norm:
        scale = max_norm / total_norm
        with torch.no_grad():
            for gradient in gradients:
                gradient.mul_(scale)
    return float(total_norm)
