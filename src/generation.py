"""Temperature and nucleus sampling for autoregressive text generation."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.attention import softmax


def generate(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    context_length: int,
    *,
    temperature: float = 1.0,
    top_p: float = 1.0,
    eot_token_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Generate a completion while retaining the original prompt and model mode."""
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if isinstance(context_length, bool) or not isinstance(context_length, int) or context_length <= 0:
        raise ValueError("context_length must be a positive integer")
    if not hasattr(model, "context_length"):
        raise ValueError("model must expose its context_length")
    if model.context_length != context_length:
        raise ValueError("context_length must equal model.context_length")
    temperature = float(temperature)
    top_p = float(top_p)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if prompt_ids.ndim != 1 or prompt_ids.dtype != torch.long or prompt_ids.numel() == 0:
        raise ValueError("prompt_ids must be a non-empty one-dimensional torch.long tensor")
    first_parameter = next(model.parameters(), None)
    if first_parameter is None:
        raise ValueError("model must have parameters to determine its device")
    if prompt_ids.device != first_parameter.device:
        raise ValueError("prompt_ids must be on the model's device")
    if max_new_tokens == 0:
        return prompt_ids.clone()

    was_training = model.training
    generated = prompt_ids.clone()
    model.eval()
    try:
        with torch.inference_mode():
            for _ in range(max_new_tokens):
                context = generated[-context_length:].unsqueeze(0)
                logits = model(context)[:, -1, :].squeeze(0).to(torch.float32)
                probabilities = softmax(logits / temperature, dim=-1)
                sorted_probabilities, sorted_indices = probabilities.sort(descending=True)
                cumulative = sorted_probabilities.cumsum(dim=-1)
                remove = cumulative - sorted_probabilities >= top_p
                filtered = sorted_probabilities.masked_fill(remove, 0.0)
                filtered = filtered / filtered.sum()

                sample_distribution = filtered
                if generator is not None:
                    sample_distribution = filtered.to(generator.device)
                sampled_rank = torch.multinomial(
                    sample_distribution, num_samples=1, generator=generator
                ).to(device=sorted_indices.device)
                next_token = sorted_indices.gather(0, sampled_rank).reshape(1)
                generated = torch.cat((generated, next_token.to(generated.device)))
                if eot_token_id is not None and int(next_token.item()) == eot_token_id:
                    break
    finally:
        model.train(was_training)
    return generated
