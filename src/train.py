"""Command-line training program for the fixed PA1 Transformer LM."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_token_array
from src.model import TransformerLM
from src.optim import AdamW
from src.training import (
    evaluate_standardized_validation,
    export_final_model,
    train_model,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=Path("data/tinystories/data/train.bin"))
    parser.add_argument(
        "--validation-path", type=Path, default=Path("data/tinystories/data/validation.bin")
    )
    parser.add_argument("--checkpoint-path", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--metrics-path", type=Path, default=Path("runs/metrics.csv"))
    parser.add_argument("--export-model-path", type=Path)
    parser.add_argument("--num-steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--learning-rate-max", type=float, default=3e-4)
    parser.add_argument("--learning-rate-min", type=float, default=3e-5)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--cosine-steps", type=int, default=9_999)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=500)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--num-validation-batches", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--vocab-size", type=int, default=8_192)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--n-q-heads", type=int, default=16)
    parser.add_argument("--n-kv-heads", type=int, default=4)
    parser.add_argument("--d-ff", type=int, default=1_344)
    parser.add_argument("--rope-theta", type=float, default=10_000.0)
    parser.add_argument("--norm-eps", type=float, default=1e-5)
    return parser


def main() -> None:
    args = _parser().parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    train_tokens = load_token_array(args.train_path)
    validation_tokens = load_token_array(args.validation_path)

    model = TransformerLM(
        args.vocab_size,
        args.context_length,
        args.d_model,
        args.num_layers,
        args.n_q_heads,
        args.n_kv_heads,
        args.d_ff,
        args.rope_theta,
        args.norm_eps,
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=args.learning_rate_max,
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    train_generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    val_generator = torch.Generator(device="cpu").manual_seed(args.seed + 2)

    train_model(
        model,
        optimizer,
        train_tokens,
        validation_tokens,
        batch_size=args.batch_size,
        sequence_length=args.sequence_length,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_steps=args.num_steps,
        learning_rate_max=args.learning_rate_max,
        learning_rate_min=args.learning_rate_min,
        warmup_steps=args.warmup_steps,
        cosine_steps=args.cosine_steps,
        max_grad_norm=args.max_grad_norm,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        checkpoint_interval=args.checkpoint_interval,
        num_validation_batches=args.num_validation_batches,
        device=device,
        train_generator=train_generator,
        val_generator=val_generator,
        checkpoint_path=args.checkpoint_path,
        resume_path=args.resume,
        metrics_path=args.metrics_path,
    )

    if (
        args.num_steps == 10_000
        and args.sequence_length == 256
        and args.context_length == 256
        and args.vocab_size == 8_192
        and args.d_model == 512
        and args.num_layers == 4
        and args.n_q_heads == 16
        and args.n_kv_heads == 4
        and args.d_ff == 1_344
    ):
        mean_loss, perplexity = evaluate_standardized_validation(
            model, validation_tokens, device
        )
        print(
            f"standardized_val_loss={mean_loss:.6f} "
            f"perplexity={perplexity:.6f}",
            flush=True,
        )
    if args.export_model_path is not None:
        export_final_model(model, args.export_model_path)


if __name__ == "__main__":
    main()
