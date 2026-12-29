"""Load a PA1 model and generate one TinyStories-style completion."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation import generate
from src.model import TransformerLM


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("final_model.pt"))
    parser.add_argument(
        "--tokenizer", type=Path, default=Path("data/tinystories/tokenizer/tokenizer.json")
    )
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = TransformerLM(8_192, 256, 512, 4, 16, 4, 1_344, 10_000.0).to(device)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model" in state:
        state = state["model"]
    model.load_state_dict(state)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not prompt_ids:
        raise ValueError("the prompt must encode to at least one token")
    prompt = torch.tensor(prompt_ids, dtype=torch.long, device=device)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    generated = generate(
        model,
        prompt,
        args.max_new_tokens,
        model.context_length,
        temperature=args.temperature,
        top_p=args.top_p,
        eot_token_id=tokenizer.token_to_id("<|endoftext|>"),
        generator=generator,
    )
    print(tokenizer.decode(generated.cpu().tolist(), skip_special_tokens=False))


if __name__ == "__main__":
    main()
