# Transformer Training and Inference

A PyTorch implementation of a small decoder-only Transformer.

## Setup and quick start

Use Python 3.11 or newer. Install a PyTorch build appropriate for your CPU or CUDA environment, then install the remaining dependencies.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell instead
# .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.train --help
python -m src.generate --help
```

The exported `final_model.pt` is included. Text generation also needs the matching tokenizer JSON, which is not included. Supply its path explicitly.

```bash
python -m src.generate --weights final_model.pt --tokenizer /path/to/tokenizer.json --prompt "Once upon a time"
```

Training expects raw little-endian uint16 token streams. Pass matching TinyStories training and validation files. The following short run checks the training path and exports a checkpoint.

```bash
python -m src.train --train-path /path/to/train.bin --validation-path /path/to/validation.bin --num-steps 2 --export-model-path checkpoints/smoke.pt
```

The default training schedule runs 10,000 updates. Use `--device cpu` or `--device cuda` to select hardware.

## Implementation

- Grouped-query attention and rotary positional embeddings
- SwiGLU feed-forward layers and Transformer blocks
- AdamW training, gradient accumulation, scheduling and checkpointing
- Autoregressive generation and training metric plots

## Results

The training report records a 10,000-update run with validation loss of 1.646 at the final update. See [REPORT.md](REPORT.md) and the [training curves](report_assets/training_curves.png).

## Project layout

- `src/` contains the model, training and generation code.
- `tests/adapters.py` contains the training interface adapter.
- `final_model.pt` is the exported model checkpoint.

The source and exported checkpoint are included. Training requires PyTorch and the token data described by the training script.

