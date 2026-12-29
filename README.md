# Transformer Training and Inference

A PyTorch implementation of a small decoder-only Transformer for CS 5326 Advanced Generative AI and Agents.

## Implementation

- Grouped-query attention and rotary positional embeddings
- SwiGLU feed-forward layers and Transformer blocks
- AdamW training, gradient accumulation, scheduling and checkpointing
- Autoregressive generation and training metric plots

## Results

The training report records a 10,000-update run with validation loss of 1.646 at the final update. See [REPORT.md](REPORT.md) and the [training curves](report_assets/training_curves.png).

## Project layout

- `src/` contains the model, training and generation code.
- `tests/adapters.py` contains the assignment adapter.
- `final_model.pt` is the exported model checkpoint.

The source and checkpoint are included as submitted. Training requires PyTorch and the token data described by the training script.
