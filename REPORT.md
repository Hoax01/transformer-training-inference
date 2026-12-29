# Training and Inference Report

## 1. Training Hyperparameter Exploration

The PA fixes the model architecture, so I kept the required 19,272,192-parameter
configuration: vocabulary size 8,192, context length 256, four Transformer
blocks, model width 512, 16 query heads, four key/value heads, and SwiGLU width
1,344. I used a short two-update CUDA smoke run before the final run. That run
checked that data loading, forward/backward propagation, validation, and
checkpoint writing worked; it was not used as a model-selection result.

For the final run I used the documented schedule rather than changing the fixed
architecture: batch size 16, sequence length 256, 16 gradient-accumulation
microbatches, maximum learning rate 3e-4, minimum learning rate 3e-5, 200 warmup
updates, cosine decay, AdamW betas (0.9, 0.95), weight decay 0.1, and global
gradient clipping at 1.0. The effective batch contained
`16 × 16 × 256 = 65,536` tokens per optimizer update.

The training evidence supported keeping this configuration. Training
cross-entropy fell from 5.086 at update 100 to 1.690 at update 10,000. The
periodic validation loss fell from 2.709 at update 500 to 1.646 at update
10,000. The learning-rate curve follows the warmup and cosine-decay schedule,
while the recorded pre-clip gradient norms remained finite throughout the run.

![Training curves](report_assets/training_curves.png)

## 2. Final Training Run

The final run completed all 10,000 optimizer updates on the TinyStories token
stream. Each sampled training window contained 256 input tokens and 256
next-token targets. Gradient accumulation allowed the run to use the required
effective batch size while keeping the GPU microbatch manageable.

The final logged training loss was 1.689980. The final logged periodic
validation loss was 1.646251; this was computed using the regular validation
logging configuration. The separate standardized validation result is reported
below.

The final model was exported as a CPU FP16 state dictionary. It contains exactly
19,272,192 tensor values and no optimizer or checkpoint metadata.

## 3. Final validation performance

Using a fresh generator seeded with 42, 100 validation batches of 16 sequences
of length 256 produced:

- Mean validation cross-entropy: **1.683037 nats/token**
- Perplexity: **5.381877**

The perplexity was computed as one exponential of the mean cross-entropy:

```text
exp(1.683037) = 5.381877
```

## 4. Inference and Decoding Analysis

I used the prompt `Once upon a time` and generated 100 new tokens with the same
final model under three sampling settings.

### Conservative decoding

Temperature 0.7, top-p 0.9:

> Once upon a time, there was a little boy named Timmy. Timmy loved to play
> outside in the park. One day, he saw a big, scary dog. The dog was barking
> and running towards him. Timmy was scared and didn't know what to do.

This setting produced a focused story with conventional wording and relatively
low variation.

### Default decoding

Temperature 0.8, top-p 0.9:

> Once upon a time, there was a big party. All the animals were happy and
> excited. One day, a little girl named Lucy went to the party. She wore a
> pretty dress and a big hat. The party was very fun.

This setting preserved the simple TinyStories style while allowing a different
story structure and character choice.

### More random decoding

Temperature 1.0, top-p 0.95:

> Once upon a time, there was a little girl named Lily. One day, she went to
> the park with her mom. While they were playing, Lily noticed a big dragonfly
> on the cover. She was scared and didn't know what to do.

The higher temperature produced more unusual continuations. It also introduced
semantic inconsistencies later in the sample, such as an implausible object
being ordered for the character's hand. This shows the usual tradeoff: higher
temperature increases variety but can reduce coherence.

Across the three settings, the model learned the short-sentence vocabulary and
story patterns common in TinyStories. Repetition and occasional semantic drift
remain visible after the fixed 10,000-update training budget.

## Submitted Artifacts

- `final_model.pt`
- `report_assets/training_curves.png`

The model artifact is the FP16 CPU state dictionary corresponding to the model
used for the validation and decoding results above.
