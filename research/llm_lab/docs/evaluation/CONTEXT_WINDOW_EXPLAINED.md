# The context window, explained with this project's numbers (Phase 3.6)

A language model reads a fixed number of tokens at once: its **context window**. Nothing outside the window
exists for it. The saved checkpoints of this lab read 64 tokens; a bench prompt is 415 to 1,144 BPE tokens.
This document explains what the window is, what a longer one costs on this laptop (measured, not guessed),
and which window Phase 4 should use.

All measurements come from `research.llm_lab.training.long_context`. The full tables are in
`artifacts/eval/phase_3_6/context_feasibility/feasibility.md`.

## 1. What limits the window

Three things in a GPT have a size tied to the window T.

**1. The position table.** With learned positions the model holds a matrix of shape (T_max, D): one learned
vector per position. A model with T_max = 64 has no vector for position 64. That is why the window of a
trained model cannot be raised in its config.

**2. The attention scores.** In each head, every position scores every earlier position:

```
q, k, v      (B, T, hs)     one head, batch B, head size hs
scores = q kᵀ / √hs       (B, T, T)     <- grows with T²
weights = softmax(mask(scores))  (B, T, T)
out = weights v      (B, T, hs)
```

Training keeps some of these (B, T, T) tensors for the backward pass. One fp32 copy for every head and
layer weighs

```
4 bytes × B × H × T² × L
```

**Example: the nano shape** (H = 4, L = 4) with B = 3 and T = 2,048:

```
4 × 3 × 4 × 2,048² × 4 = 805,306,368 bytes = 768 MB
```

That is per kept copy. At T = 512 with the same tokens per batch (B = 12), it is 192 MB.

**3. Everything else grows linearly in T.** The (B, T, D) activations of each layer, and the
(B, T, V) logits. With V = 4,096 the logits and their gradient are 2 × 4 × B × T × V bytes: 192 MB for
B × T = 6,144.

At a fixed number of tokens per batch (B × T constant), the linear parts stay constant and the attention
part grows in proportion to T.

## 2. How long our data is (BPE-4096 tokens, train and dev splits only)

| Data | Unit | Mean | p90 | p99 | Max | Fits 1,024 | Fits 1,536 | Fits 2,048 |
|---|---|---|---|---|---|---|---|---|
| Bench v0.1, 28 prompts (+128 answer tokens) | prompt | 820 | 1,103 | 1,144 | 1,144 | 64.3% | 100% | 100% |
| Data-quality supplement, 8 prompts (+128) | prompt | 1,422 | 1,565 | 1,565 | 1,565 | 0% | 50% | 100% |
| SFT train, 24,312 | whole conversation | 1,083 | 1,637 | 2,342 | 6,103 | 45.4% | 85.6% | 98.2% |
| SFT dev, 3,106 | whole conversation | 1,074 | 1,801 | 2,613 | 3,846 | 53.9% | 80.0% | 96.0% |
| RL train, 4,731 (+128) | prompt | 1,183 | 1,753 | 2,618 | 3,312 | 29.6% | 70.9% | 93.9% |
| Pretraining train | 4,096-byte chunk | 834 | 1,004 | 1,228 | 2,180 | 91.9% | 99.97% | 100% |
| Pretraining train | whole filing | 58,260 | 104,068 | 183,590 | 556,510 | 0.2% | 1.0% | 1.6% |

Lengths are in tokens, without any reserve. Percentiles are nearest-rank. For prompts (bench, data quality,
RL), the fit columns add 128 tokens for the answer; whole conversations already contain their answer.

Reading the table:

- **Every bench prompt fits 1,536.** The data-quality prompts need 2,048.
- **A whole SFT conversation must fit in one window** for training without truncation. 2,048 keeps 98% of
  them; 1,024 keeps fewer than half.
- **Pretraining does not need whole filings in one window.** A model learns from a continuous stream, cut
  into windows. A longer window only changes how far back each position can look. Filings are long enough,
  58,260 tokens on average, to fill any window.
- **Bytes per token.** The pretraining text has 4.37 bytes per token. Bench prompts have 1.97 and the
  data-quality prompts 1.70, because tables of figures, dates and ids split into short tokens. Prompts are long in tokens because they
  are made of numbers.

## 3. What a training step costs on this MacBook Air (M5, 16 GB)

**Setup.**

- 6,144 tokens per micro-batch (B = 12, 6, 4 and 3 at the four windows), AdamW, vocabulary 4,096,
  random tokens.
- Median of 5 steps after 2 warm-up steps.
- Each configuration ran in its own process, capped at 60% of the 12,124 MB working set Metal recommends,
  so 7,274 MB. Out of memory means "did not fit under the cap".
- "MB" is 2^20 bytes, read right after the forward pass, when every activation for backward is held.
- The measurement was run twice. The second run is the one saved and shown; it overwrote the first, which
  agreed with it within about 3% when the two were compared at the time.

| Model | T | Attention | Dropout | Checkpointing | s/step | tokens/s | MB after forward |
|---|---|---|---|---|---|---|---|
| nano 1.9 M | 512 | hand-written | 0.1 | no | 0.077 | 79,470 | 871 |
| nano | 2,048 | hand-written | 0.1 | no | 0.213 | 28,905 | 2,469 |
| nano | 2,048 | fused (SDPA) | 0.1 | no | 0.187 | 32,911 | 2,150 |
| nano | 2,048 | hand-written | 0 | no | 0.184 | 33,453 | 1,503 |
| nano | 2,048 | fused (SDPA) | 0 | no | **0.158** | **38,815** | **1,183** |
| nano | 2,048 | fused (SDPA) | 0.1 | yes | 0.274 | 22,448 | 235 |
| small 6.9 M | 512 | hand-written | 0.1 | no | 0.258 | 23,788 | 2,237 |
| small | 1,536 | fused (SDPA) | 0 | no | 0.397 | 15,493 | 2,596 |
| small | 2,048 | hand-written | 0.1 | no | out of memory | | |
| small | 2,048 | fused (SDPA) | 0.1 | no | out of memory | | |
| small | 2,048 | hand-written | 0 | no | 0.578 | 10,627 | 4,129 |
| small | 2,048 | fused (SDPA) | 0 | no | **0.485** | **12,663** | **3,173** |
| small | 2,048 | fused (SDPA) | 0.1 | yes | 0.840 | 7,318 | 326 |

What the measurements say:

1. **Dropout is expensive at long T, because of the attention weights.** The model has one dropout rate,
   applied to the embeddings, the attention weights, the projections and the MLP.
   - For nano at T = 2,048, setting it to 0 saved 39% to 45% of the memory held after the forward pass, and
     14% to 16% of the time.
   - With dropout 0.1 the small model does not fit at 2,048 under the cap; with dropout 0 it uses 3,173 MB.

   The saving is almost all the attention weights' dropout, which keeps a dropped fp32 copy of every
   (B, H, T, T) weight matrix and a one-byte mask:

   ```
   nano, B = 3, H = 4, L = 4, T = 2,048:   (4 + 1) bytes × 3 × 4 × 2,048² × 4 = 960 MB predicted
   measured saving: 2,469 − 1,503 = 966 MB (hand-written), 2,150 − 1,183 = 967 MB (SDPA)
   small, B = 4, H = 8, L = 6, T = 1,536:  2,160 MB predicted, 2,178 and 2,181 MB measured
   ```

   The other dropout masks have the shape (B, T, D), a few MB at these sizes.
2. **The fused kernel helps, but it is not a flash-attention kernel here.** At T = 2,048 and dropout 0, SDPA
   used 21% to 23% less memory and was 14% to 16% faster than the hand-written heads. It still holds about one
   (B, H, T, T) fp32 tensor per layer for backward.
3. **Gradient checkpointing is the large memory lever.** It cuts the memory after the forward pass to
   235 MB (nano) and 326 MB (small) at any T, and costs 38% to 47% more time than the same configuration
   without it, where that fits. It is what lets the small
   model train at 2,048 with dropout 0.1.
4. **bf16 autocast** gave the small model 21% more tokens per second at T = 512, 11% at 1,024 and 6% at
   1,536 (at 2,048 it did not fit with dropout 0.1). For nano it changed speed by −2% to +2%. Memory
   fell by only 2.5% to 7%: the weights and the optimizer state stay fp32, and autocast keeps softmax,
   normalisation and the loss in fp32.

### The prediction, checked

Before running, `estimate_bytes` predicted each configuration from a formula:

- 16 bytes per parameter;
- 10 (B, T, D) and 2 (B, T, F) tensors per layer;
- 3 (B, H, T, T) tensors per layer for hand-written attention, **none** for SDPA;
- 2 (B, T, V) for the logits.

How it compared with the measurements:

| Case | Predicted | Measured | Verdict |
|---|---|---|---|
| Hand-written attention, dropout 0.1 | | | within 11% to 20%, a slight overestimate |
| SDPA, nano, T = 2,048, dropout 0 | 440 MB | 1,183 MB | refuted: SDPA on MPS keeps about one T² tensor |
| SDPA, nano, T = 2,048, dropout 0.1 | 440 MB | 2,150 MB | refuted: dropout adds about one more |

That is the point of predicting first: the formula was wrong in one specific term, and the measurement
says which.

## 4. How long Phase 4 pretraining would take

At the measured short-run speeds, one pass over the 84.5 million tokens of the whole train split (the token
files built so far hold its first 120 MB, 27.5 million tokens, about 12 minutes at the nano speed):

| Shape and window | tokens/s | One pass |
|---|---|---|
| nano, T = 2,048, SDPA, dropout 0 | 38,815 | 84.5 M / 38,815 = 2,178 s, about 36 min |
| small, T = 1,536, SDPA, dropout 0 | 15,493 | about 1.5 hours |
| small, T = 2,048, SDPA, dropout 0 | 12,663 | about 1.9 hours |

These speeds come from 5-step runs. A fanless laptop slows down under sustained load, so plan for more,
and checkpoint (Section 2 of [MODEL_REPAIR_GUIDE.md](MODEL_REPAIR_GUIDE.md)) so a long run can stop and
resume. Phase 4A measured the slowdown for the configured nano update (4 sequences in 2 passes). It ran
at 37,260 tokens/s for the first minutes and at 31,628 after 9 minutes, 84.9% of the start. That makes
one pass over 84.5 M tokens about 38 to 45 minutes ([PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md),
Section 3.2).

## 5. Recommendation for Phase 4

- **Window 2,048 BPE tokens.**
  - It fits all 28 bench prompts and all 8 data-quality prompts with 128 answer tokens.
  - It keeps 98% of SFT conversations whole.
  - 1,536 is the cheaper fallback: all bench prompts, 86% of SFT.
- **Dropout 0**, **fused attention**, and **gradient checkpointing** only if a larger shape does not fit.
  - The memory case for dropout 0 is measured above.
  - The quality case is an argument, still to be checked: a single pass over 84.5 M tokens sees each token
    about once, so there is little to overfit. The train and validation curves of the first run will show
    whether that holds.
  - A separate rate for the attention weights would keep the other dropouts. It is not implemented,
    because nothing measured yet asks for it.
- **Choose the tokens per update on purpose**, and reach it with `accumulated_step`. Phase 3 used 2,048
  (nano: 32 sequences of 64) and 8,192 (small: 32 of 256). At T = 2,048 one sequence is already 2,048
  tokens; 8 micro-batches of 4 sequences would be 65,536. The best size at the new window is itself an
  experiment.
- **Rotary positions and tied embeddings as ablations.** Each costs one training run to judge. Neither can
  be judged without one.
- **Do not extend an existing checkpoint by changing its config.** The saved checkpoints have 64-position
  tables. A Phase 4 model is trained at its window from the start.

## 6. Commands

```bash
.venv-research/bin/python -m research.llm_lab.training.long_context --only lengths      # 16 s
.venv-research/bin/python -m research.llm_lab.training.long_context --only memory       # a few minutes, MPS
.venv-research/bin/python -m research.llm_lab.training.long_context --only components
.venv-research/bin/python -m research.llm_lab.training.long_context --combine           # one report
```

## 7. Interview questions

1. **Why does attention memory grow with T², and when does it stop mattering?** Each of T positions scores
   T positions, so the scores have T² entries per head. At short T the linear terms (D, the MLP width, the
   vocabulary) dominate. For nano at 6,144 tokens per batch, one kept copy of the scores already equals the
   logits at T = 512 (192 MB each), and it doubles with every doubling of T.
2. **Your memory formula disagreed with the device by 2.7×. What do you do?** Trust the device, find the
   term that is wrong (here: "the fused kernel keeps no T² tensor"), test it with one targeted run (here:
   dropout on and off), and write down the corrected model. Do not tune the formula until it agrees.
3. **Why compare configurations at the same tokens per batch?** Because tokens per second and memory per
   token are what a training budget is spent on. Comparing at the same batch size would hide the T² effect
   behind a 4× difference in tokens.
4. **What does gradient checkpointing trade, exactly?** Memory for the activations of every layer, against
   one extra forward pass of each block during backward. Here that cost 38% to 47% more time.
