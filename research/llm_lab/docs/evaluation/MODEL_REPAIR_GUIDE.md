# Model repair guide (Phase 3.6)

What was repaired in the model, training and evaluation code, and how each repair is tested. The diagnosis
is in [PHASE_3_6_ROOT_CAUSE_ANALYSIS.md](PHASE_3_6_ROOT_CAUSE_ANALYSIS.md). Each section follows the same
plan: what was wrong, the repair, the maths and tensor shapes, a small worked example, before and after,
the command to run, and interview questions.

Nothing here retrained a model. No training run was started in this phase.

---

## 1. The strict context policy (`bench/context.py`, `bench/solvers.py`, `bench/runner.py`)

**What was wrong.** The model solver cut every prompt to its last `block_size` tokens without saying so.
All 28 prompts then became the same 64 characters.

**The repair.** Before generation, the real prompt is encoded with the model's own tokenizer, and the
solver checks

```
prefix + prompt + reserve <= capacity                                    (1)
```

- `capacity` is the model's window (`block_size`).
- `reserve` is the declared answer allowance: 160 characters for the character models, 128 tokens in the
  BPE budget.
- If (1) fails, `context.require_fit` raises `ContextOverflow`. The runner records the scenario as
  **blocked** with the code `context_overflow`, and never calls the model.

Blocked scenarios are counted over the original denominator:

```
attempted + blocked = 28,      passed + failed = attempted
```

A blocked scenario is neither a pass nor a failure. Its key is never read.

**Shapes.**

| Tensor | Shape |
|---|---|
| Prompt ids | (1, T_prompt) |
| Model input when (1) holds | (1, T_prompt), at most (1, capacity) |
| Generation adds one token per step | (1, T_prompt + t) |

`reserve` keeps T_prompt + t <= capacity for every t <= reserve. So the window never has to drop the start
of the prompt while the answer is written.

**Worked example.** The longest bench prompt is 1,144 BPE tokens with its answer prefix. With 128 tokens
reserved:

| Window | Check | Result |
|---|---|---|
| 1,024 | 1,144 + 128 = 1,272 > 1,024 | blocked |
| 1,536 | 1,272 <= 1,536 | fits |

The same check over all 28 prompts: a window of 1,024 fits 18 of 28, and a window of 1,536 fits all 28.

**Audit fields.** Each scenario also gets an `Audit` record:

- token count, visible tokens and the share retained;
- whether the question, the as-of date, every row, every passage and the answer contract are visible (from
  byte spans of the rendered prompt);
- characters the tokenizer cannot represent;
- a digest of the exact token ids given to the model (SHA-256, first 16 hex characters): equal digests
  mean identical input tensors.

**Before and after.**

| | Before | After |
|---|---|---|
| nano_gpt:best on 28 scenarios | 28 attempted, 0 passed, 1 distinct input | 0 attempted, 28 blocked, 0 failed |

The old behaviour is still available as `nano_gpt:best@truncate`, labelled as historical, so Phase 3.5
reproduces exactly.

**Tests.** `test_bench_context.py` (12 tests) covers:

- the exact boundary, and one token over it;
- prompts that differ only in a value or a cutoff;
- a negative control: appending a unique id to each prompt makes the inputs distinct without making the
  question visible, so it cannot pass the visibility check;
- the solver reproducing the defect under `truncate`;
- a model refusing more than its window.

`test_bench_terminal.py::test_strict_policy_blocks_what_does_not_fit_and_never_calls_the_model` replaces the
model's `forward` with a function that fails if it is called.

**Disclosed test change.** The existing terminal test of a saved checkpoint now selects
`policy="truncate"` explicitly, with a comment. Its assertions did not change. Under the new default it
would see 28 blocked scenarios instead of the historical run it was written for.

**Command.**

```bash
.venv-research/bin/python -m research.llm_lab.bench.context
.venv-research/bin/python -m research.llm_lab.bench          # then: context nano_gpt:best QMB-023
```

**Interview questions.**

1. *Why reserve room for the answer, rather than only checking the prompt?* Because a decoder that runs
   out of window while it writes must drop the oldest tokens. With a full window, the oldest tokens are the
   question.
2. *Why count blocked scenarios in the denominator?* Removing them would report a pass rate over the
   scenarios that happen to be short. That is selection on a property correlated with difficulty.

---

## 2. Checkpoint persistence (`training/checkpointing.py`, `training/scaling_study.py`)

**What was wrong.** The Phase 3 scaling study kept the best weights only in memory (`best["state"]`), so no
BPE model from that phase exists. Its `.npz` files hold per-chunk losses for evaluation, not weights. The
brief warned exactly against assuming that evaluation arrays contain trained weights.

**The repair.** One format, `quantmind-checkpoint/1`, written atomically and loaded safely.

| Saved | Why |
|---|---|
| `state_dict`, `model_config` | the weights, and the shape needed to rebuild the model (same keys as before) |
| optimizer state (latest only) | AdamW's m and v; without them a resumed run takes different steps |
| schedule (lr, min_lr, warm-up, steps) | the learning rate at step s depends on the whole schedule |
| RNG state: torch, Python, NumPy, named generators, MPS | the next batch and the next dropout mask |
| step, metrics, history | where to resume and what has been measured |
| tokenizer identity (SHA-256 of the file) | a checkpoint is useless with another tokenizer; `check_tokenizer` refuses a mismatch |
| dataset identity (RECEIPT.json version and SHA-256) | which data the weights saw |
| git commit | which code wrote it |

- **Atomic write.** Write to a temporary file in the same folder, then `os.replace`. A crash leaves either
  the old file or the new one, never half a file. A test simulates the crash.
- **Safe load.** `torch.load(..., weights_only=True)`. A pickle that would run code is refused, and so are
  an old format, a truncated file and a missing file. All are tested.
- **best.pt and latest.pt.** `best.pt` is written when validation improves, without optimizer state.
  `latest.pt` is written at every evaluation, with everything needed to resume.

**Maths: sizes, computed from the parameter counts.** fp32 weights take 4 bytes per parameter, and AdamW
adds two more fp32 tensors, m and v.

| Model | Parameters | best.pt (weights only) | latest.pt (weights + m + v) |
|---|---|---|---|
| nano (BPE) | 1,852,672 | 1,852,672 × 4 = 7.4 MB | × 12 = 22 MB |
| small (BPE) | 6,901,248 | 27.6 MB | 83 MB |

**Resumption, exactly.** With dropout 0.2, a 12-step run saved at step 6, reloaded into a fresh model with
different seeds, and continued gives the same weights, bit for bit, as a run that never stopped. A negative
control shows the same run without the saved RNG state ends differently. So the test can fail. For the scaling study, `training_step` is made
to raise at call 31, after the evaluation at step 20 was saved; the run resumes from step 20 and ends with
the same history (timings aside), final numbers, sample and memorisation figures.

**Command.**

```bash
.venv-research/bin/python -m research.llm_lab.training.scaling_study --arm bpe4096:10000000:nano --resume
```

An interrupted arm continues from its `latest.pt`; `--all` resumes by itself. This shows the flag only: no
run was started in Phase 3.6.

**Interview questions.**

1. *Why is resuming from weights alone not enough?* AdamW's update divides by the square root of v. A
   fresh v of zeros makes the first resumed steps far larger than the ones the run would have taken. The
   data order and the dropout masks also change without the RNG state.
2. *Why `weights_only=True`?* A full pickle can execute code when it is loaded. A checkpoint is data and
   should load as data.

---

## 3. Long-context options for the GPT (`models/gpt.py`, `models/attention.py`, `models/fused_attention.py`)

All of these are off by default. `GPTConfig()` is still the original model, the Phase 2 configuration
still has exactly 816,705 parameters, and the five saved checkpoints still load (tested).

What justifies each option:

- fused attention and checkpointing: a memory measurement
  ([CONTEXT_WINDOW_EXPLAINED.md](CONTEXT_WINDOW_EXPLAINED.md));
- rotary positions and tying: a parameter count. Their effect on quality needs a training run, so they are
  ablations, not defaults.

### 3a. Fused attention: `GPTConfig(attention="sdpa")`

**Why.** The hand-written heads keep a (T_max, T_max) mask buffer in every head of every layer: 4,194,304
floats, or 16 MiB, per head at T = 2,048. They also build the (B, T, T) score matrix explicitly.

**What.** The same weights (`heads.<i>.query/key/value`, `proj`), but all heads go through one call to
`F.scaled_dot_product_attention(q, k, v, is_causal=True)`. It lives in its own file, so that
`attention.py` stays written out by hand, as the Phase 2 test requires.

```
x (B, T, D) -> q, k, v (B, H, T, hs) -> SDPA, causal -> (B, H, T, hs) -> (B, T, D) -> proj
```

A model saved with one attention loads into the other: a load hook drops or supplies the mask buffers, the
only state that differs. A state missing only some masks still fails, as it should.

**Measured.**

- Same outputs within 1e-5 and same gradients within 1e-5 (tests).
- nano at T = 2,048, with dropout 0:
  - 1,183 MB after the forward pass, against 1,503 MB for the hand-written heads;
  - 0.158 s per step, against 0.184 s.

### 3b. Rotary positions: `GPTConfig(position="rope")`

**Why.** A learned table of shape (block_size, D) cannot be extended. Rotary embeddings (Su et al., 2021)
have no table, so a model trained at T = 2,048 carries no 2,048 × D position parameters, which is 262,144
for D = 128.

**Maths.** For each pair of features (x_2m, x_2m+1) at position p, with θ_m = 10000^(−2m / hs):

```
[x'_2m  ]   [cos pθ_m   −sin pθ_m] [x_2m  ]
[x'_2m+1] = [sin pθ_m    cos pθ_m] [x_2m+1]          q' = R(p)q,  k' = R(p)k
```

Rotations satisfy R(i)ᵀ R(j) = R(j − i), so

```
q'_i · k'_j = q_iᵀ R(i)ᵀ R(j) k_j = q_iᵀ R(j − i) k_j
```

The attention score depends on the distance j − i, not on where the pair sits. Lengths are preserved,
because rotations are orthogonal.

**Worked example.** Take head size 4, so θ_0 = 1 and θ_1 = 10000^(−1/2) = 0.01. The vector
x = (1, 0, 1, 0) at position 2 becomes

```
(cos 2, sin 2, cos 0.02, sin 0.02) = (−0.4161, 0.9093, 0.9998, 0.0200)
```

The test `test_rotary_pairs_match_a_hand_computation` checks exactly this. Another test checks the
distance property at shifts of 1, 7 and 30.

**Measured.** In this implementation rotary positions cost 4% to 10% more time per step, with memory
unchanged, because the rotation is not fused. Whether they improve the loss can only be measured in a training run.

### 3c. Weight tying: `GPTConfig(tie_weights=True)`

**What.** `lm_head.weight` *is* `token_embedding.weight`: one (V, D) matrix that reads tokens in and scores
them out (Press and Wolf, 2017).

- For the BPE nano shape this saves V × D = 4,096 × 128 = 524,288 parameters, 28% of 1,852,672.
- For the small shape it saves 1,048,576, 15% of 6,901,248.

A load hook refuses an untied state in a tied model. Without it, the copy would silently keep whichever of
the two matrices loaded last. The quality effect needs a training run.

### 3d. Gradient checkpointing: `GPTConfig(checkpoint=True)`

**What.** Each block's activations are dropped after the forward pass and recomputed in the backward pass
(`torch.utils.checkpoint`, non-reentrant). The random state is preserved, so the dropout masks are
identical. The gradients are identical too: a test compares them, with dropout 0.2.

**Measured.**

| Model, T = 2,048 | After the forward pass | Time per step |
|---|---|---|
| nano, without checkpointing | 2,150 MB | 0.187 s |
| nano, with checkpointing | 235 MB | 0.274 s (+47%) |
| small, with checkpointing | 326 MB | 0.840 s |
| small, without checkpointing, dropout 0.1 | out of memory under a 7.3 GB cap | |

The checkpointed figure taken after the forward pass misses the memory used while blocks are recomputed
during the backward pass. For that small run, the Metal driver held 2,201 MB when the measured steps ended.

### 3e. Gradient accumulation: `train_gpt.accumulated_step(..., micro_batches=k)`

**Maths.** For k equal pieces of a batch,

```
mean over the batch of loss = (1/k) Σ_i mean over piece i of loss
=> ∇(batch loss) = Σ_i ∇((1/k) × piece-i loss)
```

`backward()` adds into `.grad`, so k backward passes on loss / k leave the full-batch gradient. Clipping and
the optimizer step then happen once.

**Worked example.** A batch of 8 split into 4 pieces of 2 gives the same loss (relative error 1e-5), the
same gradient norm (1e-4) and the same updated weights (1e-6) as one step on all 8. A negative control
shows that forgetting the 1/k multiplies the gradient norm by exactly 4.

**Why it matters here.** At T = 2,048 the memory of a step grows with the batch: nano needed 1.2 to 2.5 GB
for 3 sequences. Accumulation reaches a larger update, such as 8 micro-batches of 4 sequences, while
holding only one micro-batch at a time.

### Measured and not adopted

- **RMSNorm.** On MPS, PyTorch's `nn.RMSNorm` took 2.66 ms forward and backward on a (6,144, 256)
  activation, against 1.84 ms for `nn.LayerNorm`.
- **SwiGLU.** At equal parameters (525,312 against 525,568), SwiGLU took 9.92 ms against 8.74 ms for the
  GELU MLP.
- **Why neither was adopted.** Both are adopted at large scale for quality, and quality cannot be measured
  without a training run. On this device neither is faster.
- **Mixed precision.** bf16 autocast gave the small shape 21% more tokens per second at T = 512, falling to
  6% at T = 1,536, and changed nano's speed by −2% to +2%. It is measured only, and not wired into
  training: a loss-parity check against fp32 must come first. Phase 4A ran that check on the configured
  update. Over 40 updates bf16 followed fp32 within 0.00047 in loss, and it was 2% to 5% slower, so
  training stays in fp32 ([PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md), Section 3.5).

**Command.**

```bash
.venv-research/bin/python -m pytest research/llm_lab/tests/test_long_context.py
```

**Interview questions.**

1. *Why can you not raise `block_size` on a trained model with learned positions?* Positions at and beyond
   the old `block_size` have no trained embedding. The new rows would be random, and the old checkpoint's
   table would not even load into the new shape.
2. *Does RoPE let a model read longer texts than it was trained on?* Not reliably. The relative property
   holds at any length, but the model never learned what to do with distances it never saw. Extending
   beyond the training length needs scaling methods and some fine-tuning at the new length.
3. *Checkpointing makes training slower. When is it still the right choice?* When the alternative is not
   fitting at all, or a micro-batch too small to use the device well. For nano at T = 2,048 it cost 47% more
   time and cut the memory held after the forward pass by 89%.

---

## 4. The strict verifier

Described in [EVALUATION_INTEGRITY.md](EVALUATION_INTEGRITY.md): version `0.2-strict`, beside the
unchanged 0.1.
