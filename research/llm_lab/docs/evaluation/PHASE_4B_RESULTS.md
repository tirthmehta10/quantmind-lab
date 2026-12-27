# Phase 4B: the first pretraining run of the financial GPT

The first Phase 4 training run, approved by the owner on 2026-12-26 after the Phase 4A benchmarks: the
nano GPT trained once from scratch on 10-K text, then evaluated, tried in the playground and given the
benchmark scenarios. Section 1 was written before the run started and was not changed afterwards;
the later sections report what happened.

## 1. Pre-registration (written before the run)

### 1.1 The question and what would answer it

**Question.** Trained once from fresh weights for 3,355 updates (27.5 M tokens processed), does the
nano GPT (2,106,624 parameters, BPE-4,096, a 2,048-token window) predict 10-K text from companies it never
saw better than a Kneser-Ney n-gram fitted to the same training text?

**Measure.** Bits per byte on the Phase 3 validation text: the first 2 MB of the `val` split, 552 chunks
from 59 companies, none of them in the training text. A paired difference per company with a 95%
bootstrap interval (`eval/corpus_eval.py`, 2,000 draws). The GPT wins only if the whole interval of
"GPT minus n-gram" is below zero.

**Baselines, stated before the run.**

| Baseline | Value | Status |
|---|---|---|
| Uniform over 4,096 tokens | ln 4,096 = 8.3178 nats per token | closed form |
| The same model untrained (seed 1337) | expected first loss 8.343 nats per token (`pretrain.py` docstring) | measured in section 4 |
| Kneser-Ney, order 8, fitted to the **same 120 MB** as the GPT | not yet measured: recomputed after the run, same protocol as E09 | section 4 |
| Kneser-Ney, order 8, fitted to the first 100 MB (E09) | 0.954 bits per byte on this validation text | historical; per-chunk scores saved |
| Phase 3 nano GPT, 64-token window, 100 MB, 24,000 updates (E09) | 1.001 bits per byte on this validation text | historical; per-chunk scores saved, weights not kept |

The historical n-gram was fitted to 100 MB, and this GPT reads 120 MB. So the n-gram is fitted again to
the same 120 MB before the two are compared. The evaluation text and scoring stay exactly those of E09,
so the historical figures can still be compared, chunk for chunk.

**Prediction, made before the run.** The GPT will not beat the 120 MB n-gram overall. At 100 MB the n-gram
led by 0.047 (E09), and the count model's advantage was stored repeated wording (E11). This run processes
fewer tokens than the Phase 3 nano did: 27.5 M against 49.2 M. The GPT should lead on the validation
text that does not repeat the training text (E11: −0.036 at 100 MB). No prediction is made against the
Phase 3 nano: the 2,048-token window should help it, and the smaller number of tokens processed should
hurt it.

### 1.2 The data, verified before the run

| Fact | Value | How it was checked |
|---|---|---|
| Corpus | `artifacts/datasets/pretrain/v1`: 10-K text, train years 2016–2018, selection 2019, test 2020 (sealed) | `docs/data/DATASET_INVENTORY.md`; receipt SHA-256 `ebb76db3…58de4a` |
| Full train split | 369,632,937 bytes, 101,326 chunks, 1,314 companies, 84,534,649 BPE tokens | chunk index; token count measured in Phase 3.6 (`long_context --only lengths`) |
| **What this run reads** | **the first 119,999,482 bytes of the train split: 32,942 chunks, 1,279 companies, 27,483,606 tokens** | `tokens/bpe4096/train/index.json`; `pretrain.open_data` |
| Share of the full split | 32.5% of the bytes, the chunks and the tokens | the two rows above |
| Is it the 100 MB subset? | **No.** It is the 120 MB prefix written to token files in Phase 3.7. It contains the Phase 3 100 MB subset (22,897,124 tokens) and 20 MB more | the 100 MB view's token count in E09's report |
| Is it the full corpus? | **No.** 67.5% of the train split is not in the token files and cannot be read by this run | as above |
| Tokens per update | 4 sequences × 2,048 tokens = 8,192 | config |
| Effective batch | 4 sequences (8,192 tokens) per optimizer update | config |
| Gradient accumulation | 2 micro-batches of 2 sequences; the gradient equals that of the whole batch | `test_long_context.py` |
| Total tokens processed | 3,355 × 8,192 = 27,484,160 | arithmetic |
| Equivalent epochs, by count | 1.00002 of the 120 MB view; 0.325 of the full split | tokens processed ÷ tokens in the view |
| **Distinct training tokens the run predicts** | **17,398,959 positions: 63.31% of the view** (Poisson expectation 63.22%) | `training/coverage.py`, which replays the run's exact window draws |
| How often each position is a target | never 36.69%, once 37.01%, twice 18.30%, three times 6.05%, four or more 1.94% (at most 7) | the same replay |
| Distinct text predicted | 76,014,280 bytes: 63.35% of the view, **20.6% of the full train split** | the same replay |
| Chunks and companies reached | 24,854 of 32,942 chunks have at least one target token; 15,955 are covered completely. 1,268 of 1,279 companies are reached | the same replay |
| Vocabulary in the view | 3,989 of the 4,096 ids occur; 107 never do | `coverage.token_types` |
| Dev selection view (chooses `best.pt`) | 4,428 chunks, 3,725,923 tokens, 69 companies, after leaving out 1,064 of 5,492 dev chunks: the 2 benchmark companies (138 chunks) and 933 near-duplicate chunk ids (7 counted under both) | `pretrain.open_data`; exclusion file SHA-256 `e601932a…22488a` |
| Companies shared with training | dev 0 of 73; val 0 of 65; val_seen 106 of 110 (by design) | company ids of each split against the train view |
| Benchmark text in training | none: no bench passage or answer is in the pretraining train text | `docs/data/CONTAMINATION_AUDIT.md` |
| Sealed test split | not opened: `TokenStream` refuses it (`data.locked.guard`) | `test_pretrain.py` |

"One epoch" here would be wrong in two ways. The run's windows start at random positions, drawn with
replacement, so it processes as many tokens as the 120 MB view holds. Even so, 36.7% of that view is
never a target, and 26.3% is a target twice or more. And the view itself is a third of the corpus.
The honest description is **about 0.63 of the 120 MB prefix seen at least once, and about a fifth of
the corpus**.

### 1.3 The configuration

The configuration is the one validated in Phase 3.7 and benchmarked in Phase 4A, unchanged:
`configs/pretrain_nano_2048.json`, SHA-256 `4850820b…bf34506`.

| Part | Setting |
|---|---|
| Model | `QuantMindNanoGPT`: 4 layers, 4 heads, D 128, feed-forward 512, learned positions, fused attention (SDPA), dropout 0, untied output; 2,106,624 parameters |
| Tokenizer | BPE, 4,096 ids (`bpe4096.json`, SHA-256 `4bf124f5…62d492b`) |
| Window | 2,048 tokens |
| Precision and device | fp32 on the Apple M-series GPU (MPS), with 50% of the recommended working set as the memory cap (6,062 MiB) |
| Optimizer | AdamW (PyTorch's default implementation, not fused; betas 0.9 and 0.99). Weight decay 0.1 on the 2-D parameters (weight matrices and embedding tables), none on biases and LayerNorm gains. Gradient clipping at norm 1.0 (`train_gpt.make_optimizer`) |
| Learning rate | linear warm-up from 1e-5 at update 0 to 1e-3 at update 99, then cosine down to 1e-4 at update 3,355 (`train_gpt.lr_at`) |
| Seeds | weights 1337, training windows 1338, evaluation windows 2026 |
| Evaluation | every 250 updates and at the end: 32 dev windows of 2,048 tokens (65,536 tokens), the same windows each time |
| Not used | `torch.compile`, bf16, fused AdamW, any architecture change |

Code: commit `b96e04f`, plus two uncommitted Phase 4B changes made before the run, neither of which
touches the arithmetic:

- `training/pretrain.py` (SHA-256 `e6df3bf0…04549af`) now writes a progress line. It gives the loss
  averaged over the last 25 updates and its perplexity, the tokens processed, the throughput, the
  memory, the time elapsed and the time left. The driver now also has `--keep-every`, and it refuses a
  new run into a directory that holds a run's checkpoints.
- `training/coverage.py` is new. It produced the coverage rows above.

The test suite passed after both changes: 888 tests.

### 1.4 Expected duration

Phase 4A timed this configuration along its sustained curve, from a cool start: 13.4 minutes,
including 15 evaluations and 14 saves. The early (cool) speed gives 12.4 minutes and the hot speed 14.6.

### 1.5 What is watched during the run, and what stops it

| Risk | Watched by | Rule |
|---|---|---|
| NaN or infinite loss or gradient norm | the driver checks every update | it stops at once; nothing is saved from that state |
| Exploding gradients | the pre-clip gradient norm of every update | reported if a norm after warm-up exceeds 10 times the run's median; clipping at 1.0 bounds the step |
| Memory pressure | MPS memory in every row, and system swap and memory pressure every 30 s | the memory cap turns a leak into an error instead of swapping |
| Unexpected slowdown | throughput every 25 updates, and the thermal state every 30 s | compared with the Phase 4A curve (37,260 tokens/s falling to 31,628) |
| Overfitting | dev loss every 250 updates against the mean training loss | reported if dev rises at two evaluations in a row |
| Data leakage | the dev exclusions, the sealed split guard, and the company overlap | all checked above, before the run |
| Sleep, power | `caffeinate -i` for the run's lifetime; mains power checked before the start | the run does not start on battery |

The run is not stopped for being slow. It stops only on its guards or a memory error.

### 1.6 What happens after the run

1. Check `best.pt`, `latest.pt` and the kept step checkpoints: safe loading (`weights_only`), the state
   they hold, and inference from each.
2. Score the best and final checkpoints, the untrained model and the 120 MB n-gram on the E09 views.
   Report bits per byte, perplexity, the training-text, unseen-company and seen-company views, paired
   intervals, the E11 repetition groups (against the 120 MB), copy rates and recall probes, and the loss
   by position in the window.
3. Generate from the eight prompts the owner chose, in the playground.
4. Run the benchmark's development scenarios on the trained checkpoint and sort the answers by kind of error.

---

## 2. The run

### 2.1 What ran

The run started at 22:56:50 MST on 2026-12-26 and the trainer exited at 23:09:42. At the start the Mac
was on mains power, low-power mode was off and the thermal state was nominal, and `caffeinate -i` held a
sleep assertion for the trainer (`artifacts/eval/phase_4b/conditions_start.txt`). The SHA-256 of
`training/pretrain.py` and of the configuration at launch were those of section 1.3, at commit `b96e04f`.

| | Value |
|---|---|
| Updates | 3,355 (numbered 0 to 3,354), as approved |
| Tokens processed | 27,484,160 = 3,355 × 8,192 |
| Training loop | 766.9 s = 12.8 minutes: 759.8 s of updates, 3.3 s for the 15 evaluations, the rest for saves. Predicted: 13.4 minutes (12.4 to 14.6) |
| First loss | 8.3504 nats per token (ln V = 8.3178; predicted 8.3434). The smoke test's first update (E32) gave the same value with the same seeds and data |
| Last 25 updates | mean training loss 3.579 nats per token |
| Best development checkpoint | update 3,355. Dev improved at every evaluation, so `best.pt` is the final state |

One step happened in a different order from the plan. Section 1.1 said the 120 MB n-gram would be fitted
after the run. It was fitted at 19:44, after section 1 was written (14:04) and before the run started. It
reads only the training text, with the E09 protocol, and nothing from the GPT. The order changes nothing in
the comparison.

### 2.2 Training and development loss

The training loss is the mean of the 25 updates before each evaluation. Dev is the same 32 windows of
2,048 tokens at every evaluation, from companies the model never trained on.

| Update | Tokens processed | Training loss | Dev loss (nats) | Dev perplexity | Dev bits per byte |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | | 8.3488 | 4,225.3 | 2.7709 |
| 250 | 2,048,000 | 4.9501 | 5.0035 | 148.9 | 1.6606 |
| 500 | 4,096,000 | 4.5008 | 4.5940 | 98.9 | 1.5247 |
| 750 | 6,144,000 | 4.3378 | 4.4572 | 86.2 | 1.4793 |
| 1,000 | 8,192,000 | 4.1944 | 4.3164 | 74.9 | 1.4326 |
| 1,250 | 10,240,000 | 4.1217 | 4.2149 | 67.7 | 1.3989 |
| 1,500 | 12,288,000 | 4.0325 | 4.1258 | 61.9 | 1.3693 |
| 1,750 | 14,336,000 | 4.0001 | 4.0520 | 57.5 | 1.3448 |
| 2,000 | 16,384,000 | 3.8672 | 3.9763 | 53.3 | 1.3197 |
| 2,250 | 18,432,000 | 3.8063 | 3.9255 | 50.7 | 1.3028 |
| 2,500 | 20,480,000 | 3.8243 | 3.8735 | 48.1 | 1.2856 |
| 2,750 | 22,528,000 | 3.7099 | 3.8383 | 46.4 | 1.2739 |
| 3,000 | 24,576,000 | 3.6686 | 3.8118 | 45.2 | 1.2651 |
| 3,250 | 26,624,000 | 3.7076 | 3.7911 | 44.3 | 1.2582 |
| 3,355 | 27,484,160 | 3.5790 | 3.7813 | 43.9 | 1.2550 |

Dev fell at every evaluation, by 0.0098 nats over the last 105 updates, so the model was still learning
when the schedule ended. Training loss stayed below dev by between 0.05 and 0.14 nats, with no trend, until
the last evaluation, where the gap was 0.20. The last training mean is the lowest of the run, and a mean of
25 batches moves by up to 0.13 between evaluations. One wider gap is therefore no sign of overfitting.
Training text comes from other companies than dev, so some gap is expected.

At the end the driver also scored dev with the Phase 3.7 exclusions put back, for the record only: 3.7123
nats (1.2139 bits per byte), against 3.7813 without them. Those are different windows, so this is not a
controlled comparison. The direction is the expected one: the excluded chunks are near-duplicates and the
benchmark's companies.

### 2.3 Learning rate, gradients and clipping

The rates used were 10⁻⁵ at update 0, 2 × 10⁻⁵ at 1, 10⁻³ at 99 and 100, 8.406 × 10⁻⁴ at 1,000,
5.502 × 10⁻⁴ at 1,727 and 1.0000002 × 10⁻⁴ at 3,354: exactly `lr_at`.

| Updates | Median gradient norm (before clipping) | Updates clipped (norm above 1.0) |
|---|---:|---:|
| 0 to 99 (warm-up) | 0.871 | 13 of 100 |
| 100 to 1,217 | 0.640 | 2 of 1,118 |
| 1,218 to 2,335 | 0.851 | 85 of 1,118 |
| 2,336 to 3,354 | 1.063 | 790 of 1,019 |

The largest norm was 1.873, at update 3,271. That is 2.2 times the median after warm-up (0.844), far from
the 10-times rule. Nothing exploded, and the loss kept falling. But the norm rose steadily once the learning
rate began to fall. From update 2,382 on, more than half of every 100 updates were clipped. Clipping this
frequent changes AdamW's steps less than it seems. AdamW divides each step by the root of a running average
of squared gradients (β₂ = 0.99, roughly the last 100 updates). A scale shared by most gradients in that
window therefore largely cancels, and clipping mostly weighs the longest gradients less than their
neighbours. The run did not measure the effect. Rising gradient norms late in a decaying
schedule are often reported for normalised networks trained with weight decay. One proposed mechanism is
that decay shrinks weights whose outputs are normalised, which makes their gradients larger. This run did
not test that.

### 2.4 Speed, memory, heat and power

| | Value |
|---|---|
| Median update | 0.2207 s after the first: 37,118 tokens per second |
| Speed by 250-update block (median) | 36,490 for the first. Then 37,085 to 37,699 for updates 250 to 2,499, and 35,364, 34,069, 33,396 and 33,287 in the last four blocks |
| Thermal state | nominal until 23:03:54 (7 minutes in), then fair until the end. The last block ran 11% slower than the blocks before update 2,500. The Phase 4A sustained test lost 15% (37,260 to 31,628) |
| GPU memory | 32 MiB held between updates: weights, gradients and AdamW's two moments, 2.1 M × 16 bytes. 869 MiB at the peak of an update; 2,141 MiB held by the Metal driver. The cap of 6,062 MiB was never approached |
| Trainer process | 135 to 171 MiB resident and about 5% of a CPU core, sampled every 30 s; 473 MiB at its own peak |
| System | swap 6,710 MiB in use at launch by other programs and 6,646 MiB at the last sample. At least 38% of memory free. Mains power in all 26 samples |

One measurement went wrong. The launcher's `system.log` was meant to sample the trainer's memory and CPU,
but it sampled caffeinate's helper process (1 MiB, 0% CPU). On macOS, `caffeinate -i command` runs the
command in the process it was started as and forks a helper. A second sampler, started during the run, read
the trainer itself (`trainer_process.log`), and the driver's own memory columns were unaffected.

### 2.5 What the monitoring found

| Risk | What happened |
|---|---|
| NaN or infinite values | none; the driver's checks never fired |
| Exploding gradients | none: the largest norm was 1.873, 2.2 times the median |
| Memory pressure | none: swap flat, at least 38% of memory free, the GPU cap far away |
| Unexpected slowdown | only the expected thermal one, smaller than in Phase 4A |
| Overfitting | none: dev fell at all 14 evaluations after update 0 |
| Data leakage | the exclusions applied as registered (dev selection 4,428 chunks, 69 companies); training read only the train view; the sealed test split was not opened |
| Sleep, power | mains power throughout; the sleep assertion held for the whole run |

---

## 3. The checkpoints

All 16 files are in `artifacts/checkpoints/pretrain_nano_2048/` (git-ignored): 392.6 MB, or 374.4 MiB. They
are `best.pt`, `latest.pt`, and one full checkpoint every 250 updates plus one at 3,355 (`step_000250.pt` to
`step_003355.pt`). The folder was new. The driver refuses to start a run in a folder that holds one, and
the 12 earlier checkpoint files had the same SHA-256 after the run as before it.

| File | Step | Size | SHA-256 (first 16) | Holds |
|---|---:|---:|---|---|
| `best.pt` | 3,355 | 8.46 MB | `1eaefd9d286efd01` | weights, schedule, tokenizer identity, dataset fingerprint, run configuration, and the dev score that chose it. No optimizer or random state: this is the file to use the model |
| `latest.pt` | 3,355 | 25.75 MB | `79d3375c14eb223c` | everything needed to continue (below) |
| `step_003355.pt` | 3,355 | 25.75 MB | `8f63e98680ab3e2a` | the same as `latest.pt`, kept |
| `step_000250.pt` … `step_003250.pt` | 250 … 3,250 | 25.44 to 25.74 MB | | the same, at those updates |

`best.pt`, `latest.pt` and `step_003355.pt` hold identical weights. A full checkpoint holds:

- **Optimizer state:** AdamW's two moments and step count for all 94 parameter tensors (step 3,355).
- **Learning rate schedule:** there is no scheduler object. The rate is `lr_at(step)` of the saved schedule
  settings, and the step is saved, so the schedule continues exactly.
- **Random states:** PyTorch's CPU and MPS generators, Python's and NumPy's, and the training-window
  generator.
- **Data loading position:** the training-window generator's state. Resumed into fresh objects,
  `latest.pt` gives back update 3,355, all 15 evaluation rows and the AdamW state. Its next batch is, token
  for token, the batch that `training/coverage.py` replays for update 3,355.
- **Tokenizer:** its SHA-256 (`4bf124f5…`) and its 4,096 ids, checked when the file is loaded.
- **Training configuration:** the full run configuration.
- **Dataset fingerprints:** the receipt SHA-256 (`ebb76db3…`), the train and dev token counts (27,483,606
  and 3,725,923), and the exclusion file's SHA-256 (`e601932a…`) with its two companies.
- **Training metrics:** the 15 evaluation rows, the 3,355 update rows, the best step and the times.
- **Code:** commit `b96e04f`, the commit the run started from. The run also used the uncommitted driver
  changes of section 1.3, whose SHA-256 is in `conditions_start.txt`.

Every file loads with `training/checkpointing.load`, which uses `torch.load(weights_only=True)` (tensors and
plain values only). Each gives finite logits and generates greedily. The final state continues "The
company's total revenue increased" with " $1.1 million for the year ended December 31," (an unverified
model generation: the figure is invented).

---

## 4. The evaluation

All scores use the E09 protocol of section 1.1. Every model uses the same BPE-4,096 tokenizer, so nats per
token and perplexity compare too.

### 4.1 Companies the model never saw (val: 552 chunks, 59 companies, 458,400 tokens)

| Model | Bits per byte [95%] | Nats per token | Perplexity |
|---|---|---:|---:|
| The same model, untrained (seed 1337) | 2.7646 [2.721, 2.812] | 8.3487 | 4,224.54 |
| **Phase 4B GPT (`best.pt` = final)** | **1.2474 [1.204, 1.294]** | 3.7670 | 43.25 |
| Phase 3 nano GPT, 64-token window, 100 MB (E09) | 1.0012 [0.955, 1.050] | 3.0236 | 20.56 |
| Kneser-Ney order 8, 100 MB (E09) | 0.9538 [0.906, 0.997] | 2.8804 | 17.82 |
| Kneser-Ney order 8, the same 120 MB | 0.9404 [0.892, 0.984] | 2.8398 | 17.11 |

| Paired difference on val | Bits per byte [95%] |
|---|---|
| GPT minus the 120 MB n-gram | **+0.3070 [+0.2825, +0.3327]**: the n-gram is better |
| GPT minus the Phase 3 nano | +0.2462 [+0.2417, +0.2515]: the Phase 3 nano is better |
| GPT minus the untrained model | −1.5172 [−1.5398, −1.4984] |
| 120 MB n-gram minus 100 MB n-gram | −0.0134 [−0.0162, −0.0113] |

**The answer to the question is no.** The trained GPT predicts unseen companies' filings 1.517 bits per
byte better than its untrained self. But it is 0.307 worse than the n-gram fitted to the same text, and
0.246 worse than the Phase 3 nano. The historical baseline of 0.954 bits per byte was recomputed for the
120 MB this run reads: 0.940.

### 4.2 All four views

| View | Untrained | GPT | n-gram, 120 MB | Phase 3 nano | GPT minus n-gram [95%] |
|---|---:|---:|---:|---:|---|
| train_eval (training text) | 2.7376 | 1.1853 | 0.2167 | 0.9246 | +0.969 [+0.949, +0.989] |
| dev (unseen companies) | 2.7507 | 1.2377 | 0.9018 | 0.9899 | +0.336 [+0.295, +0.381] |
| val (unseen companies) | 2.7646 | 1.2474 | 0.9404 | 1.0012 | +0.3070 [+0.2825, +0.3327] |
| val_seen (2019 text of training companies) | 2.7262 | 1.1942 | 0.7328 | 0.9433 | +0.461 [+0.436, +0.489] |

The GPT generalises evenly. It scores 0.062 bits per byte worse on unseen companies than on its training
text, and 0.053 worse than on new text of companies it trained on. The n-gram's scores spread far wider
(0.217 on its training text, 0.733 on seen companies, 0.940 on unseen ones), because it stores its training
text. On the 440 dev chunks left after the exclusions, the GPT scores 1.2504 and the n-gram 0.9796, a
difference of +0.271 [+0.251, +0.292].

### 4.3 Text that does not repeat the training text (the E11 groups)

Each val chunk is put in a group by the share of its 50-byte windows that also occur in the 120 MB of
training text. Across val, 15.9% of the windows do.

| Windows also in training | Chunks | Share of bytes | n-gram | GPT | GPT minus n-gram [95%] |
|---|---:|---:|---:|---:|---|
| under 5%: new text | 216 | 39.7% | 1.246 | 1.450 | +0.204 [+0.185, +0.224] |
| 5% to 50% | 289 | 52.3% | 0.797 | 1.139 | +0.341 [+0.319, +0.362] |
| 50% or more | 47 | 8.1% | 0.366 | 0.956 | +0.590 [+0.514, +0.679] |

The gap is smallest on new text, but the GPT trails in every group. At 100 MB, the Phase 3 nano led on new
text by 0.036 (E11). On val_seen the gaps are +0.229, +0.420 and +0.726.

### 4.4 Why it trails the Phase 3 nano: updates, not tokens

The dev scores of the two runs during training, at the same update counts:

| Update | Phase 3 nano (2,048 tokens per update) | Phase 4B (8,192 tokens per update) |
|---:|---:|---:|
| 1,000 | 1.441 | 1.433 |
| 2,000 | 1.331 | 1.320 |
| 3,000 | 1.273 | 1.265 |
| 4,000 | 1.229 | not reached |
| 24,000 (Phase 3's end) | 1.035 | not reached |

The two dev measures differ. The Phase 3 nano scored 64-token windows of its dev view, and this run scores
2,048-token windows of the dev selection view. The table is therefore approximate, and section 4.1 is the
like-for-like comparison. Still, the pattern is clear. After the same number of updates the two models are
within 0.01 of each other, although each update of this run carried four times as many tokens. At equal
tokens (8.2 M) the Phase 3 nano had made 4,000 updates and scored 1.229, against this run's 1.433 after
1,000. Most of the extra tokens in each update bought little.

Two explanations fit, and this run cannot tell them apart:

- **The batch is too large.** Beyond some batch size, often called the critical batch size, more tokens per
  update no longer make each update better. The loss then follows the number of updates.
- **Tokens from one long window are not independent examples.** Each update here read 4 places in the text,
  with 2,048 tokens from each. The Phase 3 nano read 32 places, with 64 tokens from each. Neighbouring
  tokens are alike, so this run's gradient may carry less information per token.

In time, too, the short window wins. The Phase 3 nano made 24,000 updates in 646.8 s, 37 updates per
second at 75,992 tokens per second. This run made 3,355 in 759.8 s, 4.4 updates per second at 37,118 tokens
per second, because attention over 2,048 tokens costs more per token. It ends about where the Phase 3 nano
stood after 3,000 of its 24,000 updates.

### 4.5 Memorisation and copying

| Probe | Result |
|---|---|
| 32 free samples of 92 tokens (about 400 bytes) from end-of-text, temperature 1, seed 1338: 50-byte windows that occur in the 120 MB of training text | 0 of 12,090 (0.0%). Val's own text: 15.9% |
| Recall: a 32-token prompt from a chunk, 32 tokens generated greedily | training chunks: 4.4% of tokens right, 0.59 right before the first error. Val: 1.8%, 0.12. No chunk reproduced |
| Recall: a 256-token prompt, 64 tokens | training 2.7%, val 2.3% |
| Training chunks the run predicted in full, against chunks it never reached (32-token probe) | 3.6% against 4.5% |
| For reference, the Phase 3 nano (2.15 passes over its 100 MB) | samples 2.5% copied; recall 8.0% on training chunks, 3.0% on val |

There is no measurable memorisation. The samples copy no 50-byte passage, and the chunks the run trained on
are recalled no better than the chunks it never saw. The model reproduces the style of filings, not their
text. The Phase 3 nano, which read its training text twice, copied a little.

### 4.6 Context use

The same weights, scoring val with shorter windows. Every token is scored once, on the same tokens, so the
differences are paired:

| Window | 64 | 256 | 1,024 | 2,048 (trained) |
|---|---:|---:|---:|---:|
| Bits per byte | 1.2539 | 1.2421 | 1.2425 | 1.2474 |
| Minus the 2,048 window [95%] | +0.0065 [+0.005, +0.008] | −0.0053 [−0.006, −0.004] | −0.0050 [−0.006, −0.004] | |

Loss by position, over 223 windows of 2,048 val tokens laid end to end:

| Positions in the window | 0 | 1–3 | 4–15 | 16–63 | 64–255 | 256–1,023 | 1,024–2,047 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nats per token, trained | 5.002 | 4.327 | 3.987 | 3.838 | 3.779 | 3.773 | 3.745 |
| Nats per token, untrained | 8.349 | 8.344 | 8.339 | 8.352 | 8.350 | 8.350 | 8.348 |

Context helps up to about 256 tokens. Beyond that it helps no more, and the full window is slightly
worse: 0.005 bits per byte, with an interval that excludes zero. The positions table compares different
tokens at each position, so its small fall after position 64 is not a paired result. The window test is
the controlled one. Val chunks average 830 tokens, so most of a 2,048-token window lies in earlier chunks,
behind an end-of-text token. The model was trained with the full window but has not learned to use it.

### 4.7 Inside the model

**Token embeddings.** 108 of the 4,096 token ids were never an input in the run's 3,355 updates. 107 never
occur in the 120 MB:

- 31 control characters (tab among them; newline is read);
- the delete character;
- 57 single bytes that are not valid UTF-8 alone;
- 18 pieces that BPE built on its way to longer tokens and that never stand alone in this text, such as
  " curren" (" current" is one token) and " subsidi".

The 108th, " achi", occurs once, at a position no training window read.

These rows ended at 0.831829 to 0.83183 times their initial values. The schedule's decay product predicts
0.83183 (experiment 4.7 of the guide, `docs/guides/pretraining.md`). The largest residual is 6 × 10⁻⁶,
float32 rounding. The 3,988 rows that were read moved far: their median change is 2.3 times their initial
length, and their median cosine with their start is 0.29. The 143 tokens read fewer than 100 times moved
least (median change 1.2, cosine 0.59).

| Token | Nearest tokens after training (cosine) |
|---|---|
| " revenue" | " revenues" 0.690, " expense" 0.617, "Revenue" 0.556, " orders" 0.544, " receivables" 0.543 |
| " increased" | " decreased" 0.834, " reduced" 0.732, " increasing" 0.631, " reduce" 0.541, " offset" 0.525 |
| " million" | " billion" 0.768, "000" 0.575, " charges" 0.462, " points" 0.461, " Association" 0.460 |
| " customers" | " clients" 0.775, " suppliers" 0.698, " partners" 0.690, " manufacturers" 0.684, " counterparties" 0.672 |
| " debt" | "ebt" 0.585, " Debt" 0.572, " equity" 0.520, " credit" 0.460, " borrowings" 0.446 |
| " risk" | " risks" 0.547, " uncertainties" 0.465, " exposure" 0.463, " uncertainty" 0.427, " quality" 0.427 |

Untrained, the nearest tokens were unrelated fragments at a cosine of about 0.3. "Increased" and
"decreased" are each other's nearest neighbour, because they occur in the same contexts.

**Attention.** Measured on 4 val windows of 2,048 tokens. Layers and heads are numbered from 0. Untrained,
every head spreads its weight evenly over the past: a mean distance of 512 tokens, 4.5% of the weight
within 16 tokens, 61.6% at 256 or more, and 9.56 bits of entropy.

| Trained | Mean distance (tokens) | Weight within 16 tokens | Weight 256 or more back | Entropy (bits) |
|---|---|---|---|---|
| Layer 0, heads 0–3 | 72.5 to 94.6 | 22% to 24% | 4.0% to 8.0% | 6.2 to 6.6 |
| Layer 1, heads 0–3 | 64.2 to 78.3 | 21% to 27% | 2.5% to 4.5% | 5.2 to 6.1 |
| Layer 2, heads 0–3 | 21.0 to 48.6 | 31% to 55% | 0.03% to 0.9% | 4.1 to 5.8 |
| Layer 3, heads 0–3 | 43.9 to 107.2 | 18% to 39% | 0.8% to 10.2% | 4.6 to 7.2 |

All 16 heads learned to look locally, layer 2 most of all. Its head 3 keeps 55% of its weight within 16
tokens. No head became a sharp previous-token head: at most 4.8% of a head's weight is on the previous
token. None piles weight on the first token either (at most 2.5%). Layer 3, head 0 still reaches furthest
(10.2% at 256 or more), which matches section 4.6: the model uses some long context, but little.

---

## 5. Samples from the playground

The eight prompts the owner chose, generated by the local model only, with seed 0, temperature 0.8,
top-k 40 and 60 new tokens. `best.pt` and the final state hold the same weights, so their samples are
identical and are shown once. ↵ marks a line break. **Every completion is an unverified model generation.
Every number in it was generated, not looked up, and none is a statement of fact.**

| Prompt | Completion (unverified model generation) |
|---|---|
| The company's total revenue increased | $2.5.5 million to fiscal 2014.↵In 2014, we completed the acquisition of the Company incurred $1653,134 million of $1.5 million in the year ended December 31, 2016, respectively, we acquired in the acquisition costs incurred $13 |
| The primary risk factors affecting the company | believes that the United States of financial institutions. The policies and uncertainties that the Company’s results of operations. In addition, the Company recorded a loss and liabilities that are reported as a non-defs in the Company’s investment grade, the Company recorded a result of the Company' |
| Net income decreased because | of $6.1 million in 2014% in 2016 was primarily due to $5.0 million and $35.4 million for the year ended December 31, 2015, $38.8 million, respectively. We also included in fiscal 2015.↵(a)↵Other |
| Operating cash flow for the fiscal year | ended December 31, 2016, respectively.↵Segment↵In accordance with GAAP, the Company’s and other accounting pronouncements, and entities that is the Company’s results of operations. The Company has been classified as determined that, the Company recognizes the amounts available for operating |
| The stock market experienced | prices (iv) which would be less than the weighted average number of common shares. We have been authorized shares of common units and subject to the number of shares that are subject to shares of common stock. This shares, subject to shares of warrants and, including our common stock and restricted stock may be |
| The company's long-term debt | investments (loss), which is in accordance with accounting policies and changes in the Company’s net income and comprehensive income. [end of text] |
| Management expects future revenue | from the Company believes that thereby reducing the Company’s consolidated financial statements. We have no assurance that the Company’s management and perform the Company maintain adequate internal control over financial statements.↵Fairment, LLPresident, Inc., LPBP and Set Management, |
| The company's gross profit margin | : (iv) discounting revenue, excluding the weighted average cost of the Company’s net income and the Company’s net income and $1.8 million ($20.5 million for the years ended December 31, 2017, respectively.↵The Company accounts receivable and investment income of net |

The phrases are those of filings: "for the year ended December 31", "was primarily due to", "in
accordance with GAAP", "weighted average number of common shares". The sentences do not hold together. The
figures are malformed ("$2.5.5 million", "2014%") and attached to nothing. The playground counts and labels
them under each completion ("its 9 number(s) were generated, not looked up").

The same prompt at three checkpoints, with seed 0, 40 tokens and the playground's default sampling
(temperature 0.8, top-k 40), shows the progression:

- **update 250:** "of 2016.↵S’s.↵S.↵In February 1. We have been recorded as a result in 2017 and $1. [end of text]"
- **update 1,000:** "of 2016 and $5,000,000.↵S.1,000,000, 2016 and $35 and $5, respectively. [end of text]"
- **update 3,355:** "of $6.1 million in 2014% in 2016 was primarily due to $5.0 million and $35.4 million for the
  year ended December 31, 2015, $38"

After "The company's total revenue increased", the most likely next tokens are " $" (24.2%), " to"
(4.6%), " sales" (3.8%), " by" (2.8%) and " from" (2.8%). That prompt is 7 tokens for 37 bytes.

---

## 6. The benchmark's development scenarios

The trained model is registered as a benchmark solver: `pretrain_nano_2048:best` and
`pretrain_nano_2048:final` (`bench/solvers.py`). They hold the same weights, so the scenarios were run once.
The strict policy applies: a prompt that does not fit is blocked, never cut. Greedy decoding gets 128 new
tokens and stops at end-of-text. No benchmark passage or answer is in the pretraining text.

| | Result |
|---|---|
| Complete prompts | 28 of 28 fit with 128 tokens left for the answer. Prompts are 409 to 1,138 tokens of the 2,048, and in every one the question, all table rows and passages, the answer format and the evidence are visible. Nothing was cut |
| Context overflow | 0 |
| Formatting errors | **28**: every answer is empty |
| Numerical reasoning errors | 0 |
| Evidence errors | 0 |
| Unsupported claims | 0 |
| Correct answers | 0 |
| Multiple choice (scores each option after "Answer: ") | 11 of 28 (39.3%, 95% interval 23.6% to 57.6%); chance 28.0%: compatible with guessing |

Every answer is empty for the same reason. After each prompt, which ends with the answer format and a
blank line, the most probable next token is end-of-text, in all 28 scenarios: p = 0.453 to 0.623, median
0.515 (`first_token` in `bench.json`). The next candidates are "Item" and "ITEM" (4% to 11%) and a bullet
point. The model reads the prompt as the end of a 10-K section and predicts the end of the document or the
next heading. That is what a pretrained model without instruction tuning should do.

**A diagnostic, not a benchmark result.** With end-of-text forbidden (`model_solver(end_of_text="forbid")`),
the model writes 10-K headings in a greedy loop ("Item 1A.↵↵Item 1A. … Item 9A."). It never writes an
answer line, so all 28 are still formatting errors: no answer line in 28, no evidence line in the 24 that
need one, no calculation in the 14 that need one. The benchmark cannot yet tell numerical, evidence or
unsupported-claim errors apart for this model, because the model gives no answer to check.

---

## 7. The prediction against the result

| Made before the run | Result |
|---|---|
| The GPT will not beat the 120 MB n-gram overall | **Confirmed**: it trails by 0.3070 [0.2825, 0.3327] |
| The GPT should lead on validation text that does not repeat the training text | **Refuted**: it trails there too, by 0.204 [0.185, 0.224] |
| No prediction against the Phase 3 nano | It trails by 0.246. Section 4.4 places the cause in the number of updates, not in the window |

---

## 8. Remaining weaknesses, and the next experiment

- **Under-trained.** Dev was still falling at the last evaluation. The run made 3,355 updates; the
  Phase 3 nano made 24,000.
- **Behind both baselines** on every view and in every repetition group.
- **The long window is unused.** Nothing is gained beyond about 256 tokens (section 4.6).
- **No instruction following.** All 28 benchmark answers are empty, and multiple choice is at chance.
- **Invented, malformed figures** in fluent filing language. This is the expected behaviour of a pretrained
  model, and the reason every generated number is labelled.
- **Rising gradient norms late in the run.** 77.5% of the last third's updates were clipped. Not harmful
  here, but unexplained.
- **One seed, one run.** No interval covers training randomness, only the choice of evaluation text.

**Recommended next experiment: more updates for the same tokens.** Section 4.4 points at the number of
updates. The test changes one thing, the batch. Train the same model with the same window, data, seeds and
learning-rate settings (peak 10⁻³, a 100-update warm-up, cosine to 10⁻⁴ at the last update) on the same
27.5 M tokens, with one 2,048-token sequence per update instead of four: 13,420 updates instead of 3,355.
The sampler's draws depend on the batch size, so the same data seed then reads other windows of the same
120 MB, equally random, and the coverage stays about 63%. Phase 4A measured 34,706 tokens per second for
passes of one sequence (its section 3.4). With an optimizer step after every sequence that is about 33,000,
so the run takes about 14 minutes, longer once the Mac is hot.

- If val falls clearly below this run's 1.247, toward the Phase 3 nano's 1.001, the number of updates was
  the limit. The next step is then more updates over more of the corpus, in resumable legs of under 45
  minutes.
- If it does not, the first explanation of section 4.4 is out. The next test is then 16 sequences of 512
  tokens per update: the same updates and tokens, four times as many places in the text.

Like this run, it needs the owner's approval before it starts.

---

## 9. What changed after section 1

Section 1 has not been edited since it was written, at 14:04 on 2026-12-26. Two things differ from it.

- **The order of one step.** The 120 MB n-gram was fitted before the run, not after it (section 2.1).
- **Code written after section 1.** None of it is in `training/`, so none of it touched the run. The
  driver's SHA-256 at launch was the registered one (section 1.3).
  - Before the run: `eval/pretrain_eval.py` (this evaluation), `eval/svg_charts.py` (the guide's charts),
    `demos/playground_bpe.py` and `--pretrained` in `demos/playground.py` (the playground), and the BPE
    checkpoints as solvers in `bench/solvers.py`.
  - After the run, to read its results:
    - the `inside` part of the evaluation;
    - the bench part's `first_token` reading and the end-of-text diagnostic (`model_solver(end_of_text=...)`);
    - the paired interval of the context cut;
    - the rule that "final" means `latest.pt` when the run saved one, in the playground and the bench.

    These add measurements and change no score. The context and bench parts were run again after the
    additions, and every earlier number came back identical.

The test suite had 888 tests at section 1. It has 932 now, all passing (section 10).

## 10. Checks after the run

| Check | Result |
|---|---|
| Research tests: `.venv-research/bin/python -m pytest` | 932 passed in 34.9 s |
| Production guards: `.venv/bin/python test_guards.py` | 54 PASS, 0 FAIL, exit 0 |
| Healthcheck: `.venv-research/bin/python -m research.llm_lab.healthcheck` | PASS 20, FAIL 0, WARNING 4, BLOCKED 0, NOT TESTED 1; exit 0. Its new row, the first pretraining run (4B), passes. The four warnings: the neural accuracy (0 of 28, section 6); benchmark text in the dev selection splits, which the run's dev view leaves out (section 1.2); 4 of 14 memory configurations out of memory at T = 2,048 (Phase 3.6); the hot-laptop speed (Phase 4A) |
| Benchmark checks: `bench check` and `bench.build --check` | the verifiers' own tests: 435 of 435 verdicts right (v0.1) and 705 of 705 (strict); 28 scenarios rebuilt from the reference tables, identical to the committed files; both exit 0 |

## 11. Commands

All from the repository root, with the research environment. Nothing here calls an external API.

The run (approved: 3,355 updates). The driver refuses to write into a folder that already holds a run, so
to repeat it, give a new folder with `--checkpoint-dir`:

```bash
.venv-research/bin/python -m research.llm_lab.training.coverage \
  --out research/llm_lab/artifacts/eval/phase_4b/coverage.json          # which text the run reads, before it runs
caffeinate -i .venv-research/bin/python -u -m research.llm_lab.training.pretrain --approved --keep-every 250 \
  --report research/llm_lab/artifacts/eval/phase_4b/run_report.json
```

The evaluation (the n-gram part first; it needs about 8.3 GB of memory at its peak):

```bash
.venv-research/bin/python -m research.llm_lab.eval.pretrain_eval --only ngram
.venv-research/bin/python -m research.llm_lab.eval.pretrain_eval --only score curve repetition memorisation context inside bench figures report
```

The playground, on the trained checkpoints, locally (CPU by default; `--device mps` for the GPU):

```bash
# interactive: type a prompt; /next, /tokenize, /compare, /use best|final, /temp, /topk, /tokens, /seed, /info, /help, /quit
.venv-research/bin/python -m research.llm_lab.demos.playground --pretrained
# one completion from best and from final, same settings
.venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --prompt "Net income decreased because" \
  --tokens 60 --temperature 0.8 --top-k 40 --seed 0 --compare
# the same prompt at three points of the run
.venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --which 250,1000,final \
  --prompt "Net income decreased because" --tokens 40 --seed 0 --compare
# the ten most likely next tokens, and how a prompt is cut into tokens
.venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --prompt "The company's long-term debt" --next
.venv-research/bin/python -m research.llm_lab.demos.playground --pretrained --prompt "The company's long-term debt" --tokenize
```

The benchmark, with the trained checkpoint as a solver:

```bash
.venv-research/bin/python -m research.llm_lab.bench context pretrain_nano_2048:best QMB-001   # what the model is given
.venv-research/bin/python -m research.llm_lab.bench run pretrain_nano_2048:best               # the 28 development scenarios
.venv-research/bin/python -m research.llm_lab.bench choice pretrain_nano_2048:best            # multiple choice
```

## 12. Files

All under `research/llm_lab/`. Checkpoints and artifacts are git-ignored; the figures are in the repository.

| Path | What it holds |
|---|---|
| `artifacts/checkpoints/pretrain_nano_2048/` | the 16 checkpoints (section 3) |
| `artifacts/eval/phase_4b/run_report.json` | the run: configuration, every update's loss, gradient norm, rate and time, the 15 evaluations, memory |
| `artifacts/eval/phase_4b/train.log`, `conditions_start.txt`, `system.log`, `trainer_process.log` | the progress lines, the conditions at launch, the 30-second samples |
| `artifacts/eval/phase_4b/coverage.json` | the replay of the run's windows (section 1.2) |
| `artifacts/eval/phase_4b/checkpoints.json` | the checkpoint checks (section 3) |
| `artifacts/eval/phase_4b/score.json`, `curve.json`, `repetition_bpe4096_120MB.json` | sections 4.1 to 4.3 |
| `artifacts/eval/phase_4b/memorisation.json`, `context.json`, `inside.json` | sections 4.5 to 4.7 |
| `artifacts/eval/phase_4b/samples.txt` | section 5, with the commands that made each sample |
| `artifacts/eval/phase_4b/bench.json` | section 6 |
| `artifacts/eval/phase_4b/baseline_bpe4096_120MB.json` | the 120 MB n-gram, with its per-chunk scores in the `.npz` beside it |
| `docs/guides/figures/phase_4b_*.svg` | the five charts of the learning guide, `docs/guides/pretraining.md` |
