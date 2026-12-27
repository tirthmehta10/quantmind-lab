# Phase 4C: the second pretraining run, one sequence per update

The second Phase 4 training run, approved by the owner on 2026-12-27. It is the experiment that Phase 4B's
section 8 proposed: the same nano GPT, the same initial weights and the same training tokens in the same
order, with one 2,048-token sequence per optimizer update instead of four. Section 1 was written before the
run started and was not changed afterwards; the later sections report what happened.

## 1. Pre-registration (written before the run)

### 1.1 The question, and what changes together

**Question.** Trained from the Phase 4B initial weights on the same 27,484,160 tokens, in the same order,
with 1 sequence of 2,048 tokens per update (13,420 updates) instead of 4 (3,355 updates), how does the
validation loss compare **at equal tokens** and **at equal updates**?

**Why this run.** Phase 4B ended at 1.2474 bits per byte on the validation text, behind the Phase 3 nano
(1.0012) and the 120 MB Kneser-Ney n-gram (0.9404). Its section 4.4 found that, at equal update counts, its
dev scores were within 0.01 of the Phase 3 nano's, although each of its updates carried four times as many
tokens. Two explanations fitted: the batch was too large (the loss follows updates), or tokens from one long
window are not independent examples. This run tests the first.

**Changing the batch changes a bundle, not one thing.** A difference between the runs is the effect of
the whole bundle below. It is not the effect of the update count alone.

| | Phase 4B | Phase 4C |
|---|---:|---:|
| Sequences per update (passes) | 4 (2 passes of 2) | 1 (1 pass) |
| Updates | 3,355 | 13,420 |
| Warm-up | 100 updates = 819,200 tokens | 400 updates = 819,200 tokens |
| Learning rate at the same token count | | equal after the warm-up (largest relative difference 0.0); inside it, up to 0.75 (update 0: 10⁻⁵ against 2.5 × 10⁻⁶) |
| Mean rate per token | 5.488 × 10⁻⁴ | 5.486 × 10⁻⁴ |
| Sum of the rates over the run | 1.8412 | 7.3620 |
| Weight decay factor, Π(1 − rate × 0.1) | 0.8318 | 0.4789 |
| Adam's first-moment horizon (β₁ = 0.9, about 10 updates) | 81,920 tokens | 20,480 tokens |
| Adam's second-moment horizon (β₂ = 0.99, about 100 updates) | 819,200 tokens | 204,800 tokens |
| Noise in one update's gradient | the mean of 4 windows: variance S/4 | 1 window: variance S |
| Clipping threshold, peak and floor rate, betas, decay | 1.0, 10⁻³, 10⁻⁴, (0.9, 0.99), 0.1 | unchanged |

Each token moves the weights with the same rate in both runs. Phase 4C takes four steps where Phase 4B took
one step with the mean of four gradients. So its total step budget (the sum of the rates) is four times
larger, its weights are decayed far more (to 0.48 of their value against 0.83, before the gradients act),
and each of its gradients is noisier.

**Measures.**

- **Primary:** bits per byte on the Phase 3 validation text (the E09 protocol: the first 2 MB of `val`, 552
  chunks, 59 companies none of which is in the training text, 458,400 tokens, stride 1,024). Best and final
  checkpoints of both runs, paired by company, 95% bootstrap intervals (2,000 draws).
- **At equal tokens:** the in-training dev loss (the same 32 windows of 2,048 dev tokens in both runs) at
  Phase 4B update 250k and Phase 4C update 1,000k, k = 1 to 13, and at the end; the validation score of the
  kept checkpoints at the same pairs.
- **At equal updates:** the same measures at update 250k in both runs, k = 1 to 13.
- **Baselines:** the untrained model (2.7646 bits per byte on this text), the 120 MB n-gram (0.9404), the
  Phase 3 nano (1.0012, per-chunk scores kept, weights not), Phase 4B (1.2474).

### 1.2 Integrity: the two runs start from the same place

`training/integrity.py` rebuilt both configurations, compared them and exited 0
(`artifacts/eval/phase_4c/integrity.json`).

| Checked | Result |
|---|---|
| Initial weights | identical: SHA-256 of the state dict `a904aa85…80c6aa` in both |
| Initial dev loss | 8.348850 nats per token rebuilt on MPS, against 8.348850 recorded by Phase 4B: difference 0 |
| Tokenizer, dataset receipt, parameters (2,106,624) | identical |
| Training text | identical: 27,483,606 tokens, 32,942 chunks, 1,279 companies, content SHA-256 `a572db3e…` |
| Dev selection text, exclusions | identical: 4,428 chunks, 69 companies; the 2 benchmark companies and the exclusion file `e601932a…22488a` |
| Evaluation windows | identical: 32 windows from seed 2026, fingerprint `ec01b3b6…` |
| Token budget, seeds, optimizer settings | identical: 27,484,160 tokens; seeds 1337 (weights) and 1338 (windows); 10⁻³, 10⁻⁴, 0.1, clip 1.0, fp32 |
| **Training windows, in order** | **identical: all 13,420 windows. (shard, start) SHA-256 `2dcf278d…`, token fingerprint `9b61902f…f9023`** |
| The driver's own window source | checked against the replay for 20 updates of each configuration |

The sampler draws its windows in groups, and a group's draws depend on its size. With four sequences per
update and one per update, the same seed would read different windows. Phase 4B's plan expected that. The
driver now draws 4 windows at a time and serves 1 per update (`draw_size`, `training/pretrain.py`, "THE ORDER
OF THE WINDOWS"), so the order is the same window for window. The run also records the fingerprint as it
trains, and a resumed run continues it.

**Coverage, therefore, is Phase 4B's exactly.** Targets cover 17,398,959 positions (63.31% of the view), and
76,014,280 bytes of text (20.6% of the full train split). Each position is a target never (36.69%), once
(37.01%), twice (18.30%), three times (6.05%) or four times or more (1.94%) (`training/coverage.py`, the same
replay as Phase 4B's).

### 1.3 The configuration

`configs/pretrain_nano_2048_b1.json` (SHA-256 `688cf3e5…c17f6`): Phase 4B's configuration
(`4850820b…bf34506`) with batch 1, one pass, `draw_size` 4, 13,420 updates, a 400-update warm-up and a progress
line every 100 updates. The learning rate follows `train_gpt.lr_at` with the new length, so the cosine ends
at update 13,420. Phase 4B's 3,355-update schedule is not reused. Evaluation every 250 updates, as before,
so the dev scores pair at equal updates and, every 1,000 updates, at equal tokens.

Code: commit `1258668` (Phase 4B), plus these uncommitted Phase 4C changes, made before the run:

- `training/pretrain.py` (SHA-256 `78c89f62…f5876df`): `draw_size`, the window source, the fingerprint,
  and a resume inside a group of draws.
- `training/coverage.py`: grouped draws and the fingerprint in the replay.
- `training/throughput.py`: uses the window source.
- New: `training/integrity.py`, `eval/gradient_probe.py`, `eval/end_of_text.py`, with tests.

The research suite passed after the changes: 957 tests.

A 50-update smoke run of this configuration into a scratch folder gave the step-0 dev loss 8.348850 and
the expected window position and fingerprint. It ran on battery, at 0.141 s per update (14,556 tokens/s).

### 1.4 Phase 4B's rising gradient norms, measured before the run

Phase 4B clipped 790 of its last 1,019 updates (77.5%). `eval/gradient_probe.py` measured why, on Phase 4B's
15 checkpoints (the rebuilt step 0 and every kept step). At each one it takes the gradient of 128 fixed
training windows, one window at a time, and splits the squared norm of the batch gradient into a **signal**
|G|² (the true mean gradient) and a **noise** S (the variance of one window's gradient). Unbiased estimates:
|G|² = (N·‖ḡ‖² − mean‖gᵢ‖²)/(N − 1) and S = mean‖gᵢ‖² − |G|², with jackknife errors over 8 groups. The
ratio B_simple = S/|G|² is the noise scale of McCandlish et al. (2018), "An Empirical Model of Large-Batch
Training": batches well below it are in the small-batch regime, where the tokens needed to reach a loss
barely depend on the batch.

| Update | Tokens | Loss (probe windows) | Signal \|G\| | Noise √S | B_simple (windows) | Norm, 4 windows | Norm, 1 window |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 8.350 | 1.382 | 1.126 | 0.7 | 1.492 | 1.783 |
| 250 | 2.0 M | 4.883 | 0.240 | 0.987 | 17.0 ± 1.8 | 0.549 | 1.016 |
| 1,000 | 8.2 M | 4.197 | 0.238 | 1.221 | 26.4 ± 1.7 | 0.655 | 1.243 |
| 2,000 | 16.4 M | 3.845 | 0.327 | 1.678 | 26.3 ± 1.4 | 0.900 | 1.710 |
| 3,000 | 24.6 M | 3.662 | 0.339 | 2.103 | 38.6 ± 2.9 | 1.105 | 2.130 |
| 3,355 | 27.5 M | 3.630 | 0.258 | 2.215 | 73.5 ± 3.9 | 1.137 | 2.230 |

The norms are predicted as √(|G|² + S/B) and agree with the run's own (Phase 4B's median norm of its last
third was 1.063).

- **The rise is noise, not signal.** √S more than doubles (0.99 to 2.22) while |G| stays between 0.24 and
  0.46 at every checkpoint. It rises in every group of weights: the token embedding 0.45 → 1.22, the first
  block's attention 0.53 → 1.03, the later blocks' attention 0.06–0.08 → 0.28–0.33, the output head 0.46 → 0.63.
- **The weights downstream grew.** Output head norm 14.5 → 56.6, token embedding 14.5 → 34.4, final layer
  norm gain 11.3 → 22.3, attention matrices 5.1 → 9.7–10.8. The gradient that reaches a layer passes through
  the layers above it, so larger downstream weights give larger gradients below. This fits the measurements;
  it was not tested by an intervention.
- **It follows the learning rate.** Spearman correlation between the norm and the rate after the warm-up:
  −0.93. The norm rises as the cosine falls.
- **Nothing unstable.** The largest norm was 1.70 times its running median (100 updates); no norm exceeded
  3 times it. The loss of every stretch of 67 updates rose by at most 0.030 nats, and the dev loss never rose
  between two evaluations.
- **Adam's steps shrank as planned.** The size of one AdamW step over the size of the weights, for the
  matrices and embeddings, fell from 0.55–1.5 × 10⁻² at update 250 to 0.27–1.1 × 10⁻³ at the end, following
  the rate (10⁻³ to 10⁻⁴) and the growing weights.

**Verdict, before the run: ordinary optimization behaviour, not instability.** The clipping in Phase 4B's
last third is the noise of single windows growing as the weights grow and the rate falls. AdamW divides each
step by a running root mean square of recent gradients, so a clipping factor shared by neighbouring updates
largely cancels. The clipping threshold stays at 1.0 in this run.

The 77.5% counts the last third of the updates after the warm-up (2,336 to 3,354), as Phase 4B's table did.
Over the last third of all 3,355 updates (2,236 to 3,354) it is 72.8%; over the whole run, 26.5%. This
document gives the definition with every share.

### 1.5 Predictions, made before the run

Two hypotheses predict opposite alignments of the curves.

- **H-updates** (Phase 4B, section 4.4, first explanation): the batch was too large, and the loss follows
  the number of updates. Then Phase 4C's dev curve matches Phase 4B's **at equal updates**, and at equal
  tokens Phase 4C is far ahead; its validation score falls clearly below 1.247 toward the Phase 3 nano's 1.001.
- **H-tokens** (section 1.4): B_simple is 11 to 73 windows during Phase 4B, far above both 4 and 1, so both
  batches are in the small-batch regime. Then the curves match **at equal tokens**, and at equal updates
  Phase 4C is behind, having read a quarter of the tokens. McCandlish et al.'s model,
  tokens needed ∝ 1 + B/B_noise, gives Phase 4C a token saving of 4% to 14%. Near the end of Phase 4B's
  curve that is worth a few hundredths of a nat per token, about 0.01 bits per byte.

**The prediction is H-tokens.**

| | Prediction | Supports H-updates instead if |
|---|---|---|
| P1. Validation, best checkpoints, Phase 4C minus Phase 4B | within ±0.03 bits per byte, most likely slightly below zero | the paired interval lies entirely below −0.03 |
| P2. Dev loss at equal tokens (2 M to 26.6 M, 13 pairs, and the end) | within 0.1 nats per token at every pair after 4 M tokens (a 4% to 14% token saving is worth up to about 0.09 where Phase 4B's curve is steep), within 0.05 at the last three | Phase 4C is lower by more than 0.2 at most pairs (H-updates predicts 0.3 to 0.6) |
| P3. Dev loss at equal updates (250 to 3,250) | Phase 4C higher at every pair from update 500; above 4.6 at update 1,000 (Phase 4B: 4.316) | the curves agree within 0.05 |
| P4. Clipping | most updates clipped from about 2 M tokens on: at least 70% of all 13,420 updates, at least 95% of the last third of them (one window's norm is 1.0 to 2.2, section 1.4) | |
| P5. Baselines | Phase 4C stays behind the 120 MB n-gram (0.9404) and the Phase 3 nano (1.0012) | |
| P6. Benchmark | all 28 development answers stay empty (section 7) | |

Outcomes for P1, fixed now: an interval entirely below −0.03 supports H-updates; one entirely inside ±0.03
supports H-tokens; one entirely above +0.03 means one sequence per update is worse here (noise, the four
times larger step budget or the stronger decay); anything else is reported as inconclusive. All of this is
one initialization seed and one data order. The only seed-to-seed difference this lab has measured is
0.001 bits per byte (E07, a 10 MB nano), so ±0.03 is about thirty times it, but the spread of this
configuration is unknown. No general claim about batch size follows from one run.

### 1.6 Duration, what is watched, what stops it

Phase 4A measured 34,706 tokens/s for passes of one sequence on mains power. With an optimizer step after
every sequence, Phase 4B's plan estimated about 33,000: **about 14 minutes of updates, about 15 with 54
evaluations and saves, longer when hot.** On battery the smoke run measured 14,556 tokens/s, which would
take about 33 minutes. The run starts only on mains power, under `caffeinate -i`.

| Risk | Watched by | Rule |
|---|---|---|
| NaN or infinite loss or norm | the driver, every update | it stops at once; nothing is saved from that state |
| Exploding gradients | the pre-clip norm of every update | reported if a norm after the warm-up exceeds 10 times the run's median. Clipping in most updates is predicted (P4) and is not a stop reason |
| Memory | MPS memory in every progress line; the 50% memory cap | the cap turns a leak into an error instead of swapping |
| Slowdown, heat, power | throughput every 100 updates; power source at the start | compared with the estimate above. The run is not stopped for being slow |
| Overfitting | dev every 250 updates against the mean training loss | reported if dev rises at two evaluations in a row |
| Leakage | the dev exclusions, the sealed split guard, the company overlap | checked in section 1.2, before the run |

Checkpoints: `artifacts/checkpoints/pretrain_nano_2048_b1/`, a new folder. Phase 4B's folder is not
touched. `latest.pt` every 250 updates and at the end, each kept as `step_<n>.pt` (54 files of about 25.5 MB,
about 1.4 GB), and `best.pt` chosen on the dev selection view.

### 1.7 What happens after the run

1. Check the checkpoints: safe loading (`weights_only`), finite logits, inference, and a resume. The run is
   resumed from `step_000250.pt`, which sits inside a group of draws (250 = 62 × 4 + 2), and must reproduce
   `step_000500.pt`.
2. Score both runs' best and final checkpoints, the untrained model and the n-gram on the E09 views, with
   paired intervals, the repetition groups, memorisation, context use, the curve over the kept checkpoints,
   and the gradient probe at equal tokens.
3. Compare at equal tokens and at equal updates (P1 to P4), and reconcile Phase 4B's two scores, 1.2550 and
   1.2474.
4. Generate from the eight playground prompts; count invented and malformed figures.
5. Run the benchmark's 28 development scenarios unchanged, and the end-of-text diagnostic.

## 2. The run

### 2.1 Conditions

| | Value |
|---|---|
| Started, ended | 2026-12-27 13:18:48 and 13:34:54 MST |
| Updates, tokens | 13,420 of 13,420; 27,484,160 tokens |
| Wall time | 15.8 minutes (920.6 s of training, 949.0 s in all with 54 evaluations and saves) |
| Speed | 30,659 tokens/s overall, 0.0668 s per update (median); 31,700 to 31,950 tokens/s in the first three fifths of the run, 29,008 and 27,380 in the last two |
| Power | battery, 69% at the start and 57% at the end, lid open, under `caffeinate -i` (section 9) |
| Heat | thermal state nominal for the first 6 minutes, then "fair" from 13:24:52 to the end; never "serious" |
| Memory | MPS tensors peaked at 419.1 MB and the MPS driver at 1,146.7 MB, under the 50% cap of the GPU's recommended working set (12,124 MB); the process peaked at 473.1 MB resident |
| Code | `training/pretrain.py` SHA-256 `78c89f62…f5876df`, as in section 1.3; `configs/pretrain_nano_2048_b1.json` SHA-256 `688cf3e5…4cdb596c`, last changed at 00:18, before section 1 was written (section 1.3 misprints its hash: section 9); Git HEAD `1258668` plus the uncommitted Phase 4C changes |

The estimate in section 1.6 was about 15 minutes on mains power and 33 on battery, from the smoke run's
14,556 tokens/s. The run took 15.8 minutes on battery, so the smoke run's battery speed was not
representative. Phase 4A had already found the first minutes of a run on this laptop faster than its
sustained speed (E34). The slowdown in the last two fifths follows the thermal state.

### 2.2 Integrity, after the run

| Check | Result |
|---|---|
| Step-0 dev loss | 8.348850, equal to Phase 4B's to every printed digit (section 1.2 required it) |
| Windows served | 13,420, fingerprint `9b61902f…f9023`: the same as Phase 4B's and as the replay in section 1.2 |
| Losses and norms | all 13,420 finite |
| Dev loss | fell at every one of the 54 evaluations after update 0; best = final (update 13,420) |
| Phase 4B's checkpoints | all 16 files still have the SHA-256 recorded in Phase 4B |
| Untrained model, val | 2.7646 bits per byte, rebuilt from the seed, the same as Phase 4B's |

### 2.3 Checkpoints: safe loading, inference, resuming

`eval/phase_4c.py --only checkpoints` read every file in `artifacts/checkpoints/pretrain_nano_2048_b1/`
with the safe loader (tensors and plain values only), built the model and ran it.

- **56 files, 1.45 GB:** 54 kept `step_<n>.pt` (every 250 updates and the last), `latest.pt` and `best.pt`.
  Every one loads, gives finite logits and generates text. All carry the same tokenizer hash, dataset
  receipt and code commit. `latest.pt`, `step_013420.pt` and `best.pt` hold identical weights.
- **Greedy text from `best.pt`**, prompt "Net sales increased": " by $1.1 million, or $1.1 million, or
  $1.0 million, respectively.\nThe following table summarizes the net operating income".
- **The resume.** The run was resumed from `step_000250.pt`, which lies inside a group of draws (2 of the
  group's 4 windows used), and trained to update 500 in a scratch folder. The resumed leg served exactly
  the run's windows: its fingerprint at 500 equals the run's. Its dev loss at 500 is 5.16687152 against
  the run's 5.16687149. Its weights are not bit-identical: the largest difference is 1.5 × 10⁻⁵.

Section 1.7 said the resume "must reproduce step_000500.pt". To find out whether the difference comes
from the resume or from the GPU, `eval/phase_4c.py --only determinism` repeats the work
(`artifacts/eval/phase_4c/determinism.json`). It was run twice: first from a scratch script, then from
the repository's code. The second execution's numbers come first, the first's in brackets:

| Test | Largest weight difference |
|---|---:|
| One update, twice, from the same state and window, on the Apple GPU | 1.9 × 10⁻⁹ (9.3 × 10⁻¹⁰) |
| The same, on the CPU | 0 (0) |
| Two resumes from `step_000250.pt` to 500, against each other | 2.3 × 10⁻⁵ (3.0 × 10⁻⁵) |
| The first resume against the run | 2.2 × 10⁻⁵ (4.1 × 10⁻⁶) |
| The second resume against the run | 7.3 × 10⁻⁷ (2.6 × 10⁻⁵) |

Two resumes from the same file differ from each other as much as from the run, and by different amounts
each time; both read the run's windows (equal fingerprints). The first gradient norm that differs between
two resumes is at update 264 (251 in the first execution). So the resume restores everything the code
controls: weights, Adam's moments, the step, the random states and the window source's position. What
remains is the GPU's own run-to-run variation: one MPS update is not bit-reproducible, and 250 updates
amplify a 10⁻⁹ difference to 10⁻⁵. In that sense the resume reproduced `step_000500.pt` as closely as the
device reproduces itself, but not bit for bit. The same holds for both runs as a whole: neither would
repeat exactly on this GPU (section 11).

### 2.4 What was watched

| Risk (section 1.6) | Rule | What happened |
|---|---|---|
| NaN or infinite values | stop at once | none |
| Exploding gradients | report a norm after the warm-up above 10 × the median | largest 6.10 at update 11,284, 4.4 × the median of 1.377; not reported |
| Memory | the 50% cap | 1,146.7 MB driver peak; swap in use 4,708 MB at the start and 4,692 MB at the end |
| Slowdown, heat, power | compared with the estimate | faster than the battery estimate; 14% slower at the end than at the start, with the thermal state |
| Overfitting | dev rising at two evaluations in a row | dev never rose |
| Leakage | the checks of section 1.2 | unchanged since section 1.2 |

## 3. The predictions, read by the rules of section 1.5

| | Prediction (H-tokens) | Result | Reading |
|---|---|---|---|
| P1 | validation, best checkpoints, 4C minus 4B within ±0.03 bits per byte | −0.0785 [−0.0810, −0.0765] | **failed.** By the rule fixed in section 1.5, an interval entirely below −0.03 "supports H-updates" |
| P2 | dev loss within 0.1 nats per token at every equal-token pair after 4 M tokens, within 0.05 at the last three | −0.061 to −0.210; beyond 0.1 from 12.3 M tokens on; −0.200, −0.209 and −0.210 at the last three | **failed.** H-updates' sign (lower by more than 0.2 at most pairs) is not met either: 3 of the 14 pairs |
| P3 | at equal updates, 4C higher at every pair from 500, above 4.6 at update 1,000 | higher at all 13 pairs, by +0.43 to +0.59 from update 750; 4.7515 at 1,000 | **held.** H-updates' alternative (curves within 0.05) is far from met |
| P4 | most updates clipped from about 2 M tokens on: at least 70% of all updates, at least 95% of the last third | 77.7%; 100%. But clipping passed half of the updates only at about 8 M tokens: 24% to 44% of each 1 M tokens between 2 and 8 M | **held** by its thresholds; its "from about 2 M tokens" was wrong |
| P5 | 4C behind the n-gram (0.9404) and the Phase 3 nano (1.0012) | 1.1689 | **held** |
| P6 | all 28 benchmark answers empty | 28 of 28 empty | **held** |

**The prediction, H-tokens, failed.** It said the two curves would agree at equal tokens; Phase 4C ended
0.21 nats per token (0.078 bits per byte on validation) lower. **Its rival, H-updates, failed too.** It
said the curves would agree at equal updates; Phase 4C was 0.43 to 0.95 nats behind at every equal
update, and at equal tokens it was 0.06 to 0.21 ahead, not the 0.3 to 0.6 that H-updates predicted. The
loss followed neither count. P1's registered rule reads its interval as support for H-updates, and this
document reports that reading as it was fixed. But the rule was written for a world in which one of the
two hypotheses held. P3 shows that H-updates' own central claim is false here, so P1's interval is better
read as what it measures: one sequence per update did better per token, by more than the noise-scale model
allowed (sections 4.1 and 4.7).

## 4. Phase 4B against Phase 4C

### 4.1 Dev loss at equal tokens

Both runs evaluate the same 32 windows of the dev selection view, so these differences are exact for
those windows (the windows' own sampling error, about ±0.06, is shared by both runs and cancels).

| Tokens | 4B update | 4B dev | 4C update | 4C dev | 4C − 4B (nats per token) | 4C − 4B (bits per byte) |
|---:|---:|---:|---:|---:|---:|---:|
| 2.0 M | 250 | 5.0035 | 1,000 | 4.7515 | −0.2519 | −0.0836 |
| 4.1 M | 500 | 4.5940 | 2,000 | 4.5281 | −0.0659 | −0.0219 |
| 6.1 M | 750 | 4.4572 | 3,000 | 4.3960 | −0.0612 | −0.0203 |
| 8.2 M | 1,000 | 4.3164 | 4,000 | 4.2389 | −0.0776 | −0.0257 |
| 10.2 M | 1,250 | 4.2149 | 5,000 | 4.1318 | −0.0831 | −0.0276 |
| 12.3 M | 1,500 | 4.1258 | 6,000 | 4.0122 | −0.1136 | −0.0377 |
| 14.3 M | 1,750 | 4.0520 | 7,000 | 3.9167 | −0.1353 | −0.0449 |
| 16.4 M | 2,000 | 3.9763 | 8,000 | 3.8264 | −0.1499 | −0.0497 |
| 18.4 M | 2,250 | 3.9255 | 9,000 | 3.7578 | −0.1677 | −0.0557 |
| 20.5 M | 2,500 | 3.8735 | 10,000 | 3.6909 | −0.1826 | −0.0606 |
| 22.5 M | 2,750 | 3.8383 | 11,000 | 3.6472 | −0.1910 | −0.0634 |
| 24.6 M | 3,000 | 3.8118 | 12,000 | 3.6117 | −0.2001 | −0.0664 |
| 26.6 M | 3,250 | 3.7911 | 13,000 | 3.5824 | −0.2087 | −0.0693 |
| 27.5 M | 3,355 | 3.7813 | 13,420 | 3.5712 | −0.2101 | −0.0697 |

Phase 4C reached Phase 4B's final dev loss (3.7813) at update 8,500, after 17.4 M tokens, 63% of the
budget. As a token saving: Phase 4B needed 3.3, 5.1, 9.8, 15.4 and 23.4 M tokens to reach what Phase 4C
had at 2.0, 4.1, 8.2, 12.3 and 16.4 M, so Phase 4C used 62%, 81%, 84%, 80% and 70% of Phase 4B's tokens.
After 17.4 M tokens Phase 4C was below anything Phase 4B reached. McCandlish et al.'s model with Phase 4B's
measured B_simple predicted a saving of 4% to 20% (section 9 corrects section 1.5's "4% to 14%"). The
measured saving was 38% at 2.0 M tokens, 16% to 20% between 4 and 12 M tokens, at the top of that range,
and 30% or more from 16 M tokens on.

### 4.2 Dev loss at equal updates

| Update | 250 | 500 | 750 | 1,000 | 1,250 | 1,500 | 1,750 | 2,000 | 2,250 | 2,500 | 2,750 | 3,000 | 3,250 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4B | 5.0035 | 4.5940 | 4.4572 | 4.3164 | 4.2149 | 4.1258 | 4.0520 | 3.9763 | 3.9255 | 3.8735 | 3.8383 | 3.8118 | 3.7911 |
| 4C | 5.9518 | 5.1669 | 4.8848 | 4.7515 | 4.6501 | 4.5978 | 4.5630 | 4.5281 | 4.4927 | 4.4609 | 4.4240 | 4.3960 | 4.3504 |
| 4C − 4B | +0.948 | +0.573 | +0.428 | +0.435 | +0.435 | +0.472 | +0.511 | +0.552 | +0.567 | +0.587 | +0.586 | +0.584 | +0.559 |

### 4.3 Validation at matched checkpoints, paired by company

Every kept checkpoint of both runs at a matched point was scored on the val view with E09's scoring
(`eval/phase_4c.py --only compare`, 126 s). Differences are paired over the same 552 chunks of 59
companies, with the 95% interval of `corpus_eval.paired_difference`.

| Tokens | 4B update | 4C update | 4B | 4C | 4C − 4B [95%] |
|---:|---:|---:|---:|---:|---:|
| 2.0 M | 250 | 1,000 | 1.6452 | 1.5631 | −0.0822 [−0.0852, −0.0795] |
| 4.1 M | 500 | 2,000 | 1.5219 | 1.4958 | −0.0261 [−0.0276, −0.0246] |
| 8.2 M | 1,000 | 4,000 | 1.4303 | 1.3990 | −0.0313 [−0.0332, −0.0295] |
| 12.3 M | 1,500 | 6,000 | 1.3657 | 1.3194 | −0.0463 [−0.0489, −0.0442] |
| 16.4 M | 2,000 | 8,000 | 1.3179 | 1.2588 | −0.0591 [−0.0610, −0.0574] |
| 20.5 M | 2,500 | 10,000 | 1.2797 | 1.2107 | −0.0690 [−0.0718, −0.0667] |
| 24.6 M | 3,000 | 12,000 | 1.2568 | 1.1800 | −0.0768 [−0.0793, −0.0746] |
| 27.5 M | 3,355 | 13,420 | 1.2474 | 1.1689 | −0.0785 [−0.0810, −0.0765] |

At equal updates (250 to 3,250), Phase 4C is behind on validation at every pair, by +0.1327 [+0.1278,
+0.1382] at its smallest (update 1,000) and +0.3172 at update 250. All 14 equal-token pairs and all 13
equal-update pairs are in `compare.json`. The intervals cover the sampling of companies, not seeds
(section 11).

### 4.4 Against the baselines

| On the E09 views (bits per byte) | train sample | dev prefix | val | val_seen |
|---|---:|---:|---:|---:|
| Untrained (same initial weights) | 2.7376 | 2.7507 | 2.7646 | 2.7262 |
| Phase 4B, best = final | 1.1853 | 1.2377 | 1.2474 | 1.1942 |
| Phase 4C, best = final | 1.1056 | 1.1607 | 1.1689 | 1.1159 |
| Phase 3 nano, 100 MB | 0.9246 | 0.9899 | 1.0012 | 0.9433 |
| n-gram, order 8, 120 MB | 0.2167 | 0.9018 | 0.9404 | 0.7328 |
| **4C − 4B [95%]** | −0.0797 [−0.0815, −0.0779] | −0.0771 [−0.0789, −0.0754] | −0.0785 [−0.0810, −0.0765] | −0.0784 [−0.0808, −0.0761] |
| 4C − n-gram [95%] | +0.8889 [+0.869, +0.910] | +0.2588 [+0.2175, +0.3034] | +0.2285 [+0.2041, +0.2541] | +0.3831 [+0.357, +0.410] |
| 4C − Phase 3 nano [95%] | +0.1810 | +0.1707 | +0.1677 [+0.1642, +0.1715] | +0.1725 |

Phase 4C closed 26% of Phase 4B's gap to the n-gram on val (+0.307 to +0.229) and 32% of its gap to the
Phase 3 nano (+0.246 to +0.168). The difference from Phase 4B is the same on every view, including the
training sample: Phase 4C is better on text it trained on and on text it never saw, by the same amount.
On the dev selection view, the 440 chunks of the dev prefix that the exclusions keep, it scores 1.1747
(n-gram 0.9796).

### 4.5 Text that does not repeat the training text

E11's groups split the validation chunks by the share of their 50-byte windows that occur in the 120 MB
of training text (`compare.json`, `repetition_groups_best`):

| View, group | Chunks | Companies | 4B | 4C | 4C − 4B [95%] | 4C − n-gram [95%] |
|---|---:|---:|---:|---:|---:|---:|
| val, under 5% | 216 | 47 | 1.4499 | 1.3788 | −0.0710 [−0.0746, −0.0676] | +0.133 [+0.114, +0.153] |
| val, 5% to 50% | 289 | 52 | 1.1388 | 1.0588 | −0.0799 [−0.0823, −0.0775] | +0.262 [+0.239, +0.283] |
| val, 50% or more | 47 | 34 | 0.9561 | 0.8501 | −0.1060 [−0.1136, −0.0978] | +0.484 [+0.402, +0.579] |
| val_seen, under 5% | 107 | 53 | 1.3683 | 1.3001 | −0.0682 [−0.0714, −0.0650] | +0.161 [+0.142, +0.178] |
| val_seen, 5% to 50% | 299 | 84 | 1.1846 | 1.1063 | −0.0783 [−0.0808, −0.0758] | +0.342 [+0.315, +0.369] |
| val_seen, 50% or more | 143 | 74 | 1.0825 | 0.9962 | −0.0863 [−0.0910, −0.0815] | +0.640 [+0.589, +0.691] |

Phase 4C gains in every group, a little more on text that repeats the training text (−0.106 and −0.086)
than on text that does not (−0.071 and −0.068). It still trails the n-gram in every group. The gap is
smallest on new text, and it shrank there most: on val's under-5% group, from Phase 4B's +0.204 (E39) to
+0.133. In the other two groups of val it went from +0.341 to +0.262 and from +0.590 to +0.484.

### 4.6 Context use, memorisation, and what the weights learned

**Context.** Scoring the same val tokens with a shorter window, as in E41. A window of K tokens slides by
K/2, so every scored token sees at least K/2 tokens before it:

| Scoring window (context at least) | 4B: minus the full window [95%] | 4C: minus the full window [95%] |
|---|---:|---:|
| 64 tokens (32) | +0.0065 [+0.0050, +0.0078] | +0.0164 [+0.0154, +0.0175] |
| 256 tokens (128) | −0.0053 [−0.0064, −0.0044] | +0.0008 [+0.0001, +0.0013] |
| 1,024 tokens (512) | −0.0050 [−0.0061, −0.0040] | −0.0022 [−0.0026, −0.0018] |
| 2,048 tokens, the full window (1,024) | 1.2474 | 1.1689 |

Phase 4B scored the same with 256 tokens as with 1,024, and better with either than with its whole
window: it used no context beyond 256 tokens (E41). Phase 4C uses more. Its 1,024-token window beats its
256-token window by about 0.003 bits per byte (1.1667 against 1.1697), and cutting it to 64 tokens costs
2.5 times what it cost Phase 4B. Like Phase 4B, though, it scores worse with the full window than with
1,024 tokens, by 0.0022: neither run gains from context beyond about a thousand tokens. A context that
long almost always reaches back into the previous chunk (chunks have a median of 834 tokens); whether that
is the reason was not tested.

**Where in the window the gain is made.** The loss by position in fixed windows of 2,048 tokens (val,
bits per byte; position p has p tokens of context):

| Position | 0 | 1 to 3 | 4 to 15 | 16 to 63 | 64 to 255 | 256 to 1,023 | 1,024 to 2,047 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4B | 1.7155 | 1.4535 | 1.3436 | 1.2847 | 1.2528 | 1.2529 | 1.2361 |
| 4C | 1.7237 | 1.4276 | 1.2794 | 1.2214 | 1.1811 | 1.1779 | 1.1569 |
| 4C − 4B | +0.008 | −0.026 | −0.064 | −0.063 | −0.072 | −0.075 | −0.079 |

With no context (position 0, the next token from the current one alone) Phase 4C is no better. The gain
appears with the first few tokens of context and is mostly made by position 16. From position 64 on it is
0.072 to 0.079. So most of the gain is in how the model uses the last dozen tokens; only a small part
grows with longer context. Section 7.2 finds the clearest use of long context: Phase 4C tracks how far the
text is from the last end-of-text.

**Memorisation.** 0 of 11,990 50-byte windows of 32 free samples occur in the training text (real unseen
filings: 15.9%), as for Phase 4B. Given the first 32 tokens of a chunk, Phase 4C continues 4.6% of the
next 32 tokens correctly on training chunks and 2.3% on unseen ones; on training chunks it predicted in
full, 3.6%, and on chunks it never reached, 3.4%. No measurable memorisation.

**Weights.** The 108 embedding rows that no input ever read ended at 0.478917 to 0.478920 of their initial
values; the schedule's decay product is 0.47892. The rows that were read moved further than in Phase 4B
(relative change, median 3.12 against 2.32). " increased" and " decreased" are each other's nearest
neighbours again, at cosine 0.900 (Phase 4B: 0.834). In the first two blocks, Phase 4C's heads spread much
further: mean attention distances of 66 to 528 tokens, with 3% to 62% of their attention beyond 256
tokens, against 64 to 95 tokens and at most 8% in Phase 4B. Three of them have an entropy of 9.27 to 9.46
bits, close to an even spread over the window (an untrained head: 9.56 bits), so they average over the
window rather than look for something specific. Three of the third block's four heads are the sharpest in
either run: entropies of 3.4 to 4.1 bits, with 10% to 14% of their attention on the previous token
(Phase 4B's most: 4.8%).

### 4.7 What changed with the batch, and what does not follow

The batch was the only setting changed by hand. These changed with it, by design (section 1.1):

| Quantity | Phase 4B | Phase 4C |
|---|---:|---:|
| Gradient noise of one update | S/4 | S |
| Updates | 3,355 | 13,420 |
| Sum of learning rates | 1.8412 | 7.3620 |
| Decay product Π(1 − ηλ), measured in the unread embedding rows | 0.8318 | 0.4789 |
| Adam's horizons in tokens (β₁, β₂) | 81,920; 819,200 | 20,480; 204,800 |
| Updates clipped | 26.5% | 77.7% |
| Total weight norm at the end (44.6 at the start) | 84.2 | 97.1 |
| Update-to-weight ratio of the weight matrices, at the end | 2.7 × 10⁻⁴ to 1.1 × 10⁻³ | 2.5 × 10⁻⁴ to 1.5 × 10⁻³ |

Each update moved the weights by about the same fraction in both runs (the last row), and Phase 4C made
four times as many, so its weights travelled further despite the stronger decay. The result belongs to the
bundle. **It does not show that the update count alone caused the difference**, and nothing here
separates the parts. Three explanations remain open, and section 10.6 designs the runs that separate them:

1. **The step budget.** Adam moves each weight by about the learning rate per update, so four times the
   updates at the same rate give four times the total movement. If Phase 4B was short of movement, Phase
   4C's lead would grow as the rate falls, which is what section 4.1 shows.
2. **The decay.** A decay product of 0.48 instead of 0.83 is a different regularization. It did not keep
   Phase 4C's weights smaller (they ended larger), which rules out one way it could have helped.
3. **The noise and the clip.** One sequence's gradient is noisier, and the clip reweighted most of Phase
   4C's updates. Noise can help optimization; the noise-scale model says it cannot save more than 20% of
   the tokens at Phase 4B's measured noise scale, and the measured saving exceeded that late in the run.

## 5. Gradients and clipping

Section 1.4 found Phase 4B's clipping to be ordinary behaviour, not instability. Phase 4C repeats the
question with four times the updates and a quarter of the batch (`compare.json`, `gradients_4c.json`).

| | Phase 4B | Phase 4C |
|---|---:|---:|
| Updates clipped, all | 26.5% (890) | 77.7% (10,422) |
| Clipped, by thirds of all updates | 1.3%, 5.5%, 72.8% | 36.8%, 96.2%, 100.0% |
| Clipped, by thirds after the warm-up | 0.2%, 6.2%, 74.5% | 38.8%, 97.6%, 100.0% |
| Median norm before clipping, by thirds after the warm-up | 0.636, 0.838, 1.060 | 0.963, 1.361, 1.870 |
| Mean clip factor in the last third (1 when not clipped) | 0.934 | 0.536 |
| Largest norm against its running median | 1.70 × | 3.29 × (4 updates above 3 ×) |
| Largest norm against the median after the warm-up | 2.22 × | 4.43 × (6.10 at update 11,284) |
| Spearman, norm against learning rate, after the warm-up | −0.93 | −0.90 |
| Largest rise of the mean training loss between fiftieths of the run | 0.030 | 0.033 |
| Dev rises | 0 | 0 |

The gradient probe at each 2.0 M tokens (128 windows, `gradients_4c.json`):

| Tokens | 4B: ‖G‖, √S, B_simple | 4C: ‖G‖, √S, B_simple |
|---:|---|---|
| 2.0 M | 0.240, 0.987, 17.0 ± 1.8 | 0.274, 0.952, 12.1 ± 0.8 |
| 8.2 M | 0.238, 1.221, 26.4 ± 1.7 | 0.344, 0.989, 8.3 ± 0.4 |
| 16.4 M | 0.327, 1.678, 26.3 ± 1.4 | 0.746, 1.466, 3.9 ± 0.2 |
| 24.6 M | 0.339, 2.103, 38.6 ± 2.9 | 0.653, 1.918, 8.6 ± 0.6 |
| 27.5 M | 0.258, 2.215, 73.5 ± 3.9 | 0.631, 2.067, 10.7 ± 0.5 |

**Verdict: ordinary behaviour, as in Phase 4B.** The clipping follows from the noise: at Phase 4C's last
checkpoint, the probe expects a norm of 2.16 for one window and 1.21 for four at the same weights. The
norms rose smoothly as the learning rate fell; no spike reached the reporting rule (10 × the median); the
training loss never jumped by more than 0.033 between fiftieths of the run; the dev loss fell at all 54
evaluations. The update-to-weight ratios stayed in Phase 4B's range (section 4.7). The clipping threshold
was not changed.

What clipping did change is the weighting. From 12.3 M tokens on, every Phase 4C gradient reached Adam at
length 1.0, its direction kept and its size discarded. The guide's toy (block 4.4) shows that under Adam a
constant factor cancels and a varying one reweights updates; Phase 4C ran its last half in that regime.
Whether that helped or hurt is one of the open parts of the bundle (section 4.7).

The noise scale differs between the runs because they are at different weights: B_simple was 3.9 to 12.1
at Phase 4C's checkpoints and 11.3 to 73.5 at Phase 4B's. Phase 4C's mean gradient stayed larger (‖G‖ up
to 0.75) while its noise stayed a little smaller. Both batches stayed below the noise scale throughout.

## 6. Phase 4B's two scores: 1.2550 and 1.2474

Phase 4B reported two numbers for one checkpoint (`pretrain_nano_2048/best.pt`, update 3,355): 1.2550 bits
per byte as its dev score during training, and 1.2474 on validation in E09. They differ in two ways at
once: the text and the scoring.

- **Text.** The dev score reads the *dev selection view*: 4,428 chunks of 69 companies, 3,725,923 tokens,
  the dev split minus the two excluded companies and 933 listed chunks. Validation reads the *val view*:
  552 chunks of 59 other companies, 458,401 tokens.
- **Scoring.** During training, `pretrain.dev_loss` scores 32 windows of 2,048 tokens drawn at random from
  the view with the fixed seed 2026: every position of each window, 65,536 tokens. A window's first
  positions have little context. E09 (`pretrain_eval.gpt_scorer`) scores every token of the view once, in
  windows that advance by 1,024, so each token after the first window has at least 1,024 tokens of context.

`eval/phase_4c.py --only reconcile` fills every cell of text × scoring for the same checkpoint (64.8 s on
the Apple GPU), and `--only reconcile_4c` does the same for Phase 4C's `best.pt` (24.7 s):

| Text | Phase 4B, in-training scoring: 32 windows, every position | Phase 4B, E09 scoring: every token once, ≥ 1,024 tokens of context | Phase 4C, in-training | Phase 4C, E09 |
|---|---:|---:|---:|---:|
| Dev selection view (4,428 chunks, 69 companies) | **1.2550** (standard error 0.0291) | 1.2485 | **1.1852** (0.0293) | 1.1733 |
| Val view (552 chunks, 59 companies) | 1.2110 (standard error 0.0311) | **1.2474** | 1.1342 (0.0314) | **1.1689** |
| Dev prefix, the first 2 MB of the dev split (548 chunks, 66 companies) | | 1.2377 | | 1.1607 |

**The reconciliation, exactly.** 1.2474 − 1.2550 = −0.0076 bits per byte, and it splits along the two
changes:

1. Scoring, on the same text: 1.2485 − 1.2550 = **−0.0065**.
2. Text, under E09 scoring: 1.2474 − 1.2485 = **−0.0011**.

The two steps add up to −0.0076, so nothing else differs. For Phase 4C the same route runs from 1.1852 to
1.1689, −0.0163: −0.0119 for the scoring and −0.0044 for the text. Both are small next to the sampling error of the
in-training score: its 32 windows have a per-window standard deviation of 0.165 bits per byte, a standard
error of 0.029, and a 95% interval of about ±0.057. The whole difference is a quarter of one standard error for Phase 4B and about half of one for Phase 4C.

**What the in-training number is.** It is a sample of 32 windows, not a property of the view. The other
route through the table shows it: on val, the same 32-window scoring gives 1.2110, 0.036 below val's E09
score, although its first positions have less context (Phase 4C: 1.1342, 0.035 below). Its windows happened
to be easier, for both models. The fixed seed
makes the 32 windows identical at every evaluation and in both runs, so the in-training scores compare
checkpoints and runs fairly with each other. Against E09 scores they carry an error of about ±0.06.

**Context inside the windows.** Split at position 1,024, the 32 dev windows score 1.2817 before it and
1.2288 from it; the 32 val windows 1.2256 and 1.1966. For Phase 4C: 1.2126 and 1.1584 on dev, 1.1517 and 1.1169 on val.
Positions with at least 1,024 tokens of context are 0.03 to 0.05 bits per byte easier, which is why E09's
scoring, which gives every token that context, is lower on the same text (step 1). Section 4.6 has the
loss by position in the window for both runs.

**Which "dev" Phase 4B reported.** Phase 4B's E09 table has a dev column, 1.2377: the first 2 MB of the dev
split, a third view. 108 of its 548 chunks are ones the selection view leaves out, so it is not the dev
selection view; its other 440 chunks score 1.2504. The three dev numbers, 1.2550, 1.2485 and
1.2377, are three texts or scorings, not three measurements of one thing. Phase 4C's are 1.1852, 1.1733
and 1.1607, and its score on those 440 chunks is 1.1747. Sections 4.3 and 4.4 compare the runs on val with
E09's scoring, paired by company; section 4.1 compares their in-training dev scores, which share the 32
windows.

## 7. The benchmark and the end-of-text token

### 7.1 The benchmark, unchanged (P6)

The 28 development scenarios of QuantMind Bench were run through the unchanged solver
(`pretrain_eval.py --only bench`, strict policy: a prompt that does not fit is blocked, never cut).

| | Phase 4B `best.pt` | Phase 4C `best.pt` |
|---|---|---|
| Prompts that fit whole | 28 of 28 (409 to 1,138 tokens) | 28 of 28 |
| Answer mode: passed | 0 of 28 | 0 of 28 |
| Failure kinds | 28 formatting errors: every answer empty | 28 formatting errors: every answer empty |
| End-of-text the most probable first token | 28 of 28, p 0.45 to 0.62 (median 0.515) | 28 of 28, p 0.24 to 0.71 (median 0.448) |
| Multiple choice | 11 of 28 (39.3%; interval 23.6% to 57.6%): compatible with guessing | 13 of 28 (46.4%; interval 29.5% to 64.2%): above guessing by the lab's rule |
| Diagnostic only, end-of-text forbidden | no answer line in 28; 10-K headings ("Item 1A.") | no answer line in 28; 10-K headings ("Item 1A.\n\nItem 9.\nNone.") |

The chance rate of the multiple-choice questions is 28.0%. Phase 4C's interval starts at 29.5%, just
above it, so the lab's rule reads it as above guessing. Two more correct answers out of 28 is not a
measured difference between the runs. With no answer written, the benchmark cannot yet tell numerical
errors from evidence errors (E42); that stays true for Phase 4C.

### 7.2 Why the answers are empty

`eval/end_of_text.py` ran on both runs' best checkpoints (`end_of_text_4b.json`, `end_of_text_4c.json`). It
is a diagnostic: the official benchmark is unchanged, nothing suppresses end-of-text, and none of these
numbers is a score.

**Serialization.** `bench/solvers.py` encodes `render_prompt(view) + "\n\n"` with no end-of-text before
it. The tokenizer's one special token is end-of-text (id 4,095); the literal text `<|endoftext|>`
encodes to 8 ordinary tokens and cannot produce it. In the 120 MB of training text, end-of-text is 0.12%
of the tokens (32,944), closes chunks of median 834 tokens (90% between 596 and 1,071), and follows "\n"
93.0% of the time and "\n\n" 5.4%. P(end-of-text next) is 0.071 after "\n" and 0.188 after "\n\n".

**The first token after a prompt, by how the prompt ends** (median p of end-of-text over the 28 prompts;
what greedy decoding does):

| Prompt ending | 4B: p | 4B: greedy | 4C: p | 4C: greedy |
|---|---:|---|---:|---|
| Official: a blank line | 0.515 | 28 stop at once | 0.448 | 28 stop at once |
| One newline | 0.031 | 28 write bullets ("•\n•\n…") | 0.112 | 27 stop at once, 1 writes text |
| Nothing after the format line | 0.0002 | 28 write bullets or text | 0.0001 | 27 write only whitespace, then stop; 1 writes text |
| Blank line + "Answer:" | 0.0003 | 28 write text | 0.0006 | 6 write only whitespace, then stop; 22 write text |
| Blank line + "Answer: " | 0.0003 | 28 write text | 0.0003 | 28 write text |
| End-of-text first (a document start) | 0.491 | 28 stop at once | 0.396 | 24 stop at once, 4 write 10-K headings |
| Only the prompt's last 256 tokens | 0.430 | 28 stop at once | 0.285 | 10 stop at once, 18 write 10-K headings |

**Temperature.** The exact probability of end-of-text as the first token, and how often sampled answers
(4 seeds per prompt, 112 per temperature) are empty:

| Temperature | 4B: median p | 4C: median p | 4B: sampled answers empty | 4C: sampled answers empty |
|---:|---:|---:|---:|---:|
| 0.5 | 0.955 | 0.897 | | |
| 0.7 | | | 96 of 112 | 77 of 112 |
| 0.8 | 0.723 | 0.636 | | |
| 1.0 | 0.515 | 0.448 | 55 of 112 | 54 of 112 |
| 1.3 | 0.258 | 0.224 | 30 of 112 | 25 of 112 (1 of them whitespace, then end-of-text) |
| 2.0 | 0.049 | 0.043 | | |

Greedy decoding takes the argmax, so no temperature changes the official, greedy result.

**Calibration on real text.** 223 windows of the val view, every position:

| Where | Positions | Observed end-of-text rate | 4B predicted | 4C predicted |
|---|---:|---:|---:|---:|
| After a blank line | 149 | 0.134 | 0.114 | 0.157 |
| After a newline | 7,051 | 0.0733 | 0.0716 | 0.0753 |
| After any other token | 449,504 | 0.0000289 | 0.0000422 | 0.0000415 |
| 0 to 255 tokens after the last end-of-text | 133,440 | 0.0000225 | 0.00079 | 0.00013 |
| 256 to 511 | 114,026 | 0.0000877 | 0.00120 | 0.00072 |
| 512 to 767 | 87,196 | 0.00107 | 0.00129 | 0.00192 |
| 768 to 1,023 | 28,147 | 0.00703 | 0.00186 | 0.00393 |
| 1,024 to 1,535 | 2,990 | 0.00803 | 0.00176 | 0.00438 |

| Greedy decoding on real text | 4B | 4C |
|---|---:|---:|
| Stops at a true chunk end | 22.4% (123 of 550) | 64.2% (353 of 550) |
| Stops anywhere else | 0.18% (830 of 456,154) | 0.30% (1,357 of 456,154) |

Both models know which tokens end chunks: by current token, both are close to the observed rates. They
differ in the second cue, the distance from the last end-of-text. The observed rate rises about 360-fold
from the start of a chunk to past 1,024 tokens. Phase 4B's prediction rises 2.2-fold: it hardly tracks the
distance. Phase 4C's rises 35-fold: it tracks it, too weakly, but far better. Counting back to a boundary
up to 1,500 tokens away is the clearest use of long context measured in this lab so far (section 4.6). It
makes Phase 4C stop at 64% of real chunk ends, against 22%.

**The reading.** A benchmark prompt is 409 to 1,138 tokens of filing-like text with no document start,
ending with a blank line. For a pretrained model that is what the end of a chunk looks like.

- Phase 4B ends it because of the blank line. Its end-of-text probability barely depends on the prompt's
  length (Spearman +0.13), and cutting the prompt to its last 256 tokens changes little (0.430).
- Phase 4C ends it because of the blank line and the length. Its probability follows the prompt's length
  (Spearman +0.93; 0.26 for the shortest prompt, of 409 tokens, and 0.70 for the longest, of 1,138). Cutting the prompt to 256
  tokens lowers it to 0.285, and 18 of 28 then continue with 10-K headings instead of stopping. Given no
  blank line, it writes whitespace itself and then stops (27 of 28).

Neither model has seen a question followed by an answer, so neither has a reason to answer. The empty
answer is what pretraining on 10-K chunks teaches, not a decoding bug. Suppressing end-of-text does not
produce answers either (section 7.1): it produces headings. The format of the official prompt is left
as it is. What would change the behaviour is instruction tuning with an end-of-text after each answer
(section 10.5).

## 8. Samples: coherence and invented figures

Each best checkpoint continued the 8 playground prompts with 8 seeds each, 60 tokens, temperature 0.8,
top-k 40, on the CPU (`eval/phase_4c.py --only samples`). Both runs used the same seeds, so the differences
are paired by prompt, with a bootstrap over the 8 prompts.

| Per continuation | Phase 4B | Phase 4C | 4C − 4B [95%, over prompts] |
|---|---:|---:|---:|
| Numbers per 100 tokens | 6.73 | 5.07 | −1.63 [−2.85, −0.61] |
| Malformed numbers per 100 tokens ("2.5.5", "1653,134") | 0.31 | 0.21 | −0.10 [−0.51, +0.19] |
| Malformed share of numbers | 4.6% | 4.2% | |
| Distinct share of word pairs | 0.920 | 0.920 | +0.002 [−0.015, +0.018] |
| Share of 4-word sequences that repeat | 2.25% | 1.25% | −0.010 [−0.027, +0.005] |

Seed 0, two of the prompts:

- "The company's total revenue increased" — Phase 4B: " $2.5.5 million to fiscal 2014.\nIn 2014, we
  completed the acquisition of the Company incurred $1653,134 million of $1.5 million in the year ended
  December 31, 2016, respectively, …". Phase 4C: " $100. For the year ended December 31, 2018 compared to
  the Company completed the sale of $6.1 million and $5.7 million. The decrease in our investment in the
  fourth quarter of 2015, …".
- "The company's gross profit margin" — Phase 4C: " of (loss), net sales in 2014, $1.3.2 million, net
  income increased 2.75% and 75% for the year ended December 31, 2015, compared to 2015, offset by $3.5
  million …".

**Numerical fabrication.** Every figure in every sample is invented: the prompts give no data, and a
pretrained model fills the 10-K pattern with plausible numbers. Phase 4C writes fewer of them per token,
an interval that excludes zero. Malformed numbers still occur in both ("$1.3.2 million"); the difference
is not resolved with 8 prompts.

**Financial coherence.** Neither run keeps a financial statement coherent for a sentence. The phrasing is
10-K phrasing and the grammar mostly holds, but periods, quantities and causes do not fit together
("increased 2.75% and 75% for the year ended December 31, 2015, compared to 2015"). The lower loss shows
in fewer broken numbers and less repetition, not in meaning.

**Evidence.** No sample cites a source, and no benchmark answer exists to check against its evidence. The
anti-hallucination validator therefore has nothing to grade yet.

## 9. What changed after section 1

1. **Power.** Section 1.6 said the run would start only on mains power. The charger did not arrive, and
   the owner gave the go-ahead to run on battery (69%, lid open, `caffeinate -i`). Power changes speed,
   not arithmetic; section 2.1 has the speed and the thermal state.
2. **An erratum in section 1.5.** "Gives Phase 4C a token saving of 4% to 14%" is wrong. McCandlish et
   al.'s model, 1 − (1 + 1/B)/(1 + 4/B), gives 3.9% at B = 73 and 20.0% at B = 11; 14.3% is its value at
   B = 17, Phase 4B's first probe. P2's thresholds were derived from the 14% figure ("worth up to about
   0.09"). Recomputed with the corrected range, the expected differences are a little larger early in the run,
   where B_simple was 11 to 17, and still about 0.02 nats near the end, where it was 39 to 73 (a saving of
   4% to 7%): within P2's thresholds of 0.1 and 0.05. P2's verdict does not depend on the correction: the last three pairs differ by 0.20 to 0.21.
3. **An erratum in section 1.3.** It gives the configuration's SHA-256 as `688cf3e5…c17f6`. The file's hash
   is `688cf3e5…4cdb596c`, recorded in full when the run started (`conditions_start.txt`). The file was last
   changed at 00:18, before section 1 was written (08:36) and frozen (08:59), so the run used the
   configuration section 1.3 describes. The misprinted ending is that of another file's hash
   (`eval/gradient_probe.py`, `564c926a…40c17f6`), copied into the wrong place.
4. **Speed.** Section 1.6 estimated about 33 minutes on battery from the smoke run. The run took 15.8.
5. **Code added or fixed after section 1, each with tests.** None of it touches the training code or the
   configuration the run used (`training/pretrain.py` and `configs/pretrain_nano_2048_b1.json` keep the
   hashes of section 1.3).
   - `eval/phase_4c.py` gained the `checkpoints`, `determinism` and `reconcile_4c` parts. The determinism
     test was first run from a scratch script, after the resume check found the 1.5 × 10⁻⁵ difference; it
     was then moved into `phase_4c.py`, with a test, and run again. Section 2.3 gives both executions.
   - **Defect found and fixed:** the figure of the dev loss against tokens was named
     `phase_4c_loss_vs_tokens.svg`, which the root `.gitignore`'s credentials rule `*_token*` keeps out of
     the repository. It is now `phase_4c_loss_vs_text_read.svg`; the rule is unchanged.
   - **Defect found and fixed:** `pretrain_eval.py` passed a relative `--out` to the scaling study, which
     reads relative paths as inside the lab. It created an empty folder there (removed) and stopped the
     repetition part. The paths are now resolved against the working directory. The parts that had run
     (score, curve) had written to the right folder and were kept.
   - **Defect found and fixed:** `gradient_probe.py` read a relative `--run-dir` inside the lab, found no
     checkpoint and probed only the rebuilt model without failing. It now resolves the path and stops if
     the folder is missing. The probe was rerun.
   - **Defect found and fixed:** `end_of_text.py` counted a continuation of only whitespace as "end-of-text
     first". It now has its own labels ("whitespace, then end-of-text"; "only whitespace"). Both runs'
     diagnostics were rerun: every number was identical, Phase 4B's labels were unchanged, and 28 of Phase
     4C's greedy continuations and 1 sampled one moved to the new label.
   - `gradient_probe.py` keeps a run's last checkpoint when it selects checkpoints by tokens, so that both
     runs are probed at their ends.
   - The healthcheck reads Phase 4C's resume record (windows and weights) as well as Phase 4B's.
   - **Defect found and fixed:** `compare.json` names Phase 4B "a" and Phase 4C "b", but its paired
     differences carried `corpus_eval.paired_difference`'s own flags, in which "a" is the function's first
     argument, here Phase 4C. Every "a_better: true" meant Phase 4C was lower. The flags are now
     `phase_4c_lower` and `phase_4b_lower`; the comparison was rerun, and every number was identical.
6. **Monitoring.** The launcher's per-process columns in `system.log` read 0: it looked for the trainer as a
   child of the process it had started under `caffeinate -i`, found none, and fell back to PID 0. The trainer was
   sampled directly from 13:26 (`trainer_process.log`: 219 to 441 MB resident), and the run report's own
   peak (473.1 MB) covers the whole run.
7. **The leakage row of section 1.6.** It names three checks, the dev exclusions, the sealed split guard
   and the company overlap, as "checked in section 1.2, before the run", but section 1.2 shows only the
   first. The other two were in place, elsewhere. The driver opens only the train and dev token files, and
   the guard in `data/locked.py` refuses a sealed directory before reading it (`training/pretrain.py`).
   After the run, the access logs of the three sealed test sets (pretraining, SFT and RL) had no entry: none
   has been opened since it was sealed on 17 December 2026. The company overlap is the Phase 3.7 leakage
   audit of the same pretraining dataset (version v1, whose receipt section 1.2 found identical for both
   runs): none of the dev split's 73 companies and none of the val split's 65 is in the train split
   (`val_seen` shares its companies with train by design). The healthcheck's audit row reads the same file,
   but its own company check covers the SFT and RL splits.

## 10. Experiments designed and not run

None of these was started. Each needs the owner's approval, and each fits the standing limits: no
download, no paid compute, no sealed split. Times are from this run's 27,400 to 32,000 tokens per second
on battery (section 2.1) and Phase 4B's 37,118 on mains.

### 10.1 A 512-token window on the same tokens

- **Question.** E41 found that Phase 4B scores no better with its 2,048-token window than with 256 tokens
  of it. Phase 4C uses a little more: 0.003 bits per byte between 256 and 1,024 tokens, and nothing beyond
  (section 4.6). Does training with a 512-token window, on exactly the same targets, lose anything?
- **Design.** Phase 4C's windows, each cut into four pieces of 512 tokens (plus one target token). The
  four pieces of one window together predict the same 2,048 targets, in the same order, in one update of
  4 × 512. Only the context changes: each target sees at most 511 tokens back instead of 2,047. Same
  13,420 updates, schedule, decay and clip. The position table shrinks to 512 rows (1,910,016 parameters).
  The other tensors start from the shared initial weights, and the first 512 rows of the 2,048-row table
  are copied, so the initialization stays the same.
- **Measured against.** Phase 4C, on the E09 views with the same 512-token scoring window for both models
  (Phase 4C scored as in E41), paired by company, plus Phase 4C's own 2,048-token score.
- **Prediction to register.** Within ±0.02 bits per byte of Phase 4C. Faster per update: attention costs
  T² per window, and 4 × 512² is a quarter of 2,048².
- **Cost.** About 15 minutes, memory below Phase 4C's 1.1 GB driver total. Fingerprint: the pieces' tokens
  concatenate to Phase 4C's windows, so the same chain can be checked.

### 10.2 Every position once: without replacement

- **Question.** Random windows with replacement predicted 63.31% of the 120 MB's positions at least once
  (76.0 MB of distinct text). Does one pass without replacement, reading all of it once, do better on the
  same token budget?
- **Design.** Phase 4C's configuration, but its 13,420 windows tile the 27,483,606-token view without
  overlap, in an order shuffled by the data seed. Every position is a target exactly once, except the
  tail that a whole window cannot hold. A new `WindowSource` mode, with a test that coverage is 100%
  and that no target repeats.
- **Measured against.** Phase 4C (same init, batch, schedule; only the window positions change), on the
  E09 views and the repetition groups. `training/coverage.py` would show 100% instead of 63.3%.
- **Prediction to register.** Lower validation bits per byte, by 0.005 to 0.03. A third more distinct text
  is a modest gain once a quarter of the text repeats 50-byte windows of the rest (E11).
- **Cost.** About 15 minutes; no new data.

### 10.3 The full 369.6 MB train split

- **Question.** With three times the text, how far does the GPT move toward the n-gram (0.9404) and the
  Phase 3 nano (1.0012)?
- **What it needs first.** BPE token files for the 249.6 MB of the train split after the first 120 MB.
  Tokenizing them reads local files and downloads nothing. Its time has not been measured; it should be
  timed on a 10 MB piece first. At about 0.229 tokens per byte, the split is about 84.6 M tokens, about
  170 MB of 16-bit token files.
- **Design.** One pass by count at one sequence per update: 41,300 updates, warm-up 819,200 tokens, the
  same peak and floor of the learning rate. The cosine spans the longer run, so the decay product over the
  run must be reported again (it falls further than Phase 4C's 0.4789 at λ = 0.1; matching it needs a
  smaller λ). The n-gram must be refitted to the same 369.6 MB to stay a fair baseline.
- **Cost.** About 50 minutes of updates, over the 30 to 45 minutes this fanless laptop sustains, so in
  two or three resumed legs. A resume restores the windows exactly and the weights to within the GPU's own
  run-to-run variation (section 2.3). Kept checkpoints every 1,000 updates:
  about 1.1 GB.

### 10.4 Several seeds

- **Question.** Is Phase 4C minus Phase 4B larger than the difference between two seeds of one
  configuration? Nothing in this lab measures that spread at this size.
- **Design.** Two more seeds of each configuration: the initial weights' seed and the data seed changed
  together, both runs of a pair sharing them, so that each pair is matched exactly as Phase 4B and 4C
  are. Three pairs in all. Report the three paired differences and their spread, and the spread of each
  configuration alone.
- **Cost.** Four runs of about 15 minutes each, plus about 10 minutes of evaluation each: about 1.7 hours.
- **What it settles.** Whether the batch result of section 4 is larger than seed noise. One seed's
  result cannot.

### 10.5 Supervised financial instruction fine-tuning (design only; not started, by instruction)

- **Base.** The pretrained checkpoint that the experiments above select; scored first on everything
  below, so that the change is measured, not assumed.
- **Data.** The Phase 3.7 instruction records in the quantmind-instruct/1 format: 24,270 training and
  3,102 development records converted from FinQA, ConvFinQA and TAT-QA, all passing the validator,
  grounding included, and a pilot of 100 (94 real, 6 synthetic). Targets are human-written (the QA
  datasets) or built by rules from filings; none was generated by Claude. The sealed test split (3,375
  records) stays sealed. Each record's prompt and answer must be measured in tokens first;
  any that does not fit the window is left out and counted, never cut.
- **Format.** Prompt, then answer, then end-of-text, so that the model learns to stop after an answer.
  The loss counts the answer tokens only. This also changes the end-of-text behaviour of section 7: the
  model would learn what follows the blank line after a question.
- **Training.** A full fine-tune (2.1 M parameters need no LoRA); learning rate 1 × 10⁻⁴ to 3 × 10⁻⁴,
  one to three passes, chosen on the development records.
- **Evaluation.** The 28 benchmark development scenarios through the unchanged solver, the
  anti-hallucination validator, reward v2 on the development records, and the four E09 views. The last
  checks that fine-tuning did not damage the language model.
- **Risks.** Memorising answer templates rather than reading evidence: check against paired records that
  differ only in their evidence. Copying numbers from the prompt that the question did not ask for: the
  validator's grounding check finds those.

### 10.6 Which part of the bundle helped

- **Question.** Phase 4C changed the noise of each update, the number of updates, the sum of learning
  rates, the decay product, Adam's horizons and the clipping regime together (section 4.7). Which of them
  made it better at equal tokens?
- **Design.** Four runs on Phase 4C's windows, initial weights and evaluation, each changing one thing
  back. The decay product follows from the rates: Π(1 − η_t λ) ≈ exp(−λ Σ η_t).

| Arm | Batch, updates | Peak and floor rate | λ | Σ η | Decay product | Matches |
|---|---|---|---:|---:|---:|---|
| Phase 4B (run) | 4, 3,355 | 1 × 10⁻³, 1 × 10⁻⁴ | 0.1 | 1.84 | 0.832 | |
| Phase 4C (run) | 1, 13,420 | 1 × 10⁻³, 1 × 10⁻⁴ | 0.1 | 7.36 | 0.479 | |
| (a) a quarter of the rate | 1, 13,420 | 2.5 × 10⁻⁴, 2.5 × 10⁻⁵ | 0.1 | 1.84 | 0.832 | Phase 4B's movement budget and decay, with Phase 4C's noise and count |
| (b) a quarter of the decay | 1, 13,420 | 1 × 10⁻³, 1 × 10⁻⁴ | 0.025 | 7.36 | 0.832 | Phase 4B's decay, with everything else of Phase 4C |
| (c) four times the rate | 4, 3,355 | 4 × 10⁻³, 4 × 10⁻⁴ | 0.1 | 7.36 | 0.479 | Phase 4C's movement budget and decay, with Phase 4B's noise and count |
| (d) another seed | 1, 13,420 | as Phase 4C | 0.1 | 7.36 | 0.479 | Phase 4C with both seeds changed: one seed-to-seed difference at this size |

- **Readings, to be fixed before the runs.** Each arm is compared with both runs on val, paired by
  company, and against the seed difference of (d): a difference smaller than twice (d)'s is not read as an
  effect.
  - (a) close to Phase 4C: the count and noise of the updates helped. (a) close to Phase 4B: the learning-
    rate budget or the decay helped.
  - (b) close to Phase 4C: the stronger decay did not matter. (b) clearly worse: it helped.
  - (c) close to Phase 4C: Phase 4B was short of movement, and a batch of 4 does as well with a larger rate.
    (c) close to Phase 4B: the movement budget alone does not explain the gain.
- **Risk.** (c)'s peak of 4 × 10⁻³ may be unstable. A 200-update smoke run checks it first; if the run
  diverges, that is its result, and it is not retuned.
- **Cost.** (a), (b) and (d) about 16 minutes each, (c) about 13 (Phase 4B took 12.8 on mains), and about
  10 minutes of evaluation each: about 1.6 hours in all. No new data; about 1.4 GB of checkpoints per arm
  at 250-update spacing, or 0.35 GB at 1,000.

### 10.7 The recommendation

**Run 10.6 next, with arms (d) and (a) first.** The reasons, from the measured results:

1. The one result this phase measured, −0.0785 bits per byte on val at equal tokens, belongs to a bundle,
   and every next choice depends on which part of it helped. The full-split run (10.3) needs a batch,
   a learning rate and a decay, and today there is no measured reason to prefer batch 1 over batch 4 with
   a larger rate.
2. The difference is large next to the noise that was measured: company-sampling intervals of about
   ±0.002, and on a smaller model a seed spread of 0.001 (E07). But no seed spread has been measured at
   this size, so (d) runs first: it says how small a difference the other arms can resolve.
3. It is cheap and stays inside this phase's controls: the same 120 MB, the same windows and
   fingerprints, the same evaluation, on mains power, at no cost.
4. After it: 10.4 (seeds) for whichever configuration 10.6 favours, then 10.2 (coverage) and 10.1 (512
   tokens), which are both 15-minute runs, and then 10.3. Fine-tuning (10.5) waits for the base model that
   these runs select.


## 11. Limitations and open defects

**Limitations of the result**

- **One seed per configuration.** Both runs share one initialization and one window order, so their
  difference is exactly paired, but nothing here measures how much a second seed would move either run.
  The paired intervals cover the sampling of validation companies, not run-to-run variance. Sections 10.4
  and 10.6 (arm d) design the check.
- **A bundle, not one cause.** Going from four sequences per update to one changed the gradient noise of
  each update, the number of updates, the sum of the learning rates (1.8412 to 7.3620), the decay product
  (0.8318 to 0.4789), Adam's averaging horizons in tokens (four times shorter) and how often and how hard
  the clip acts. These moved together by design. The result belongs to the bundle; it is not evidence that
  the update count alone did anything.
- **The same 120 MB, about one pass by count.** Both runs predicted 63.31% of the training view's positions
  at least once. Neither says what more text, or each position once, would do (sections 10.2 and 10.3).
- **A 2.1 M-parameter model.** Batch-size behaviour depends on the noise scale, and the noise scale grows
  as the loss falls and differs between models. B_simple was measured at one size only.
- **The gradient probe is an estimate.** 128 windows per checkpoint, with jackknife errors; B_simple's
  error is largest where ‖G‖² is small, late in training.
- **28 prompts.** The end-of-text study and the benchmark use the 28 development scenarios. Their
  conclusions are about this prompt format, not about prompts in general.
- **The Apple GPU does not repeat itself exactly.** One update from the same state on the same window
  differed by 9.3 × 10⁻¹⁰ and by 1.9 × 10⁻⁹ between two executions on MPS, in two tests, and not at all
  on the CPU (section 2.3).
  Over 250 updates that grows to 10⁻⁵. Neither run would repeat bit for bit; a resume matches its run's
  windows exactly and its weights to within this variation. The differences in this document are 10⁴
  times larger, but a second execution of either run would not give identical digits in every place.

**Open defects**

- **The launcher's per-process columns.** `system.log`'s trainer memory and CPU columns read 0. The
  launcher (a scratch script, not part of the repository) looked for the trainer as a child of the process
  it had started under `caffeinate -i`, found none, and fell back to PID 0, whose columns read 0. The
  trainer was sampled directly from 13:26 (`trainer_process.log`), and the run report's own memory peaks
  cover the whole run.
- **A misprint in the frozen section 1.3.** The configuration's hash there ends in the wrong digits. Section
  1 cannot be edited, so section 9 records the correct value and why the configuration was unchanged.
- **A pointer in the frozen section 1.6.** Its leakage row says three checks are in section 1.2, which shows
  one. Section 9 (item 7) says where the other two are; both pass.
- **No document start in benchmark prompts.** `bench/solvers.py` encodes the prompt without an
  end-of-text before it, unlike every training chunk after the first. Section 7.2 measured what adding one
  does. For Phase 4B, nothing: median p 0.491 instead of 0.515, and all 28 answers still empty. For Phase
  4C, a little: 0.396 instead of 0.448, and 4 of 28 then write 10-K headings instead of stopping. It is left
  unchanged because the brief keeps the official benchmark as it is.

## 12. Files and commands

**Code** (in `research/llm_lab/`, each with its tests in `tests/`):

| File | What it does here |
|---|---|
| `training/pretrain.py` | the window source (groups of 4 draws, served one window per update), the chain fingerprint, `latest.pt` and resuming |
| `training/coverage.py` | replays the window sampler: how many positions were targets, how often |
| `training/integrity.py` | section 1.2: two configurations rebuilt and compared, the step-0 dev loss recomputed |
| `training/throughput.py` | the batch-1 smoke measurement of section 1.6; its timed `latest.pt` now carries the window source |
| `eval/gradient_probe.py` | B_simple, ‖G‖² and S at kept checkpoints, with jackknife errors, and the clipping record |
| `eval/end_of_text.py` | section 7.2: serialization, the first token, prompt endings, temperature, calibration |
| `eval/phase_4c.py` | the parts `checkpoints`, `determinism`, `reconcile`, `reconcile_4c`, `compare`, `samples`, `figures` |
| `eval/pretrain_eval.py` | the E09 scores, the curve, repetition groups, memorisation, context, weights and the benchmark, for any run folder |
| `bench/solvers.py` | registers the run `pretrain_nano_2048_b1` with the same tokenizer, so that the unchanged benchmark can load Phase 4C |
| `healthcheck.py` | reads both runs' reports, resume records and comparison |

**Configuration:** `configs/pretrain_nano_2048_b1.json`. **Checkpoints:**
`artifacts/checkpoints/pretrain_nano_2048_b1/` (56 files, 1.45 GB, git-ignored). **Results:**
`artifacts/eval/phase_4c/` (git-ignored): `run_report.json`, `train.log`, `conditions_start.txt`,
`system.log`, `trainer_process.log`, `integrity.json`, `coverage.json`, `checkpoints.json`,
`determinism.json`, `score.json`, `curve.json`, `repetition_bpe4096_120MB.json`, `memorisation.json`,
`context.json`, `inside.json`, `bench.json`, `gradients_4b.json`, `gradients_4c.json`,
`end_of_text_4b.json`, `end_of_text_4c.json`, `reconcile.json`, `reconcile_4c.json`, `compare.json`,
`samples.json`, `figures.json`. **Figures:** `docs/guides/figures/phase_4c_*.svg`, used by the guide
[batch_size_and_optimization.md](../guides/batch_size_and_optimization.md), each with its table.

**Commands**, from the repository root (`PY=.venv-research/bin/python`, `CFG=research/llm_lab/configs/pretrain_nano_2048_b1.json`,
`RUN=research/llm_lab/artifacts/checkpoints/pretrain_nano_2048_b1`, `OUT=research/llm_lab/artifacts/eval/phase_4c`):

```bash
# before the run: section 1.2
$PY -m research.llm_lab.training.integrity --b $CFG --reference-report research/llm_lab/artifacts/eval/phase_4b/run_report.json --out $OUT/integrity.json
$PY -m research.llm_lab.training.coverage --config $CFG --out $OUT/coverage.json

# the run: about 16 minutes
caffeinate -i $PY -u -m research.llm_lab.training.pretrain --config $CFG --approved --keep-every 250 --report $OUT/run_report.json

# after it
$PY -m research.llm_lab.eval.phase_4c --only checkpoints determinism
$PY -m research.llm_lab.eval.pretrain_eval --config $CFG --run-dir $RUN --out $OUT --ngram-dir research/llm_lab/artifacts/eval/phase_4b \
    --only score curve repetition memorisation context inside bench
$PY -m research.llm_lab.eval.gradient_probe --config $CFG --run-dir $RUN --report $OUT/run_report.json --every-tokens 2048000 --out $OUT/gradients_4c.json
$PY -m research.llm_lab.eval.end_of_text --checkpoint research/llm_lab/artifacts/checkpoints/pretrain_nano_2048/best.pt --out $OUT/end_of_text_4b.json
$PY -m research.llm_lab.eval.end_of_text --checkpoint $RUN/best.pt --config $CFG --out $OUT/end_of_text_4c.json
$PY -m research.llm_lab.eval.phase_4c --only reconcile reconcile_4c compare samples figures
```

The evaluation takes about 15 minutes on the Apple GPU, most of it the curve over 55 checkpoints (220 s),
the paired comparison (114 to 145 s) and the gradient probe (132 s). Phase 4B's probe
(`gradients_4b.json`) was made before the run, for section 1.4, with Phase 4B's configuration and run
folder: the rebuilt initial weights and its 14 kept checkpoints.

## 13. Checks after the run

Run after the last change to the code and the documents, from the repository root.

| Check | Result |
|---|---|
| Research tests: `.venv-research/bin/python -m pytest` | 982 passed in 35.5 s; 932 at the end of Phase 4B. The 50 new tests are 34 in four new files, 14 in existing files and 2 for the new guide, listed in the [testing strategy](TESTING_STRATEGY.md) |
| Production guards: `.venv/bin/python test_guards.py` | 54 PASS, 0 FAIL, exit 0 |
| Healthcheck: `.venv-research/bin/python -m research.llm_lab.healthcheck` | PASS 21, FAIL 0, WARNING 4, BLOCKED 0, NOT TESTED 1; exit 0. Its new row, the second pretraining run (4C), passes. The four warnings are Phase 4B's: the neural accuracy (0 of 28: the row scores the first model, in name order, that reads every prompt whole, which is Phase 4B's; Phase 4C's 0 of 28 is in section 7.1); benchmark text in the dev selection splits, which both runs' dev view leaves out (section 1.2); 4 of 14 memory configurations out of memory at T = 2,048 (Phase 3.6); the hot-laptop speed (Phase 4A) |
| Benchmark checks: `bench check`, `bench.build --check`, `bench.supplement --check`, `bench.robustness --check` | the verifiers' own tests: 435 of 435 verdicts right (v0.1) and 705 of 705 (strict); 28 scenarios rebuilt from the reference tables, 8 supplement scenarios from the SEC archives and 151 robustness variants from the two suites, each identical to the committed files; all four exit 0 |
