# Phase 4 readiness (after Phase 4A)

> **Update after Phase 4B (2026-12-26).** The owner approved the first run, and it ran: 3,355 updates in
> 12.8 minutes, exactly as set up here. Its results, including what it means for the goals below, are in
> [PHASE_4B_RESULTS.md](PHASE_4B_RESULTS.md). The rest of this document is the assessment as it stood
> before the run, except the approval row of Section 5.

Phase 4 in the [roadmap](../ROADMAP.md) is **pretraining a small GPT** on the lab's financial text, with
two goals:

- beat the Kneser-Ney n-gram on 100 MB of text: 0.954 bits per byte on validation, with a paired interval
  that excludes zero;
- reach a context long enough to read a benchmark question.

This document says what is ready, what is not, and what to run first. Phase 3.6 ran no training. Phase 3.7
ran only the readiness smoke test of Section 4: 43 optimizer steps that check the mechanics. Phase 4A
measured the speed with the machine awake on mains power, over 15 minutes and one change at a time
([PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md)). Its real-text parts made 130 updates, in three runs that
were thrown away. No model worth evaluating has been trained.

## 1. The assessment

**Ready to start the first nano pretraining run, once the owner approves it. Phase 4A re-timed it with the
machine awake on mains power: about 13.4 minutes. Not ready to claim any financial ability.**

What Phase 3.6 established:

- The saved models cannot read a benchmark question: 64-token windows against 415 to 1,144-token prompts.
- Their neural accuracy is therefore **blocked, not 0%**. The healthcheck reports it as BLOCKED.
- The rules solver's 28 of 28 is arithmetic, not a model.
- The infrastructure to train a model that can read the questions is built, tested and measured.
- Three steps between it and a training run were not done (Section 4).

What Phase 3.7 added:

- **The pretraining driver.** `training/pretrain.py`, with `configs/pretrain_nano_2048.json`, builds the
  Section 3 setup. It refuses more than 50 updates without `--approved`.
- **The smoke test.** It passed every check in 43 steps, including resuming in a new process and a
  one-batch check (Section 4, item 2).
- **Selection without leaked text.** 1,064 of the 5,492 dev chunks are removed from checkpoint selection:
  two companies whose text is in bench prompts, and 933 chunks that are near duplicates of train text.
- **A run sized to the tokenized text.** 3,355 updates of 8,192 tokens are one pass over the 27.5 M tokens
  on disk.
- **Data for the later phases.** The instruction format with a validated pilot and conversion
  ([INSTRUCTION_DESIGN.md](../data/INSTRUCTION_DESIGN.md)), and reward v2 measured on RL train and dev tasks held out from its rule-writing
  ([REWARD_ENGINEERING.md](REWARD_ENGINEERING.md)); the test splits stay sealed. Nothing was fine-tuned and no RL was run.

What Phase 4A added ([PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md)):

- **The speed, re-timed.** The driver's update runs at 36,768 tokens/s on the real text, 2.4 times the
  smoke test's degraded figure.
- **The sustained speed.** Over 15 minutes the laptop slows from 37,260 to 31,628 tokens/s (84.9%), in two
  steps, at 6 and at 8.5 minutes. The full run takes about 13.4 minutes, inside one session.
- **One change at a time.** `torch.compile` gave 1.59 times the speed in a short run. bf16, fused AdamW,
  one host sync and the pass count gave nothing measurable.
- **bf16 parity.** Over 40 updates from the same weights, bf16 followed fp32 within 0.00047 in loss, but
  it was slower.
- **The old symptom explained.** The identical text for different questions was a historical Phase 3.5
  result. Two display defects that made it look current were fixed.

## 2. What is ready

| Area | State | Evidence |
|---|---|---|
| Pretraining text | 369.6 MB train text, 84,534,649 BPE tokens (4.37 bytes per token); dev 4,584,354 tokens. The token files on disk hold only the first 120 MB of the train split (section 4, item 3) | dataset receipts; `long_context --only lengths`; `tokens/bpe4096/train/index.json` |
| SFT and RL data | SFT 24,312 train and 3,106 dev; RL 4,731 train and 2,153 dev; test splits sealed, opened 0 times | healthcheck: dataset integrity, sealed test sets |
| Tokenizer | BPE-4,096 | healthcheck: tokenizer compatibility |
| Model | the GPT with fused attention, rotary positions, tied embeddings and gradient checkpointing as options; defaults unchanged; old checkpoints load | `test_long_context.py`, 35 tests |
| Training mechanics | warm-up and cosine schedule, clipping at 1.0, AdamW with decay on matrices only; gradient accumulation equal to the full batch (tested) | `train_gpt.py`, `test_long_context.py` |
| Checkpoints | `best.pt` and `latest.pt` with optimizer, schedule, every random state, tokenizer and dataset identity; resuming gives bit-identical weights | `test_checkpointing.py`, `test_scaling_study.py` |
| Memory and speed | measured for 2 shapes × 4 windows × 7 variants on this laptop (Phase 3.6); the configured update re-timed on the real text, sustained for 15 minutes and against 10 single changes (Phase 4A) | [CONTEXT_WINDOW_EXPLAINED.md](CONTEXT_WINDOW_EXPLAINED.md), [PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md) |
| Evaluation | strict verifier (705 of 705 on its own test); blocked kept apart from failed; 151 robustness variants; contamination scan | [EVALUATION_INTEGRITY.md](EVALUATION_INTEGRITY.md) |
| Pretraining driver | `training/pretrain.py`; the smoke test passed every check in 43 steps | `artifacts/eval/phase_3_7/smoke/smoke.md` |
| Health | 2026-12-26 (Phase 4A): 17 PASS, 0 FAIL, 4 WARNING (the three below and the new training-throughput row: the speed falls to 84.9% when hot), 2 BLOCKED, 1 NOT TESTED. Earlier, 2026-12-21: 17 PASS, 0 FAIL, 3 WARNING (checkpoints, evaluation integrity, memory), 2 BLOCKED (context limits, neural accuracy), 1 NOT TESTED (capabilities not built). The day's first run showed 1 FAIL from a defect in the check itself: `pretrain dev` was read as a train split because "pretrain" contains "train". The check was fixed and a test added | `python -m research.llm_lab.healthcheck`; saved to `artifacts/eval/phase_3_7/healthcheck.json` |

## 3. Recommended architecture for the first Phase 4 run

| Choice | Value | Why (measured unless marked) |
|---|---|---|
| Tokenizer | BPE-4,096 | built and tested; changing it would make Phase 3's bits per byte incomparable |
| Window | **2,048 tokens** | Fits all 28 bench prompts and all 8 data-quality prompts with 128 answer tokens, and 98.2% of SFT train conversations whole. 1,536 fits all bench prompts but only 85.6% of SFT. |
| Shape | **nano**: D 128, 4 layers, 4 heads, MLP 512 | Phase 3 found training time, not size, was the limit. At T = 2,048: 2,106,624 parameters with learned positions; 1,183 MB after the forward pass at 3 sequences per step. |
| Attention | fused (`attention="sdpa"`) | at T = 2,048 and dropout 0: 21% less memory and 14% faster than the hand-written heads |
| Dropout | 0 | 966 MB saved at T = 2,048, almost all of it the attention weights' dropout. Quality not measured: argued from a single pass over the data. |
| Positions | learned for the first run; rotary as an ablation | rotary removes 262,144 parameters at T = 2,048 and costs 4% to 10% more time; its quality effect needs a run |
| Tied embeddings | off for the first run; on as an ablation | saves 524,288 parameters (25% of 2,106,624); quality needs a run |
| Gradient checkpointing | off for nano; on only for small | small at T = 2,048 with dropout 0.1 does not fit under the cap without it |
| Precision | fp32 | Phase 4A: bf16 followed fp32's losses within 0.00047 over 40 updates, but it was 2% to 5% slower |
| Compilation | off for the first run | `torch.compile` was 1.59 times faster over 25 updates (Phase 4A). Before training uses it, it needs a driver option, a test, a parity check and a smoke re-run |
| Tokens per update | chosen by experiment, reached with accumulation | Phase 3 used 2,048 (nano) and 8,192 (small); at T = 2,048 one sequence is 2,048 tokens |

As a configuration (field names as in `GPTConfig`):

```json
{"vocab_size": 4096, "block_size": 2048, "n_embd": 128, "n_head": 4, "n_layer": 4, "ff_dim": 512,
 "dropout": 0.0, "attention": "sdpa", "position": "learned", "tie_weights": false, "checkpoint": false}
```

### Time, from the measured throughput

| Run | tokens/s | One pass over 84.5 M tokens |
|---|---|---|
| nano, the configured update, cool (Phase 4A, the first minutes) | 37,260 | about 38 minutes |
| nano, the configured update, hot (Phase 4A, after 9 minutes) | 31,628 | about 45 minutes |
| small, T = 1,536, SDPA, dropout 0 (Phase 3.6, 5-step runs) | 15,493 | about 1.5 hours |
| small, T = 2,048, SDPA, dropout 0 (Phase 3.6, 5-step runs) | 12,663 | about 1.9 hours |

The token files built so far hold 27.5 M of these tokens. The configured run makes one pass over them in
about 13.4 minutes, from a cool start (Section 4, item 3; [PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md),
Section 4). The small rows are still Phase 3.6's short runs on random tokens. The slowdown under sustained
load was measured for nano only, so expect them to be slower than shown. The run saves `latest.pt` every
250 updates, so a long run can stop and resume.

## 4. What is not ready

Items 1 to 4 were the Phase 3.6 blockers. Phase 3.7 resolved them, and the evidence is listed with each.

1. **Resolved: a training driver uses the options.** `training/pretrain.py` builds the model from
   `configs/pretrain_nano_2048.json` with the Phase 3.6 options (fused attention, dropout 0). It reaches 8,192
   tokens per update with `accumulated_step`: 4 sequences in 2 passes.
2. **Resolved: the smoke run at the new window.** Every check passed
   (`artifacts/eval/phase_3_7/smoke/smoke.md`, 2026-12-20):

   | Check | Measured |
   |---|---|
   | first loss | 8.3504, against ln 4,096 = 8.3178 and the predicted 8.3434 |
   | losses and gradient norms | all finite; norms 0.916 to 1.488 before clipping |
   | reload | max logit difference 0 on the same device |
   | resume in a new process | max loss difference 4.77 × 10⁻⁷ (MPS is not bit-exact by design; limit 10⁻⁴) |
   | one fixed batch, 10 updates | 8.3472 → 6.9101 (a mechanics check, not a full overfit) |
   | dev loss with the selection exclusions | 7.9706 nats per token |
   | CPU leg | 3 steps, losses within 4.77 × 10⁻⁷ of the device run |
   | prompt fit | 187 of 187 prompts fit 2,048 − 128 = 1,920 tokens; the longest is 1,635 |
   | step budget | 43 of 50 |

3. **Resolved by sizing: the run reads only the tokenized text.** The token files still hold the first 120 MB
   of the train split: 32,942 of 101,326 chunks, 27,483,606 tokens. The configured 3,355 updates of 8,192
   tokens (27,484,160) are one pass over them. A longer run needs the token files extended first.
4. **Resolved: the selection data no longer overlap the benchmark.** The selection view drops 1,064 of 5,492
   dev chunks (863,924 tokens):
   - every chunk of the two companies whose dev text is in bench prompts (CIK 849399 and 851968);
   - the 933 chunks with at least half of their 13-word runs in pretrain train (`data/leakage.py`).

   The dev loss is reported with the exclusions, with the companies only, and without any.
4a. **Resolved in Phase 4A: the speed is re-timed.** The smoke test ran on battery (73%), under memory
   pressure, and mostly in dark wake, and measured 15,286 tokens/s. Awake on mains power, under
   `caffeinate -i`, the driver's update runs at 36,768 tokens/s on the real text. 15 minutes of the same
   update fall from 37,260 to 31,628 tokens/s (84.9%) as the laptop heats up. The full run takes about
   13.4 minutes, between 12.4 and 14.6 ([PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md)).
5. **The benchmark is not held out.**
   - The 28 keys are public, and the companies come from the dev bucket.
   - A sealed benchmark from validation companies is planned in the roadmap, not built.
   - Until it exists, a bench score after training shows ability on known companies, not generalisation.
6. **The revenue rule for dataset v2 is a proposal.** The frozen datasets still take the largest revenue
   tag ([FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md)). Pretraining text is not affected; SFT
   targets built from revenue figures are.
7. **Measured in Phase 4A:** sustained (thermal) throughput, and bf16 loss parity over 40 updates.
   **Still not measured:**
   - any quality effect of rotary positions, tied embeddings or dropout 0;
   - `torch.compile` beyond 25 updates: its sustained speed and its losses.
8. **Out of scope by instruction:** reinforcement learning, a full Phase 4 run without approval, prices
   (no licensed source), and earnings surprises (no licensed analyst estimates).

## 5. Go / no-go for the first Phase 4 run

| Condition | Status |
|---|---|
| Healthcheck: no FAIL | met (exit 0 on 2026-12-26: PASS 17, FAIL 0, WARNING 4, BLOCKED 2, NOT TESTED 1. The new row, training throughput (4A), is a WARNING because the speed falls below 90% of its start once the laptop is hot) |
| Full research test suite passes | met (879 passed on 2026-12-26) |
| Every bench prompt fits the chosen window with the declared answer allowance | met at 2,048 (36 of 36) |
| Memory and speed measured at that window | met (short runs in Phase 3.6; sustained for 15 minutes in Phase 4A) |
| Training script accepts the options; smoke run and one-batch check pass | met (Phase 3.7 smoke test) |
| Selection data cleaned of bench overlap, or reported both ways | met (both: 1,064 chunks excluded, and reported three ways) |
| Token files cover the training text the run will read (now 27.5 M of 84.5 M tokens), or the run is sized to them | met (sized: 3,355 updates × 8,192 tokens) |
| Speed re-timed with the machine awake on mains power | **met** (Phase 4A: 36,768 tokens/s on the real text; about 13.4 minutes for the run) |
| The owner approves the run (the Phase 3.7 brief forbids starting full pretraining) | **given** on 2026-12-26 for one run of 3,355 updates; the run is done ([Phase 4B](PHASE_4B_RESULTS.md)) |

## 6. Learning roadmap

Each step has a document in this folder and something to do by hand.

1. **Why a blind model gives one answer.** [PHASE_3_6_ROOT_CAUSE_ANALYSIS.md](PHASE_3_6_ROOT_CAUSE_ANALYSIS.md):
   evaluation mode plus greedy decoding is a function, so one input gives one output. Reproduce it with
   `context nano_gpt:best QMB-023` in the bench terminal.
2. **Context windows and attention memory.** [CONTEXT_WINDOW_EXPLAINED.md](CONTEXT_WINDOW_EXPLAINED.md):
   derive the T² term, then recompute the 960 MB dropout prediction and compare it with the measured
   966 MB.
3. **Positions.** Learned tables against rotary embeddings: do the head-size-4 rotation by hand
   ([MODEL_REPAIR_GUIDE.md](MODEL_REPAIR_GUIDE.md) §3b), and prove the distance property from
   R(i)ᵀR(j) = R(j − i).
4. **Optimizer state and resumption.** Why AdamW's m and v, the schedule and every random state must be
   saved. Run the negative-control test and watch the resumed run differ.
5. **Accumulation and checkpointing.** Show that k backward passes of loss / k equal one full-batch
   gradient; explain what checkpointing recomputes and why it cost 38% to 47% more time here.
6. **Precision.** fp32, bf16 and fp16: range against precision, and why autocast keeps softmax,
   normalisation and the loss in fp32. Phase 4A measured the parity: same losses, but slower here.
7. **Training performance.** [The guide](../guides/training_performance.md): count the FLOPs of one token,
   time an asynchronous GPU correctly, read a throttling curve and budget a run. Then compute the
   utilisation from the measured speed yourself: 18.0% of the measured ceiling.
8. **Evaluation integrity.** [EVALUATION_INTEGRITY.md](EVALUATION_INTEGRITY.md): how a lenient grader
   becomes a hackable reward. Write one new attack and the legitimate variant it must not break.
9. **Contamination and point-in-time data.** 13-gram overlap, dev and train exposure, acceptance time
   against filing date ([FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md)).
10. **Next phases.**
   - Phase 4 pretraining at a long window.
   - Then supervised fine-tuning with the loss on the answer tokens only. This is the "small supervised
     run once a model can see its inputs" that the repair brief names as the next experiment.
   - Then LoRA (Phase 5).
   - GRPO (Phase 6) comes last, and only with the strict verifier as its reward.

## 7. Commands

```bash
.venv-research/bin/python -m research.llm_lab.healthcheck                       # the current state, one line per area
.venv-research/bin/python -m pytest                                             # the research test suite
.venv/bin/python test_guards.py                                                 # the production bot's own check
.venv-research/bin/python -m research.llm_lab.bench report                      # strict and 0.1 side by side, blocked counted
.venv-research/bin/python -m research.llm_lab.training.long_context --only memory   # re-measure memory and speed (MPS, minutes)
.venv-research/bin/python -m research.llm_lab.hybrid --demo                     # the rules pipeline and the blocked neural stage
.venv-research/bin/python -m research.llm_lab.training.pretrain --smoke          # the readiness smoke test (at most 50 updates)
caffeinate -i .venv-research/bin/python -m research.llm_lab.training.throughput  # Phase 4A: speed, sustained, variants, bf16 (MPS, about 20 minutes)
```

## 8. Budget

$50 available, **$0 spent**. Nothing was bought and no paid API was called. Phase 3.6 and Phase 4A downloaded nothing.
Phase 3.7 downloaded 435 files from SEC EDGAR, free public records, under the registry's `sec_edgar` approval:
215 filing summaries and 220 income-statement pages, 38,113,160 bytes in all. They were used to check the
revenue rules against the statements companies presented. The first Phase 4 run needs none of these: it runs on this laptop with data already on disk.

## 9. Interview questions

1. **Your model scores 0 on the benchmark. Is it bad at finance?** Unknown. It never saw a question: every
   prompt was blocked before generation. A score needs a model whose window holds the prompt and its answer.
2. **Why train the small model first when a larger one exists in the code?** Phase 3 measured that, on this
   laptop, training time limited the result more than size. The cheapest informative experiment comes
   first; the larger shape is justified only by the smaller one's curve.
3. **What would make you stop a Phase 4 run early?**
   - A first loss far from ln V.
   - Non-finite losses.
   - Validation rising while training falls.
   - Throughput dropping sharply under sustained load: thermal throttling makes the time budget wrong.
4. **What does "ready" mean here, exactly?** Every condition in Section 5 met and recorded, including the
   owner's approval. Code that exists is not the same as a measured result.
