# Phase 4 readiness (after Phase 3.6)

Phase 4 in the [roadmap](../ROADMAP.md) is **pretraining a small GPT** on the lab's financial text, with
two goals:

- beat the Kneser-Ney n-gram on 100 MB of text: 0.954 bits per byte on validation, with a paired interval
  that excludes zero;
- reach a context long enough to read a benchmark question.

This document says what is ready, what is not, and what to run first. Nothing in it has been started:
Phase 3.6 ran no training.

## 1. The assessment

**Ready to start Phase 4 with a smoke run and one nano pretraining experiment, once the owner approves.
Not ready to claim any financial ability.**

What Phase 3.6 established:

- The saved models cannot read a benchmark question: 64-token windows against 415 to 1,144-token prompts.
- Their neural accuracy is therefore **blocked, not 0%**. The healthcheck reports it as BLOCKED.
- The rules solver's 28 of 28 is arithmetic, not a model.
- The infrastructure to train a model that can read the questions is built, tested and measured.
- Three steps between it and a training run are not done (Section 4).

## 2. What is ready

| Area | State | Evidence |
|---|---|---|
| Pretraining text | 369.6 MB train text, 84,534,649 BPE tokens (4.37 bytes per token); dev 4,584,354 tokens. The token files on disk hold only the first 120 MB of the train split (section 4, item 3) | dataset receipts; `long_context --only lengths`; `tokens/bpe4096/train/index.json` |
| SFT and RL data | SFT 24,312 train and 3,106 dev; RL 4,731 train and 2,153 dev; test splits sealed, opened 0 times | healthcheck: dataset integrity, sealed test sets |
| Tokenizer | BPE-4,096 | healthcheck: tokenizer compatibility |
| Model | the GPT with fused attention, rotary positions, tied embeddings and gradient checkpointing as options; defaults unchanged; old checkpoints load | `test_long_context.py`, 35 tests |
| Training mechanics | warm-up and cosine schedule, clipping at 1.0, AdamW with decay on matrices only; gradient accumulation equal to the full batch (tested) | `train_gpt.py`, `test_long_context.py` |
| Checkpoints | `best.pt` and `latest.pt` with optimizer, schedule, every random state, tokenizer and dataset identity; resuming gives bit-identical weights | `test_checkpointing.py`, `test_scaling_study.py` |
| Memory and speed | measured for 2 shapes × 4 windows × 7 variants on this laptop | [CONTEXT_WINDOW_EXPLAINED.md](CONTEXT_WINDOW_EXPLAINED.md) |
| Evaluation | strict verifier (705 of 705 on its own test); blocked kept apart from failed; 151 robustness variants; contamination scan | [EVALUATION_INTEGRITY.md](EVALUATION_INTEGRITY.md) |
| Health | 11 PASS, 0 FAIL, 3 WARNING, 2 BLOCKED, 1 NOT TESTED | `python -m research.llm_lab.healthcheck` |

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
| Precision | fp32 | bf16 changed nano's speed by −2% to +2%; not wired into training until a loss-parity check exists |
| Tokens per update | chosen by experiment, reached with accumulation | Phase 3 used 2,048 (nano) and 8,192 (small); at T = 2,048 one sequence is 2,048 tokens |

As a configuration (field names as in `GPTConfig`):

```json
{"vocab_size": 4096, "block_size": 2048, "n_embd": 128, "n_head": 4, "n_layer": 4, "ff_dim": 512,
 "dropout": 0.0, "attention": "sdpa", "position": "learned", "tie_weights": false, "checkpoint": false}
```

### Time, from the measured throughput

| Run | tokens/s | One pass over 84.5 M tokens |
|---|---|---|
| nano, T = 2,048, SDPA, dropout 0 | 38,815 | about 36 minutes |
| small, T = 1,536, SDPA, dropout 0 | 15,493 | about 1.5 hours |
| small, T = 2,048, SDPA, dropout 0 | 12,663 | about 1.9 hours |

The token files built so far hold 27.5 M of these tokens; one pass over them alone takes about 12 minutes
(section 4, item 3). These speeds come from 5-step runs on random tokens. A fanless laptop slows under sustained load. The
first real run must log its own speed, and save `latest.pt` so a long run can stop and resume.

## 4. What is not ready

1. **No training script uses the new options yet.**
   - `scaling_study.MODEL_KEYS` passes only the six original model fields.
   - Neither training loop calls `accumulated_step`.
   - The options and accumulation are tested as functions; wiring them into a config is the first Phase 4
     change.
2. **No smoke run at the new window.** That means at most 50 steps at T = 2,048 on the real pretraining
   text. It should show:
   - a first loss near ln 4,096 = 8.318 (the memory benchmark measured 8.34 to 8.38 on random tokens);
   - finite losses;
   - a `latest.pt` that resumes;
   - a one-batch overfit.
3. **Only a third of the training text is tokenized.**
   - The pretraining build wrote BPE token files for the first 120 MB of the train split (its
     `train_token_bytes` setting, 120,000,000): 32,942 of 101,326 chunks, 27,483,606 tokens.
   - The 84.5 M figure counts the whole 369.6 MB split (`long_context --only lengths`).
   - A pass over the files as they stand takes about 12 minutes at 38,815 tokens/s. A pass over the whole
     split needs the token files extended first.
4. **The selection data overlap the benchmark.** Two pretraining dev records contain a 13-word run of a
   bench passage (QMB-002 and QMB-028), and three bench companies have dev records. Exclude them from
   checkpoint selection, or report selection with and without them.
5. **The benchmark is not held out.**
   - The 28 keys are public, and the companies come from the dev bucket.
   - A sealed benchmark from validation companies is planned in the roadmap, not built.
   - Until it exists, a bench score after training shows ability on known companies, not generalisation.
6. **The revenue rule for dataset v2 is a proposal.** The frozen datasets still take the largest revenue
   tag ([FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md)). Pretraining text is not affected; SFT
   targets built from revenue figures are.
7. **Not measured at all:**
   - sustained (thermal) throughput;
   - any quality effect of rotary positions, tied embeddings or dropout 0;
   - bf16 loss parity.
8. **Out of scope by instruction:** reinforcement learning, a full Phase 4 run without approval, prices
   (no licensed source), and earnings surprises (no licensed analyst estimates).

## 5. Go / no-go for the first Phase 4 run

| Condition | Status |
|---|---|
| Healthcheck: no FAIL | met (exit 0) |
| Full research test suite passes | met (see the Phase 3.6 report) |
| Every bench prompt fits the chosen window with the declared answer allowance | met at 2,048 (36 of 36) |
| Memory and speed measured at that window | met (short runs) |
| Training script accepts the options; smoke run and one-batch overfit pass | **not met** |
| Selection data cleaned of bench overlap, or reported both ways | **not met** |
| Token files cover the training text the run will read (now 27.5 M of 84.5 M tokens), or the run is sized to them | **not met** |
| The owner approves the run (the Phase 3.6 brief forbids starting full Phase 4 training) | **not given** |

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
   normalisation and the loss in fp32.
7. **Evaluation integrity.** [EVALUATION_INTEGRITY.md](EVALUATION_INTEGRITY.md): how a lenient grader
   becomes a hackable reward. Write one new attack and the legitimate variant it must not break.
8. **Contamination and point-in-time data.** 13-gram overlap, dev and train exposure, acceptance time
   against filing date ([FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md)).
9. **Next phases.**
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
```

## 8. Budget

$50 available, **$0 spent**. Nothing was bought, no paid API was called, and nothing was downloaded in
Phase 3.6. The first Phase 4 run needs none of these: it runs on this laptop with data already on disk.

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
