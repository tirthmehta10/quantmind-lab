# Phase 4A results: one inconsistency explained, and the training speed measured

Written 2026-12-26. Phase 4A comes before the first Phase 4 pretraining run. It had two tasks:

- explain why the bench terminal once printed one generated text for three different questions, when the
  healthcheck says no prompt reaches the model;
- measure how fast, and for how long, this laptop trains the Phase 4 setup, so the run can be planned from
  measurements.

No model was trained. The benchmark builds models and throws them away. Each of its three parts on the
real text stops at or below 50 updates, the driver's own limit without the owner's approval. Together they
made 130 updates, each part from fresh weights (Section 2). Its long part runs on random tokens. The
production WhatsApp bot was not changed, and no sealed test split was opened.

The outputs are under `research/llm_lab/artifacts/eval/phase_4a/`, which is not in Git. The experiment
register has one entry per result:
[E33 to E36](../research/EXPERIMENTS.md#phase-4a-the-inconsistency-and-training-performance). The learning
guide for this phase is [training performance](../guides/training_performance.md).

## 1. Identical text for different questions: historical, not current

**The report.** The interactive bench once printed the same generated nonsense for QMB-001, QMB-010 and
QMB-028 with `nano_gpt:best`. The current healthcheck says strict inference blocks all 28 prompts before
generation. Both cannot describe the same code. Four explanations were tested, and none was assumed:

1. **a remaining defect**: some path of the current code still generates from a cut prompt;
2. **cached output**: a stored result shown instead of a new run;
3. **an old session**: a bench process started before the Phase 3.6 repair, still running;
4. **historical results**: output of the Phase 3.5 code, or a report it wrote.

**Method.**

- **Fresh processes.** Each run started a new Python process with `-B -X pycache_prefix=<a new, empty
  folder>`, so no bytecode compiled from an older tree could load.
- **The terminal as a person uses it.** A pseudo-terminal typed the same lines a person would and recorded
  what the screen showed.
- **Two code trees.** The current tree, at commit 994e540 with no change under `research/` at the time,
  and, separately, the Phase 3.5 tree, commit 08bbe4a. The Phase 3.5 tree was extracted into a scratch
  folder with `git archive` and given the same checkpoint and tokenizer.
- **Every call of the model counted.** A forward pre-hook on every module
  (`torch.nn.modules.module.register_module_forward_pre_hook`) counted the GPT's forward passes during
  each command. It observes and changes nothing, and it is the method of the preflight trace.
- **The same weights.** `nano_gpt/best.pt` has not changed since 2026-12-13 (sha256 `6149873c…`), so both
  trees read the same model.

**Evidence.**

| Explanation | What was checked | Result |
|---|---|---|
| A remaining defect | The current tree, in a fresh process: `why`, `run`, `context`, `scores` and `choice` with plain `nano_gpt:best`, for QMB-001, QMB-010 and QMB-028, then for all 28 | All blocked before generation: 2,016, 1,722 and 2,084 prompt tokens + 160 reserved for the answer > the window of 64. **0 forward passes in every command.** The full run attempted 0 and blocked 28. **Ruled out.** |
| Cached output | Where the terminal's outputs come from | Only from runs made in the same process (`Desk.runs`, in memory). No command reads a saved report, and nothing survives the process. **Ruled out**, across processes. Within one session the cache is real: in the Phase 3.5 tree the first `why` generated all 28 answers (4,480 forward passes, 28 × 160 characters), and the next two `why` commands made 0, reusing that run. |
| An old session | Every running Python process | No bench process was running. The one long-running lab process (since 2026-12-13) is `demos.playground`, a free-text prompt for the character model. It loads no scenario. **Ruled out.** |
| Historical results | The Phase 3.5 tree in a fresh process, with the same checkpoint; the saved reports | `why nano_gpt:best 1`, `10` and `28` print one text: "The re rond sthe rond sthe sthe row s sthe sthe rororon s sthe cororons." The report saved before the repair (`phase_3_6/baseline/report_v0_3_5.json`) holds it for all 28 scenarios under plain `nano_gpt:best`. The current report (`bench/report.json`, 2026-12-19) holds no output for `nano_gpt:best`, because all 28 are blocked, and this text only under `nano_gpt:best@truncate`. **Confirmed.** |

**Where the text can still appear.** Only under the explicit name `nano_gpt:best@truncate`, which the
`solvers` list labels as the historical policy. In the current tree, `why nano_gpt:best@truncate 1` made
4,480 forward passes and printed the same text. That is by design: it is how the Phase 3.5 numbers still
reproduce.

**Conclusion.** The identical text is a historical result. The Phase 3.5 code kept the last 64 characters
of every prompt, and those characters are the same in all 28. The text comes from sessions and reports
made before the Phase 3.6 repair. It is not cached output and not an old session, and the generation path
has no remaining defect.

**Two defects in what was displayed, now fixed.** The current code reported the blocked case
inconsistently, and that could make the old symptom look current:

1. **The terminal.** `why`, `scores` and `compare` printed a blocked scenario as `FAIL  score 0.000` with
   the output `(nothing)`, and `why` printed its reason code twice (`context_overflow: context_overflow:
   …`). Meanwhile `run` printed `BLOCKED … the model was not called`. They now print `BLOCKED` and "not
   scored". The output line reads "(not generated: the model was not called)", the reason is printed once,
   and the `scores` summary counts the blocked scenarios.
2. **The preflight script's transcript mode** (`tools/quantmind_preflight.py --log`). It took the empty
   outputs of blocked scenarios as identical responses. On a transcript of the current tree, in which the
   model was never called, it reported "BLOCKED  Identical responses on different displayed questions" and
   exited 2. That is the Phase 3.5 alarm, raised by an empty output. Blocked questions are now counted
   apart. When every displayed question was blocked, the check ends with "NOT RUN" and exit 1. A transcript
   of the Phase 3.5 tree still exits 2.

Neither change touches a stored verdict, a score or the generation path. The new tests are
`test_why_scores_and_compare_show_a_blocked_scenario_as_blocked_not_failed` and
`test_the_preflight_transcript_check_tells_identical_answers_from_questions_never_run`, in
`tests/test_bench_terminal.py`. Both fail on the code before the change and pass after it.

What the terminal prints now, in a fresh process (the full transcript is not kept in Git):

```
bench> why nano_gpt:best 1
  nano_gpt:best on QMB-001: A reported annual figure from one 10-K
  QMB-001  BLOCKED  not scored
    checks   answer -   evidence -   calculation -   format -
    output   (not generated: the model was not called)
    because  context_overflow: 2,016 prompt tokens + 160 reserved for the answer > window of 64

bench> scores nano_gpt:best
  nano_gpt:best: answer / evidence / calculation / format, then the reasons
  QMB-001  BLOCKED    -    [- - - -]  context_overflow
  ...
  passed 0 of 28 (strict); 0 under version 0.1; blocked 28 (the model was not called)
```

The preflight script's transcript mode, on that transcript: "NOT RUN  Every displayed question was blocked
before generation (context_overflow): no response to compare.", exit 1.

## 2. How the speed was measured

The benchmark is `research.llm_lab.training.throughput`. It ran on 2026-12-26 from 11:47 to 12:07 MST,
20 minutes in all, under `caffeinate -i`.

- **Conditions, read by the benchmark at the start and again at the end.** A MacBook Air, Apple M5 (8 GPU
  cores), 16 GB, macOS 26.6.2, Python 3.14.4, PyTorch 2.15.0. It was on mains power ("AC attached", the
  battery at 80% and not charging), with Low Power Mode off and idle sleep prevented. The thermal state
  was nominal at both ends. A browser was running in the background, and was left alone.
- **The order.** A fanless laptop gets slower as it heats, so the order of the parts matters:
  1. the real-text part, then the 15-minute sustained part, both from a cool machine, as a real run starts;
  2. a cool-down: idle until macOS read the thermal state as nominal again, and at least 3 minutes
     (181 s; it read fair for the first 45 s);
  3. the matrix-product ceiling, the pieces of one pass, and the eleven variants;
  4. bf16 against fp32.
- **Timing.** Every timed region starts and ends with `torch.mps.synchronize()`, because the GPU runs
  asynchronously. The first updates of each process are discarded: 5 for the GPU runs, 1 for the CPU.
  Times are medians with the 10th and 90th percentiles.
- **Isolation.** Each variant and the sustained part ran in their own Python process, under the driver's
  memory cap (half of what macOS recommends for the GPU). Their tokens are random, drawn on the CPU for
  every update and then moved to the GPU. The speed does not depend on what the tokens say.
- **The real text.** The real-text part runs the driver's own `pretrain.train()`, unchanged, on the train
  token files. Its checkpoints went to a scratch folder that was deleted afterwards.
- **Updates on the real text: 130 in all.** They were 50 in the driver's timing run and 40 in each of the
  two parity runs. Each started from fresh weights and was thrown away, so no model was trained. Each part
  stayed within 50. But the smoke test counts all its legs against one limit of 50, and this benchmark
  did not, so the total is stated here. On random tokens it made 4,022 updates: 3,768 sustained and 254
  in the variants.

## 3. Results

### 3.1 The driver on the real text

| Measure | Value |
|---|---|
| Updates | 50 of 8,192 tokens (4 sequences of 2,048 in 2 passes), fp32, fused attention |
| Time per update | median 0.2228 s; 10th to 90th percentile 0.2209 to 0.2282 s; the first update 0.363 s |
| Speed | **36,768 tokens/s** |
| Loss | 8.3504 → 7.0821 (dev 8.3488 → 7.0444); every loss and gradient norm finite |
| Dev evaluation, 32 windows | 0.486 s at step 0 (the first call), 0.176 s at step 50 |
| Against earlier figures | 2.41 times the Phase 3.7 smoke test (15,286, on battery and mostly asleep). 5.3% below Phase 3.6's 38,815, which was measured differently: 5 updates of 3 sequences in one pass, on random tokens |

### 3.2 Sustained: 15% slower after 8 minutes

The configured update ran for 15 minutes on random tokens. That is 3,768 updates, with the thermal state
read every 30 seconds outside the timed regions.

| Minutes | Tokens/s, per minute | Thermal state |
|---|---|---|
| 0 to 5 | 37,033 to 37,502 | nominal |
| 6 to 7 | 34,800 and 34,813 | nominal; fair from 7.5 minutes |
| 8 | 33,157 | fair |
| 9 to 13 | 30,886 to 31,729 | fair |
| 14 | 32,801 | fair |

- **Early** (0.5 to 3.5 minutes): 37,260 tokens/s. **Late** (the last 3 minutes): 31,628 tokens/s, **84.9%**
  of the early speed. The first minute more than 10% slower than early was minute 8.
- **The speed fell in steps, not gradually.** It held near 37,600 until 360 s and dropped 7% at 360 s. It
  held near 34,900 until about 500 s, and from 510 s it was near 31,800. This looks like a lower clock
  setting chosen by the system. It was not measured directly.
- **macOS's thermal state lagged the speed.** It read nominal at 420 s and first read fair at 450 s, more
  than a minute after the first step. It never reached serious.
- **For the plan:** the same update passed its 3,355th repetition, the length of the full run, at 795 s.

### 3.3 Where the time goes

**The ceiling.** Matrix products, 20 repetitions each after 3 warm-up ones, in TFLOP/s:

| Product | fp32 | bf16 |
|---|---|---|
| square 1,024 | 1.054 | 1.865 |
| square 2,048 | 2.323 | 10.559 |
| square 4,096 | **2.898** | **12.188** |
| q, k or v projection: (4,096 × 128) by (128 × 128) | 0.517 | 0.561 |
| MLP up: (4,096 × 128) by (128 × 512) | 1.343 | 2.120 |
| MLP down: (4,096 × 512) by (512 × 128) | 1.335 | 2.141 |
| output layer: (4,096 × 128) by (128 × 4,096) | 2.606 | 7.120 |

The large fp32 squares reach 2.9 TFLOP/s, as measured on 2026-12-12 (the lab's hardware table). The
model's own products are smaller. The 128-wide projections reach a fifth of the ceiling, and bf16 does not
help them.

**Utilisation.** Training costs 14,158,848 FLOPs per token (forward 4,719,616: projections and MLP
1,572,864, attention 2,098,176, output layer 1,048,576). At 36,768 tokens/s that is 0.521 TFLOP/s, **18.0%
of the fp32 ceiling**. An update of 116.0 GFLOP would take 40.0 ms at the ceiling, and it takes 222.8 ms.

**The pieces of one pass.** Each piece was timed alone, forward and backward, for one pass of 2 sequences
(4,096 tokens), in fp32:

| Piece | ms | Per pass, 4 layers | Share |
|---|---|---|---|
| attention kernel (causal, fused) | 22.97 per layer | 91.9 | **73%** |
| MLP (D → F → D, GELU) | 2.32 per layer | 9.3 | 7% |
| output layer and cross-entropy | 9.44 | 9.4 | 8% |
| LayerNorm, 2 per block | 1.07 each | 8.5 | 7% |
| q, k, v and output projections | 1.50 per layer | 6.0 | 5% |
| sum | | 125.1 | |
| optimizer step, default AdamW (94 tensors) | 2.69 per update | | |
| optimizer step, fused AdamW | 1.67 per update | | |

The fused attention kernel takes 73% of a pass, for 44.5% of the FLOPs as counted here. The count charges
each token only for the keys it can see. If the kernel also computes the masked half, which was not
checked, attention's share of the arithmetic is 61.5%. Either way it is the bottleneck, and nothing short
of a faster kernel would change that. The pieces sum to 125.1 ms. A measured update is
222.8 ms, two passes and a 2.7 ms optimizer step, which puts a pass at about 110 ms. Pieces timed alone
therefore over-count by about 14%, because each ends with its own sync and sum. The fused optimizer saves
1.0 ms of a 223 ms update: 0.5%.

### 3.4 One change at a time

Random tokens, 5 warm-up and 20 timed updates, each variant in its own process. The configured update
ran first and again last, to show how much the machine itself drifted.

| Variant | Tokens/s | Against the first configured run | Peak after a forward pass, MiB | Verdict |
|---|---|---|---|---|
| configured: 2 passes of 2 sequences, fp32, fused attention | 35,245 | 1.00 | 869 | the reference |
| 1 pass of 4 sequences | 35,836 | 1.02 | 1,578 | no measurable gain; 82% more memory |
| 4 passes of 1 sequence | 34,706 | 0.98 | 451 | no measurable loss; 48% less memory |
| hand-written attention | 30,376 | **0.86** | 1,189 | slower and larger, as Phase 3.6 found |
| bf16 autocast | 34,658 | 0.98 | 802 | no gain |
| fused AdamW | 36,409 | 1.03 | 869 | inside the noise; its pieces predict 0.5% |
| one host sync per update | 35,358 | 1.00 | 869 | no gain at 0.23 s per update |
| `torch.compile` | 56,052 | **1.59** | not read | the one large gain; the first update took 3.5 s |
| fused AdamW, one sync and `torch.compile` | 59,940 | **1.70** | not read | the fastest; its first update took 0.7 s, after the compile cache |
| configured, again | 36,161 | 1.03 | 869 | the drift: the noise is about 3% |
| the CPU | 27,657 | 0.78 | | 3 timed updates; the GPU is only 1.3 times faster |

- **The same arithmetic.** Every fp32 variant computed the same first loss, 8.3451, including the compiled
  ones and the CPU. bf16 gave 8.3454. Every loss was finite.
- **Memory under `torch.compile`.** The memory hook was left off for the compiled model, because it can
  break the compiled graph. The driver's allocation peak is the same as without it: 2,107 MiB against
  2,109.
- **Not measured.** Where the compiler's gain comes from, its speed when the machine is hot, and its
  losses after the first update.

### 3.5 bf16 against fp32

Two runs of 40 updates on the real text, from the same initial weights, with the same batches and the same
learning-rate schedule. Both dev losses were scored in fp32 on the same windows.

| Measure | fp32 | bf16 | Difference |
|---|---|---|---|
| first loss | 8.35042 | 8.35033 | −0.00009 |
| loss after 40 updates | 7.40340 | 7.40321 | −0.00019 |
| largest difference at any update | | | 0.00047 (mean 0.00019) |
| dev loss after 40 updates | 7.36862 | 7.36854 | −0.00008 |
| median time per update | 0.2248 s | 0.2357 s | bf16 4.6% slower |

Over 40 updates bf16 trains like fp32, but it is slower here: 4.6% in this pair, 1.7% among the variants.
bf16 speeds up large products, yet the products are a small share of this model's time, and the attention
kernel did not get faster. The first run stays in fp32.

### 3.6 Memory and checkpoints

- **Training memory.** 869 MiB allocated after a forward pass, when the activations for the backward pass
  are alive. The driver's peak is 2,109 to 2,141 MiB, and the process's resident memory 474 MiB.
  macOS recommends at most 12,124 MiB for the GPU, so the driver's cap is 6,062 MiB, and the run uses about
  a third of it.
- **The state is small.** Weights, gradients and AdamW's moments come to 2,106,624 × 16 bytes = 32.1 MiB.
  The activations take the rest.
- **Checkpoints.** `latest.pt` is 24.2 MiB and takes 0.097 s to write. The prediction was 24.1 MiB for
  the weights, m and v at 12 bytes per parameter, plus small states.
- **Data.** A batch read from the memory-mapped token files takes 0.36 ms, and opening them 0.07 s.

## 4. The full run's time

The configured run is 3,355 updates of 8,192 tokens: one pass over the 27,483,606 tokens in the train token
files. It evaluates 15 times (step 0, every 250 and the last), and writes `latest.pt` 14 times, plus
`best.pt` at most once per evaluation.

| Speed used | Updates | Evaluations | Checkpoints | Total |
|---|---|---|---|---|
| early, cool (37,260 tokens/s) | 12.3 min | 5.0 s | 2.8 s | 12.4 min |
| late, hot (31,628 tokens/s) | 14.5 min | 5.0 s | 2.8 s | 14.6 min |
| the driver's real-text speed (36,768 tokens/s) | 12.5 min | 5.0 s | 2.8 s | 12.6 min |
| along the sustained curve, from a cool start | 13.25 min | 5.0 s | 2.8 s | **13.4 min** |

- **The estimate.** About 13.4 minutes, and between 12.4 and 14.6. The updates are 99% of it.
- **Thermals.** The run fits one session, inside the 30 to 45 minutes this laptop is planned for. It will
  run hot, at about 85% of its starting speed, for roughly its second half.
- **A pass over all 84.5 M train tokens** would take 37.8 minutes at the cool speed and 44.5 at the hot
  one. That needs the token files extended first, and it is at the edge of one session, so it would rely
  on `latest.pt` and `--resume`.

## 5. What this changes for the first run

**Keep the smoke-tested configuration unchanged:** fp32, the fused attention kernel, 2 passes of 2
sequences, the default AdamW, and the driver's own update.

- **Nothing small is worth a change.** fp32 to bf16, the optimizer kernel, the pass count and the host
  syncs moved the speed by less than the 3% noise of the measurement, or made it slower.
- **`torch.compile` is the exception: 1.59 times the speed**, 1.70 with fused AdamW and one sync. That
  would make the run about 8 to 9 minutes instead of 13.4. Even so, it is not recommended for the first
  run. It changes the code path the smoke test verified, and it was measured for 25 updates from a cool
  machine. Before it is used for training it needs:
  1. a driver option and a test;
  2. a parity check against eager on the real text, as Section 3.5 did for bf16;
  3. a smoke test re-run with the option on;
  4. a sustained measurement.
  It is worth that work before a longer run, such as the full 84.5 M tokens, where it would save about
  15 minutes and some of the heat.
- **Expected for the first run:**
  - about 13.4 minutes;
  - 0.9 GiB allocated and 2.1 GiB at the driver's peak, under a 6 GiB cap;
  - 15 dev evaluations, and checkpoints of 24 MiB.
- **How to run it, once approved.** On mains power, with the lid open and nothing heavy running:

```bash
caffeinate -i .venv-research/bin/python -m research.llm_lab.training.pretrain --approved
caffeinate -i .venv-research/bin/python -m research.llm_lab.training.pretrain --resume --approved   # only if it was interrupted
```

## 6. Readiness for the first Phase 4 run

| Condition | Status |
|---|---|
| Healthcheck: no FAIL | met (exit 0 on 2026-12-26: PASS 17, FAIL 0, WARNING 4, BLOCKED 2, NOT TESTED 1. The new row, training throughput (4A), is a WARNING because the speed falls below 90% of its start once the laptop is hot) |
| Full research test suite passes | met (879 passed on 2026-12-26) |
| Speed re-timed with the machine awake on mains power | **met** (36,768 tokens/s on the real text; 84.9% of the early speed after 15 minutes) |
| The run's time and memory fit one session | met (about 13.4 minutes; a driver peak of 2.1 GiB under a 6 GiB cap) |
| bf16 loss parity | measured over 40 updates (within 0.00047); not used, because it is slower |
| The owner approves the run | **not given** |

**Decision: ready to start the first nano pretraining run once the owner approves it.** No measured
condition is outstanding. Not ready to claim any financial ability: no model has been trained, and the
benchmark is still not held out ([PHASE_4_READINESS.md](PHASE_4_READINESS.md), Section 4).

## 7. Limitations

- **One machine, one afternoon.** The heat a fanless laptop builds depends on the room, the surface and
  the background load. Another day can differ by a few percent.
- **Short comparisons.** The variants ran 20 timed updates each. The configured update differed by 2.6%
  between its first and last runs, so smaller differences are not resolved.
- **`torch.compile` is measured only briefly.** It ran 25 updates, from a cool machine, with default
  settings, and its losses after the first update are not compared.
- **The parity covers 40 updates.** It says nothing about bf16 at the end of a long run.
- **The thermal state is coarse** and lags the speed. The chip's temperature needs administrator rights and
  was not read.
- **Random tokens.** The variants and the sustained part used random tokens. Reading the data is therefore
  measured only in the real-text part, where a batch read takes 0.36 ms.
- **The pieces are timed alone.** They over-count a pass by about 14%. Their shares are a guide to where
  the time goes, not an exact split.

## 8. Reproduce

```bash
caffeinate -i .venv-research/bin/python -m research.llm_lab.training.throughput                    # every part, about 20 minutes
caffeinate -i .venv-research/bin/python -m research.llm_lab.training.throughput --only sustained   # one part, merged into throughput.json
.venv-research/bin/python -m research.llm_lab.training.throughput --only budget                    # the run's time again, from the saved measurements
.venv-research/bin/python -m pytest research/llm_lab/tests/test_throughput.py                       # the arithmetic and limits, on the CPU
.venv-research/bin/python -m research.llm_lab.healthcheck                                           # includes the row "training throughput (4A)"
.venv-research/bin/python -m research.llm_lab.bench                                                 # then: why nano_gpt:best 1
.venv-research/bin/python -B research/llm_lab/tools/quantmind_preflight.py --log FILE                # check a saved transcript
```

The benchmark writes `artifacts/eval/phase_4a/throughput.json` and `throughput.md`.
