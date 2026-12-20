# LLM research lab

The research side of [QuantMind Lab](../../README.md): an isolated workspace for
building and training language models. The production bot (everything at the
repository root) does not import anything from here and does not install any
of the lab's libraries.

**Long-term goal:** a financial language model that we train and run
ourselves, with Claude as an optional fallback instead of the main engine.

---

## Status

| Phase | What | State |
| --- | --- | --- |
| 1 | Character tokenizer + bigram next-token model, tests, training demo | **Done**: val loss 2.5296 at the last step (4,225 params); 2.47 when the stopping step is chosen fairly (Phase 2 study) |
| 2 | Self-attention, multi-head attention, transformer block, QuantMind Nano GPT | **Done**: GPT built from scratch and tested (816,705 params). Fair 5-seed result: val 2.42 ± 0.01, slightly better than the bigram network (2.47), not distinguishable from a count bigram (2.44), well behind a count 3-gram (2.18). Trained to step 2,000 it recites 46 of the 48 training sentences (val 5.04) |
| 3 | Financial data platform: licence gate, point-in-time tables, BPE tokenizer, four datasets, knowledge graph, daily ingestion, scaling study | **Done, except prices**: 4.08 GB collected from 9 approved sources; 129,124 filings, 123,432 events and 2.23 M statement figures for 664 index companies; four datasets built, three sealed test splits opened 0 times. Scaling study, in bits per byte on unseen companies: the Kneser-Ney n-gram wins on 100 KB and 1 MB; on 10 MB the BPE GPT wins (1.055 against 1.162 after 24,000 steps); on 100 MB, with the same eleven minutes of training, the n-gram is ahead again (0.954 against 1.001, paired interval +0.026 to +0.071), while the GPT stays ahead on the 42% of validation text that does not repeat the training set. No licensed price source yet, so no return labels |
| 3.5 | Evaluation before training: QuantMind Bench, a verifier with named reasons, an interactive terminal | **Done**: 28 financial scenarios on real SEC and BLS data (one synthetic fixture and one synthetic edit, both labelled), keys checked by an independent recomputation; the verifier judges 435 of 435 planted wrong and rewritten answers correctly. The saved checkpoints pass 0 of 28 (they read 64 characters of 1,084 to 2,082-character prompts) and are at or below guessing on multiple choice: no financial ability shown |
| 3.6 | Diagnosis and repair before training: why every model gave one answer, a strict context policy, checkpoint persistence, long-context options, a strict verifier, data-quality checks | **Done**: the 28 prompts share one 64-character ending, so the 64-token models were given one identical input (silent truncation); a prompt that does not fit is now blocked before generation and counted, never cut. The verifier 0.1 accepted a note to the grader in 28 of 28 cases and a wrong answer line before the right one in 22 of 22; the strict verifier refuses all 298 such attacks and still passes 90 legitimate variants (705 of 705). Measured on this laptop: all bench prompts fit 2,048 BPE tokens with room for the answer, and a nano GPT training step at T = 2,048 (fused attention, dropout 0) holds 1.2 GB and runs at 38,815 tokens/s in short runs. 151 robustness variants, a contamination scan (nothing in any train split), a research-only hybrid demo and a healthcheck. No model was trained |
| 4 | Pretraining a small GPT; Hugging Face model loading | Planned |
| 5 | Supervised fine-tuning, LoRA / QLoRA (MLX) | Planned |
| 6 | Reward engineering, GRPO experiments | Planned |
| 7 | Evaluation harness, optimisation, local inference, bot integration behind a flag | Planned |

Each phase is marked done only when its code runs, has tests, and has a
recorded result. No placeholder modules.

---

## Quick start

From the repository root:

```bash
# one-time: the research environment (separate from the bot's .venv)
uv venv .venv-research --python 3.14
uv pip install --python .venv-research/bin/python -r requirements-research.txt

.venv-research/bin/python -m pytest                                      # all lab tests (673, under a minute)
.venv-research/bin/python -m research.llm_lab.training.train_char_lm     # train (~2 s)
.venv-research/bin/python -m research.llm_lab.training.train_char_lm --device mps --no-save
```

Learning material: [Phase 1: tokenizer and bigram](docs/01_tokenizer_and_bigram.md),
[Phase 2: attention and GPT](docs/02_attention_and_gpt.md),
[Phase 3: the financial data platform](docs/03_financial_data_platform.md),
[Phase 3.5: evaluating financial answers](docs/evaluation/LEARNING_GUIDE.md),
[Phase 3.6: diagnosis and repair](docs/evaluation/PHASE_3_6_ROOT_CAUSE_ANALYSIS.md),
[guide: the financial knowledge graph](docs/guides/financial_knowledge_graph.md).
Research notes: [analysis of two papers](docs/research/PAPER_ANALYSIS.md),
[references](docs/research/REFERENCES.md),
[experiment register](docs/research/EXPERIMENTS.md),
[limitations](docs/research/LIMITATIONS.md),
[roadmap](docs/ROADMAP.md),
[architecture and designs](docs/research/ARCHITECTURE_AND_ROADMAP.md).
Evaluation (Phase 3.5): [QF-Bench analysis](docs/evaluation/QF_BENCH_ANALYSIS.md),
[benchmark architecture](docs/evaluation/BENCHMARK_ARCHITECTURE.md),
[testing strategy](docs/evaluation/TESTING_STRATEGY.md),
[Phase 3.5 status and roadmap](docs/evaluation/PHASE_3_5_ROADMAP.md).

```bash
.venv-research/bin/python -m research.llm_lab.demos.attention_demo       # Q, K, V step by step
.venv-research/bin/python -m research.llm_lab.training.train_gpt         # Nano GPT (~40 s on MPS)
.venv-research/bin/python -m research.llm_lab.eval.compare_models        # bigram vs n-gram vs GPT, memorisation checks
.venv-research/bin/python -m research.llm_lab.eval.baseline_study        # the comparison to quote: 5 seeds, dev-selected (~5 min)
.venv-research/bin/python -m research.llm_lab.demos.playground           # type prompts to the saved Nano GPT (no training)
```

Phase 3, the data platform. The first block only reads what is on disk:

```bash
.venv-research/bin/python -m research.llm_lab.data.inventory             # every download, dataset and sealed test split
.venv-research/bin/python -m research.llm_lab.data.registry              # every source and its licence decision
.venv-research/bin/python -m research.llm_lab.data.contracts             # every table, its columns and its known-at column
.venv-research/bin/python -m research.llm_lab.data.build_reference --report   # also: build_pretrain, build_sft, build_rl, build_quant
.venv-research/bin/python -m research.llm_lab.graph.kg --about security:FB --as-of 2019-06-28
.venv-research/bin/python -m research.llm_lab.training.scaling_study --summary
.venv-research/bin/python -m research.llm_lab.training.scaling_study --config research/llm_lab/configs/scaling_study_100mb.json --repetition bpe4096:100000000   # who wins on repeated text
.venv-research/bin/python -m research.llm_lab.data.ingest --status       # the last ingestion run and its checks
.venv-research/bin/python -m research.llm_lab.data.ingest --plan         # what the next run would read
```

These write. Builders read the downloads and never the network. Fetching is done by `ingest --run` and by
the source modules in `data/sources/` (a file already downloaded is reused); requests to the SEC need
`SEC_USER_AGENT` in the repository's `.env` (see `.env.example`):

```bash
.venv-research/bin/python -m research.llm_lab.data.build_sft             # rebuild one dataset (a sealed test split is compared, never rewritten)
.venv-research/bin/python -m research.llm_lab.data.ingest --run --max-companies 5    # a capped pilot: collect, stage, verify, promote
.venv-research/bin/python -m research.llm_lab.training.scaling_study --all            # resumable; about 1.5 hours in all
```

Phase 3.5, QuantMind Bench. Everything runs from the committed suite files, with no network and no
database; the saved checkpoints join as solvers when they exist on disk:

```bash
.venv-research/bin/python -m research.llm_lab.bench                     # the interactive desk: choose, show, key, run, compare, why
.venv-research/bin/python -m research.llm_lab.bench open QMB-023        # one scenario: the question and its input rows
.venv-research/bin/python -m research.llm_lab.bench check               # the verifiers' own tests: 435 (0.1) and 705 (strict)
.venv-research/bin/python -m research.llm_lab.bench report              # every solver; writes artifacts/eval/bench/report.md
.venv-research/bin/python -m research.llm_lab.bench.build --check       # rebuild from the database and compare (needs Phase 3 data)
```

---

## Layout

```
research/llm_lab/
  tokenizer/char_tokenizer.py   text <-> ids, save/load            (Phase 1)
  models/bigram.py              embedding + linear head LM          (Phase 1)
  data/finance_corpus.txt       3.5 KB fixed training text          (Phase 1)
  data/dataset.py               batching, split, bigram-entropy floor
  training/train_char_lm.py     training loop + demo CLI
  configs/char_bigram.json      every hyperparameter of the run
  models/attention.py           single-head and multi-head causal attention (Phase 2)
  models/gpt.py                 feed-forward, block, QuantMindNanoGPT      (Phase 2)
  models/ngram.py               smoothed count n-gram: the baseline to beat
  training/train_gpt.py         training step, model-agnostic loop, LR schedule,
                                clipping, best-val checkpoint, samples
  eval/lm_eval.py               full-split loss, per-token losses, paired
                                bootstrap, copy and recall checks
  eval/compare_models.py        bigram vs n-gram vs GPT on identical data
  eval/baseline_study.py        dev-selected, multi-seed comparison
  demos/attention_demo.py       prints every attention matrix
  demos/playground.py           type prompts to a saved checkpoint; no training
  configs/nano_gpt*.json        Phase 2 model + training settings
  configs/baseline_study.json   seeds, dev split, n-gram grid
  tests/test_char_lm.py         tokenizer, model, training, isolation contract
  tests/test_gpt.py             attention, masking, leakage, parameters,
                                training step, checkpoints, generation
  tests/test_baselines.py       n-gram maths, bootstrap, selection protocol
  tests/test_phase2_review.py   tests added after breaking the code on purpose
  tests/test_playground.py      the playground loads, never trains
  docs/                         explanations for learning
  artifacts/                    outputs; contents are git-ignored
    checkpoints/  tokenizers/  adapters/  eval/  datasets/  ingest/

Phase 3: the data platform
  data/sources.json             34 sources: licence, evidence, decision
  data/registry.py              the licence gate: require(source, purpose) or refuse
  data/store.py                 raw store: paced, cached, hashed downloads with a manifest
  data/locked.py                sealed test sets: read-only, hashed, every access logged
  data/contracts.py             the shape of every table, each with a known-at column
  data/tables.py                Parquet files written and queried through DuckDB
  data/sources/                 sec_edgar, membership, macro, edgar_corpus, qa: fetch and parse one source each
  data/splits.py                company + time splits by hashing the company number
  data/stream.py                chunking, shuffle without loading, memory-mapped token shards
  data/build_reference.py       point-in-time tables: filings, events, statement figures, macro, index
                                membership, ticker -> company links
  data/build_pretrain.py        pipeline 1: financial text for next-token training
  data/build_sft.py             pipeline 2: instruction records with checked programs
  data/build_quant.py           pipeline 3: point-in-time factor values per company and date
  data/build_rl.py              pipeline 4: tasks a program can score
  data/ingest.py                daily update: collect -> stage -> verify -> promote (never trains)
  data/inventory.py             what is on disk
  tokenizer/bpe.py              byte-level BPE trained from scratch
  models/ngram_sparse.py        Kneser-Ney n-gram that scales: the baseline for megabytes
  eval/corpus_eval.py           bits per byte with company-level bootstrap intervals
  eval/verifiable.py            program executor and the reward function, with its audit
  training/scaling_study.py     100 KB / 1 MB / 10 MB x two tokenizers x two model sizes; follow-ups to 100 MB
  quant/factors.py              trailing twelve months, fundamental and macro factors
  quant/targets.py              benchmark-relative labels, purged walk-forward, train-only scaling
  quant/baselines.py            zero / last-return / moving-average forecasts and the metrics
  graph/kg.py                   knowledge graph: DuckDB stores edges, NetworkX walks them
  configs/scaling_study.json    every setting of the study
  configs/scaling_study_*.json  its follow-ups: second seed, 24,000 steps, 100 MB, the order-6 baseline
  docs/guides/                  one learning guide per component (the graph so far)
  docs/research/                paper analysis, references, experiment register, limitations,
                                architecture and designs
  docs/ROADMAP.md               status and next milestones

Phase 3.5: evaluation
  bench/units.py                units in families, tolerance from the requested decimals
  bench/schema.py               scenarios, keys and the vault that seals keys while a solver runs
  bench/verify.py               four checks, a score and named reasons for every answer
  bench/solvers.py              independent rule interpreter, baselines, saved checkpoints
  bench/runner.py               runs, Wilson intervals, McNemar test, multiple choice, report
  bench/mutations.py            the verifier's own test: planted wrong and rewritten answers
  bench/terminal.py             the interactive desk
  bench/build.py                builds and checks the suite from the reference tables
  bench/suites/v0_1/            the frozen suite: scenarios.json (public), keys.json, MANIFEST.json
  tests/test_bench_*.py         verifier, suite and terminal tests
  docs/evaluation/              QF-Bench analysis, architecture, testing strategy, roadmap, learning guide
```

Planned additions keep the same split: `data/sources/prices.py`, `quant/models/`
(ARIMA, trees, LSTM), `quant/regimes.py`, `quant/risk.py`, `quant/simulator.py`,
`graph/extract.py`; `training/sft.py`, `training/lora_mlx.py` (Phase 5);
`rl/grpo.py`, `rl/market_env.py` (Phase 6). The full table is in
[docs/research/ARCHITECTURE_AND_ROADMAP.md](docs/research/ARCHITECTURE_AND_ROADMAP.md).

## Architecture decisions

1. **Lives in `research/llm_lab/`.** The repository had no research
   structure, so this is new. It is a Python package (`research.llm_lab`) run
   with `python -m` from the repository root.
2. **One-way dependency.** The lab may later *read* production modules (e.g.
   `market_data` to build datasets). Production must never import the lab.
   A test enforces this, along with keeping ML libraries out of
   `requirements.txt`.
3. **Separate environments.** `.venv` + `requirements.txt` for the bot,
   `.venv-research` + `requirements-research.txt` for the lab. A broken or
   upgraded PyTorch can never take the bot down.
4. **PyTorch first, MLX for the heavy phases.** PyTorch is where the
   from-scratch learning happens (readable, standard, MPS works). MLX
   benchmarked ~1.9× faster than PyTorch MPS here, and `mlx-lm` is the
   practical route to LoRA/QLoRA and inference on this Mac (Phase 5+).
5. **CPU for tiny models, MPS from ~100K parameters.** Measured: the
   4K-parameter bigram trains 2.6× *faster* on CPU than on MPS, because GPU
   launch overhead dominates such small matrices. The 817K-parameter Nano
   GPT is 2.0–2.6× faster on MPS (59–76 vs 29 steps/s); the 112K variant
   1.1–1.9×. MPS timings vary by 20–30% between runs on this fanless machine.
6. **Reproducible by construction.** Fixed seed, a separate random stream
   for training batches, and every hyperparameter in a JSON config. Two
   runs produce identical loss curves on CPU (tested). On MPS they agree to
   about four decimal places, not bit for bit.
7. **Artifacts are git-ignored**, including weights, tokenizers, adapters,
   downloaded data and eval outputs. Only the folder skeleton is kept.
8. **"A beats B" needs a fair protocol.** Phase 2's first comparison
   flattered the GPT. Any such claim now goes through
   `eval/baseline_study.py`: a smoothed count n-gram as a baseline, every
   choice (stopping step, smoothing, size) made on a dev split cut from
   train, 5 seeds, and a paired bootstrap interval on the difference.
9. **Licence before download.** `data/store.py` refuses to fetch from a
   source that `data/sources.json` does not approve for the stated purpose.
   FRED, Stooq and every news dataset we checked failed this and are not used.
10. **Every table knows when each row became public.** One `known_at`
    column per table; every join into a training set takes the newest row
    known before the date. A restatement is a new row, never an overwrite.
11. **Four datasets, kept apart.** Text for next-token training, instruction
    records, factor tables and reward tasks have different learning
    objectives, different splits and different leak risks. They share the
    reference tables and nothing else.
12. **Test splits are sealed when written.** Read-only, hashed, and readable
    only through one function that logs the reason first. All three have
    been opened 0 times.
13. **Ingestion never trains.** New data goes through collect, stage, verify,
    promote; a rejected build leaves the live tables untouched. No model is
    retrained by it (a test checks the module cannot even import training code).
14. **Compare language models in bits per byte.** Loss per token depends on
    the tokenizer; bits per byte does not.

## Hardware (measured 2026-12-12)

| | |
| --- | --- |
| Machine | MacBook Air (Mac17,3), Apple M5 |
| CPU | 10 cores (4 performance, 6 efficiency), arm64 |
| GPU | 8-core Apple GPU |
| Memory | 16 GB unified, shared by CPU and GPU; macOS needs ~4–5 GB, so ~10–11 GB is realistic for models |
| Disk | 460 GB, 241 GB free |
| Python | 3.14.4 (Homebrew); `uv` available |
| PyTorch | 2.15.0, MPS available: 2.9 TFLOP/s fp32 matmul (CPU: 2.1) |
| MLX | 0.32.5, GPU device: 5.4 TFLOP/s |

No NVIDIA GPU, so no CUDA, which rules out `bitsandbytes` QLoRA and
Unsloth. On this Mac, quantised fine-tuning goes through MLX instead.
The MacBook Air has no fan and will throttle on long runs, so plan
training jobs in short sessions.

### What fits in 16 GB (estimates; check before every download)

Rule of thumb: memory ≈ parameters × bytes per parameter, plus activations.

| Task | Bytes / parameter | Largest practical model here |
| --- | --- | --- |
| Train from scratch (fp32 weights + AdamW state) | ~16 | ~0.3–0.5 B; realistically 10–50 M for useful speed |
| Full fine-tune (bf16 + optimizer) | ~8–12 | ~0.5–1 B |
| LoRA on bf16 base | ~2 + small adapter | ~1.5–3 B |
| QLoRA on 4-bit base (MLX) | ~0.5–0.6 | ~7–8 B (slow, tight) |
| Inference, 4-bit | ~0.5–0.6 | ~8 B comfortable, 14 B tight |

Example: a 7 B model in 4-bit is about 7e9 × 0.55 ≈ 3.9 GB of weights, a
~4 GB download. The same model in bf16 is ~14 GB and does not fit.

## Roadmap

**Phase 2 (done): attention and a tiny GPT.** Scaled dot-product
self-attention with a causal mask, multi-head attention, the transformer
block (pre-norm, residuals, MLP) and positional embeddings, written by hand
and tested. On *training* text the GPT goes far below the bigram floor of
2.256 nats, which no bigram model can do. On *unseen* text it does not beat
a smoothed count 3-gram: 3.5 KB is too little for it to learn general
patterns before it memorises. Details and numbers:
[docs/02_attention_and_gpt.md](docs/02_attention_and_gpt.md), sections 7–8.

**Phase 3 (done, except prices): the financial data platform.** A licence
gate in front of every download; point-in-time reference tables for the
historical S&P 500 since 2016 (survivorship-free membership, ticker to
company links by evidence); a byte-level BPE tokenizer trained from scratch;
four separate datasets (pretraining text, instruction records, factor tables,
reward tasks) with sealed test splits; a knowledge graph; daily ingestion
that stages and verifies before it replaces anything. The question carried
over from Phase 2 has a two-part answer. With BPE tokens the transformer
overtakes the count n-gram between 1 MB and 10 MB of text. On 100 MB it
falls behind again, because minutes of training no longer keep up with the
text; on text that does not repeat the training set it stays ahead at both
sizes. Details and numbers:
[docs/03_financial_data_platform.md](docs/03_financial_data_platform.md).
What is missing: daily prices (so no return labels), news, analyst
estimates, filing text after 2020, supplier and customer links.

**Phase 3.5 (done): evaluation before training.** QuantMind Bench 0.1: 28 scenarios
in 14 categories, among them restated figures, point-in-time questions, stock splits,
missing data, contradictions and questions with no answer. Every answer key is
recomputed independently. The verifier gives a score from four checks (answer,
evidence, calculation, format) and names the reason for each failure. The verifier
itself is tested on 435 planted answers. The saved checkpoints pass nothing,
because they cannot read the prompt. The first model that can will need a context of
at least 1,163 BPE tokens. Details:
[docs/evaluation/PHASE_3_5_ROADMAP.md](docs/evaluation/PHASE_3_5_ROADMAP.md).

**Phase 3.6 (done): diagnosis and repair before training.**

- **Why every model gave one answer.** All 28 prompts end with the same 64-character answer instructions,
  and the solver silently kept the last 64 tokens. Prompts that do not fit are now blocked before
  generation and reported as `context_overflow`; the old behaviour survives as `@truncate`, for
  reproduction.
- **Grader attacks.** Version 0.1 of the verifier accepted notes to the grader, prose and repeated fields.
  The strict verifier 0.2 refuses them and is the headline score; 0.1 is kept beside it.
- **Long context, measured.** Context length, memory and speed were measured up to 2,048 tokens.
- **Model options**, all off by default: fused attention, rotary positions, weight tying, gradient
  checkpointing, gradient accumulation.
- **Data quality.** The revenue mapping, AvalonBay and PepsiCo were checked against the SEC files.
- **New tools:** robustness variants, a contamination scan, a hybrid demo and a healthcheck.

Documents:

- [root cause](docs/evaluation/PHASE_3_6_ROOT_CAUSE_ANALYSIS.md)
- [repairs](docs/evaluation/MODEL_REPAIR_GUIDE.md)
- [context window](docs/evaluation/CONTEXT_WINDOW_EXPLAINED.md)
- [data quality](docs/evaluation/FINANCIAL_DATA_QUALITY.md)
- [evaluation integrity](docs/evaluation/EVALUATION_INTEGRITY.md)
- [Phase 4 readiness](docs/evaluation/PHASE_4_READINESS.md)

**Phase 3b: prices.** Blocked on a decision about the price source (see
[the roadmap](docs/research/ARCHITECTURE_AND_ROADMAP.md), section 9). With
prices: labels, price-based factors, and the first walk-forward test of the
baselines and of each factor.

**Phase 4: Pretraining and Hugging Face.** Sized by the Phase 3 scaling
study: BPE tokens, 100 MB of text, and the nano GPT trained for half an hour
and more (saved at intervals) before any larger model, because training time
was the limit and the larger model did not pay for its cost. Target: beat
the Kneser-Ney n-gram on 100 MB (0.954 bits per byte on validation) with a
paired interval that excludes zero. Score a small open model from Hugging
Face (≤1.5 B, memory checked first) on the same text as an outside
reference. On the quant side: ARIMA and boosted trees.

**Phase 5: SFT and LoRA.** Fine-tune a small open instruct model with
LoRA/QLoRA via MLX on "market fact sheet → analysis" pairs. Important: do
not train on Claude's outputs without checking Anthropic's terms, which
restrict using outputs to build competing models. Write targets by hand, or
generate them from rules over the data.

**Phase 6: Rewards and GRPO.** Rewards that can be checked automatically:
every number in the answer must match the data given, the format must be
right, and the analysis must not claim an unsupported cause. Treat "did the
call make money tomorrow" as a noisy signal and keep it out of early rewards.
Run GRPO on ≤1.5 B models with LoRA.

**Phase 7: Evaluation, optimisation and integration.** A fixed evaluation
set (factual accuracy against tool data, hallucination rate, format, blind
preference against Claude), quantisation and MLX inference speed, then a
`provider` switch in the bot: local model first, Claude as fallback, behind a
flag that defaults off.

**Realistic expectation:** a model trained from scratch on a laptop will not
match Claude's analysis. The practical route to "our own model" is Phase 5:
adapt a good open model (1–8 B) to our data and format, keep it grounded in
the bot's live tool data, and measure it against Claude before it carries
any production traffic.
