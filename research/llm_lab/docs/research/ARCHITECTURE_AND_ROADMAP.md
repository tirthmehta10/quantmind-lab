# QuantMind: architecture and roadmap

Written 2026-12-16, at the end of Phase 3. It extends the plan in the lab's README with what the two research
papers suggested (analysis: [PAPER_ANALYSIS.md](PAPER_ANALYSIS.md)). Nothing from Phases 1–2 is replaced.
Numbers of things that exist come from receipts on disk
(`.venv-research/bin/python -m research.llm_lab.data.inventory`); everything else is marked as planned.

Sections 2, 4.5, 5, 6 and 10 were updated on 2026-12-21, after Phase 3.7.

State words used below: **built** = code, tests and a real result exist. **designed** = specified here, not
written. **blocked** = cannot start until a named decision or input arrives.

## 1. Architecture

```
 SOURCES                 GATE                RAW STORE             REFERENCE TABLES (point in time)
 SEC bulk + daily  ─┐    data/registry.py    data/store.py         data/build_reference.py
 S&P 500 lists     ─┼──► licence checked ──► append-only, hashed ─► ticker_links · index_membership · security_master
 Fed H.15 · BLS    ─┤    before any fetch    paced, manifests       filings · events · fundamentals · macro_series
 FinQA/ConvFinQA/  ─┤                                               each row says WHEN it became knowable
 TAT-QA            ─┘                                                        │
 EDGAR-CORPUS                 data/ingest.py: collect → stage → verify → promote (daily; never trains)
                                                                             │
        ┌────────────────────────┬───────────────────────┬──────────────────┼──────────────────────┐
        ▼                        ▼                       ▼                  ▼                      ▼
 1 PRETRAINING            2 INSTRUCTION           3 QUANT            4 REWARD TASKS         KNOWLEDGE GRAPH
 build_pretrain.py        build_sft.py            build_quant.py     build_rl.py            graph/kg.py
 text → tokens            conversations with      factor_values      tasks a program        entities + evidence-
 learn: next token        human-written answers   + labels (blocked) can score              backed edges
                          learn: imitate          learn: rank        learn: maximise reward  use: retrieve, features
        │                        │                       │                  │                      │
        ▼                        ▼                       ▼                  ▼                      │
 Nano GPT (built)         LoRA on a small open    baselines (built)   GRPO after SFT          ◄────┘
 larger GPT (Phase 4)     model (Phase 5)         ARIMA, trees, LSTM  market simulator
                                                   (Phase 4+)          (Phase 6)
        └────────────────────────┴───────────┬───────────┴──────────────────┘
                                             ▼
                      EVALUATION: sealed test splits, baselines first, intervals not points
                                             ▼
                      WhatsApp bot (production, unchanged): own model behind a flag, Claude as fallback
```

Why four datasets and not one: they teach four different things. Mixing them would make it impossible to say
which data caused which behaviour, and each has its own way of leaking the future.

| Pipeline | A training example is | The model learns to | How the future could leak in | The guard |
|---|---|---|---|---|
| 1 Pretraining | a stretch of filing text | predict the next token | text of the same company in train and test | split by company and year; sealed test |
| 2 Instruction | a question about a report page and a human answer | imitate the answer | another page of the test company in train | split by company across all three datasets |
| 3 Quant | a company on a date, with factor values and a later return | rank stocks | figures not yet published; survivors only; overlapping labels | `filed < date`; membership intervals; purged walk-forward |
| 4 Reward tasks | a question plus everything a program needs to score an answer | maximise a reward | tasks already seen in fine-tuning | a company pool that fine-tuning never sees |

## 2. What exists today

| Component | State | Real result |
|---|---|---|
| Source registry and licence gate | built | 40 sources reviewed: 13 approved (9 in use), 3 restricted, 4 need the user, 15 rejected, 5 frameworks for reference. Phase 3.7 gives each a decision class ([licensing audit](../data/LICENSING_AUDIT.md)) |
| Raw store | built | 4.12 GB downloaded in 466 files (Phase 3.7 added 435 SEC statement files, 38.1 MB), every file hashed in a manifest |
| Reference tables | built | 129,124 filings · 123,432 events · 2,230,035 statement figures · 36,257 macro points · 664 companies |
| Identity (ticker → company) | built | 745 tickers since 2016 → 664 companies by evidence; 54 tickers unlinked and listed |
| Pipeline 1, pretraining | built | 3,477 filings read; 369.6 MB train text; test split sealed, opened 0 times |
| Byte-level BPE tokenizer, n-gram baseline | built | 4,096-entry vocabulary, 4.37 bytes per token; Kneser-Ney up to order 16 |
| Scaling study (100 KB, 1 MB, 10 MB, 100 MB) | built and run | On unseen companies the n-gram wins at 100 KB and 1 MB. At 10 MB the GPT with BPE tokens wins (1.055 against 1.162 bits per byte after 24,000 steps). At 100 MB with the same eleven minutes of training the n-gram is ahead again (0.954 against 1.001, paired interval +0.026 to +0.071); the GPT stays ahead on the 42% of validation text that does not repeat the training set. Reading in `docs/03_financial_data_platform.md`, section 8 |
| Pipeline 2, instruction | built | 24,312 train · 3,106 dev · 3,375 test (sealed) from 37,421 questions |
| Pipeline 4, reward tasks | built | 4,731 train · 2,153 dev · 2,409 test (sealed); reward audited against 7 trivial policies |
| Pipeline 3, quant | built in part | 388,488 point-in-time factor values over 131 month ends; **labels blocked: no licensed prices** |
| Labels, purged walk-forward, baselines, metrics | built | tested on simulated prices only |
| Knowledge graph | built | 1,793 nodes · 124,761 edges, every edge with evidence; 4 relation types defined but empty |
| Incremental ingestion | built | pilot on 2026-12-17: 3 daily indices, 71 companies had filed, 5 fetched, 8 of 8 checks passed. A second run on 2026-12-18 rebuilt the tables after a macro fix: an empty download was caught in staging, the store was hardened, 8 of 8 checks passed |
| Inventory | built | one command lists every download, dataset and sealed split; Phase 3.7 adds an audit from proposed to evaluated |
| Corrections v1 (3.7) | built | revenue for 26,480 filing groups: where the two rules disagree, the figure the income statement presents (194 statements read), or none; 1,381 facts flagged; reference v1 unchanged |
| Selection exclusions v1 (3.7) | built | 2 companies and 933 pretraining dev chunks, and 347 QA dev records, left out of checkpoint selection |
| Instruction format quantmind-instruct/1 (3.7) | built | 13 tasks; pilot of 100 records (94 real, 6 synthetic); 24,270 train and 3,102 dev records converted and valid |
| Grounding check and reward v2 (3.7) | built | false acceptance on corrupted answers 0.0718% (RL dev) and 0.0346% (RL train), against 88% for reward v1; false rejection 0.36% and 0%. Held out from the rule-writing, not test sets |
| Briefing schema and renderer (3.7) | built | 14 of 14 synthetic fixtures; 16 of 16 real-world scenarios against the code |
| Pretraining driver (3.7) | built | smoke test of the Phase 4 setup: every check passed in 43 updates; used for the first run in Phase 4B |
| First pretraining run (4B) | trained | nano at T = 2,048: 3,355 updates, 27.5 M tokens from the first 120 MB, 12.8 minutes; val 1.247 bits per byte, behind the n-gram fitted to the same text (0.940); its window holds every benchmark prompt, and it answers none |
| Second pretraining run (4C) | trained | the same model, initial weights and tokens in the same order, one sequence per update: 13,420 updates, 15.8 minutes; val 1.169 bits per byte, 0.0785 better than 4B, still behind the n-gram; one seed, and the batch changed several things at once, so no single cause is shown; it answers no benchmark prompt either |

## 3. Research findings in one page

- **The two papers** offer ideas, not evidence. Paper 1 is a review with no experiment; its one comparison
  (AIEQ 15.35% a year against 14.91% for the S&P 500 over 3.2 years) is statistically indistinguishable from
  nothing and stops five years before publication. Paper 2 reports "92.6% prediction accuracy" without
  defining it; it is not directional accuracy, and our simulation shows that a forecast with no information
  scores 93–99% on price-level accuracy. Details and our counter-experiments are in the analysis document.
- **Frameworks reviewed on 2026-12-13** (licences in `data/sources.json`; none is a dependency):

| Framework | What it is | What we take | What we do not take |
|---|---|---|---|
| Microsoft Qlib (MIT) | A quant research platform: factor expressions, tree and neural models, backtests | The evaluation vocabulary (IC, rank IC, cost-aware backtest) and the "baselines before deep models" order | Its bundled price data (collected from a source whose terms do not allow our use) |
| FinGPT (MIT) | Recipes for fine-tuning open language models on financial text with LoRA | The recipe: small open model + LoRA, in Phase 5 | Its training sets, rejected for their licences |
| FinRL (MIT) | Market environments and deep RL agents | The environment shape for market RL, in Phase 6 | Any result: RL backtests overfit easily |
| Fin-R1 (licence unverified) | A financial reasoning model trained by fine-tuning then RL | The order: supervised first, RL second, as in our Track A | The model itself until its licence is verified |
| FinQA, ConvFinQA, TAT-QA (MIT / CC BY 4.0) | Numerical question answering over report pages | Used: pipelines 2 and 4 | Their official splits: 99 of FinQA's 100 test companies also appear in its training file |

- **Licences decide the roadmap.** FRED/ALFRED forbid machine-learning use, so macro data comes from the
  Federal Reserve and the BLS directly. Every news, tweet and transcript dataset we checked was
  non-commercial only, unlicensed, or tagged with a licence its uploader had no right to grant. No free
  price source can be used without an account or a purchase.
- **Our own scaling study** says what limits the language model today: training time, not text and not
  model size. On 100 MB of filings the count model is ahead overall; the GPT is ahead only on the text
  that does not repeat the training set, and the larger GPT did not pay for its cost
  (`docs/03_financial_data_platform.md`, section 8).

## 4. Designs for what is not built

Each design names its inputs, its method, how it is judged, and the condition for starting. None is
implemented; learning guides are written when the code is (ARIMA, LSTM, regimes, portfolio risk and RL each
get their own; the knowledge-graph guide is part of `docs/03`).

### 4.1 Forecasting engine (`quant/`)

- **Target.** `y[t, i]` = return of stock i from the close of day t to the close of day t+h, minus the
  benchmark's, for h = 1, 5, 20. Built: `quant/targets.py`.
- **Features.** The factor panel (`build_quant.panel_sql`), ranked within each day so that no scaling has to
  be fitted across time.
- **Models, in this order.** Each must beat the one before on the same folds or it is dropped.

| Step | Model | Parameters learned | Why it is in the list |
|---|---|---|---|
| 0 | zero, last price, last return, moving average (**built**) | none | The floor. Costs nothing |
| 1 | ARIMA per stock | a few autoregressive and moving-average weights, by maximum likelihood | The classical linear benchmark the papers use |
| 2 | LightGBM, then XGBoost, on the panel | a few hundred small decision trees, by gradient boosting | The strongest standard method for tabular factors |
| 3 | LSTM in PyTorch on each stock's factor history | recurrent weights, by gradient descent | Tests whether sequence memory adds anything over trees |
| 4 | Small numerical transformer (optional) | attention weights | Only if step 3 shows that sequence matters |
| 5 | Ensembles of the survivors | blend weights fitted on validation folds only | Averaging unlike models usually helps |

- **Validation.** Walk-forward folds with purging by h and an embargo (built). Scalers fitted on training
  rows only (built). A final period sealed before the first experiment.
- **Metrics.** MAE, RMSE, directional accuracy, rank IC with t-value (built). To add with the first model:
  *calibration* (sort forecasts into ten groups; the average outcome of each group should rise with the
  forecast), *benchmark-relative performance* (return of the top fifth minus the bottom fifth of each day's
  ranking), *after costs* (subtract an assumed cost per unit of turnover; report the cost level at which the
  result reaches zero).
- **New libraries**, added to `requirements-research.txt` only when step 1 or 2 starts: `statsmodels`,
  `lightgbm`, `xgboost`. All free, all run on this Mac.
- **Starts when:** daily prices exist. **No profit claim without out-of-sample evidence after costs.**

### 4.2 Market regimes

A regime is a label for the kind of market a day belongs to (calm rise, volatile fall). The rule for every
detector: the label for day t uses data up to day t only.

| Detector | Input | Method | Note |
|---|---|---|---|
| Rules | benchmark price, its 200-day average, realised volatility | thresholds | Transparent; the baseline |
| Hidden Markov model | benchmark returns | 2–3 hidden states with their own mean and volatility, fitted by the EM algorithm | Must use *filtered* state probabilities (past data only), never *smoothed* ones (which look ahead) |
| Volatility clustering | daily returns | GARCH(1,1): today's variance from yesterday's variance and yesterday's surprise | Calm and stormy periods persist |
| Breadth | all index members | share of members above their own 200-day average | Needs member prices |
| Trend / momentum | benchmark | sign and strength of 3–12 month return | |

Judged by: do forecast errors and rank IC differ across the labelled regimes on held-out years? If a label
does not change model behaviour, it is not kept. **Starts when:** prices exist.

### 4.3 Sentiment and events

- **Built:** `events` holds 123,432 dated 8-K events of 15 kinds with the minute each became public and
  whether that was before the open, during trading or after the close.
- **Defined, empty:** guidance changes, interest-rate decisions, product announcements, regulatory actions,
  announced mergers, analyst revisions (`EVENT_TYPES_NOT_YET_COLLECTED`); `news_items` and
  `sentiment_scores` contracts keep publication time, ingestion time and the source's licence on every row.
- **Earnings surprise** without analyst data: reported EPS minus EPS of the same quarter a year earlier.
  Inputs are collected; the quarter alignment is the next piece of work in `quant/factors.py`.
- **FinBERT as a sentiment baseline: to investigate before any download.** Three checks: the model's licence
  and that of the data it was trained on (Financial PhraseBank is non-commercial share-alike, which would
  make scores research-only); its size and memory need on this Mac; and its release date, because a
  sentiment model trained on text from after a backtest date has seen the future. The first text to score
  would be 8-K press releases from the SEC, which we may use.
- **Sentiment is not impact.** Sentiment is a model's opinion of the wording. Impact is measured: the
  stock's benchmark-relative return in the days after `known_at`, compared across event kinds (an event
  study). The two are stored in separate tables so that one can be tested against the other.

### 4.4 Portfolio risk and the simulator (research only)

- **Analytics** on any list of holdings: period returns, volatility (standard deviation of daily returns ×
  √252), correlation matrix, maximum drawdown (largest fall from a previous peak), Sharpe ratio (mean excess
  return ÷ volatility), sector concentration, each against the benchmark.
- **Simulator:** replays history day by day. A decision made with data up to the close of day t is executed
  at the next day's price, never the same close. Costs: a fixed fraction per trade plus slippage that grows
  with trade size relative to volume. Delisted holdings pay out their last price. Output: the same analytics
  plus turnover.
- **It never places orders.** No broker interface is part of this project.
- **Starts when:** prices and corporate actions exist.

### 4.5 Reinforcement learning, two separate tracks

| | Track A: language model | Track B: market |
|---|---|---|
| Agent | The fine-tuned language model | A small policy network |
| Action | Writing an answer | Portfolio weights for the next period |
| Reward | Computed by a program: correct number, grounded figures, working that executes (`eval/verifiable.py`, built and audited; reward v2 in `eval/reward_v2.py` adds independent components and grounding gates, Phase 3.7) | Benchmark-relative return after costs, minus a penalty for risk and for breaking allocation limits |
| Algorithm | GRPO: sample several answers per task, reward each, push the model toward the better ones | PPO with constraints on position size |
| Baseline to beat | The same model after supervised fine-tuning only, on the same tasks | Equal weight, the benchmark, and the best supervised ranker used greedily |
| May start when | A supervised model exists and its reward on the RL dev tasks is recorded | The simulator exists and the supervised baselines are reproducible |

Neither track starts before its baseline exists. An RL result with no baseline cannot be told apart from
what the starting model already knew.

## 5. Phased plan

| Phase | Work | Done when |
|---|---|---|
| **3** | Data platform, four pipelines, graph, ingestion, scaling study | **Done**, except items listed under 3b |
| **3.5–3.7** | Evaluation before training; diagnosis and repair; data quality, the instruction format, grounding, reward v2 and the Phase 4 smoke test | **Done** |
| **3b** | Daily prices and corporate actions → labels, price factors, first walk-forward of baselines and single factors; earnings-surprise factor; daily ingestion on a schedule | Blocked on the price-source decision (section 9) |
| **4** | Pretraining sized by the scaling study: BPE tokens, 100 MB, the nano GPT for half an hour and more (saved at intervals), then nano with a longer context at equal time, before any larger model. Phase 3.7 fixed the first run: nano at T = 2,048, 3,355 updates of 8,192 tokens. Phase 4B ran it: 1.247 bits per byte on validation. Phase 4C ran the same tokens in four times the updates: 1.169, a gain that neither pre-registered hypothesis predicted. Next: the runs that separate the parts of that gain, with a second seed (Phase 4C results, section 10.6), then score one small open model from Hugging Face on the same validation text. In parallel on the quant side: ARIMA and boosted trees | The GPT beats Kneser-Ney order 8 fitted to the same text (0.954 bits per byte on validation for 100 MB; 0.940 for the 120 MB of Phase 4B) with a paired interval that excludes zero, reported with the three repetition groups; trees beat the best single factor |
| **5** | Supervised fine-tuning with LoRA (MLX) on the instruction set; base model scored first | Fine-tuned model beats the base model on the instruction dev set; reward on RL dev tasks recorded |
| **6** | Track A (GRPO) on the reward tasks; simulator; Track B only if 3b and 4 delivered a ranker worth trading | RL beats its supervised baseline on held-out tasks |
| **7** | Final evaluation on the sealed test splits (opened once, with a logged reason), local inference, and the bot using our model behind a flag with Claude as fallback | A written evaluation, and the production self-check still passing |

## 6. Repository structure

Everything stays inside `research/llm_lab/`. Production code at the repository root is untouched.

```
research/llm_lab/
  data/
    registry.py  sources.json   licence gate                               built
    store.py  locked.py         raw store; sealed test sets                built
    contracts.py  tables.py     table shapes with known_at; Parquet/DuckDB built
    sources/                    sec_edgar · membership · macro · edgar_corpus · qa      built
    splits.py  stream.py        company+time splits; chunking, shuffle, token shards    built
    build_reference.py          point-in-time reference tables             built
    build_pretrain.py  build_sft.py  build_quant.py  build_rl.py           the four pipelines   built
    ingest.py  inventory.py     daily ingestion; what is on disk           built
    sources/prices.py           daily bars and corporate actions           blocked (3b)
  graph/kg.py                   knowledge graph                            built
  graph/extract.py              quoted supplier/customer/competitor edges  designed
  quant/factors.py  targets.py  baselines.py                               built
  quant/models/                 arima · trees · lstm · ensemble            designed (4)
  quant/regimes.py  risk.py  simulator.py                                  designed (3b–6)
  tokenizer/  models/  training/  eval/     GPT, BPE, n-gram, study, rewards            built
  rl/                           grpo.py (track A), market_env.py (track B) designed (6)
  bench/                        QuantMind Bench: suite, verifier, terminal built (3.5)
  bench/context.py  robustness.py  contamination.py  supplement.py   strict context policy, variants, scan, data quality  built (3.6)
  training/checkpointing.py  long_context.py   resumable checkpoints; memory and speed at long windows  built (3.6)
  hybrid.py  healthcheck.py     research-only hybrid demo; lab health report               built (3.6)
  data/audit.py  quality.py  leakage.py   inventory audit; data quality and corrections; contamination   built (3.7)
  data/instruct.py  build_instruct_pilot.py   instruction format, pilot, SFT conversion             built (3.7)
  eval/grounding.py  reward_v2.py  scenarios.py   anti-hallucination check; reward v2; scenarios    built (3.7)
  briefing.py  training/pretrain.py   briefing schema and renderer; pretraining driver          built (3.7)
  training/throughput.py        training speed: real text, sustained, one change at a time  built (4A)
  training/coverage.py  eval/pretrain_eval.py  eval/svg_charts.py  demos/playground_bpe.py   text a run reads; the run's evaluation; charts; BPE playground  built (4B)
  training/integrity.py  eval/gradient_probe.py  eval/end_of_text.py  eval/phase_4c.py   two runs' starting point; noise scale; end-of-text; the comparison  built (4C)
  tests/                        one test file per module                   982 tests
  docs/01, 02, 03               learning guides, one per phase             built
  docs/guides/                  one guide per component (knowledge graph; nine from 3.7; one each from 4A, 4B and 4C)  built
  docs/data/                    inventory, licensing, contamination, instructions, briefing  built (3.7)
  docs/research/                paper analysis; this document              built
  docs/evaluation/              QF-Bench analysis, benchmark, tests, guide built
```

## 7. Data requirements

| Data | Needed for | Source | Licence state | Have it? |
|---|---|---|---|---|
| Filings index, 8-K events, XBRL statement figures | Pipelines 3, 4, graph | SEC | free to reuse | Yes |
| Filing text 2016–2020 | Pipeline 1 | EDGAR-CORPUS | Apache-2.0 | 0.9 GB (the validation files); the 7.4 GB training files not downloaded |
| Filing text after 2020 | Pipeline 1, events | SEC full-text | free to reuse | No: needs a fetch-and-clean step |
| Index membership history | Universe | open lists (MIT; CC BY-SA 4.0) | allowed | Yes, 54 tickers unlinked |
| Treasury yields, CPI, employment | Macro factors | Fed H.15, BLS | public | Yes, from 2014 |
| **Daily prices, volume, splits, dividends** | Labels, 6 factor families, regimes, simulator | none connected | see section 9 | **No** |
| Benchmark and sector index levels | Labels, sector performance | comes with the price source, or computed from members | | No |
| News and sentiment | Sentiment factors | none permitted so far | every dataset checked was non-commercial only, unlicensed, or tagged by an uploader with no right to license the articles | No; 8-K press releases are the planned first text |
| Analyst estimates and revisions | Surprise, revisions | commercial only | not licensed | No; same-quarter-last-year stands in |
| Numerical QA | Pipelines 2, 4 | FinQA, ConvFinQA, TAT-QA | MIT / CC BY 4.0 | Yes |
| Supplier, customer, competitor links | Graph, supply-chain factors | 10-K text | free to reuse | No: needs the extraction step |

## 8. Evaluation methodology

1. **A baseline before a model.** Language: uniform, bigram, Kneser-Ney n-gram. Quant: zero, last price,
   last return, moving average. Reward tasks: seven trivial policies. Instruction: the base model before
   fine-tuning.
2. **Comparable units.** Language models on different tokenizers are compared in bits per byte, never in
   loss per token.
3. **Splits that match the claim.** By company and time for text; by company for questions; walk-forward
   with purging for returns.
4. **Intervals, not points.** Text: bootstrap over companies, and paired differences between two models on
   the same companies. Quant: rank IC with its t-value, discounted for overlapping labels.
5. **Sealed test splits.** Sealed when written; every sanctioned read is logged with a reason. Today all
   three are at zero reads. A test split is opened once, for a finished model.
6. **Memorisation is measured.** Copy rate of generated text against the training text, compared with the
   copy rate natural text has anyway. Validation scores are also split by how much of each chunk repeats
   the training text, because one average over repeated and new text hid opposite results.
7. **Negative results are reported** with the same care as positive ones.

## 9. Constraints and open decisions

No money has been spent: everything above ran on one laptop with free data. Paid data or compute is used
only after an explicit decision by the maintainer, and only where the licence allows the intended use.

| # | Decision | Options | Current position |
|---|---|---|---|
| 1 | **Daily prices** (unblocks Phase 3b and most of the quant work) | (a) Alpaca Basic, $0: needs an account and key; its newest data terms forbid AI training and were described as not yet applying to this plan. (b) Sharadar, $39 for one month: delisted companies, actions and index membership in one file; terms explicitly allow training one's own predictive models; raw data must be deleted after cancelling, derived features may be kept. (c) EODHD, $19.99 a month: cheapest; terms silent on training and retention | Open. (a) is the first candidate if the terms on the day allow it; if money is spent, (b) is the one whose terms say yes in writing. Either way the terms are re-read on the day: all were rewritten in the two months before this was written |
| 2 | More filing text for pretraining | EDGAR-CORPUS test files, 0.92 GB; training files, 7.4 GB | Not now. On 100 MB, and again in Phases 4B and 4C, the limit was training, not text, and 250 MB of the 370 MB of training text on disk has never been read: Phase 4B read the first 120 MB (`docs/03`, section 8). Revisit when a run on the full 370 MB stops improving |
| 3 | Link more former index members | SEC Financial Statement Data Sets, about 0.6 GB | Low priority: at most 54 tickers |
| 4 | Weekly renewal of the SEC bulk archives | about 3 GB per renewal | Manual for now; daily increments are small |

## 10. Immediate next actions

1. A decision on the price source (section 9, row 1). With prices: `data/sources/prices.py`, labels, price-based factors, and the
   first honest test of whether any factor ranks returns.
2. Earnings-surprise factor (needs earnings per share collected from the statement figures we already hold).
3. Phase 4, once the owner approves it: four runs of about 15 minutes that separate the parts of Phase 4C's
   gain over Phase 4B (a quarter of the learning rate, a quarter of the weight decay, four times the
   learning rate at four sequences per update, and a second seed;
   [Phase 4C results](../evaluation/PHASE_4C_RESULTS.md), sections 10.6 and 10.7); and one small open model
   scored on the same validation text.
4. Put `data.ingest --run` on a daily schedule once the pilot runs have been reviewed.
5. The extraction step for quoted supplier, customer and competitor sentences from 10-K text.
6. New tasks that reward v2's rules have never seen, so its false-acceptance rate can be measured on a
   held-out set again before any RL.
7. A size estimate for the 10-Q, 8-K and earnings-release text, before any download.
