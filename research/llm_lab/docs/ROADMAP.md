# Roadmap

**Development status: active research and development.** Last checked against the repository on
21 December 2026.

This page says where the project stands and what comes next. The designs behind each planned item (inputs,
method, how it is judged, when it may start) are in
[research/ARCHITECTURE_AND_ROADMAP.md](research/ARCHITECTURE_AND_ROADMAP.md) and are not repeated here.

Two rules govern the whole roadmap:

1. A phase is done only when its code runs, has tests and has a recorded result.
2. Each step has a baseline it must beat. A step that does not beat it is reported as a negative result
   and is not built on.

## Completed

- Character tokenizer and bigram language model (Phase 1)
- Custom GPT transformer written from scratch, with local training and inference (Phase 2)
- BPE tokenizer trained from scratch (Phase 3)
- Financial dataset engineering: licence gate, raw store, point-in-time tables, four datasets (Phase 3)
- SEC EDGAR ingestion with staging and verification (Phase 3; run by hand, not yet scheduled)
- Financial knowledge graph with evidence and dates on every edge (Phase 3)
- Financial instruction datasets with executed, checked programs (Phase 3)
- Verifiable reinforcement learning task datasets and their reward function (Phase 3; no training yet)
- Controlled dataset scaling experiments from 100 KB to 100 MB (Phase 3)
- Reproducible model evaluation: bits per byte, paired bootstrap intervals, sealed test splits (Phase 3)
- Financial answer evaluation: QuantMind Bench 0.1, 28 scenarios with independently recomputed keys, a verifier
  tested on 435 planted answers, and an interactive terminal (Phase 3.5;
  [status and next steps](evaluation/PHASE_3_5_ROADMAP.md))
- Diagnosis and repair before training (Phase 3.6):
  - prompts that do not fit a model's window are blocked, never cut;
  - a strict verifier, tested on 705 cases;
  - resumable checkpoints;
  - long-context model options, with memory and speed measured up to 2,048 tokens;
  - eight data-quality scenarios and 151 robustness variants;
  - a contamination scan, a hybrid demo and a healthcheck.

  [Phase 4 readiness](evaluation/PHASE_4_READINESS.md)
- Data quality, instructions and rewards before fine-tuning (Phase 3.7):
  - an inventory and a licence decision for every data item;
  - the revenue rules tested against 194 income statements, and a versioned corrections table;
  - a contamination audit: 2 companies, 933 pretraining chunks and 347 QA records left out of selection;
  - the instruction format quantmind-instruct/1, a 100-record pilot and the converted SFT records;
  - a grounding check and reward v2, measured on corrupted and correct answers from RL train and dev tasks
    held out from the rule-writing (the test splits stay sealed);
  - a briefing schema, 16 real-world scenarios and nine learning guides;
  - a pretraining driver and its smoke test.

  [Phase 3.7 results](evaluation/PHASE_3_7_RESULTS.md)
- Before the Phase 4 run (Phase 4A):
  - the identical-output symptom traced to the Phase 3.5 code and its reports, and two display defects
    fixed;
  - the training speed measured: 36,768 tokens/s on the real text, 84.9% of the early speed after
    15 minutes, about 13.4 minutes for the run;
  - one change at a time, and bf16 against fp32;
  - a learning guide on training performance.

  [Phase 4A results](evaluation/PHASE_4A_RESULTS.md)
- The first pretraining run (Phase 4B), approved by the owner and pre-registered:
  - the nano GPT trained once at T = 2,048: 3,355 updates, 27.5 M tokens from the first 120 MB, 12.8 minutes;
  - on unseen companies 1.247 bits per byte, behind the n-gram fitted to the same text (0.940) and the
    Phase 3 nano (1.001); short of updates, not of tokens;
  - its checkpoints checked, a local playground, the benchmark (all 28 prompts given whole, 0 answered);
  - a learning guide with the run's charts.

  [Phase 4B results](evaluation/PHASE_4B_RESULTS.md)
- The second pretraining run (Phase 4C), approved by the owner and pre-registered:
  - the same model, initial weights and tokens in the same order, with one sequence per update: 13,420
    updates in 15.8 minutes;
  - on unseen companies 1.169 bits per byte, 0.0785 better than Phase 4B and still behind the n-gram
    (0.940) and the Phase 3 nano (1.001); both pre-registered hypotheses (the loss follows the tokens, or
    the updates) failed;
  - the clipping traced to gradient noise; Phase 4B's two scores reconciled; the empty benchmark answers
    explained by an end-of-text diagnostic, the benchmark unchanged;
  - five experiments designed, not run, and a learning guide with both runs' charts.

  [Phase 4C results](evaluation/PHASE_4C_RESULTS.md)

## In progress

| Work | State | Next step |
|---|---|---|
| Extended financial GPT pretraining | Two runs at T = 2,048 are done on the same 27.5 M tokens: Phase 4B (4 sequences per update) 1.247 and Phase 4C (1 per update) 1.169 bits per byte on unseen companies, both behind the n-gram fitted to the same 120 MB (0.940) and both still improving | With the owner's approval: four runs of about 15 minutes that separate the parts of Phase 4C's gain, one of them a second seed ([Phase 4C results](evaluation/PHASE_4C_RESULTS.md), Sections 10.6 and 10.7) |
| Historical stock price ingestion | Blocked on a licensed source; eight providers reviewed; contracts and label code tested on synthetic prices | Choose a source whose terms permit model training, then build `data/sources/prices.py` |
| Point-in-time quantitative training datasets | Factor panel built from statement figures and macro series | Return labels and price-based factors, as soon as prices exist; an earnings-surprise factor from figures already collected |

## Planned

| When | Work | Done when |
|---|---|---|
| Phase 4 | **Pretrained financial model benchmarking**: score one small open pretrained model on our validation text | Its bits per byte stand next to ours in the experiment register |
| Next, Phase 3.5 follow-up | **Held-out financial benchmark**: the 14 QuantMind Bench categories rebuilt from validation companies and sealed | Built, sealed with an access log, and scored once per milestone |
| Phase 4 | Context long enough for the benchmark | **Done in Phase 4B**: the trained model's window holds every prompt with its answer allowance, and it was scored in answer mode: 0 of 28, because a pretrained model answers nothing (it predicts end-of-text). Phase 4C: the same, and a diagnostic shows why (a blank line after a long text ends a training chunk). Answering is the job of fine-tuning (Phase 5) |
| Phase 4 | Pretraining target | The GPT beats the Kneser-Ney n-gram fitted to the same text (0.954 bits per byte on validation for 100 MB; 0.940 for the 120 MB of Phase 4B) with a paired interval that excludes zero, reported for new and for repeated text separately. Not met by the first two runs: +0.307 and +0.229 |
| Phase 3b, with prices | First walk-forward test of the forecasting baselines and of each single factor | Rank IC per factor with its interval across folds, positive or not |
| Phase 4, with prices | **ARIMA forecasting**, then **LightGBM and XGBoost** on the factor panel | Trees beat the best single factor on identical folds |
| After the tree models | **LSTM forecasting** | Kept only if it beats the trees, across seeds |
| With prices | **Market regime detection**: rules, hidden Markov model, volatility clustering | Model errors differ across regimes on held-out years; a label that changes nothing is dropped |
| With a licensed text source | **Financial sentiment intelligence** | A text source with a usable licence exists; the first candidate is 8-K press releases from the SEC |
| Phase 5 | **Financial LoRA fine-tuning** with MLX on the instruction dataset (quantmind-instruct/1: 24,270 training and 3,102 development records) | The fine-tuned model beats its base model on the instruction development set |
| Phase 6 | **GRPO reinforcement learning** on the verifiable reward tasks, with reward v2 once its rules pass a fresh held-out set (every set it has seen was read while fixing them) | It beats the supervised-only model on held-out tasks |
| Phase 6, with prices | **Portfolio risk optimization** and the research simulator | Risk analytics and a historical replay with costs and slippage, tested |
| Phase 6 | **PPO-based market simulation** | Starts only if the earlier phases produced a ranking model worth simulating; must beat equal weight, the benchmark and a greedy use of the best supervised ranker, after costs |
| Phase 7 | **Local financial LLM deployment** | Quantised local inference, with speed and accuracy measured |
| Phase 7 | **WhatsApp integration using our approved locally trained model** | A written evaluation on the sealed test splits; the bot uses the local model behind a switch that is off by default, with the hosted model as a fallback; the bot's security self-check still passes |

Also planned, smaller: an extraction step that quotes supplier, customer and competitor relationships from
filing text; daily scheduling of the SEC ingestion; filing text after 2020.

## What will not be done

- No real-money trading integration.
- No claim of profitable prediction without out-of-sample evidence after costs.
- No reinforcement learning before reproducible supervised and simulation baselines exist.
- No dataset whose licence does not permit the intended use.

## Releases

Each research milestone is tagged, and its results are added to the
[experiment register](research/EXPERIMENTS.md) and reflected in [LIMITATIONS.md](research/LIMITATIONS.md).

| Release | Contents |
|---|---|
| `v0.3.0` | Phases 1 to 3: tokenizers and GPT from scratch, the financial data platform, four datasets, the knowledge graph, the scaling study |
| `v0.3.5` | Phase 3.5: QuantMind Bench 0.1, its verifier, terminal and documentation |
| next | The extended pretraining run and the pretrained-model benchmark |
