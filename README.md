# QuantMind Lab — Financial AI & Quantitative Research

**Maintainer:** [Tirth Mehta](https://github.com/tirthmehta10)<br>
**Development status:** Active Research and Development

QuantMind Lab is an ongoing, research-driven financial AI engineering project. Its goal is to research,
implement, train, evaluate and eventually deploy financial AI models that are developed independently: the
tokenizers, the transformer, the datasets and the evaluation tools are written and tested in this
repository.

The project combines:

- custom transformer architectures
- financial language model pretraining
- financial dataset engineering
- supervised fine-tuning
- quantitative machine learning
- financial knowledge graphs
- reinforcement learning
- financial reasoning
- real-time market intelligence

This is not a finished commercial product, and it is not a simple wrapper around a hosted model's API. It
is a research record. Each component is measured against a baseline and reported with its failures as well
as its successes. **Development is ongoing: more models and experiments will be added in future releases.**

## Contents

- [The repository at a glance](#the-repository-at-a-glance)
- [Development status](#development-status)
- [Results so far](#results-so-far)
- [Research Foundations and Academic Inspiration](#research-foundations-and-academic-inspiration)
- [Open-source research resources](#open-source-research-resources)
- [Research integrity](#research-integrity)
- [Quick start](#quick-start)
- [The market intelligence bot](#the-market-intelligence-bot)
- [Data and licences](#data-and-licences)
- [Documentation](#documentation)
- [Roadmap and releases](#roadmap-and-releases)
- [Citing this project](#citing-this-project)
- [Licence and disclaimer](#licence-and-disclaimer)

## The repository at a glance

| Part | Where | What it is |
|---|---|---|
| **Research lab** | [`research/llm_lab/`](research/llm_lab/) | Tokenizers, a GPT written from scratch, a financial data platform, four training datasets, a knowledge graph, a financial evaluation benchmark, a grounding check and a reward tested on corrupted answers, evaluation tools and every recorded experiment. 932 automated tests. |
| **Market intelligence bot** | repository root; guide in [`docs/WHATSAPP_BOT.md`](docs/WHATSAPP_BOT.md) | A WhatsApp bot that posts three market updates on each US trading day and answers questions in one group. Today it works from live market-data tools and a hosted language model. It is where a locally trained model will be deployed once one has passed evaluation. |

The two parts are isolated. The bot never imports the lab and never installs its machine-learning
libraries. Tests enforce both rules.

## Development status

**Active research and development.** The lists below were checked against the repository on
21 December 2026, their Phase 4A and 4B rows on 26 December 2026, and their Phase 4C rows on 27 December 2026. A component counts as completed only when its code runs, has tests and has a recorded
result. Paths are relative to [`research/llm_lab/`](research/llm_lab/).

### Completed

| Component | Evidence in the repository |
|---|---|
| Character tokenizer and bigram language model | `tokenizer/char_tokenizer.py`, `models/bigram.py`; [guide 01](research/llm_lab/docs/01_tokenizer_and_bigram.md) |
| Custom GPT transformer from scratch | `models/attention.py`, `models/gpt.py`: causal self-attention, multi-head attention, pre-norm blocks, 816,705 parameters; [guide 02](research/llm_lab/docs/02_attention_and_gpt.md) |
| Local training and inference | `training/train_gpt.py` (training loop, schedule, checkpoints), `demos/playground.py` (prompts to a saved model) |
| BPE tokenizer | `tokenizer/bpe.py`: byte-level byte-pair encoding trained from scratch, 4,096 entries |
| Financial dataset engineering | A licence gate in front of every download, a raw store with SHA-256 manifests, point-in-time tables, and four separate datasets (pretraining text, instruction records, factor tables, reward tasks); [guide 03](research/llm_lab/docs/03_financial_data_platform.md) |
| SEC EDGAR ingestion | `data/sources/sec_edgar.py`, `data/ingest.py`: rate-limited and cached; new data is collected, staged, verified and only then promoted. 129,124 filings, 123,432 dated events and 2.23 million statement figures for 664 companies of the historical S&P 500. Run by hand so far, not yet on a daily schedule |
| Financial knowledge graph | `graph/kg.py`: 1,793 nodes and 124,761 edges, each edge with its evidence and two dates. Supplier, customer and competitor edges are deliberately empty until an extraction step can quote its evidence; [guide](research/llm_lab/docs/guides/financial_knowledge_graph.md) |
| Financial instruction datasets | `data/build_sft.py`: 24,312 training, 3,106 development and 3,375 sealed test records, each with a program that was executed and checked |
| Verifiable reinforcement learning task datasets | `data/build_rl.py`, `eval/verifiable.py`: 4,731 training, 2,153 development and 2,409 sealed test tasks that a program can score. These are datasets and two reward functions (v2 from Phase 3.7); no reinforcement learning has been run |
| Controlled dataset scaling experiments | `training/scaling_study.py`: 100 KB to 100 MB of text, two tokenizers, two model sizes, with follow-up runs |
| Reproducible model evaluation | `eval/`: bits per byte, paired bootstrap intervals over companies, fixed seeds, every setting in `configs/` |
| Financial answer benchmark (Phase 3.5) | `bench/`: QuantMind Bench 0.1, 28 scenarios on real SEC and BLS data (one labelled synthetic fixture). Keys are recomputed independently; the verifier scores answer, evidence, calculation and format, names each failure, and judges 435 of 435 planted answers correctly; an interactive terminal shows question, inputs, expected answer and verdicts; [learning guide](research/llm_lab/docs/evaluation/LEARNING_GUIDE.md) |
| Diagnosis, repair and evaluation integrity (Phase 3.6) | `bench/context.py`: a prompt that does not fit a model's window is blocked before generation and counted, never silently cut; `bench/verify.py`: a strict verifier (0.2) that refuses grader attacks version 0.1 accepted, 705 of 705 on its own test; `training/checkpointing.py`: resumable checkpoints; `training/long_context.py`: memory and speed measured up to 2,048 tokens; `bench/robustness.py`, `bench/contamination.py`, `hybrid.py`, `healthcheck.py`; [root cause](research/llm_lab/docs/evaluation/PHASE_3_6_ROOT_CAUSE_ANALYSIS.md), [Phase 4 readiness](research/llm_lab/docs/evaluation/PHASE_4_READINESS.md) |
| Data quality, instructions and rewards (Phase 3.7) | `data/audit.py`, `data/quality.py`, `data/leakage.py`: an inventory and a licence decision for every data item, the revenue rules tested against 194 income statements with a versioned corrections table, and a contamination audit; `data/instruct.py`: an instruction format with 13 tasks, a 100-record pilot and 27,372 converted records; `eval/grounding.py`, `eval/reward_v2.py`: a grounding check, and a reward that accepts 0.0346% to 0.0718% of held-out corrupted answers where the earlier reward accepts 88%; `briefing.py`, `eval/scenarios.py`, `training/pretrain.py` and its smoke test; [results](research/llm_lab/docs/evaluation/PHASE_3_7_RESULTS.md), [nine learning guides](research/llm_lab/docs/guides/) |
| Training performance (Phase 4A) | `training/throughput.py`: the configured Phase 4 update timed on the real text, sustained for 15 minutes, against one change at a time, and bf16 against fp32, keeping no model; a healthcheck row for it; [results](research/llm_lab/docs/evaluation/PHASE_4A_RESULTS.md), [guide](research/llm_lab/docs/guides/training_performance.md) |
| First pretraining run (Phase 4B) | `training/pretrain.py` run once, as approved: 3,355 updates, 27.5 M tokens of 10-K text, 12.8 minutes on the Apple GPU, with every checkpoint kept and checked; `training/coverage.py` (which text the run read), `eval/pretrain_eval.py` (the evaluation against an n-gram fitted to the same text), `demos/playground_bpe.py` (a local playground); [results](research/llm_lab/docs/evaluation/PHASE_4B_RESULTS.md), [guide](research/llm_lab/docs/guides/pretraining.md) |
| Second pretraining run (Phase 4C) | The same model, initial weights and tokens in the same order, with one sequence per update instead of four: 13,420 updates, 15.8 minutes, every checkpoint kept, loaded safely and run, and a resume checked; `training/integrity.py` (the two runs start from the same place), `eval/gradient_probe.py` (the gradient noise scale), `eval/end_of_text.py` (why the benchmark answers are empty), `eval/phase_4c.py` (the comparison); [results](research/llm_lab/docs/evaluation/PHASE_4C_RESULTS.md), [guide](research/llm_lab/docs/guides/batch_size_and_optimization.md) |

### In progress

| Work | State today |
|---|---|
| Extended financial GPT pretraining | Two runs with a 2,048-token window are done on the same 27.5 M tokens: Phase 4B (4 sequences per update) 1.247 and Phase 4C (1 per update) 1.169 bits per byte on unseen companies, both behind the n-gram fitted to the same 120 MB (0.940) and both still improving. Next, once the owner approves it: four runs of 13 to 16 minutes that separate the parts of Phase 4C's gain, one of them with another seed. The target stays the n-gram fitted to the same text |
| Historical stock price ingestion | **Blocked on a licensed source.** Eight providers were reviewed. The table contracts and the label code exist and are tested on synthetic prices. No price data has been collected |
| Point-in-time quantitative training datasets | The factor panel is built: 388,488 values over 131 month-end dates, from statement figures and macro series. Return labels and price-based factors wait for prices |

### Planned

| Work | Notes |
|---|---|
| Pretrained financial model benchmarking | Next step of Phase 4: score one small open pretrained model on our validation text as an outside reference. Not started |
| Financial LoRA fine-tuning | With MLX on Apple silicon, on the Phase 3.7 instruction format; the base model is scored first so the gain is measured |
| LightGBM and XGBoost | Gradient-boosted trees on the factor panel; they must beat the best single factor |
| ARIMA and LSTM forecasting | Each model must beat the one before it on identical walk-forward folds |
| Financial sentiment intelligence | Held back by licences: no news dataset we reviewed may be used. The first candidate text is 8-K press releases from the SEC |
| Market regime detection | Rules, a hidden Markov model and volatility clustering; a label may use past data only |
| GRPO reinforcement learning | On the verifiable reward tasks, after a supervised baseline exists, with reward v2 once its rules pass a fresh held-out set |
| PPO-based market simulation | A research-only simulator with costs and slippage; starts only when prices and reproducible supervised baselines exist |
| Portfolio risk optimization | Volatility, correlation, drawdown and concentration first, then allocation under limits |
| Local financial LLM deployment | Quantised local inference, measured for speed and accuracy |
| WhatsApp integration using our approved locally trained model | Behind a switch that is off by default, after a written evaluation; the hosted model stays as a fallback |

**Not demonstrated and not claimed:** profitable stock prediction, any trading result, completed
reinforcement learning, or a language model of ours that produces usable financial analysis.

## Results so far

Scores are on text the model did not train on. From the scaling study onwards they are in **bits per
byte** (lower is better; it does not depend on the tokenizer), measured on annual-report text from
companies that were never in the training set, in a later year. Intervals are 95% bootstrap intervals over
companies. The n-gram is a Kneser-Ney count model, the classical baseline a neural language model has to
beat. In the Phase 3.7 rows, "held out" means not read while the check's rules were written or fixed. Those
sets are training and development splits: the sealed test sets have not been opened.

| Experiment | Result | Reading |
|---|---|---|
| Bigram character model, 4,225 parameters | Validation loss 2.47 nats per character | The floor for a model that sees one character |
| GPT from scratch on 3.5 KB of text, 816,705 parameters | 2.42 ± 0.01 over five seeds; a count 3-gram scores 2.18. Trained longer, the GPT recites 46 of the 48 training sentences and its validation loss rises to 5.04 | **Negative.** With this little text the transformer memorises before it generalises |
| Scaling study, 100 KB of filings | n-gram 1.961, best GPT 2.193 | **Negative.** The count model wins |
| Scaling study, 1 MB | n-gram 1.488, best GPT 1.535 | **Negative.** The count model wins |
| Scaling study, 10 MB | n-gram 1.162, GPT 1.055; difference −0.107 (−0.117 to −0.096) | **Positive.** The first win for the transformer, with BPE tokens. Byte-level GPTs still lose here |
| 100 MB, equal training time of 11 minutes | n-gram 0.954, GPT 1.001; difference +0.047 (+0.026 to +0.071) | **Negative.** With ten times the text and the same minutes of training, the count model is ahead again |
| 100 MB, split by repetition | On the 42% of validation text that does not repeat the training set: GPT 1.207, n-gram 1.243; difference −0.036 (−0.051 to −0.018) | **Mixed.** The transformer is ahead on new text; the n-gram wins overall by storing repeated wording |
| Larger GPT (6.9 M parameters) on 100 MB | 1.057 after twice the training time of the smaller model, which scored 1.001 | **Negative.** On this hardware the limit is training time, not model size |
| A price forecast that contains no information | 93% to 99% "accuracy" on price levels, 50% on direction | A price-level accuracy means nothing without a last-price baseline |
| QuantMind Bench 0.1: our saved checkpoints on 28 financial scenarios | 0 of 28 passed (95% interval 0% to 12%); multiple choice at or below guessing (2 to 5 of 28, chance 28%) | **Negative.** No financial ability shown. The models read the last 64 characters of prompts of 1,084 to 2,082 characters, and those characters are the same in every scenario |
| The benchmark's own check | Reference and independent recomputation pass 28 of 28; 435 of 435 planted wrong and rewritten answers judged correctly; shortcut solvers pass at most 3 of 28 | **Finding.** The evaluation works before any model can use it |
| Why every checkpoint gave one answer (Phase 3.6) | All 28 prompts end with the same 64 characters; the 64-token models were given 1 distinct input for 28 questions | **Finding.** Silent truncation, not a model property. Prompts that do not fit are now blocked and reported as `context_overflow` |
| Attacks on the verifier 0.1 (Phase 3.6) | A note to the grader passed 28 of 28; a wrong answer line before the right one 22 of 22; the strict verifier refuses all 298 attack cases and still passes 90 legitimate variants | **Finding.** The strict verifier is now the headline score and the future reward; 0.1 is kept so old results reproduce |
| Training at a 2,048-token window on this laptop (Phase 3.6) | nano GPT: 1.2 GB after the forward pass, 38,815 tokens/s with fused attention and dropout 0; the 6.9 M model fits only with dropout 0 or gradient checkpointing | **Finding.** A window that holds every benchmark prompt is affordable; short runs, and Phase 4A measured the sustained speed |
| Revenue concept mapping (Phase 3.6, corrected in 3.7) | "Largest tag wins" passes over the `Revenues` tag in 340 of 26,480 filing groups (first reported as 364) | **Finding.** Against 194 income statements neither rule is reliable; a corrections table records the presented figure, and the frozen datasets are unchanged |
| Contamination audit (Phase 3.7) | 933 of 5,492 pretraining dev chunks are near duplicates of training text, with no company shared; 0 of 388,488 factor rows are known after their date | **Finding.** These chunks, 2 bench companies and 347 QA dev records are left out of checkpoint selection |
| Grounding of human-written references (Phase 3.7) | Held-out first pass, SFT train and dev: 64 of 26,810 correct references refused in error (0.239%); 62 fixed since, 2 remain. After the fixes, 42 of 24,312 train and 4 of 3,106 dev references are refused, each for a stated reason | **Finding.** The refused references are left out of the converted set; the check's rate on model answers is not measured |
| Reward v2 against reward v1 (Phase 3.7) | Held-out corrupted answers accepted: v1 88.03% (RL dev) and 88.30% (RL train); v2 0.0718% and 0.0346%. Correct answers refused by v2: 0.36% and 0% | **Positive.** On generated corruptions, not a model's errors; no held-out set remains for the current rules |
| Phase 4 smoke test (Phase 3.7) | First loss 8.3504 against a predicted 8.3434; a resumed run matches within 4.77 × 10⁻⁷; one batch from 8.3472 to 6.9101; 187 of 187 prompts fit | **Positive, mechanics only.** Its speed (15,286 tokens/s) was measured on battery, with the machine asleep for most of the run; Phase 4A re-timed it |
| Identical text for three questions (Phase 4A) | The current code calls the model 0 times for the 28 blocked prompts; the text comes only from the Phase 3.5 code and its reports, or from the explicit `@truncate` name | **Finding.** A historical result. Two display defects that made it look current were fixed |
| Training speed, re-timed (Phase 4A) | 36,768 tokens/s on the real text, awake on mains power; over 15 minutes, 37,260 falling to 31,628 (84.9%); the run takes about 13.4 minutes | **Finding.** The smoke test's figure was 2.4 times too low; a plan must use the speed after the laptop heats up |
| One change at a time, and bf16 (Phase 4A) | `torch.compile` 1.59 times faster over 25 updates; bf16, fused AdamW, one host sync and the pass count within the 3% noise. bf16 follows fp32's losses within 0.00047 over 40 updates, but is slower | **Mixed.** The first run keeps the smoke-tested setup; compilation needs a test and a parity check first |
| First pretraining run against the n-gram (Phase 4B) | 1.247 bits per byte on companies the model never saw; the n-gram fitted to the same 120 MB 0.940; difference +0.3070 (+0.2825 to +0.3327). Untrained, the same model scores 2.765 | **Negative.** The GPT learned (1.517 better than untrained) but the count model is ahead, as predicted |
| Phase 4B on text that does not repeat the training text | On validation chunks with under 5% of their 50-byte windows in training: GPT 1.450, n-gram 1.246; difference +0.204 (+0.185 to +0.224) | **Negative.** The lead on new text that was predicted before the run did not appear |
| Phase 4B against the Phase 3 nano, at the same update counts | Dev 1.433, 1.320 and 1.265 after 1,000, 2,000 and 3,000 updates, against 1.441, 1.331 and 1.273, with four times the tokens per update (approximate: the dev measures differ) | **Finding.** Short of updates, not of tokens: the next run tests this |
| Copying and context use (Phase 4B) | 0 of 12,090 50-byte windows of free samples occur in the training text (15.9% for real unseen filings). A 256-token window scores 0.005 better than the full 2,048 (paired) | **Finding.** No measurable memorisation, and the long window is unused |
| QuantMind Bench with the Phase 4B model | 28 of 28 prompts given whole, none cut; 0 of 28 answered: end-of-text is the most probable first token after every prompt (p 0.45 to 0.62); multiple choice 11 of 28, chance 28% | **Negative, as expected.** A pretrained model with no instruction tuning does not follow the answer format |
| One sequence per update instead of four (Phase 4C) | Same tokens, same initial weights, same order: val 1.169 against 1.247 bits per byte, a difference of −0.0785 (−0.0810 to −0.0765) paired by company; lower at every equal token count, higher at every equal update count | **Negative for the prediction.** The pre-registered hypothesis (the loss follows the tokens) failed. The registered rule reads the interval as support for its rival (it follows the updates), but the rival's own claim failed too. One seed, and the batch changed several things at once |
| Clipping at one sequence per update (Phase 4C) | 77.7% of updates clipped, every one after 12.3 M tokens; largest norm 4.4 times the median after the warm-up; dev fell at all 54 evaluations; gradient noise scale 3.9 to 12.1 windows | **Finding.** Ordinary behaviour, as predicted: the noise grows as the mean gradient shrinks |
| Phase 4B's two scores, 1.2550 and 1.2474 (Phase 4C) | The scoring accounts for −0.0065 and the text for −0.0011, exactly the difference; the in-training score's standard error is 0.029 | **Finding.** Two texts and two scorings, not a discrepancy |
| Why the benchmark answers are empty (Phase 4C) | Both models end text after a blank line; Phase 4C also counts length (end-of-text probability against prompt length, Spearman +0.93) and stops at 64% of real chunk ends, Phase 4B at 22%. Phase 4C answers 0 of 28; multiple choice 13 of 28 | **Finding.** The empty answer is what pretraining on 10-K chunks teaches; the benchmark was not changed |

Every row, with its configuration, command and caveats, is in
[EXPERIMENTS.md](research/llm_lab/docs/research/EXPERIMENTS.md). What these results do not show is in
[LIMITATIONS.md](research/llm_lab/docs/research/LIMITATIONS.md).

## Research Foundations and Academic Inspiration

Two published papers shaped the direction of this project. They are cited as sources of ideas.

- Their authors did not take part in QuantMind Lab and have not reviewed or endorsed it.
- We have not reproduced the experimental results of either paper. Nothing in this repository confirms them.
- The papers' PDF files are not redistributed here. Please use the official links below.

### Paper 1: Analyzing Some Successful AI Models for Stock Investment Today

> Vu Thanh Tung and Vu Thi Huong Giang (2026). "Analyzing Some Successful AI Models for Stock Investment
> Today." *Eunomia – Rozwój Zrównoważony – Sustainable Development*, 2(112), pp. 121–135. Published by the
> University of Applied Sciences in Racibórz. eISSN 2657-5760. Licence: CC BY-NC-ND 4.0.<br>
> Official publication: <https://ojs.akademiarac.edu.pl/index.php/eunomia/article/view/336>

The paper is a descriptive review of AI-run investment products: an exchange-traded fund managed with
EquBot's model, and rule-based trading robots. It describes how such a system joins companies, news and
economic factors in a knowledge graph and ranks companies from many kinds of information, and it discusses
where AI in investing fails.

| Idea that came from the paper | Our independently implemented work | State |
|---|---|---|
| EquBot-inspired financial intelligence: rank companies from many sources, with a person deciding | Ranking across companies as the quantitative objective, scored by rank IC (the correlation between predicted and realised ranks). The bot informs and explains; it never trades | Metric built and tested; ranking models planned |
| Financial knowledge graphs | `graph/kg.py`: companies, securities, the index, industries and event kinds, stored in DuckDB and walked with NetworkX | Built: 1,793 nodes, 124,761 edges |
| Evidence-backed company relationships | Every edge stores the document that states it, when the relationship held and when it became public. No relationship is inferred | Built for the relations we have evidence for; supplier, customer and competitor edges stay empty until they can be quoted from a filing |
| Multi-factor stock analysis | A point-in-time factor panel from statement figures and macro series | Fundamental and macro factors built; price-based factors wait for prices |
| Structured and unstructured financial data integration | One platform holds filing text, XBRL statement figures, dated 8-K events and macro series; every row records when it became public | Built; news is absent for licence reasons |
| Market regime awareness | Regime detectors that may use past data only | Planned |
| Portfolio risk assessment | Research-only risk analytics on any list of holdings | Planned |
| Continuous model validation | Walk-forward validation with purging, sealed test splits, and ingestion that verifies new data and never retrains a model by itself | Tools built and tested on synthetic data; first real use waits for prices |

### Paper 2: StockGenie

> Felix Jobi, Nagaraj Menon K S, Revathy Biju, Shraya S Santhosh and Anu V Kottath (2026). "StockGenie:
> AI-Driven Stock Market Assistant and Forecasting System." *International Journal on Emerging Research
> Areas (IJERA)*, 6(1), pp. 205–210. ISSN 2230-9993. Licence: CC BY 4.0.<br>
> DOI: <https://doi.org/10.5281/zenodo.19851699>

The paper describes a platform for beginner investors that places price forecasting (ARIMA and LSTM),
portfolio analysis, a practice trading simulator and a chatbot around one workflow. It inspired the
following **planned** work:

| Idea that came from the paper | Our planned work | State |
|---|---|---|
| ARIMA statistical forecasting | ARIMA per stock as the classical benchmark, on benchmark-relative returns instead of prices | Planned; waits for prices |
| LSTM-based financial time-series modelling | An LSTM on each stock's factor history, kept only if it beats boosted trees | Planned |
| Comparative forecasting benchmarks | A fixed ladder: forecasts that need no model, then ARIMA, boosted trees, LSTM. Each must beat the one before on identical folds | The no-model baselines and the metrics are built and tested on synthetic prices |
| Portfolio risk analysis | Volatility, correlation, drawdown and concentration against a benchmark | Planned |
| Virtual trading simulation | Historical replay with costs and slippage. It never places orders and has no broker connection | Planned |
| AI-powered financial research assistants | The WhatsApp bot, later backed by our own model with retrieval | The bot runs today on a hosted model; our own model is the long-term goal |

### What is independently ours

These parts were designed and implemented in this project and come from neither paper: the tokenizers and
the transformer written from scratch; the licence gate and source registry; point-in-time tables; splits by
company and time with sealed test sets; the Kneser-Ney baseline and the scaling study; bits-per-byte
evaluation with company-level bootstrap intervals; the verifiable reward function; and the simulation that
shows why a price-level accuracy needs a last-price baseline.

### How we read the two papers

Paper 1 is a review and runs no experiment of its own. Paper 2 reports one results table, and its
"prediction accuracy" column is not defined in the paper, so we do not treat its 92.6% as directional
accuracy. Both papers gave us ideas to build and to test. Neither is used here as evidence that a method
works. The full reading, with what each paper reports kept apart from our assessment and our proposals, is
in [PAPER_ANALYSIS.md](research/llm_lab/docs/research/PAPER_ANALYSIS.md).

## Open-source research resources

Licences were read from each project's repository on 13 and 17 December 2026. No code or data from these
projects is included in this repository. Full citations are in
[REFERENCES.md](research/llm_lab/docs/research/REFERENCES.md).

### Already used

| Resource | Licence | How it is used here |
|---|---|---|
| [FinQA](https://github.com/czyssrs/FinQA) | MIT | Source records for the instruction dataset and the reward tasks: numerical reasoning over pages of financial reports |
| [ConvFinQA](https://github.com/czyssrs/ConvFinQA) | MIT | The same two datasets: multi-turn numerical questions |
| [TAT-QA](https://github.com/NExTplusplus/TAT-QA) | MIT (repository), CC BY 4.0 (Hugging Face mirror) | The same two datasets: questions over tables and text together |
| [Andrej Karpathy's GPT-from-scratch resources](https://github.com/karpathy/nn-zero-to-hero) (the *Neural Networks: Zero to Hero* lectures, [nanoGPT](https://github.com/karpathy/nanoGPT)) | MIT | Educational reference for the order of Phases 1 and 2: a character-level bigram model, then self-attention, then a small GPT. The code in this repository was written for this project and is not copied from those repositories |
| [Apple MLX](https://github.com/ml-explore/mlx) | MIT | Installed and benchmarked on the development machine (about 1.9 times the matrix-multiplication throughput of PyTorch on the same GPU). Not yet imported by any lab module |

We use the three question-answering datasets with our own splits by company: 99 of the 100 companies in
FinQA's official test file also appear in its training file.

### Planned for future experiments

| Resource | Licence | Planned relevance |
|---|---|---|
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Loading a small open pretrained model to score on our validation text, and base models for fine-tuning |
| [MLX-LM](https://github.com/ml-explore/mlx-lm) | MIT | LoRA and QLoRA fine-tuning and local inference on Apple silicon |
| [Hugging Face TRL](https://github.com/huggingface/trl) | Apache-2.0 | GRPO training on the verifiable reward tasks |
| [Microsoft Qlib](https://github.com/microsoft/qlib) | MIT | Reviewed as a method reference: its evaluation vocabulary (IC, rank IC, cost-aware backtests) and its order of baselines before deep models. Not a dependency; its bundled price data is not used |
| [FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) | MIT (code) | Reviewed as a recipe: a small open model adapted with LoRA on financial text. Its training sets are not used, for licence reasons |
| [FinRL](https://github.com/AI4Finance-Foundation/FinRL) | MIT | Reference for the shape of a market environment in reinforcement learning. Its results are not relied on |
| [Fin-R1](https://github.com/SUFE-AIFLM-Lab/Fin-R1) | Unverified: no licence file is detected | Reference for the order of training: supervised fine-tuning first, reinforcement learning second. The model itself is not used until its licence is verified |

## Research integrity

This project aims at honest, reproducible research. In practice:

- **Unsuccessful experiments are published next to successful ones.** Five of the nine results above are
  negative.
- **Baselines come first.** No model is called good until it beats a stated baseline on the same data, and
  a claim that one model beats another needs a paired interval that excludes zero.
- **Test splits are sealed.** Three test sets are written read-only and hashed, and every access is logged.
  All three have been opened 0 times; every number in this repository comes from development or validation
  data.
- **Our own mistakes stay on record**, for example a first model comparison that flattered the GPT and a
  memory estimate that capped a baseline too low.
- **Nothing is claimed before it is demonstrated.** There is no claim of profitable prediction and no
  completed reinforcement learning. The project has no real-money trading integration.

Where each topic is documented:

| Topic | Document |
|---|---|
| Every experiment, successful or not | [EXPERIMENTS.md](research/llm_lab/docs/research/EXPERIMENTS.md) |
| Model limitations, training constraints, overfitting and memorisation, generalisation, computational efficiency, unresolved questions | [LIMITATIONS.md](research/llm_lab/docs/research/LIMITATIONS.md) |
| Statistical baseline comparisons | [EXPERIMENTS.md](research/llm_lab/docs/research/EXPERIMENTS.md) and [guide 03, section 8](research/llm_lab/docs/03_financial_data_platform.md) |
| Data licensing restrictions | [`data/sources.json`](research/llm_lab/data/sources.json): 40 sources with licence, evidence and decision; the [licensing audit](research/llm_lab/docs/data/LICENSING_AUDIT.md) |
| Missing market data and known biases | [LIMITATIONS.md](research/llm_lab/docs/research/LIMITATIONS.md) and [guide 03, section 14](research/llm_lab/docs/03_financial_data_platform.md) |

## Quick start

The lab is developed and tested with Python 3.14 on macOS with Apple silicon. Other platforms are untested.

```bash
git clone https://github.com/tirthmehta10/quantmind-lab.git
cd quantmind-lab

# the research environment (separate from the bot's)
uv venv .venv-research --python 3.14
uv pip install --python .venv-research/bin/python -r requirements-research.txt

.venv-research/bin/python -m pytest                                    # 982 tests, under a minute
.venv-research/bin/python -m research.llm_lab.training.train_char_lm   # Phase 1: bigram model, about 2 seconds
.venv-research/bin/python -m research.llm_lab.demos.attention_demo     # self-attention, one matrix at a time
.venv-research/bin/python -m research.llm_lab.training.train_gpt       # Phase 2: the GPT, about 40 seconds on an Apple GPU
.venv-research/bin/python -m research.llm_lab.data.registry            # every data source and its licence decision
.venv-research/bin/python -m research.llm_lab.bench                    # Phase 3.5: the benchmark's interactive terminal
.venv-research/bin/python -m research.llm_lab.healthcheck              # Phase 3.6: PASS / FAIL / WARNING / BLOCKED per area
.venv-research/bin/python -m research.llm_lab.briefing --all           # Phase 3.7: 14 synthetic briefings, every figure checked
```

The tests, the Phase 1 and 2 commands and the benchmark need no downloads. The Phase 3 datasets are built on your own
machine from the public sources (about 4 GB); the commands are in the
[lab README](research/llm_lab/README.md).

## The market intelligence bot

The repository root holds a WhatsApp bot that posts a pre-market brief (8:00), a midday pulse (12:30) and a
closing wrap (4:15, New York time) on each US trading day, and answers @mentions in one group with live
numbers and a plain-language read. Setup, operation and costs:
[docs/WHATSAPP_BOT.md](docs/WHATSAPP_BOT.md).

Today the question answering and the optional closing recap call a hosted model (Anthropic's Claude API);
without a key the recap falls back to a rules-based summary. Replacing the hosted model with our own
locally trained one, with the hosted model kept as a fallback, is the long-term goal of the lab and is not
done.

Its security rules are enforced in code and checked by `python test_guards.py`:

1. **One destination.** The bot can message only the one group id it is configured with.
2. **It reads only what it must.** It never reads chat history.
3. **No hard-coded credentials.** Everything comes from environment variables; `.env` is git-ignored.
4. **No secret in any log.** Every log line passes through a redaction filter.
5. **No bot signature.** Messages are sent exactly as composed.

The scheduled workflow in `.github/workflows/` is switched off in this public repository and holds no
secrets. To run the bot, use your own private copy as the guide describes.

## Data and licences

- **No dataset, model weight or credential is stored in this repository.** Downloads, built datasets,
  checkpoints and evaluation outputs are git-ignored and rebuilt locally.
- **Licence before download.** The raw store refuses to fetch from a source that
  [`data/sources.json`](research/llm_lab/data/sources.json) does not approve for the stated purpose. Of 34
  sources reviewed, 12 are approved (9 in use), 12 rejected, 4 wait for an account or a purchase, 2 are
  limited to non-commercial research and are not used, and 4 are method references.
- **In use:** SEC EDGAR (public records), EDGAR-CORPUS (Apache-2.0), FinQA and ConvFinQA (MIT), TAT-QA
  (MIT and CC BY 4.0), two S&P 500 membership lists (MIT and CC BY-SA 4.0), Federal Reserve H.15 rates and
  Bureau of Labor Statistics series (US government, public domain).
- **Not available:** daily prices and corporate actions (no licensed source yet), news and analyst
  estimates (no usable licence found), filing text after 2020.
- The bot reads quotes through `yfinance` with a Stooq fallback and the Nasdaq calendar. That data is shown
  in messages only; it is not stored here and is not used for training. Anyone who deploys the bot is
  responsible for following those providers' terms.

## Documentation

| Document | Contents |
|---|---|
| [Lab README](research/llm_lab/README.md) | Phase table, commands, layout, architecture decisions, measured hardware |
| [Guide 01: tokenizer and bigram](research/llm_lab/docs/01_tokenizer_and_bigram.md) | From text to numbers to a trained next-character model, with the maths |
| [Guide 02: attention and GPT](research/llm_lab/docs/02_attention_and_gpt.md) | Self-attention, the transformer block, and an honest comparison with count models |
| [Guide 03: the financial data platform](research/llm_lab/docs/03_financial_data_platform.md) | Licence gate, point-in-time tables, BPE, the four datasets, the scaling study |
| [Guide: the financial knowledge graph](research/llm_lab/docs/guides/financial_knowledge_graph.md) | Nodes, edges, evidence and time |
| [Guide 3.5: evaluating financial answers](research/llm_lab/docs/evaluation/LEARNING_GUIDE.md) | Units and tolerance, evidence, point in time, refusals, key isolation, mutation testing, intervals, and the link to reinforcement learning |
| [Evaluation documents](research/llm_lab/docs/evaluation/) | QF-Bench analysis, benchmark architecture, testing strategy, Phase 3.5 status and roadmap; Phase 3.6 root cause and repairs; reward engineering, the anti-hallucination layer and Phase 4 readiness (Phase 3.7); Phase 4A to 4C results |
| [Phase 3.7 results](research/llm_lab/docs/evaluation/PHASE_3_7_RESULTS.md) | What Phase 3.7 measured, what is still defective or blocked, and what comes next |
| [Phase 4A results](research/llm_lab/docs/evaluation/PHASE_4A_RESULTS.md) | The identical-output symptom traced to its source, and the training speed measured: sustained, one change at a time, bf16 |
| [Phase 4B results](research/llm_lab/docs/evaluation/PHASE_4B_RESULTS.md) | The first pretraining run: pre-registration, the run, its checkpoints, the evaluation against the baselines, samples, the benchmark, the next experiment |
| [Phase 4C results](research/llm_lab/docs/evaluation/PHASE_4C_RESULTS.md) | The second pretraining run: pre-registration, the run, both runs compared at equal tokens and at equal updates, clipping and the noise scale, Phase 4B's two scores reconciled, the empty benchmark answers explained, five experiments designed |
| [Data documents](research/llm_lab/docs/data/) | Dataset inventory, licensing audit, contamination audit, instruction design, briefing schema |
| [Learning guides](research/llm_lab/docs/guides/) | Dataset engineering, instruction tuning, data leakage, reward functions, grounded generation, financial hallucinations, context windows, supervised fine-tuning, RL prerequisites, training performance, pretraining (with the first run's charts), batch size and the optimizer (with both runs' charts); each with code a test runs |
| [Paper analysis](research/llm_lab/docs/research/PAPER_ANALYSIS.md) | The two papers: what they report, our assessment, our proposals |
| [References](research/llm_lab/docs/research/REFERENCES.md) | Papers, datasets, software and their licences |
| [Experiments](research/llm_lab/docs/research/EXPERIMENTS.md) | The experiment register |
| [Limitations](research/llm_lab/docs/research/LIMITATIONS.md) | What the work does not show |
| [Roadmap](research/llm_lab/docs/ROADMAP.md) | Status and next milestones |
| [Architecture and designs](research/llm_lab/docs/research/ARCHITECTURE_AND_ROADMAP.md) | The system architecture and the designs for what is not built yet |
| [WhatsApp bot guide](docs/WHATSAPP_BOT.md) | Setup, security rules, operation, troubleshooting |

## Roadmap and releases

The next milestones are a second pretraining run with more updates, measured against the n-gram fitted to the
same text, a licensed price source, and the first walk-forward test of the forecasting baselines. The full list is in
[ROADMAP.md](research/llm_lab/docs/ROADMAP.md).

Each research milestone is tagged as a release, and its results are added to the experiment register.
`v0.3.0` covers Phases 1 to 3: the models from scratch, the data platform and the scaling study.
`v0.3.5` covers Phase 3.5: QuantMind Bench, the financial answer benchmark, with its verifier and terminal.

## Citing this project

Citation metadata is in [CITATION.cff](CITATION.cff); GitHub shows it under "Cite this repository".

```bibtex
@software{mehta_quantmind_lab,
  author = {Mehta, Tirth},
  title  = {QuantMind Lab: Financial AI and Quantitative Research},
  year   = {2026},
  url    = {https://github.com/tirthmehta10/quantmind-lab}
}
```

If you build on an idea that came from one of the two papers above, please cite the paper.

## Licence and disclaimer

**Licence.** The code and documentation in this repository are released under the
[MIT License](LICENSE), copyright (c) 2026 Tirth Mehta. Third-party datasets, papers and tools keep their
own licences. None of them is included in this repository; they are listed in
[REFERENCES.md](research/llm_lab/docs/research/REFERENCES.md).

**Not financial advice.** This is a research and education project. Nothing in this repository, and nothing
the bot posts, is investment advice. No model here has been shown to predict returns. The project has no
real-money trading integration.
