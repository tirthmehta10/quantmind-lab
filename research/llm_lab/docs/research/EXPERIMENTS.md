# Experiment register

Every experiment QuantMind Lab has recorded, successful or not. Each entry gives the question, the baseline,
the result and a verdict, and points to the guide that holds the full tables.

How to read it:

- **Verdict** is one of *positive* (the tested idea beat its baseline), *negative* (it did not), *mixed*,
  or *finding* (a measurement that was not a contest).
- Scores are on text the model did not train on. No entry uses a test split: all three sealed test sets
  have been opened 0 times.
- Phases 1 and 2 report cross-entropy in nats per character. From Phase 3 on, scores are in **bits per
  byte** (lower is better), which does not depend on the tokenizer.
- Intervals are 95% bootstrap intervals. From Phase 3 on they resample companies, not single tokens,
  because text from one company is correlated.
- Hardware for every run: one MacBook Air (Apple M5, 16 GB, no fan), PyTorch on the Apple GPU unless
  stated. Commands are run from the repository root with `.venv-research/bin/python -m ...`.

| # | Experiment | Verdict |
|---|---|---|
| [E01](#e01-bigram-character-model) | Bigram character model | finding |
| [E02](#e02-gpt-from-scratch-on-35-kb-memorisation) | GPT from scratch on 3.5 KB: memorisation | negative |
| [E03](#e03-is-the-transformer-better-a-fair-comparison) | Is the transformer better? A fair comparison | negative |
| [E04](#e04-how-much-context-does-the-memorising-gpt-use) | How much context does the memorising GPT use? | finding |
| [E05](#e05-cpu-against-gpu-for-small-models) | CPU against GPU for small models | finding |
| [E06](#e06-scaling-study-100-kb-to-10-mb) | Scaling study, 100 KB to 10 MB | positive at 10 MB, negative below |
| [E07](#e07-a-second-seed) | A second seed | finding |
| [E08](#e08-three-times-the-training-steps) | Three times the training steps | positive |
| [E09](#e09-ten-times-the-text-at-equal-training-time) | Ten times the text at equal training time | negative |
| [E10](#e10-a-larger-model-on-100-mb) | A larger model on 100 MB | negative |
| [E11](#e11-where-each-model-wins-new-text-against-repeated-text) | Where each model wins: new text against repeated text | mixed |
| [E12](#e12-a-baseline-capped-by-a-wrong-estimate) | A baseline capped by a wrong estimate | correction |
| [E13](#e13-a-price-forecast-with-no-information) | A price forecast with no information | finding |
| [E14](#e14-licence-review-of-34-data-sources) | Licence review of 34 data sources | finding |
| [E15](#e15-official-dataset-splits-share-companies) | Official dataset splits share companies | finding |
| [E16](#e16-quantmind-bench-01-the-saved-checkpoints-on-28-financial-scenarios) | QuantMind Bench 0.1: the saved checkpoints on 28 financial scenarios | negative |
| [E17](#e17-does-the-verifier-catch-planted-errors) | Does the verifier catch planted errors? | finding |
| [E18](#e18-benchmark-companies-in-the-instruction-training-data) | Benchmark companies in the instruction training data | finding |
| [E19](#e19-benchmark-prompts-in-bpe-tokens) | Benchmark prompts in BPE tokens | finding |

---

## Phase 1

### E01. Bigram character model

- **Question.** Can a 4,225-parameter network that sees one character learn the next-character statistics
  of a 3.5 KB finance text?
- **Baseline.** The bigram entropy of the training text, 2.256 nats per character: the best any
  one-character model can reach on that text.
- **Result.** Validation loss 2.5296 at the last training step. When the stopping step is chosen on a
  development split (the fair protocol introduced in E03), 2.471 ± 0.012 over five seeds.
- **Verdict.** Finding. The model does what a bigram model can do and no more.
- **Reproduce.** `research.llm_lab.training.train_char_lm` (about 2 seconds on CPU).
  Details: [guide 01](../01_tokenizer_and_bigram.md).

## Phase 2

### E02. GPT from scratch on 3.5 KB: memorisation

- **Question.** What does an 816,705-parameter GPT do with 3.5 KB of training text?
- **Result.** By step 2,000 the training loss is 0.100 and the validation loss has risen to 5.04. The model
  reproduces 46 of the 48 training sentences word for word.
- **Verdict.** Negative. The model memorises the text. Falling below the bigram floor of 2.256 on training
  text is not evidence of generalisation, and it is not reported as such.
- **Reproduce.** `research.llm_lab.training.train_gpt`, then `research.llm_lab.eval.compare_models`.
  Details: [guide 02, section 7](../02_attention_and_gpt.md).

### E03. Is the transformer better? A fair comparison

- **Background.** The first comparison put one GPT run (validation 2.4155) next to the Phase 1 bigram
  (2.5296) and looked like a clear win. It had three flaws: the baseline was weak, the checkpoint was
  chosen with the validation text, and there was one seed.
- **Protocol.** Smoothed count n-grams as baselines; every choice (stopping step, smoothing, size) made on
  a development split cut from the training text; five seeds; a paired bootstrap interval on each
  difference. The validation text is 354 characters.
- **Result** (validation loss, nats per character):

  | Model | Parameters | Validation loss |
  |---|---|---|
  | count 2-gram | none | 2.444 |
  | count 3-gram | none | 2.184 |
  | count 6-gram | none | 2.077 |
  | neural bigram | 4,225 | 2.471 ± 0.012 |
  | nano GPT tiny | 23,233 | 2.404 ± 0.030 |
  | nano GPT small | 112,193 | 2.406 ± 0.026 |
  | nano GPT | 816,705 | 2.418 ± 0.006 |

  GPT minus count 2-gram: −0.026, interval −0.094 to +0.039 (includes zero).
- **Verdict.** Negative. The GPT cannot be told apart from a count bigram and is well behind a count
  3-gram. The apparent win of the first comparison came from its protocol.
- **Reproduce.** `research.llm_lab.eval.baseline_study` (about 5 minutes).
  Details: [guide 02, section 8](../02_attention_and_gpt.md).

### E04. How much context does the memorising GPT use?

- **Question.** Is the step-2,000 GPT of E02 broken everywhere, or only when it uses long contexts?
- **Result.** Given one character of context it scores 2.30, better than the count bigram's 2.44. Given its
  full 64 characters it scores 5.04.
- **Verdict.** Finding. Its short-range statistics are sound; the damage comes from memorised long
  continuations. Details: [guide 02, section 8](../02_attention_and_gpt.md).

### E05. CPU against GPU for small models

- **Result.** The 4,225-parameter bigram trains 2.6 times faster on the CPU than on the Apple GPU. The
  816,705-parameter GPT trains 2.0 to 2.6 times faster on the GPU (59 to 76 steps per second against 29),
  and a 112,193-parameter variant 1.1 to 1.9 times faster. GPU timings vary by 20 to 30% between runs on
  this fanless machine. In a matrix-multiplication benchmark, MLX reached 5.4 TFLOP/s against 2.9 for
  PyTorch on the same GPU.
- **Verdict.** Finding. Below roughly 100,000 parameters the CPU is the right device here.

---

## Phase 3: the scaling study

All entries use the pretraining dataset built from annual reports (10-K filings). Scores are bits per byte
on **validation**: 59 companies that were never trained on, in a later year. The baseline is a Kneser-Ney
n-gram whose order and discount are chosen on development data. Models: **nano** (4 blocks, width 128,
context 64 tokens; 1.85 M parameters with BPE tokens) and **small** (6 blocks, width 256, context 256;
6.90 M parameters with BPE). Full tables: [guide 03, section 8](../03_financial_data_platform.md).

### E06. Scaling study, 100 KB to 10 MB

- **Question.** Phase 2 ended with a count model beating the GPT. Does that change with real amounts of
  text, and what decides it: the amount of text, the tokenizer or the model size?
- **Design.** Training text of 100 KB, 1 MB and 10 MB; byte tokens and BPE tokens (4,096 entries); nano
  for 8,000 steps and small for 3,000 steps.
- **Result.**

  | Training text | Kneser-Ney, bytes | Kneser-Ney, BPE | GPT nano, bytes | GPT small, bytes | GPT nano, BPE | GPT small, BPE |
  |---|---|---|---|---|---|---|
  | 100 KB | 1.977 | **1.961** | 2.220 | 2.366 | 2.531 | 2.193 |
  | 1 MB | 1.492 | **1.488** | 1.593 † | 1.535 † | 1.549 | 1.547 |
  | 10 MB | 1.215 | 1.162 | 1.542 † | 1.431 † | 1.132 † | **1.095** † |

  † stopped by the step limit while still improving: the figure is a bound for that configuration.

  Best GPT minus the best n-gram, paired: 100 KB +0.232 (+0.222 to +0.242); 1 MB +0.048 (+0.036 to +0.060);
  10 MB, small with BPE −0.068 (−0.077 to −0.058); 10 MB, nano with BPE −0.030 (−0.041 to −0.019);
  10 MB, small with bytes +0.269 (+0.252 to +0.286).
- **Verdict.** Negative at 100 KB and 1 MB: the count model wins. Positive at 10 MB with BPE tokens: the
  first time in this project that a transformer beats a count model on unseen text. Negative for byte
  tokens at every size under these training limits.
- **Reproduce.** `research.llm_lab.training.scaling_study --all` (resumable, about 1.5 hours), then
  `--summary`. Settings: `configs/scaling_study.json`.

### E07. A second seed

- **Question.** The 10 MB result of E06 rests on one training run. Does it survive another seed?
- **Result.** Nano with BPE on 10 MB: 1.132 with seed 1337 and 1.131 with seed 2024. GPT minus n-gram:
  −0.030 and −0.031.
- **Verdict.** Finding. The gap to the n-gram is about thirty times the difference between seeds. Only
  this one configuration has been repeated. Settings: `configs/scaling_study_seed2.json`.

### E08. Three times the training steps

- **Question.** Every 10 MB run in E06 was cut off while improving. What does more training buy?
- **Result.** Nano with BPE on 10 MB for 24,000 steps (10.6 minutes): 1.055, against 1.132 after 8,000
  steps (paired difference −0.076). Against the n-gram's 1.162: −0.107 (−0.117 to −0.096). It is also 0.039
  better than the small model's 1.095 from E06, which took longer to train.
- **Verdict.** Positive. Training time was the limit in E06. The run was again stopped while improving.

### E09. Ten times the text at equal training time

- **Question.** Does 100 MB of text help when the training time stays at about eleven minutes?
- **Result.**

  | Model | Training text | Train | Validation | 95% interval |
  |---|---|---|---|---|
  | Kneser-Ney, order 8 | 10 MB | 0.217 | 1.162 | 1.116 to 1.210 |
  | GPT nano, 24,000 steps | 10 MB | 0.843 | 1.055 | 1.006 to 1.107 |
  | Kneser-Ney, order 8 | 100 MB | 0.218 | **0.954** | 0.906 to 0.997 |
  | GPT nano, 24,000 steps | 100 MB | 0.925 | 1.001 | 0.955 to 1.050 |

  On 100 MB, GPT minus n-gram: +0.047 (+0.026 to +0.071). Ten times the text improved the GPT by 0.054 and
  the n-gram by 0.208.
- **Verdict.** Negative. With ten times the text and the same minutes of training, the count model is ahead
  again. In 24,000 steps the GPT passes over the 100 MB about twice; the n-gram reads all of it in two
  minutes.
- **Reproduce.** `research.llm_lab.training.scaling_study --config research/llm_lab/configs/scaling_study_100mb.json --all`.

### E10. A larger model on 100 MB

- **Question.** Does the small model (6.90 M parameters) use 100 MB better than the nano model?
- **Result.** Small, 3,000 steps, 22.4 minutes: 1.057 (1.011 to 1.106). That is 0.056 worse than nano's
  1.001 on the same text for twice the training time, and no better than the nano model of E08, which saw
  only 10 MB (difference +0.002, interval −0.003 to +0.007). The extra text did help the small model
  itself: it is 0.038 better than its own 10 MB run.
- **Verdict.** Negative. At this training time the larger model does not pay for its cost.
  Settings: `configs/scaling_study_100mb_small.json`.

### E11. Where each model wins: new text against repeated text

- **Question.** Annual reports repeat one another. Does one average over the validation text hide opposite
  results?
- **Design.** Each validation chunk is assigned to a group by the share of its 50-byte windows that also
  occur in the 100 MB of training text. The thresholds, 5% and 50%, were fixed before any model was scored.
- **Result** (models trained on 100 MB):

  | Windows also in the training text | Share of validation | Kneser-Ney | GPT nano | GPT minus n-gram | 95% interval |
  |---|---|---|---|---|---|
  | under 5%: new text | 41.6% | 1.243 | **1.207** | −0.036 | −0.051 to −0.018 |
  | 5% to 50%: partly repeated | 51.1% | **0.803** | 0.887 | +0.084 | +0.064 to +0.103 |
  | 50% or more: mostly repeated | 7.3% | **0.361** | 0.628 | +0.267 | +0.181 to +0.362 |

  With both models trained on 10 MB the GPT leads on new text by 0.143 and on partly repeated text by 0.100.
- **Verdict.** Mixed. The transformer is ahead on text that does not repeat the training set, at both
  sizes. The count model wins overall because it stores repeated wording, which a 7 MB model cannot do for
  100 MB of text.
- **Reproduce.** `research.llm_lab.training.scaling_study --config research/llm_lab/configs/scaling_study_100mb.json --repetition bpe4096:100000000`.

### E12. A baseline capped by a wrong estimate

- **What happened.** For the 100 MB runs the n-gram's order was first capped at 6, because its memory need
  at order 8 had been estimated at about 10 GB, too much for a 16 GB machine.
- **Correction.** Measured afterwards, order 8 peaks at 5.5 GB and runs in about two minutes. It scores
  0.954 against 0.962 for order 6. The cap had understated the baseline by 0.008.
- **Consequence.** Every 100 MB comparison in this register uses order 8. The order-6 files are kept under
  their own configuration (`configs/scaling_study_100mb_order6.json`). The lesson is recorded in the guide:
  fit a smaller case, measure it, and scale from the measurement.

---

## Other recorded findings

### E13. A price forecast with no information

- **Question.** A paper we studied reports "92.6% prediction accuracy" for a price forecast without
  defining the term. What does a forecast with no information score on a price-level accuracy?
- **Design.** 2,500 days of 50 simulated stocks with independent daily moves of about 1.2%, so the prices
  are unpredictable by construction. "Accuracy" is 100% minus the mean absolute percentage error.
- **Result.** The rule "the price stays the same" scores 99.0% one day ahead, 97.9% five days ahead and
  92.6% sixty days ahead. Rules that take a side are right about direction 49.6% to 49.9% of the time, with
  a rank IC of −0.002.
- **Verdict.** Finding. A price-level accuracy has to be compared with the last-price figure on the same
  data before it means anything. This says nothing about what the paper measured; its metric is undefined.
- **Reproduce.** `tests/test_quant.py::test_a_price_forecast_can_look_accurate_and_know_nothing` runs a
  smaller version. Details: [PAPER_ANALYSIS.md](PAPER_ANALYSIS.md).

### E14. Licence review of 34 data sources

- **Result.** 12 approved (9 in use), 12 rejected, 4 waiting for an account or a purchase, 2 limited to
  non-commercial research and not used, 4 method references. FRED's terms prohibit machine-learning use.
  No news, tweet or transcript dataset we reviewed can be used. No free price source can be used without
  an account or a purchase.
- **Verdict.** Finding. Licences, not engineering, decide what data the project has: there are no prices
  and no news today. Register: [`data/sources.json`](../../data/sources.json).

### E15. Official dataset splits share companies

- **Result.** 99 of the 100 companies in FinQA's official test file also appear in its training file.
- **Verdict.** Finding. A model can score well on such a split by remembering a company's report. Our
  instruction and reward datasets are split by company and time instead, and their test parts are sealed.

---

## Phase 3.5: evaluation

QuantMind Bench 0.1 is described in [docs/evaluation/](../evaluation/). Its scenarios use companies of the dev
bucket only, and its keys are public, so these are development results, not held-out ones.

### E16. QuantMind Bench 0.1: the saved checkpoints on 28 financial scenarios

- **Question.** Can any saved checkpoint of the lab answer a financial question from data it is given? That
  means the right figure, for the right period, citing the rows it used.
- **Baseline.** Four shortcut solvers. Silence passes 0 of 28, always refusing 3, the first number in the rows
  1, and the newest row 0.
- **Design.**
  - 28 scenarios in 14 categories, on SEC filings and BLS consumer prices.
  - Each model generates 160 characters greedily after the prompt.
  - The verifier checks answer, evidence, calculation and format.
  - Second mode: multiple choice by mean log-probability per character. Every option list includes "cannot be
    determined".
- **Result.**
  - All five checkpoints pass 0 of 28 (95% interval 0% to 12%), with a mean score of 0.000. Each writes one
    identical text for all 28 scenarios.
  - Multiple choice, against a chance rate of 28%:

    | Checkpoint | Right, of 28 | Reading |
    |---|---|---|
    | char_bigram | 2 | below guessing |
    | nano_gpt:best | 5 | compatible with guessing |
    | nano_gpt:last | 2 | below guessing |
    | nano_gpt_small:best | 3 | below guessing |
    | nano_gpt_small:last | 3 | below guessing |

  - An earlier option list put the refusal only where it was right, and the rates then reached 9 to 11 of 28.
    It was fixed before these numbers were taken.
- **Verdict.** Negative: no financial ability shown. The models read at most the last 64 characters of
  prompts of 1,084 to 2,082 characters, and all 28 prompts end with the same 64 characters. The result
  shows that these models cannot take the test; it says nothing about reasoning.
- **Reproduce.** `research.llm_lab.bench report`. Details:
  [PHASE_3_5_ROADMAP.md](../evaluation/PHASE_3_5_ROADMAP.md).

### E17. Does the verifier catch planted errors?

- **Question.** Does the verifier reject wrong answers and accept right answers written another way?
- **Design.**
  - **Damage that must fail, with a stated reason** (317 cases): 19 kinds applied to every reference output
    they fit:
    - wrong numbers, scale, sign and unit family;
    - a swapped period, and future information;
    - fabricated, missing, irrelevant, future and superseded evidence;
    - broken calculations, wrong refusals, and no answer.
  - **Harmless rewrites that must pass** (118 cases): 6 kinds.
- **Result.** 435 of 435 judged correctly, all with the expected reason. During development it found one
  hole: a tolerance of 0.5 on counts accepted 1.37 for the answer 1. Counts are now exact.
- **Verdict.** Finding. The evaluation was shown to work before any model could use it.
- **Reproduce.** `research.llm_lab.bench check`. Details:
  [TESTING_STRATEGY.md](../evaluation/TESTING_STRATEGY.md).

### E18. Benchmark companies in the instruction training data

- **Question.** Can a company that the company split keeps out of training still appear in the training data?
- **Result.** Yes.
  - The instruction and reward-task datasets are split by a hash of the ticker. The company split uses a
    hash of the SEC number.
  - Of the 66 dev-bucket companies with statement figures, 11 have rows in those training files. Two of them
    were in the first draft of the benchmark: AMAT with 119 rows, and SPGI with 8.
  - 3 more companies have a ticker in that dataset's sealed test bucket.
- **Verdict.** Finding, fixed. The benchmark excludes all 14 companies, and 7 scenarios were rebuilt. As in
  E15, a split protects only along its own key.

### E19. Benchmark prompts in BPE tokens

- **Question.** How long a context does a model need to read a whole benchmark prompt?
- **Result.** With the lab's 4,096-entry BPE tokenizer:
  - prompts are 415 to 1,144 tokens long;
  - the longest prompt with its answer is 1,163 tokens;
  - the tokenizer reads these prompts at 1.97 bytes per token, because tables of figures, dates and row ids
    split into short tokens.
- **Verdict.** Finding. The 256-token context planned for Phase 4 holds less than a quarter of the longest
  prompt. Either the context or the prompt format has to change before a model is scored in answer mode.

---

## What has been built and counted

These are inventory figures, not experiments. They are printed by `research.llm_lab.data.inventory`.

| Item | Count |
|---|---|
| Downloads | 4.08 GB in 31 files from 9 approved sources |
| Reference tables | 664 companies, 129,124 filings, 123,432 dated events, 2,230,035 statement figures, 36,257 macro observations |
| Pretraining text | 369.6 MB training, with development, two validation and one sealed test split |
| Instruction records | 24,312 training, 3,106 development, 3,375 sealed test |
| Reward tasks | 4,731 training, 2,153 development, 2,409 sealed test |
| Factor panel | 388,488 values over 131 month-end dates |
| Knowledge graph | 1,793 nodes, 124,761 edges |
| Benchmark scenarios | 28 in 14 categories (QuantMind Bench 0.1) |
| Automated tests | 475 |

## Not yet run

No experiment exists yet for: any forecast on real prices, any trading simulation, fine-tuning of a
pretrained model, reinforcement learning, a score on a sealed test split, or a score on a held-out
benchmark.
