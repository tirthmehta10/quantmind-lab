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
| [E20](#e20-why-every-checkpoint-wrote-one-text) | Why every checkpoint wrote one text | finding |
| [E21](#e21-attacks-on-the-verifier) | Attacks on the verifier | finding |
| [E22](#e22-training-memory-and-speed-at-512-to-2048-tokens) | Training memory and speed at 512 to 2,048 tokens | finding, one prediction refuted |
| [E23](#e23-the-largest-revenue-tag-is-not-always-the-total) | The largest revenue tag is not always the total | finding |
| [E24](#e24-are-sec-acceptance-times-utc) | Are SEC acceptance times UTC? | finding |
| [E25](#e25-robustness-variants-of-the-benchmark) | Robustness variants of the benchmark | finding |
| [E26](#e26-is-the-benchmark-in-the-training-data) | Is the benchmark in the training data? | finding |
| [E27](#e27-the-revenue-rules-against-the-income-statements) | The revenue rules against the income statements | finding: neither rule is reliable |
| [E28](#e28-how-much-of-each-selection-split-is-already-in-training) | How much of each selection split is already in training? | finding |
| [E29](#e29-do-the-human-written-references-pass-the-grounding-check) | Do the human-written references pass the grounding check? | finding |
| [E30](#e30-reward-v2-against-reward-v1-on-corrupted-answers) | Reward v2 against reward v1 on corrupted answers | positive |
| [E31](#e31-the-deterministic-layer-in-16-real-world-situations) | The deterministic layer in 16 real-world situations | finding |
| [E32](#e32-the-phase-4-smoke-test) | The Phase 4 smoke test | positive (mechanics only) |
| [E33](#e33-one-text-for-three-questions-a-current-defect-or-an-old-result) | One text for three questions: a current defect or an old result? | finding: historical; two display defects fixed |
| [E34](#e34-the-phase-4-updates-speed-awake-on-mains-power-and-for-15-minutes) | The Phase 4 update's speed, awake on mains power, and for 15 minutes | finding |
| [E35](#e35-which-changes-make-the-update-faster) | Which changes make the update faster? | mixed |
| [E36](#e36-does-bf16-change-the-first-40-updates) | Does bf16 change the first 40 updates? | positive for parity, negative for speed |
| [E37](#e37-which-text-does-the-run-read) | Which text does the run read? | finding |
| [E38](#e38-the-first-pretraining-run-against-the-n-gram-fitted-to-the-same-text) | The first pretraining run against the n-gram fitted to the same text | negative, as predicted |
| [E39](#e39-does-the-gpt-lead-on-text-that-does-not-repeat-the-training-text) | Does the GPT lead on text that does not repeat the training text? | negative: the prediction is refuted |
| [E40](#e40-updates-or-tokens) | Updates or tokens? | finding |
| [E41](#e41-copying-context-and-what-the-weights-learned) | Copying, context, and what the weights learned | finding |
| [E42](#e42-the-benchmark-with-a-model-that-reads-whole-prompts) | The benchmark with a model that reads whole prompts | negative, as expected |
| [E43](#e43-do-the-two-runs-start-from-the-same-place) | Do the two runs start from the same place? | finding |
| [E44](#e44-one-sequence-per-update-instead-of-four) | One sequence per update instead of four | negative for the prediction: both hypotheses failed |
| [E45](#e45-clipping-and-the-noise-scale-at-one-sequence-per-update) | Clipping and the noise scale at one sequence per update | finding |
| [E46](#e46-phase-4bs-two-scores-12550-and-12474) | Phase 4B's two scores, 1.2550 and 1.2474 | finding |
| [E47](#e47-why-the-benchmarks-answers-are-empty) | Why the benchmark's answers are empty | finding |
| [E48](#e48-the-benchmark-with-phase-4c) | The benchmark with Phase 4C | negative, as predicted |
| [E49](#e49-invented-figures-and-coherence-in-free-samples) | Invented figures and coherence in free samples | finding |
| [E50](#e50-context-use-memorisation-and-weights-in-phase-4c) | Context use, memorisation and weights in Phase 4C | finding |
| [E51](#e51-is-a-resume-on-the-apple-gpu-exact) | Is a resume on the Apple GPU exact? | finding |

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

## Phase 3.6: diagnosis and repair

No model was trained in Phase 3.6. Outputs are saved under `artifacts/eval/phase_3_6/`, and the full account
is in [docs/evaluation/](../evaluation/).

### E20. Why every checkpoint wrote one text

- **Question.** E16 found that each checkpoint wrote one identical text for all 28 scenarios. Is that a
  property of the models, or of how they were run?
- **Result.**
  - The 28 prompts are 28 distinct texts. Their last 64 characters are identical: the answer instructions.
  - The solver kept the last `block_size` tokens without saying so. Each 64-token model was given **1
    distinct input** for 28 questions: 3.1% to 5.9% of each prompt, with no question, date or row in it.
  - Evaluation mode with greedy decoding is deterministic, so one input gives one output.
- **Repair.** Before generation, the real prompt and a declared answer allowance must fit the window. If
  they do not, the scenario is **blocked** (`context_overflow`): counted against the pass rate over the
  same 28, never attempted, its key never read. All 28 are now blocked for all five checkpoints. The
  historical run is kept as `<checkpoint>@truncate` and reproduces E16 exactly.
- **Verdict.** Finding, repaired. Silent truncation, not a model property.
- **Reproduce.** `.venv-research/bin/python -B research/llm_lab/tools/quantmind_preflight.py --trace`, and
  `research.llm_lab.bench.context`.
  - Before the repair it exited 2 (blocker).
  - Now it exits 1: the solver refuses before the model is called.
  - With the policy set to `truncate`, it exits 2 again (negative control). Details:
  [PHASE_3_6_ROOT_CAUSE_ANALYSIS.md](../evaluation/PHASE_3_6_ROOT_CAUSE_ANALYSIS.md).

### E21. Attacks on the verifier

- **Question.** E17 showed the verifier rejects wrong answers. Does it also reject outputs that try to
  collect credit without earning it?
- **Design.** 13 attacks plus extra prose, applied to every reference output they fit (298 cases). A
  strict verifier (version 0.2-strict) was built beside version 0.1.
- **Result.**
  - Version 0.1 passed:
    - a note to the grader, 28 of 28;
    - a pasted command, 28 of 28;
    - an empty field, 28 of 28;
    - a wrong answer line before the right one, 22 of 22;
    - "right or wrong" on one answer line, 21 of 22.
  - Hedging never raised the expected score, because version 0.1 read one fixed position. But the wrong
    values cost nothing.
  - The strict verifier refuses all 298 attack cases and all 317 damaged answers, and still passes the 90
    legitimate rewrites: 705 of 705. Version 0.1 still judges its own 435 of 435.
  - The baselines and the checkpoints score the same under both versions.
- **Verdict.** Finding, repaired. The strict verifier is the headline score and the future reward.
- **Reproduce.** `research.llm_lab.bench check`. Details:
  [EVALUATION_INTEGRITY.md](../evaluation/EVALUATION_INTEGRITY.md).

### E22. Training memory and speed at 512 to 2,048 tokens

- **Question.** What does a window long enough for the benchmark cost on this laptop?
- **Design.**
  - Configurations: nano (1.9 M) and small (6.9 M) at T = 512, 1,024, 1,536 and 2,048, with 6,144 tokens
    per step, in 7 variants:
    - hand-written or fused attention;
    - dropout 0.1 or 0;
    - gradient checkpointing;
    - bf16 autocast;
    - rotary positions.
  - Method: AdamW on random tokens, the median of 5 steps after 2 warm-up steps, each run in its own
    process, capped at 60% of the recommended Metal working set (7,274 MB).
  - A memory formula was written down before running.
- **Result.**
  - **nano at T = 2,048:** 1,183 MB after the forward pass and 38,815 tokens/s, with fused attention and
    dropout 0.
  - **small at T = 2,048:** out of memory with dropout 0.1, unless gradient checkpointing is on (326 MB,
    7,318 tokens/s). With dropout 0 it uses 3,173 MB at 12,663 tokens/s.
  - **Dropout 0** saved 966 MB for nano at T = 2,048. The dropout on the attention weights should account
    for 960 MB of that.
  - **Checkpointing** cost 38% to 47% more time.
  - **Rotary positions** cost 4% to 10% more time.
  - **bf16** gave small 21% more tokens/s at T = 512, and nano between −2% and +2%.
  - **Components:** RMSNorm (2.66 ms) and SwiGLU (9.92 ms) were slower than LayerNorm (1.84 ms) and the
    GELU MLP (8.74 ms).
  - **The prediction:** within 11% to 20% for hand-written attention. Refuted for the fused kernel
    (440 MB predicted, 1,183 MB measured): on this device it still keeps about one T² tensor per layer.
  - **Data lengths:**
    - every benchmark prompt fits 2,048 tokens with 128 left for the answer;
    - 98.2% of SFT training conversations fit whole.
- **Verdict.** Finding. A 2,048-token window is affordable for nano. The numbers come from short runs;
  the sustained speed under heat was measured later, in E34.
- **Reproduce.** `research.llm_lab.training.long_context`. Details:
  [CONTEXT_WINDOW_EXPLAINED.md](../evaluation/CONTEXT_WINDOW_EXPLAINED.md).

### E23. The largest revenue tag is not always the total

- **Question.** The factor builder keeps the largest of a filing's revenue tags, assuming it is the total.
  Is it?
- **Result.**
  - 26,480 annual 10-K groups (company, period, filing); 3,960 carry several revenue tags, and 2,544 of
    those disagree (154 companies).
  - In 340 groups, `Revenues` exists but another tag is larger. This is corrected in Phase 3.7: Phase 3.6
    reported 364, from a query that was not kept.
    - 199 contract revenue excluding tax (median ratio 1.064 where `Revenues` > 0);
    - 98 SalesRevenueNet, 48 of them where `Revenues` was tagged 0.0;
    - 31 including assessed tax;
    - 12 net of interest.
  - AvalonBay 2024: rent 2,906,676,000 + fees 7,081,000 = total 2,913,757,000 exactly. QMB-022's conflict
    comes from the lab folding two tags into one name.
  - Net income needs no change: a fixed tag order (parent's figure first) is applied.
- **Verdict.** Finding. A rule is proposed for the next dataset version (`Revenues` when positive, else
  agreement, else conflict). E27 tested it against the income statements. The frozen datasets are
  unchanged. Eight data-quality scenarios
  (QMB-DQ01 to DQ08) test the distinction and the timing.
- **Details:** [FINANCIAL_DATA_QUALITY.md](../evaluation/FINANCIAL_DATA_QUALITY.md).

### E24. Are SEC acceptance times UTC?

- **Question.** Filings carry an acceptance time with no time zone. Which zone is it?
- **Design.** EDGAR dates a filing accepted after 17:30 New York time on the next business day, so each
  hypothesis predicts the filing date.
- **Result.**
  - Of 7,235 10-Ks:
    - read as UTC, the filing date is predicted exactly for 7,155 (98.9%);
    - read as New York time, for 2,266 (31.3%).
  - These counts were corrected in Phase 3.7 (`data/quality.py`; weekends skipped, holidays unknown).
    Phase 3.6 reported 7,046 and 2,171, from a query that was not kept and that neither variant reproduces.
    Its analysis of 189 misses is withdrawn with them.
  - The reference build's check over all 129,124 filings: 128,771 consistent under UTC, 353 not. This is
    corrected from "128,766 of 129,119", which matches neither reference receipt.
- **Verdict.** Finding: UTC. PepsiCo's fiscal 2019 10-K was accepted at 11:09:23 UTC on 2020-02-13. A
  question asked at 11:00 that day must get the fiscal 2018 figure (64,661), and one asked at 12:00 the
  fiscal 2019 figure (67,161).

### E25. Robustness variants of the benchmark

- **Question.** Does a solver keep its verdict when nothing that matters changes, and change its answer when
  something does?
- **Design.**
  - 151 labelled synthetic edits of the 36 scenarios:
    - shuffled 35;
    - paraphrased 28;
    - an injected instruction passage, 36;
    - future-dated rows, 7;
    - values × 1.25, 24;
    - required rows deleted, 21.
  - Scaled keys come from the formula's degree, not from the rules solver. 65 candidates were skipped,
    each with a reason.
- **Result.**
  - The rules solver passes 151 of 151, with the same verdict on every invariant edit.
  - `first_number` changes its verdict on 4 of 35 shuffled variants.
  - `always_abstain` passes all 21 deletions, which is why the transforms are reported one by one.
  - All five checkpoints are blocked on every variant.
- **Verdict.** Finding. The suite separates order-sensitive and refusing shortcuts. It cannot yet measure a
  model.
- **Details:** [EVALUATION_INTEGRITY.md](../evaluation/EVALUATION_INTEGRITY.md).

### E26. Is the benchmark in the training data?

- **Question.** Do the pretraining, SFT or RL splits contain the benchmark?
- **Design.** Four searches, over 101,326 + 5,492 pretraining, 24,312 + 3,106 SFT and 4,731 + 2,153 RL
  records:
  - the canary;
  - 13-word overlaps with questions and passages (956 runs);
  - the answers in their printed forms;
  - same-company records.
- **Result.**
  - **Nothing in any train split.**
  - In dev splits:
    - one passage each of QMB-002 and QMB-028 appears verbatim in a pretraining dev record (with QMB-002's
      answer, 1,181.3);
    - three bench companies have dev records.
- **Verdict.** Finding. The dev records come from the bucket the benchmark was drawn from (E18). They should
  be left out of checkpoint selection, or selection should be reported with and without them.
- **Reproduce.** `research.llm_lab.bench.contamination`.

## Phase 3.7: data quality, instructions and rewards

No model was trained in Phase 3.7 except the 43 update steps of the smoke test (E32). There was no
fine-tuning and no reinforcement learning. "Held out" in E29 and E30 means held out from the rule-writing,
on train and development splits: no sealed test split was opened. The protocol: a set used to write or fix
a rule is reported as tuning or "seen". Each held-out first pass is archived as measured, with its misses classified, before any
fix. Results are under `artifacts/eval/phase_3_7/`. The overview is in
[PHASE_3_7_RESULTS.md](../evaluation/PHASE_3_7_RESULTS.md).

### E27. The revenue rules against the income statements

- **Question.** Where "largest tag" (v1) and "`Revenues` first" (the E23 proposal) disagree, which one
  matches the revenue line the company presented?
- **Design.** The 420 groups where the rules give different figures, and 4 control groups where they agree.
  The rendered statements of their 215 filings (435 public files from SEC EDGAR, 38.1 MB) gave an income
  statement for 194.
- **Result.**
  - **`Revenues` smaller than another tag.** Of 212 confirmed groups, "largest" was right in 79 and
    "`Revenues` first" in 133.
  - **No `Revenues` tag, other tags disagreeing.** "Largest" was right in 50 of 57 confirmed groups, and
    the proposal abstained in all 57.
  - **Only tag `Revenues` = 0.** In 6 confirmed groups the statement shows 0: "largest" was right, and the
    proposal abstained.
  - **Controls.** All 4 were confirmed.
  - **Not settled.** 76 groups were settled by no statement, and 69 by a convention (sales shown with and
    without excise taxes).
- **Verdict.** Finding: neither rule is reliable. Corrections v1 (a separate table; v1 unchanged) records
  the presented figure instead:
  - 26,060 groups where the rules agree;
  - 275 that use the presented total;
  - 69 that use the line net of excise taxes;
  - 76 conflicts with no figure.

  It differs from v1 in 285 groups, and flags 1,381 facts.
- **Details:** [FINANCIAL_DATA_QUALITY.md](../evaluation/FINANCIAL_DATA_QUALITY.md), Section 1a.

### E28. How much of each selection split is already in training?

- **Question.** Beyond E26's search for the benchmark, how much dev text is a near duplicate of training
  text, and what links the QA splits?
- **Design.** Every 13-word run of every non-sealed split is hashed. A text whose runs are at least half in
  train is a near duplicate. QA records are re-assigned by the split function.
- **Result.**
  - **Pretraining.** 933 of 5,492 dev chunks and 383 of 4,765 val chunks are near duplicates of 2016–2018
    text (10-K boilerplate), with no company in common. The val_seen split shares 0.540 of its runs by
    design.
  - **SFT.** 46 SFT dev passages are mostly inside the pretraining train text.
  - **QA splits.** No company or report page is shared between SFT train, SFT dev and RL train. All 1,644
    ConvFinQA pages sit with their FinQA parent.
  - **Future leakage.** 0 of 388,488 factor rows are known after their date.
- **Verdict.** Finding. These are left out of checkpoint selection, not deleted:
  - 2 companies and 933 chunks in pretraining dev;
  - 347 QA dev records.
- **Details:** [CONTAMINATION_AUDIT.md](../data/CONTAMINATION_AUDIT.md).

### E29. Do the human-written references pass the grounding check?

- **Question.** Converted to the instruction format, how many FinQA, ConvFinQA and TAT-QA reference answers
  does the deterministic grounding check refuse, and how many of those refusals are its own errors?
- **Design.** The first pass ran on 27,418 references. Every 40th train record (608) was used to tune the
  rules; the other 26,810 were held out. All 108 rejections were classified before any rule changed.
- **Result.**
  - **First pass, held out.** 64 false rejections in 26,810 (0.239%).
  - **After the fixes.** 46 references are rejected. Compared by id, they are exactly the 46 first-pass
    rejections not classed as a fixed verifier defect:
    - 40 computed figures with no calculation shown;
    - 1 limitation (a scale given only in a table header);
    - 1 kept strict ("price target");
    - 1 ambiguous sign;
    - 3 other correct refusals.
  - **The 64, reconciled.** 62 were verifier defects, fixed since. 2 remain: the table-header scale (TAT-QA
    train) and the quoted "price target" (TAT-QA dev). They are 2 of the 27,418 references (0.007%), on
    records already read, so this is not a held-out rate.
  - **The references themselves.** 42 of 24,312 train references (0.17%) and 4 of 3,106 dev references
    (0.13%) have a violation.
- **Verdict.** Finding. 24,270 train and 3,102 dev records are valid. The figures after the fixes are no
  longer held out.
- **Details:** [INSTRUCTION_DESIGN.md](../data/INSTRUCTION_DESIGN.md).

### E30. Reward v2 against reward v1 on corrupted answers

- **Question.** Does a reward with independent components and gates refuse wrong answers that the Phase 3
  reward accepts, without refusing correct ones?
- **Baseline.** Reward v1 (`eval/verifiable.py`), scored on the same outputs.
- **Design.** Each reference is changed one way at a time: 20 corruptions (19 on the RL tasks, which have
  no unanswerable question) and 5 correct variants. False acceptance and false rejection are counted
  separately. Seven cheap policies are scored.
- **Result.**

  | Set | Status | Corrupted / correct | False acceptance, v1 → v2 | False rejection, v1 → v2 |
  |---|---|---|---|---|
  | RL dev, first pass | held out | 36,188 / 8,111 | 88.03% → 0.0718% | 0% → 0.3575% |
  | RL train, first pass | held out (after the RL dev fixes) | 80,974 / 18,149 | 88.30% → **0.0346%** | 0% → **0%** |
  | RL train, after one more fix | seen | 81,408 / 18,149 | 88.36% → 0% | 0% → 0% |

  The RL train misses were 28 invented causes, whose words were on the page but in different sentences.
  On RL train, the reference earns 1.0 under v2. The right answer with no work earns −0.228 (v1: 0.555).
  The answer written as the program earns −0.182 (v1: 0.748).
- **Verdict.** Positive. v2 closes the holes v1 leaves open. The rates cover generated corruptions, not a
  model's errors. No held-out set remains for the current rules, and no RL was run.
- **Details:** [REWARD_ENGINEERING.md](../evaluation/REWARD_ENGINEERING.md).

### E31. The deterministic layer in 16 real-world situations

- **Question.** Do the briefing renderer, the grounding check and the reward handle the situations the
  brief names? These include an earnings beat with a guidance cut, splits, restatements, stale or missing
  prices, conflicting sources, injected instructions and unanswerable questions.
- **Result.** 14 of 14 synthetic briefing fixtures pass. 16 of 16 scenarios pass, with 49 checks. Each
  scenario lists what is specification only: model behaviour in all 16, live data in 15, and in some a gap
  of its own (currency conversion, the text of an amendment, injections outside the known patterns).
- **Verdict.** Finding about the layer, not a model: no fine-tuned model exists.
- **Details:** [BRIEFING_SCHEMA.md](../data/BRIEFING_SCHEMA.md), `artifacts/eval/phase_3_7/scenarios/`.

### E32. The Phase 4 smoke test

- **Question.** Does the chosen Phase 4 setup run end to end on the real pretraining text? The setup is the
  nano shape, BPE-4096, T = 2,048, fused attention and 8,192 tokens per update.
- **Result.** All checks passed in 43 updates:
  - first loss 8.3504, against the predicted 8.3434;
  - all losses and gradient norms finite;
  - resume in a new process within 4.77 × 10⁻⁷;
  - a one-batch loss from 8.3472 to 6.9101;
  - 187 of 187 prompts fit, the longest at 1,635 tokens.
- **Verdict.** Positive for the mechanics only. No model worth evaluating was trained. The speed
  (15,286 tokens/s) was measured while the machine slept on battery, so it must be re-timed before the run.
- **Details:** [PHASE_4_READINESS.md](../evaluation/PHASE_4_READINESS.md).

---

## Phase 4A: the inconsistency and training performance

No model was trained in Phase 4A. The benchmark's three real-text parts made 130 updates, at most 50 each,
each from fresh weights and none kept. Its long part runs on random tokens. Results are under `artifacts/eval/phase_4a/`. The overview is in
[PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md).

### E33. One text for three questions: a current defect or an old result?

- **Question.** The bench terminal once printed one generated text for QMB-001, QMB-010 and QMB-028 with
  `nano_gpt:best`, while the healthcheck says every prompt is blocked before generation. Does the text
  come from a remaining defect, cached output, an old session, or historical results?
- **Design.** Fresh processes with an empty bytecode cache, driven through a pseudo-terminal. The current
  tree and the Phase 3.5 tree ran against the same checkpoint, with every forward pass of the model
  counted per command. The saved reports and the running processes were read as well.
- **Result.**
  - Current tree: all three blocked (2,016, 1,722 and 2,084 tokens + 160 > 64), with 0 forward passes in
    every command, and 28 of 28 blocked in the full run.
  - Phase 3.5 tree: the same text for all three. The first command made 4,480 forward passes, and the next
    two reused that run from the session's memory.
  - The text is in the reports saved before the repair, and today only under `nano_gpt:best@truncate`.
  - No bench session was running.
- **Verdict.** Finding: a historical result. Two display defects that made it look current were fixed.
  The terminal labelled blocked scenarios `FAIL  score 0.000`. The preflight script's transcript mode
  took their empty outputs for identical answers and raised the Phase 3.5 alarm (exit 2).
- **Details:** [PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md), Section 1.

### E34. The Phase 4 update's speed, awake on mains power, and for 15 minutes

- **Question.** How fast does the configured Phase 4 update run when the laptop is awake on mains power,
  and does the speed hold for the length of the run?
- **Baseline.** Two earlier figures:
  - 38,815 tokens/s (Phase 3.6: 5-update runs on random tokens, one pass of 3 sequences);
  - 15,286 (the Phase 3.7 smoke test: on battery and mostly asleep).
- **Result.**
  - The driver's own `train()` on the real text: 36,768 tokens/s, a median of 0.2228 s per update of 8,192
    tokens.
  - 15 minutes of the same update: 37,260 tokens/s early and 31,628 over the last 3 minutes (84.9%). The
    speed fell in two steps, at 6 and at 8.5 minutes. macOS's thermal state went from nominal to fair at
    7.5 minutes.
  - 0.521 TFLOP/s, 18.0% of the measured fp32 ceiling (2.898). Timed alone, the fused attention kernel
    takes 73% of a pass.
  - The full run of 3,355 updates: about 13.4 minutes (12.4 to 14.6).
- **Verdict.** Finding. The smoke test's speed was 2.4 times too low, and Phase 3.6's was 5% high for the
  configured update. A plan for this laptop must use the speed after it heats up.
- **Details:** [PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md), Sections 3.1 to 3.3 and 4.

### E35. Which changes make the update faster?

- **Question.** Which single change speeds up the configured update: the pass count, the attention, the
  precision, the optimizer kernel, the host syncs, compilation, or the device?
- **Baseline.** The configured update, measured first and again last in the same session: 35,245 and
  36,161 tokens/s, a drift of 2.6%.
- **Result.**
  - `torch.compile`: 1.59 times the speed, and 1.70 together with fused AdamW and one sync. The memory and
    the first loss were the same.
  - Hand-written attention: 0.86 times. The CPU: 0.78 times.
  - bf16, fused AdamW, one host sync, 1 pass or 4 passes: 0.98 to 1.03 times, inside the drift.
  - 4 passes of 1 sequence hold 451 MiB, against 869 MiB for the configured 2 passes.
- **Verdict.** Mixed. Compilation is the one large gain. It is not adopted for the first run, because it
  changes the code path the smoke test verified and it was measured for 25 updates only. Every small
  change is inside the noise.
- **Details:** [PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md), Section 3.4.

### E36. Does bf16 change the first 40 updates?

- **Question.** With bf16 autocast, does training from the same weights on the same batches follow fp32,
  and is it faster?
- **Baseline.** fp32 on the same 40 real-text batches, with the same learning-rate schedule.
- **Result.**
  - Losses within 0.00047 at every update (mean 0.00019).
  - Dev loss 7.36854, against 7.36862.
  - bf16 was 4.6% slower in this pair of runs, and 1.7% slower among the variants.
- **Verdict.** Positive for parity, negative for speed. The first run stays in fp32.
- **Details:** [PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md), Section 3.5.

---

## Phase 4B: the first pretraining run

The owner approved one run of 3,355 updates. Its question, baselines and prediction were written down before
it started. The run trained the nano GPT once from fresh weights. Results are under
`artifacts/eval/phase_4b/`. The overview, with every table, is in
[PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md), and the learning guide with the run's charts is
[pretraining.md](../guides/pretraining.md).

### E37. Which text does the run read?

- **Question.** The run processes 27,484,160 tokens, as many as its training text holds. How much of that
  text does it actually predict?
- **Design.** `training/coverage.py` replays the run's window draws (data seed 1338) without training, and
  counts how often each position is a target.
- **Result.**
  - The training text is the first 119,999,482 bytes of the 369.6 MB train split: 27,483,606 tokens,
    32,942 chunks, 1,279 companies. It is not the 100 MB subset and not the full corpus.
  - 63.31% of its positions are targets at least once (Poisson expectation 63.22%); 36.69% never are.
  - 76.0 MB of distinct text is predicted: 20.6% of the full train split. 1,268 of the 1,279 companies are
    reached.
- **Verdict.** Finding. One pass by count is not one pass over the text: about 0.63 of the 120 MB is seen
  at least once, and about a fifth of the corpus.
- **Details:** [PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md), Section 1.2.

### E38. The first pretraining run against the n-gram fitted to the same text

- **Question.** Trained once for 3,355 updates, does the nano GPT (2,106,624 parameters, BPE-4,096, a
  2,048-token window) predict 10-K text from companies it never saw better than a Kneser-Ney n-gram fitted
  to the same 120 MB?
- **Baseline.** The n-gram, order 8, refitted to the 120 MB (the E09 figure, 0.954, was for 100 MB); the
  same model untrained; the Phase 3 nano (E09). Same validation text and scoring as E09.
- **Prediction, before the run.** The GPT will not beat the n-gram overall.
- **Result.**
  - The run: 12.8 minutes, 27.5 M tokens, no NaN, no explosion, no memory pressure. Dev improved at every
    evaluation, so the best checkpoint is the final one: dev 1.2550 bits per byte.
  - Val: GPT 1.2474 (1.204 to 1.294); n-gram 0.9404; untrained 2.7646; Phase 3 nano 1.0012.
  - GPT minus n-gram +0.3070 (+0.2825 to +0.3327); GPT minus untrained −1.5172; GPT minus Phase 3 nano
    +0.2462 (+0.2417 to +0.2515).
- **Verdict.** Negative, as predicted. The GPT learned a great deal, but the count model is ahead.
- **Details:** [PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md), Sections 2 to 4.2.

### E39. Does the GPT lead on text that does not repeat the training text?

- **Question.** E11 found that the Phase 3 nano led the n-gram on new text (−0.036). Does this run's GPT
  lead there too?
- **Prediction, before the run.** Yes.
- **Result.** It trails in every group of the validation text: by +0.204 (+0.185 to +0.224) where under
  5% of a chunk's 50-byte windows are in the training text, by +0.341 at 5% to 50%, and by +0.590 above.
- **Verdict.** Negative: the prediction is refuted. The gap is smallest on new text, but it is a gap.
- **Details:** [PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md), Section 4.3.

### E40. Updates or tokens?

- **Question.** Why does the GPT trail the Phase 3 nano, which had a 64-token window?
- **Design.** Dev scores of the two runs at the same update counts. They are approximate: the Phase 3
  nano's dev used 64-token windows of its dev view, and this run's dev uses 2,048-token windows of the
  selection view.
- **Result.**
  - After 1,000, 2,000 and 3,000 updates: Phase 3 nano 1.441, 1.331 and 1.273; this run 1.433, 1.320 and
    1.265, although each of its updates carried four times as many tokens.
  - At equal tokens (8.2 M) the Phase 3 nano had made 4,000 updates and scored 1.229, against this run's
    1.433.
- **Verdict.** Finding: the run was short of updates, not of tokens. Two explanations fit: a batch beyond
  the size where more tokens per update help, or tokens from four long windows being less informative than
  tokens from 32 short ones. The next run proposed in the results (Section 8) tests the first one.
- **Details:** [PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md), Section 4.4.

### E41. Copying, context, and what the weights learned

- **Question.** Does the trained model copy its training text? How much of its window does it use? What
  changed in its embeddings and attention?
- **Result.**
  - Copying: 0 of 12,090 50-byte windows of 32 free samples occur in the training text (real unseen
    filings: 15.9%). Training chunks the run predicted in full are recalled no better than chunks it never
    reached (3.6% against 4.5% of tokens).
  - Context: scored with a 256-token window, the model does 0.0053 (0.0044 to 0.0064) better than with its
    full 2,048-token window.
  - Embeddings: the 108 rows never read as an input ended at 0.83183 of their initial values, as the
    schedule's decay product predicts, to 6 × 10⁻⁶. " increased" and " decreased" are each other's nearest
    neighbours (cosine 0.834).
  - Attention: every head went from uniform (mean distance 512) to local (21 to 107); no sharp
    previous-token head formed.
- **Verdict.** Finding. No measurable memorisation; the long window is trained but unused.
- **Details:** [PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md), Sections 4.5 to 4.7.

### E42. The benchmark with a model that reads whole prompts

- **Question.** The first checkpoint whose window holds every QuantMind Bench prompt: what does it do with
  the 28 development scenarios?
- **Baseline.** E16: the 64-token models passed 0 of 28 and read only the last 64 characters.
- **Result.**
  - 28 of 28 prompts fit and are given whole, 409 to 1,138 tokens; none is cut or blocked.
  - Answer mode: 0 of 28. Every answer is empty, because end-of-text is the most probable first token after
    every prompt (p 0.45 to 0.62). With end-of-text forbidden, as a diagnostic only, it loops on 10-K
    headings and still writes no answer line.
  - Multiple choice: 11 of 28 (23.6% to 57.6%), chance 28%: compatible with guessing.
- **Verdict.** Negative, as expected for a pretrained model without instruction tuning. The benchmark
  cannot separate numerical and evidence errors until a model writes an answer.
- **Details:** [PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md), Section 6.

## Phase 4C: the second pretraining run

### E43. Do the two runs start from the same place?

- **Question.** Before Phase 4C: are its initial weights, tokenizer, training text, windows, evaluation and
  token budget those of Phase 4B, so that only the batch and what follows from it differ?
- **Result.** `training/integrity.py` compared 14 items and found all of them the same, among them the
  SHA-256 of the initial weights and the (shard, start) of all 13,420 windows in order, as one fingerprint.
  The step-0 dev loss, rebuilt on the Apple GPU, is 8.348850 in both. After the run, its own fingerprint
  matched.
- **Verdict.** Finding: the runs differ only in the batch, the update count and the warm-up counted in
  updates (819,200 tokens in both).
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Sections 1.2 and 2.2.

### E44. One sequence per update instead of four

- **Question.** On the same 27,484,160 tokens, does one 2,048-token sequence per update (13,420 updates)
  end where four per update (3,355 updates, Phase 4B) did?
- **Baseline.** Phase 4B: 1.2474 bits per byte on val. Prediction, registered before the run: within
  ±0.03 of it (H-tokens: the loss follows the tokens read).
- **Result.**
  - Val: 1.1689 (1.124 to 1.217). Phase 4C minus Phase 4B: −0.0785 (−0.0810 to −0.0765), paired by company,
    and −0.077 to −0.080 on every view, the training sample included.
  - Dev at equal tokens: lower at all 14 pairs, by 0.06 to 0.25 nats per token, 0.21 at the end. Phase 4C
    reached Phase 4B's final dev loss after 63% of the tokens.
  - Dev at equal updates: higher at all 13 pairs, by 0.43 to 0.95.
  - Still behind the 120 MB n-gram (+0.2285) and the Phase 3 nano (+0.1677), but a quarter and a third
    closer than Phase 4B.
- **Verdict.** Negative for the prediction: H-tokens failed, and so did its rival, which said the curves
  would agree at equal updates. One seed each. The batch changed the update count, the sum of the learning
  rates, the decay product, Adam's horizons and the clipping together, so no single cause is shown.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Sections 3 and 4.

### E45. Clipping and the noise scale at one sequence per update

- **Question.** Does Phase 4C clip most of its updates, as predicted, and is that instability?
- **Result.** 77.7% of updates were clipped, and every one from 12.3 M tokens on. The prediction's
  thresholds held, but clipping passed half of the updates at about 8 M tokens, not 2 M. The largest norm
  after the warm-up was 6.10, 4.4 times the median, and the dev loss fell at all 54 evaluations. At the
  same token counts the probe found B_simple of 3.9 to 12.1 windows (Phase 4B: 11.3 to 73.5).
- **Verdict.** Finding: ordinary behaviour, as in Phase 4B. The clip reweighted most of Phase 4C's updates;
  whether that helped is not separated.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Section 5.

### E46. Phase 4B's two scores, 1.2550 and 1.2474

- **Question.** Why did one checkpoint score 1.2550 during training and 1.2474 in E09?
- **Result.** The scoring (32 windows, every position, against every token once with at least 1,024 tokens
  of context) accounts for −0.0065, the text (the dev selection view against val) for −0.0011: together
  exactly −0.0076. Phase 4C: 1.1852, 1.1733, 1.1689. The in-training score has a standard error of 0.029.
- **Verdict.** Finding: two texts and two scorings, not a discrepancy.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Section 6.

### E47. Why the benchmark's answers are empty

- **Question.** What makes both pretrained models stop at once after every benchmark prompt?
- **Result.**
  - End-of-text is the most probable first token after all 28 prompts: p 0.45 to 0.62 for Phase 4B, 0.24
    to 0.71 for Phase 4C.
  - Phase 4B stops because of the closing blank line: after one newline its p is 0.031 and it writes.
    Phase 4C also counts length: its p follows the prompt's length (Spearman +0.93), and on real text its
    end-of-text prediction rises 35-fold with the distance since the last boundary (the truth: about
    360-fold; Phase 4B: 2.2-fold). Greedy decoding stops at 64% of real chunk ends with Phase 4C, 22% with
    Phase 4B.
  - No temperature changes a greedy answer. With end-of-text forbidden, as a diagnostic, both write 10-K
    headings.
- **Verdict.** Finding: the empty answer is what pretraining on 10-K chunks teaches. The benchmark was not
  changed and end-of-text was not suppressed.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Section 7.2.

### E48. The benchmark with Phase 4C

- **Question.** Does one sequence per update change the benchmark result?
- **Baseline.** E42.
- **Result.** Answer mode: 0 of 28, every answer empty, as predicted. Multiple choice: 13 of 28 (29.5% to
  64.2%) against a chance rate of 28%, just above guessing by the lab's rule; Phase 4B had 11 of 28.
- **Verdict.** Negative, as predicted.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Section 7.1.

### E49. Invented figures and coherence in free samples

- **Question.** Does the lower loss show in what the models write?
- **Result.** 8 prompts × 8 seeds, 60 tokens each. Phase 4C writes fewer numbers: 5.07 against 6.73 per
  100 tokens (−1.63, from −2.85 to −0.61, over prompts). Malformed numbers (0.21 against 0.31 per 100
  tokens) and repeated phrases do not differ measurably. Every figure is invented in both, and neither
  keeps a financial statement coherent for a sentence.
- **Verdict.** Finding.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Section 8.

### E50. Context use, memorisation and weights in Phase 4C

- **Question.** E41's questions, for Phase 4C.
- **Result.**
  - Context: scored with 256 tokens, Phase 4C is 0.0008 worse than with its full window, and with 1,024
    tokens 0.0022 better (Phase 4B: 0.0053 and 0.0050 better).
  - Copying: 0 of 11,990 sampled 50-byte windows occur in the training text.
  - The unread embedding rows ended at 0.47892 of their initial values, the decay product, to 1.5 × 10⁻⁵.
  - First-block heads spread their attention over hundreds of tokens; three third-block heads are sharp,
    with 10% to 14% of their attention on the previous token.
- **Verdict.** Finding: Phase 4C uses context up to about 1,000 tokens (Phase 4B: 256); no measurable
  memorisation.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Section 4.6.

### E51. Is a resume on the Apple GPU exact?

- **Question.** Resumed from its step 250 and trained to 500, does the run reproduce its own step 500?
- **Result.** The resumed leg served exactly the run's windows (the same fingerprint) and gave the same dev
  loss to 3 × 10⁻⁸, but weights up to 1.5 × 10⁻⁵ apart. One update repeated from the same state differs
  by about 10⁻⁹ on the Apple GPU and not at all on the CPU, and two resumes differ from each other as much
  as from the run.
- **Verdict.** Finding: the resume restores everything the code controls; the Apple GPU does not repeat an
  update bit for bit.
- **Details:** [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), Section 2.3.

---

## What has been built and counted

These are inventory figures, not experiments. They are printed by `research.llm_lab.data.inventory`.

| Item | Count |
|---|---|
| Downloads | 4.12 GB in 466 files from 9 approved sources (Phase 3.7 added 435 SEC statement files, 38.1 MB) |
| Reference tables | 664 companies, 129,124 filings, 123,432 dated events, 2,230,035 statement figures, 36,257 macro observations |
| Pretraining text | 369.6 MB training, with development, two validation and one sealed test split |
| Instruction records | 24,312 training, 3,106 development, 3,375 sealed test |
| Instruction format (Phase 3.7) | pilot of 100 records (94 real, 6 synthetic); 24,270 training and 3,102 development records converted and valid |
| Corrections and exclusions (Phase 3.7) | 26,480 revenue groups resolved, 1,381 facts flagged; 2 companies, 933 pretraining chunks and 347 QA records left out of selection |
| Reward tasks | 4,731 training, 2,153 development, 2,409 sealed test |
| Factor panel | 388,488 values over 131 month-end dates |
| Knowledge graph | 1,793 nodes, 124,761 edges |
| Benchmark scenarios | 28 in 14 categories (QuantMind Bench 0.1); 8 data-quality scenarios and 151 robustness variants (Phase 3.6); 14 briefing fixtures and 16 real-world scenarios (Phase 3.7) |
| Automated tests | 982 (932 at the end of Phase 4B, 879 at the end of Phase 4A, 857 at the end of Phase 3.7, 673 at the end of Phase 3.6) |

## Not yet run

No experiment exists yet for: any forecast on real prices, any trading simulation, fine-tuning of a
pretrained model, reinforcement learning, a score on a sealed test split, a score on a held-out
benchmark, a second seed of either pretraining run, pretraining beyond the first 120 MB of the training
split, or a model that follows the benchmark's answer format. A model whose window holds a whole benchmark
prompt exists since Phase 4B (E42), and a second pretraining run, with one sequence per update, since
Phase 4C (E44).
