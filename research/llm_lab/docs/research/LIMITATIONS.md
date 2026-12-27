# Limitations

What the work in this repository does not show, where its numbers are weak, and which questions are still
open. This page is updated with every research milestone. Figures come from the
[experiment register](EXPERIMENTS.md) and the phase guides.

## 1. What has not been demonstrated

- **No model here predicts returns.** No experiment on real prices exists, because no price data has been
  collected.
- **No trading result exists**, simulated or real. The project has no real-money trading integration.
- **No reinforcement learning has been run.** The reward tasks and two reward functions are built. Reward
  v2 (Phase 3.7) refuses corrupted answers that v1 accepts, on RL train and dev tasks held out from its
  rule-writing. No policy has been trained on either,
  so whether v2 gives a useful training signal is untested.
- **No model of ours produces usable financial analysis.** The language models are small research models
  scored by how well they predict the next token. On QuantMind Bench 0.1, 28 financial questions answered
  from given data, they pass none. They read only the last 64 characters of each prompt, which are the same
  in every scenario. On multiple choice they are at or below guessing.
- **No fine-tuned model exists**, and no pretrained model has been scored on our data yet.
- **No model's hallucination rate has been measured.** The grounding check has been measured on
  human-written references and on generated corruptions of them. How often a model of ours would invent a
  figure is unknown: no model of ours can yet answer a question.
- **No test-set number exists.** The three sealed test splits have been opened 0 times. Every figure in
  this repository comes from development or validation data.

## 2. Model limitations

- **Size.** The largest transformer trained so far has 6.90 million parameters and a context of 256
  tokens. Current open language models are a thousand times larger and more.
- **Architecture.** One standard design (pre-norm GPT with learned positions) at a few sizes. There has
  been no architecture search, the only BPE vocabulary size tried is 4,096, and context length was never
  varied separately from model size.
- **The count model is still ahead overall.** On 100 MB of filings the Kneser-Ney n-gram scores 0.954 bits
  per byte against 1.001 for our best transformer at equal training time. The transformer leads only on
  text that does not repeat the training set.
- **One kind of text.** Every language-model result is on annual reports (10-K filings) of S&P 500
  companies from 2016 to 2020. Nothing is known about news, earnings calls, quarterly filings or
  conversational financial text.
- **The production bot does not run our models.** Its question answering uses a hosted model and live
  market-data tools.

## 3. Training constraints

- **One laptop.** A MacBook Air with an Apple M5, 16 GB of memory shared by CPU and GPU, and no fan. Long
  runs throttle, and the machine sleeps on battery. One timing in the scaling study was corrupted by sleep
  (the loss figure was not).
- **Minutes, not days.** The longest training run so far took 22 minutes. Every transformer run on 10 MB
  and 100 MB was stopped by its step limit while the loss was still falling, so each of those figures is a
  bound for its configuration, not its best.
- **Few repetitions.** The Phase 2 comparison uses five seeds. In the scaling study one configuration was
  repeated with a second seed (the two runs differ by 0.001); all other runs are single runs.
- **No paid compute or paid data** has been used. That is a constraint of the project and it shapes what
  could be tried.
- **Not bit-for-bit reproducible on the GPU.** Two runs with the same seed give identical loss curves on
  the CPU (tested). On the Apple GPU they agree to about four decimal places.
- **Platform.** Developed and tested on macOS with Apple silicon and Python 3.14 only.

## 4. Statistical baseline comparisons

- **Which baselines.** Language models are compared with uniform, unigram, bigram and Kneser-Ney count
  models. Forecasts will be compared with zero, last-return and moving-average forecasts.
- **What the intervals cover.** Intervals resample companies in the validation set, so they describe
  uncertainty about which companies were drawn. They do not cover the choice of training text, the seed
  (except where E07 measures it) or the time period.
- **Validation data has been looked at many times.** Choices are made on development data, but the
  validation scores have been read after every study, and later studies were designed knowing them. The
  sealed test splits exist to give one clean number at the end; that number has not been taken yet.
- **Small validation sets.** Phase 2 validates on 354 characters. Phase 3 validates on 2 MB from 59
  companies.
- **A baseline was once set too low.** The 100 MB n-gram was first capped by a wrong memory estimate and
  understated by 0.008 bits per byte. It is corrected (E12), and it shows that a baseline needs the same
  care as the model.

## 5. Overfitting and memorisation

- **Shown directly in Phase 2.** With 3.5 KB of text, the GPT reproduces 46 of 48 training sentences word
  for word while its validation loss rises to 5.04 (E02). A training loss below the bigram floor proved
  memory, not understanding.
- **The n-gram stores its text by design.** It scores 0.22 bits per byte on its own training text, which
  says nothing about new text.
- **Filings repeat each other.** 7.2% of 50-byte windows in held-out text also occur in 10 MB of training
  text. Part of every validation score is therefore earned by remembering standard wording. E11 separates
  new text from repeated text for that reason.
- **Checked, with limits.** Asked to continue a training chunk from its first tokens, no scaling-study
  model reproduced one. That check covers 27 to 32 chunks per run, not the whole training set.

## 6. Generalisation

- **What is tested.** Validation companies were never in the training set, and their text comes from a
  later year. A second validation set holds later-year text from training companies.
- **What is not.** Other document types, other markets, companies outside the historical S&P 500, and
  years after 2020.
- **Familiar companies are easier.** Both kinds of model score better on later reports of companies they
  trained on than on unseen companies, and the count model gains most (0.762 against 0.954 on 100 MB).
  A score on familiar companies would overstate what the model knows about new ones.
- **The instruction and reward datasets inherit their sources.** They are built from FinQA, ConvFinQA and
  TAT-QA, so they cover the question styles and report years of those datasets and no others.

## 7. Computational efficiency

| Model | Training speed | Memory | A full run |
|---|---|---|---|
| GPT nano, BPE (1.85 M parameters) | 35 to 48 steps per second | 1.3 GB on the GPU | 24,000 steps in about 11 minutes |
| GPT small, BPE (6.90 M parameters) | 2.5 to 3.2 steps per second | 3.6 to 4.6 GB on the GPU | 3,000 steps in 16 to 22 minutes |
| Kneser-Ney, order 8, 100 MB of text | one pass, about 2 minutes | 4.3 GB of tables, 5.5 GB at peak | no training loop |

- The small model is more than ten times slower per step than the nano model and did not earn that cost
  within the time available (E10).
- The n-gram's memory grows almost in step with the text. With byte tokens its tables for 100 MB would
  need about 20 GB and do not fit this machine. The transformer's memory does not depend on the amount of
  text.
- In 24,000 steps the nano model sees 100 MB of text about twice. The 370 MB of training text on disk has
  never been used in full.
- For models under about 100,000 parameters the CPU is faster than the GPU on this machine (E05).

## 8. Data licensing restrictions

- **No daily prices.** No free source may be used without an account or a purchase, and the terms of
  several providers prohibit model training. Nothing is collected until a source's terms are confirmed.
- **No news, tweets or transcripts.** Every such dataset we reviewed was limited to non-commercial use,
  had no licence, or carried a licence its uploader could not grant.
- **No FRED or ALFRED.** Their terms prohibit machine-learning use. Macro data comes from the Federal
  Reserve and the Bureau of Labor Statistics directly, which leaves out dated revisions.
- **Two research-only datasets are kept out** (Financial PhraseBank, FinanceBench). A third, TAT-QA, is
  inside the SFT and RL datasets. Phase 3.7 found its licence unclear (below), so those datasets are for
  non-commercial research only.
- **A dataset's licence does not cover the documents it quotes.** The FinQA and ConvFinQA annotations carry
  their own licences (MIT, CC BY), but the report pages they quote are the companies' text. TAT-QA's pages
  come from annualreports.com, which grants no reuse rights, and its README (CC BY 4.0) and its paper
  (non-commercial) disagree. A commercial build refuses TAT-QA in code
  ([LICENSING_AUDIT.md](../data/LICENSING_AUDIT.md)).
- **10-Q, 8-K and earnings-release text is approved but not downloaded.** Its size has not been estimated.
  The rule is to state the size first, and to ask before anything over ~2 GB.
- **Nothing is redistributed.** The repository holds code and documentation. Each user builds the datasets
  from the original sources under those sources' terms.
- **Licences change.** Each finding carries the date it was read. Several price providers rewrote their
  terms in the two months before our review.
- **One licence is unverified.** Fin-R1 is cited for its method only.
- The full register is [`data/sources.json`](../../data/sources.json).

## 9. Missing market data and known biases

| Gap or bias | Effect |
|---|---|
| No daily prices or corporate actions | No return labels, six factor families empty, no regime detection, no simulator |
| 54 former index tickers are not linked to a company number, mostly early leavers | Survivorship bias in 2016 and 2017 |
| No news and no analyst estimates | No sentiment factors, no estimate revisions, no earnings surprise against expectations |
| Industry labels are today's | They are hidden from past dates by default, so industry features are unavailable historically |
| BLS figures are today's versions | Small revisions leak into past dates |
| The posting hour of daily Treasury yields was not confirmed | A yield counts as known from the second weekday after its day, which is safe and slightly late; US holidays are not modelled |
| Filing text ends in 2020 | The language models know nothing later |
| Supplier, customer and competitor relationships | Empty in the knowledge graph: we do not infer relationships without quoted evidence |
| Factor dates are month-ends | Not a trading calendar; that arrives with prices |
| The universe is the historical S&P 500 since 2016 | Large US companies only |
| Revenue where the two mapping rules disagree: 420 of 26,480 filing groups | The frozen datasets keep v1's figure. Corrections v1 records the figure the statement presents for 344 of them, and no figure for 76 |
| 1,381 statement figures flagged | Period end after the filing date 84, unexpected unit 549, `Revenues` tagged 0 165, a flow figure with no period start 583. Flagged in corrections v1, not removed |
| Filing times | Read as UTC, they predict the filing date for 98.9% of a 7,235-filing sample. US holidays are not modelled, and the 80 misses were not examined |
| TAT-QA records have no dates | Future-leakage checks on them fall back to "a year no source names" |

## 10. Limitations of the market bot

- Its answers come from a hosted language model and public market data. They can be wrong or out of date.
- Its buy, hold or avoid lean is an opinion formed from public data. It knows nothing about the reader's
  situation. It is not financial advice.
- Its quote sources are free services that can fail or change without notice; the bot prints "n/a" and
  carries on.
- Running it needs the deployer's own accounts and credentials.

## 11. Limitations of the evaluation benchmark

QuantMind Bench 0.1 ([docs/evaluation/](../evaluation/)) has limits of its own:

- **It is a development benchmark.** Its keys are public and its companies come from the dev bucket, so a
  score on it is not a held-out result. A sealed version is planned.
- **28 scenarios is a small sample.** 0 of 28 still allows a true pass rate of up to 12%. With two scenarios
  per category, a rate per category means nothing.
- **The keys share one specification.** The builder and the independent recomputation read the same
  structured form of each question, so a mistake in that form would be repeated by both. Figures the
  companies reported confirm 6 of the 28. Every key was read by hand, but not yet by a second reviewer.
- **The verifier is tested on the mistakes we thought of.** It judges 435 of 435 planted answers
  correctly. A kind of mistake nobody planted can still get past it. Phase 3.6 showed this happening:
  version 0.1 also passed a note to the grader, a pasted command and a wrong answer line before the right
  one. The strict verifier (705 of 705 on its own test) refuses those. Attacks nobody has written yet can
  still get past it too.
- **No model has been measured on the benchmark in answer mode.** Every prompt is longer than the saved
  models' 64-token window, so all 28 are blocked before generation (`context_overflow`). That is "not
  measured", not 0% ability.
- **The benchmark's companies are in the development splits.** Two bench passages appear verbatim in
  pretraining dev records, and three bench companies have dev records (nothing in any train split).
  A model chosen by its dev loss may have been scored on that text; whether any past run's dev sample held
  those records was not checked. From Phase 3.7, checkpoint selection leaves out:
  - the pretraining dev chunks of the 2 companies whose pages are in the bench;
  - 933 dev chunks that are near duplicates of training text;
  - 347 QA dev records, 283 of them from a bench company.

  Past runs were selected before this ([CONTAMINATION_AUDIT.md](../data/CONTAMINATION_AUDIT.md)).
- **Text answers in one format only.** There is no code execution and no use of tools over several steps,
  unlike agent benchmarks such as QF-Bench.
- **The key vault is not a sandbox.** It stops mistakes in our own code, not a program that opens the key
  file itself.
- **One synthetic fixture.** No licensed price history is on disk, so the total-return scenario uses
  invented prices.

## 12. Limitations of the instruction data, the grounding check and reward v2 (Phase 3.7)

- **The checks read patterns, not meaning.** Advice, forecasts, causes and injected instructions are matched
  against word lists and regular expressions, and a paraphrase outside them passes. The cause check is word
  overlap within one source sentence. The list of injection phrases has 7 patterns.
- **Period binding is positional.** A correct sentence that names the period after two figures can be
  refused. The suite has no corruption of this kind, so the rate is not measured
  ([ANTI_HALLUCINATION.md](../evaluation/ANTI_HALLUCINATION.md)).
- **Known refusals of correct text.** A scale given only in a table header is not applied: one reference is
  refused for it. An advice phrase quoted from a source ("price target" in a vesting condition) is refused
  on purpose.
- **The rates are for generated corruptions.** The corruptions are one change at a time, and a model's
  errors will not be. The false-acceptance rates bound what the suite catches, not what a model will
  produce.
- **No held-out set remains for the current rules.** Every set the reward has been scored on was read
  while fixing it. The sealed RL test split is kept for the final evaluation, so the next honest
  measurement needs new tasks.
- **Reward v1 cannot read the instruction format.** It refuses 50.40% of the pilot's correct answers, so
  the pilot can be scored only by v2.
- **Support is not truth.** A figure copied correctly from a wrong source document passes.
- **The Phase 4 speed was measured in degraded conditions.** The smoke test ran at 15,286 tokens per
  second, on battery, under memory pressure and mostly in dark wake (the machine slept for most of the
  run). Phase 4A re-timed it awake on mains power: 36,768 tokens per second (Section 13).

## 13. Limitations of the Phase 4A measurements

- **One machine, one afternoon.** A fanless laptop's speed depends on the room, the surface it stands on
  and the background load. The 15% slowdown after 8 minutes is this afternoon's figure.
- **Small differences are not resolved.** The configured update differed by 2.6% between its first and
  last measurements, so the variants within about 3% of it cannot be told apart.
- **`torch.compile` is measured briefly.** It ran 25 updates from a cool machine, with default settings.
  Its sustained speed, and its losses after the first update, are not measured.
- **bf16 parity covers 40 updates.** It says nothing about the end of a long run.
- **macOS's thermal state is coarse and lags the speed.** The speed fell more than a minute before it
  changed, and the chip's temperature was not read.
- **The pieces of a pass are timed alone.** They over-count a pass by about 14%, so their shares are a
  guide, not an exact split.

## 14. Limitations of the Phase 4B run

- **One run, one seed.** Every interval covers the choice of evaluation text, not training randomness. A
  second seed could move the curves.
- **Short of updates.** Dev was still falling at the last evaluation. The run ends about where the Phase 3
  nano stood after 3,000 of its 24,000 updates, so it says little about what this model can reach.
- **A fifth of the corpus.** The run read the first 120 MB of the 369.6 MB train split, and 36.7% of those
  positions were never a target. Text from the other 249.6 MB was never seen.
- **The equal-update comparison is approximate.** The two runs' in-training dev measures use different
  windows and different text (PHASE_4B_RESULTS.md, Section 4.4).
- **Two explanations are not separated.** Too many tokens per update, or too few independent places in the
  text per update: the run cannot tell them apart. (Phase 4C tested the first: the loss followed neither the
  tokens nor the updates, E44.)
- **The benchmark cannot grade this model yet.** It writes no answer, so numerical, evidence and
  unsupported-claim errors cannot be told apart. The end-of-text diagnostic changes the model's output and
  is not a result.
- **Attention averages hide detail.** The head profiles are means over 4 windows of validation text.
- **The rising gradient norm is unexplained.** Its effect on the late updates was not measured. (Phase 4C's
  section 1.4 since traced it to the gradient noise growing while the mean gradient stays small.)

## 15. Limitations of the Phase 4C run

- **One seed per configuration.** Phase 4C and Phase 4B are one exactly paired pair. The intervals cover
  the sampling of validation companies, not training randomness, and no seed spread has been measured at
  this size.
- **A bundle, not one cause.** One sequence per update instead of four changed the gradient noise, the
  update count, the sum of the learning rates (1.84 to 7.36), the decay product (0.832 to 0.479), Adam's
  horizons in tokens and the clipping together. The result belongs to the bundle; it does not show that
  the update count alone did anything (PHASE_4C_RESULTS.md, section 4.7).
- **The same 120 MB.** Both runs read the same windows: 63.3% of the positions of the first 120 MB, a fifth
  of the train split.
- **The Apple GPU does not repeat itself.** One update repeated from the same state differs by about 10⁻⁹,
  so neither run would repeat in every digit, and a resume matches its run's windows exactly but its
  weights only to about 10⁻⁵.
- **Conditions differed from the plan.** The run started on battery, with the owner's go-ahead, where the
  pre-registration said mains power only. The launcher's per-process memory columns read 0 (the run report
  has the peaks). The frozen pre-registration misprints the configuration's hash; section 9 of the results
  gives the right one.
- **The benchmark still cannot grade the model.** Every answer is empty, so numerical, evidence and
  unsupported-claim errors cannot be told apart. The end-of-text study explains the empty answers; it is a
  diagnostic, not a score.

## 16. Unresolved research questions

1. Does the nano GPT overtake the n-gram when it makes many more updates, or does it level off first?
   Phase 4B made 3,355 updates and Phase 4C 13,420 on the same tokens; both were still improving, and both
   trail it (by 0.307 and 0.229 bits per byte).
2. Phase 4B used no context beyond about 256 tokens and Phase 4C up to about 1,000; neither gained from
   its full 2,048. Would longer chunks, or more updates, change that?
3. Would a different vocabulary size than 4,096 change the scaling result?
4. Is repeated wording something a small transformer should learn at all, or should retrieval supply it?
5. How does a small open pretrained model score on the same validation text, and how much of our gap is
   simply scale?
6. Do point-in-time fundamental factors rank next-month returns at all (rank IC different from zero across
   walk-forward folds)?
7. Do boosted trees beat the best single factor, and does an LSTM add anything over trees?
8. Do knowledge-graph features improve a ranking model? Until that is measured, graph neural networks are
   not justified.
9. Can supplier and customer relationships be extracted from filing text with quoted evidence at a useful
   precision?
10. Can a small fine-tuned model answer the instruction tasks better than its base model, and does
    reinforcement learning on verifiable rewards add anything beyond supervised fine-tuning?
11. Which licensed price source permits model training at a cost this project can justify?
12. How long a context, and how much supervised fine-tuning, does a small model need before it passes any
    QuantMind Bench scenario, and does a sealed version of the benchmark agree with the public one?
13. How often does a model of ours break the grounding rules once it can answer, and how many of those
    breaks does the detector miss? The detector's miss rate is known only for generated errors.
14. Does reward v2 hold on tasks its rules have never seen, and do its −0.5 penalty and 0.30 shaping floor
    give GRPO a usable gradient?
15. Which part of Phase 4C's gain over Phase 4B came from the number of updates, the sum of the learning
    rates, the weight decay or the clipping, and is the gain larger than seed-to-seed variation?
    PHASE_4C_RESULTS.md, section 10.6, designs the runs that would answer it.
