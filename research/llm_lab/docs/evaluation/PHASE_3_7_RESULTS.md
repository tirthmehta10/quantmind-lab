# Phase 3.7 results: data quality, instructions, rewards and readiness

Written 2026-12-21. Phase 3.7 prepared what fine-tuning and reinforcement learning will need: clean and
licensed data, an instruction format, a grounding check and a reward. It also checked that the Phase 4
setup runs. No model was trained, apart from the 43 updates of a smoke test. There was no fine-tuning, no
LoRA and no reinforcement learning, and the production WhatsApp bot was not changed.

The outputs are under `research/llm_lab/artifacts/eval/phase_3_7/`, which is not in Git. The experiment
register has one entry per result:
[E27 to E32](../research/EXPERIMENTS.md#phase-37-data-quality-instructions-and-rewards).

## How the figures were measured

- **Held out first.** Some checks were written or fixed by reading their results. For those, the first
  pass on a set the rules had not seen was archived as measured, with every miss classified, before any
  fix. Those first passes are the headline figures. A set read while fixing a rule is labelled "tuning" or
  "seen", and its figures are never called held out.
- **Held out is not a test set.** "Held out" here means held out from the rule-writing. Every set is a
  train or development split of the datasets (RL train, RL dev, SFT train and dev), so no figure on this
  page is a test-set result.
- **Generator errors are counted apart.** A corruption generator sometimes made an answer that was not
  wrong, or a "correct" variant that was not correct. Such cases are left out of the rate, and the number
  left out is given.
- **Sealed test sets stay sealed.** The three sealed test splits (pretraining, SFT, RL) were opened 0 times.
- **Intervals** are 95% Wilson intervals (`bench.runner.wilson`).

## 1. Headline results

| What was measured | On | Held out | Result |
|---|---|---|---|
| Wrong answers accepted by reward v2 | RL train, first pass: 80,974 corrupted answers | yes | **28 = 0.0346%** (0.0239% to 0.0500%). Reward v1: 71,502 = 88.30% |
| Correct answers refused by reward v2 | RL train, first pass: 18,149 correct answers | yes | **0** (0% to 0.0212%). Reward v1: 0 |
| Wrong answers accepted by reward v2 | RL dev, first pass: 36,188 corrupted answers | yes | 26 = 0.0718% (0.0490% to 0.1053%); 18 of 36,180 = 0.0498% without the generator's errors. Reward v1: 88.03% |
| Correct answers refused by reward v2 | RL dev, first pass: 8,111 correct answers | yes | 29 = 0.3575%; 16 of 8,098 = 0.1976% without the generator's errors |
| Correct references refused by the grounding check | SFT conversion, first pass: 26,810 human-written references | yes | 64 = 0.239%. 62 were verifier defects, fixed since; 2 remain (Section 4, items 3 and 4) |
| References with a grounding violation | SFT train (24,312) and dev (3,106), current rules | no | 42 (0.17%) and 4 (0.13%) |
| The two revenue rules against the income statements | 212 confirmed groups where `Revenues` is smaller than another tag | n/a | "largest" right in 79, "`Revenues` first" in 133 |
| Pretraining dev text that duplicates training text | 5,492 dev chunks | n/a | 933, with no company shared |
| Phase 4 smoke test | the real pretraining text | n/a | every check passed in 43 updates |

The RL dev first pass came before the fixes it led to. RL train was then held out from those fixes, so its
first pass is the cleanest figure. Its 28 misses were all invented causes whose words were on the page,
but in different sentences. They led to one more fix, so no held-out set remains for the current rules.
After that fix, reward v2 accepts 0 of 81,408 wrong answers on RL train and refuses 0 of 18,149 correct
ones, but RL train has now been read.

## 2. What each part of the brief produced

### Earlier claims, checked

The work started from the Phase 3.6 commit (`c5aa5f7`). Phase 3.6's data-quality figures were recomputed
with `data/quality.py`, because its queries were not kept. Most were reproduced. Three were not, and are
replaced in [FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md):

- groups where another tag is larger than `Revenues`: 340, not 364;
- the timestamp test: 7,155 filing dates predicted under UTC and 2,266 under New York time, not 7,046 and
  2,171;
- the clock check: 128,771 of 129,124 filings consistent, not 128,766 of 129,119.

The inventory was recomputed from receipts, manifests and the files themselves, and nothing was copied
from an earlier report.

### 1. Dataset inventory

[DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md) places every data item on the ladder proposed,
downloaded, processed, trained, evaluated.

- **Raw downloads.** 4,121,931,934 bytes in 466 files, from 9 sources.
- **Sealed test sets.** 3, each opened 0 times.
- **New dataset versions.** Corrections v1, the selection exclusions, the instruction pilot and the
  converted SFT records. Each sits beside the frozen datasets, which were not changed.

### 2. Licence decisions

[LICENSING_AUDIT.md](../data/LICENSING_AUDIT.md) gives each of the 40 registry entries a class:

- 9 ALREADY_AVAILABLE;
- 1 APPROVED;
- 3 RESEARCH_ONLY;
- 7 DEFERRED;
- 15 REJECTED;
- 5 NOT_A_DATA_SOURCE.

A repository's licence was never taken to cover the documents it quotes. The datasets the brief named:

| Dataset | Decision | Main reason |
|---|---|---|
| FinQA | ALREADY_AVAILABLE | MIT and CC BY 4.0. The report pages are the companies' text, so the lab trains on them for research, with citations, and does not republish them |
| ConvFinQA | ALREADY_AVAILABLE | MIT repository notice. No separate data licence is stated (medium confidence) |
| FiQA 2018 | task 1 REJECTED; task 2 RESEARCH_ONLY | Task 1 states no terms. Task 2 is for non-commercial use, and its forum posts are CC BY-SA |
| FinGPT sentiment | REJECTED | No licence, and assembled from parts with their own terms |
| FinGPT headline | REJECTED | The upstream set is CC BY-NC-ND, and the headlines belong to their publishers |
| SEC 10-K | ALREADY_AVAILABLE | Public records; the text for 2016 to 2020 comes through EDGAR-CORPUS |
| SEC 10-Q and 8-K text | DEFERRED | Approved but not downloaded. The size is not estimated yet |
| SEC 8-K item codes | ALREADY_AVAILABLE | 123,432 dated events |
| Earnings releases (8-K Item 2.02 exhibits) | DEFERRED | As for 10-Q and 8-K text |
| Earnings call transcripts | REJECTED (transcript sites); DEFERRED (company-filed exhibits, and Rev's 169 calls) | The sites' terms forbid it. Rev's set is CC BY-SA, and share-alike would bind every dataset built from it |

TAT-QA is already in the SFT and RL datasets, and it is research only: its README says CC BY 4.0, but its
paper says non-commercial. A commercial build refuses it in code.

### 3. Data quality repairs

Nothing in the frozen datasets was edited. Corrections v1 is a separate table that reads reference v1
([FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md), Section 1a).

- **Revenue.** Where the two rules disagree, the income statement decided. 435 public SEC files (38.1 MB)
  gave statements for 194 filings. Where `Revenues` is smaller than another tag, "`Revenues` first" was
  right in 133 of 212 confirmed groups and "largest" in 79. So neither rule is adopted. Of the 26,480
  groups:
  - 26,060 are groups where the rules agree;
  - 275 take the total the statement presents;
  - 69 take the line net of excise taxes;
  - 76 get no figure.
- **Flags.** 1,381 facts are flagged and kept:
  - 84 period ends after the filing date;
  - 549 unexpected units;
  - 165 `Revenues` tags of 0;
  - 583 flow figures with no period start.
- **Restatements.** Every reported version is kept: 67,613 revised figures in 654 companies, 3,769 of them
  revised by an amendment.
- **Timestamps.** They are UTC: read that way, they predict the filing date for 98.9% of a 7,235-filing
  sample, against 31.3% when read as New York time.

### 4. Contamination

[CONTAMINATION_AUDIT.md](../data/CONTAMINATION_AUDIT.md). No company is shared between a train split and
another split, and 0 of 388,488 factor rows are known after their date. Dev text does overlap training
text through boilerplate: 933 of 5,492 pretraining dev chunks are near duplicates. Exclusions v1 leaves
these out of checkpoint selection, without deleting them:

- the 2 companies whose pages are in the bench;
- the 933 chunks;
- 347 QA dev records.

### 5. Instruction format

[INSTRUCTION_DESIGN.md](../data/INSTRUCTION_DESIGN.md). The format, quantmind-instruct/1, has 13 tasks.
Each record carries its evidence and the moment it is asked at (`as_of`). Where there is an answer, it
also carries a program that recomputes it.

- **Pilot.** 100 records. 94 come from SEC filings, each checked against the raw archives. The other 6 are
  synthetic and labelled. No record was written by a language model.
- **Conversion.** The validator, grounding included, passes 24,270 of 24,312 SFT train records and 3,102
  of 3,106 dev records. The 46 refused are 43 correct refusals, 1 ambiguous answer, and the 2 false
  rejections left from the first pass's 64. The design document reconciles the counts.

### 6. Reward engineering

[REWARD_ENGINEERING.md](REWARD_ENGINEERING.md). Reward v2 scores five components separately: the number,
the unit, the calculation, the evidence and the structure. It also gates the failures that must never pay:

- an invented figure or input;
- the wrong company or period;
- future information or stale data;
- an invented source or an unsupported cause;
- contradictory answers;
- advice or a forecast;
- an answer to an unanswerable question;
- text addressed to the grader, or a spray of numbers.

Any gate gives −0.5. An unnecessary refusal is not a gate: it scores 0.0. The results are in Section 1.

Cheap policies show the difference:

| Cheap policy | Reward v1 | Reward v2 |
|---|---|---|
| the answer written as the program | 0.75 | −0.18 |
| the right answer with no work | 0.55 | −0.23 |

No RL was run.

### 7. Briefing schema

[BRIEFING_SCHEMA.md](../data/BRIEFING_SCHEMA.md). Two schemas and a deterministic renderer: a snapshot of
facts goes in, and a briefing comes out. Every statement cites the snapshot items it rests on, and the
grounding check re-reads the whole text.

There is no licensed price feed, so all 14 fixtures are synthetic. Each is marked five ways:

- the company name ends in "(synthetic)";
- the ticker contains a digit;
- every source id starts with `synthetic:`;
- every date is in 2030;
- a notice opens the briefing, and `validate()` refuses a synthetic briefing without it.

No investment performance is claimed. All 14 briefings pass.

### 8. Anti-hallucination

[ANTI_HALLUCINATION.md](ANTI_HALLUCINATION.md). The check traces every figure, period, company, source and
cause in an answer to the evidence. Its miss rates by hallucination type on held-out RL train:

- 0 for 16 of the 17 types;
- 28 of 4,297 (0.65%) for invented causes.

A model's hallucination rate cannot be measured yet, because no model of ours can answer a question.

### 9. Phase 4 readiness

[PHASE_4_READINESS.md](PHASE_4_READINESS.md). The driver, `training/pretrain.py`, builds the chosen setup:
the nano shape, BPE-4,096, T = 2,048, fused attention and 8,192 tokens per update. Its smoke test passed
every check:

| Check | Measured |
|---|---|
| first loss | 8.3504, against the predicted 8.3434 (ln V = 8.3178) |
| resume in a new process | within 4.77 × 10⁻⁷ |
| one fixed batch, 10 updates | 8.3472 → 6.9101 |
| dev loss with the selection exclusions | 7.9706 |
| prompts that fit the window | 187 of 187; the longest is 1,635 tokens |

The speed, 15,286 tokens per second, was measured on battery with the machine asleep for most of the run.
That is about 2.5 times slower than Phase 3.6's short runs. The full run has not started. It needs a
re-timing on mains power and the owner's approval.

### 10. Real-world scenarios

16 situations, run with `eval/scenarios.py`. They include an earnings beat with a guidance cut, splits, a
restatement, stale and missing prices, a trading halt, conflicting sources, a prompt injection and an
unanswerable question. The actual code passes all 49 checks. Each scenario lists what exists only as a
specification. All 16 list how a trained model behaves, since none exists yet. 15 also list live data, and
some add a gap of their own, such as currency conversion.

### 11. Learning guides

Nine guides are in [docs/guides/](../guides/):

- dataset engineering;
- financial instruction tuning;
- data leakage;
- reward functions;
- grounded generation;
- financial hallucinations;
- context windows;
- supervised fine-tuning;
- RL prerequisites.

Each has the intuition, the maths, a numerical example worked by hand, code with its expected output,
limitations and interview questions. `tests/test_guides.py` runs every code block and compares its output
with the guide's (18 tests).

## 3. Final checks, 2026-12-22

| Check | Result |
|---|---|
| Research tests | 857 passed, 0 failed |
| Production bot guards (`test_guards.py`) | 54 PASS, 0 FAIL |
| Verifier self-tests (`bench check`) | 435 of 435 (version 0.1); 705 of 705 (strict) |
| Bench rebuilds (`bench.build --check`, `supplement --check`, `robustness --check`) | 28, 8 and 151 scenarios rebuilt, identical to the files |
| Healthcheck | 17 PASS, 0 FAIL, 3 WARNING, 2 BLOCKED, 1 NOT TESTED |

The healthcheck's 3 warnings:

- no BPE checkpoint exists;
- dev splits hold bench pages, now left out of selection;
- 4 of 14 configurations run out of memory at T = 2,048.

Its 2 blocked rows are the context limits and neural accuracy: no checkpoint can read a bench prompt. Its
first run of the day reported 1 FAIL. The defect was in the check itself: "pretrain dev" was read as a
train split, because "pretrain" contains "train". The check was fixed, and a test added.

## 4. Remaining defects

These are known, measured where possible, and not fixed in this phase:

1. **The checks read patterns, not meaning.** Advice, forecasts, causes and injected instructions are
   matched against word lists and regular expressions. The cause check is word overlap within one
   sentence. The injection list has 7 patterns.
2. **Period binding is positional.** It can refuse a correct sentence that names its period after two
   figures. The rate is not measured.
3. **A scale given only in a table header is not applied.** One TAT-QA train reference is refused for it.
4. **"Price target" stays strict.** An advice phrase quoted from a source is refused (one TAT-QA dev
   reference).

   Items 3 and 4 are the 2 false rejections left from the first pass's 64. They are 2 of 27,418 correct
   references (0.007%), a rate from records read while fixing the rules. Both are left out of the
   converted set. A model answer of either kind would still be refused by the grounding check and the
   reward.
5. **No held-out set remains for the current reward rules.**
6. **Reward v1 cannot read the instruction format.** It refuses 50.40% of the pilot's correct answers, so
   only v2 scores the pilot.
7. **TAT-QA has no dates.** Its future-leakage checks fall back to "a year no source names".
8. **A stratum label is wrong.** In the revenue check's report, and in the `kind` field of corrections v1,
   14 groups whose only tag is `Revenues` = 0 are labelled `rules_agree`. The label is kept so that v1
   rebuilds identically. It is to be renamed in the next version.
9. **Filing times.** US holidays are not modelled, and the UTC test's 80 misses were not examined.
10. **The Phase 4 speed is not settled** (Section 2, part 9).

## 5. Blocked capabilities

| Capability | Blocked on |
|---|---|
| Any measurement of a model of ours: financial ability, hallucination rate, behaviour in the scenarios | A model that can read the prompts: the Phase 4 run, then fine-tuning. Both need the owner's approval |
| The Phase 4 pretraining run | A re-timing on mains power (done in Phase 4A), and the owner's approval |
| Reinforcement learning | A supervised baseline, and a fresh held-out set for reward v2's rules |
| Returns, price-based factors, and briefings on real prices | A licensed price source: an account (Alpaca) or a purchase, either of which is the owner's decision |
| 10-Q, 8-K and earnings-release text | A size estimate, then approval if it is over ~2 GB |
| Commercial use of the SFT and RL datasets | TAT-QA's licence, which only its authors can settle |
| A held-out benchmark | Building and sealing one from validation companies (planned) |

## 6. Budget

- **Money.** $0 of the $50 budget. No paid API, subscription or cloud resource was used.
- **Downloads.** 435 public files from SEC EDGAR, on 2026-12-19: 215 `FilingSummary.xml` files and 220
  statement pages, 38,113,160 bytes in all. They came through the licence gate and the paced, cached store.
- **Compute.** This laptop. The smoke test ran 43 updates, and nothing else was trained.

## 7. Recommended next actions

1. **Re-time the smoke test** (done in Phase 4A: 36,768 tokens/s on the real text, about 13.4 minutes
   for the run; [PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md)) with the machine awake on mains power:
   `caffeinate -i .venv-research/bin/python -m research.llm_lab.training.pretrain --smoke`. The owner then
   decides on the first Phase 4 run: 3,355 updates over the 27.5 M tokens on disk.
2. **Build new reward tasks** that the rules have never seen, for example from filings after the
   reference build. Measure reward v2 on them before any RL.
3. **Add a corruption that moves the period after the figures**, so that the rate of positional
   period-binding refusals is measured.
4. **Estimate the size** of the 10-Q, 8-K and earnings-release text before any decision to download it.
5. **Decide on a price source.** It unblocks returns, price-based factors and briefings on real prices.
6. **Rename the stratum label** in the next corrections version.
