# Contamination audit (Phase 3.7)

Written 2026-12-21. Code: `research/llm_lab/data/leakage.py`. Results:
`artifacts/eval/phase_3_7/leakage/leakage.{json,md}`, written by
`.venv-research/bin/python -m research.llm_lab.data.leakage` in 60.7 s. The run also writes the selection
exclusions to `artifacts/datasets/exclusions/v1/`. The audit opened no sealed test set
(`data.locked.guard`; each of the three sealed sets is recorded as opened 0 times).

## Why a dev score can lie

A dev score estimates the score on unseen data only if nothing in the dev set, and nothing that gives
its answers away, was also in training. "Seen" takes more forms than an identical copy:

| Form | Example in this data |
|---|---|
| exact duplicate | one 10-K filed by two co-registrants under two CIKs |
| near duplicate | a re-filed exhibit, or a template with a new date |
| company overlap | the same company on both sides: its segments and wording repeat from year to year |
| QA overlap | the same question, or the same report page, in train and dev |
| parent overlap | a ConvFinQA conversation is built from FinQA questions on the same page, so the two must sit in the same split |
| cross-dataset | a QA passage that also appears in the pretraining text |
| benchmark | our own bench's passages or answers inside training or dev text |
| future leakage | a training row that uses information published after the moment it describes |

## How "near" is measured

Text is cut into words: lower-case runs of letters and digits, with "1,181.3" counted as one word. Every
run of 13 consecutive words is hashed. Thirteen words is the threshold of the GPT-3 contamination
study (Brown et al., 2020): long enough that a shared run is not a common phrase. For a dev text $d$:

$$\text{shared}(d) = \frac{|\text{grams}(d) \cap \text{grams}(\text{train})|}{|\text{grams}(d)|}$$

An exact copy has shared = 1. A text counts as a near duplicate when shared ≥ 0.5. The hashing is a
rolling polynomial over word ids in numpy ($h \leftarrow hP + \text{id}$, wrapping at $2^{64}$), so the
369.6 MB training split is scanned in about a minute.

## Pretraining: held-out splits against train (101,326 train chunks, 2016-2018)

| Split | Chunks | Exact copies | Fully contained | Near duplicates (≥ 0.5) | Any shared run | Mean shared | Companies also in train |
|---|---|---|---|---|---|---|---|
| dev (2019) | 5,492 | 12 | 21 | 933 | 4,478 | 0.204 | 0 of 73 |
| val (2019) | 4,765 | 3 | 4 | 383 | 3,639 | 0.144 | 0 of 65 |
| val_seen (2019) | 7,569 | 132 | 210 | 4,318 | 7,375 | 0.540 | 110 of 110 |

How to read it:

- **dev and val** share no company with train, yet 933 and 383 of their chunks are near duplicates of
  training text. This is boilerplate common to every 10-K: risk-factor templates, forward-looking-statement
  disclaimers, accounting-policy paragraphs. A model trained on 2016-2018 has seen these passages, so the
  dev loss on them is lower than on genuinely new text.
- **val_seen** contains, by design, the same 110 companies a year later. Its mean shared fraction of
  0.540 measures how much a company's 10-K repeats from one year to the next. It is the "seen company"
  control, not a leak.
- **Action taken.** The 933 dev chunk ids, and the chunks of the 2 companies the bench is built on, are
  written to `exclusions/v1/selection_exclusions.json`. The Phase 4 smoke test removes them from the view
  used to choose a checkpoint: 1,064 chunks and 863,924 tokens, leaving 4,428 chunks of 69 companies.

## QA passages inside the pretraining text

| QA side | Records | Any shared 13-word run | Near duplicates | Mean shared |
|---|---|---|---|---|
| SFT train | 24,312 | 12,635 | 521 | 0.050 |
| SFT dev | 3,106 | 1,412 | 46 | 0.048 |

FinQA and TAT-QA pages are annual-report pages. The pretraining corpus is annual reports too, so the
same passages occur on both sides. The 46 SFT dev records whose passage is mostly inside the pretraining
train text are excluded from selection. A pretrained model has read the page those questions ask about.

## QA splits

| Check | Result |
|---|---|
| companies shared, any two of SFT train / SFT dev / RL train | 0 |
| companies shared, RL dev and SFT dev | 10, by design: both are the dev bucket of the same ticker hash, and RL dev is the verifiable part of the same dev pages |
| report pages shared between splits | 0 |
| ConvFinQA pages with their FinQA parent in these splits | 1,644 of 1,644, and 0 pages in more than one split |
| records re-assigned by the split function landing in another split | 0 in every split |
| dev questions whose text also occurs on a training side | 293, of which 73 have the same final answer |
| dev evidence texts also on a training side | 0 exact; 18 near duplicates; mean shared fraction 0.0275 |

The 293 repeated questions are templates ("what was the percentage change in ...") asked about other
companies' pages. In 73 of them the final answer happens to be the same. The 18 dev records with
near-duplicate evidence are excluded from selection.

The sealed test splits are never opened, so their contamination is bounded by construction: the QA split
is a pure function of the ticker (`build_sft.bucket`). The audit re-assigns every record outside the test
splits and checks that each lands in its own split. That also proves that no page has one question in
train and another in test.

## Our benchmark

| Finding | Detail |
|---|---|
| bench passages verbatim in dev text | QMB-028 in `pretrain dev: 849399_2019.htm#00032`; QMB-002 in `pretrain dev: 851968_2019.htm#00028` |
| a bench answer printed in dev text | QMB-002: chunk `851968_2019.htm#00028` prints 1,181.3 |
| bench passages or answers in train text | none |
| bench companies with QA dev records | QMB-016 (HII): 283 SFT dev and 283 RL dev records |

Both verbatim hits are in a selection split, not in training. Selecting a checkpoint on those chunks
would reward memorising the bench's own pages, so the two companies (70 and 68 chunks) and the 283 QA
dev records are excluded from selection.

## Future leakage

| Check | Result |
|---|---|
| quant factor rows known after their date | 0 of 388,488 |
| pretraining years | train 2016-2018, selection 2019, test 2020 (sealed) |
| events known before their date | 516, listed in the data-quality audit: 8-K items whose stated event date is after their filing |

## Selection exclusions, written to `exclusions/v1/`

| List | Count | Why |
|---|---|---|
| `pretrain_dev_ciks` | 2 | the bench's companies, whose pages are in pretrain dev |
| `pretrain_dev_chunk_ids` | 933 | dev chunks that are near duplicates of training text |
| `qa_dev_ids_bench_company` | 283 | QA dev records of a bench company |
| `qa_dev_ids_overlapping_train` | 18 | QA dev records whose evidence is a near duplicate of training evidence |
| `qa_dev_ids_in_pretrain_train` | 46 | QA dev records whose passage is mostly inside the pretraining train text |

Excluded records are not deleted. They stay in their splits and are left out only when a score is used
to choose between checkpoints.

## Limitations

- Thirteen-word runs miss paraphrase. A rewritten passage with the same figures is not caught.
- Digits are words, so a table that reappears with changed figures counts as new text.
- The bench check covers this lab's bench. Public benchmarks are covered only where their files are
  local. QF-Bench is never copied (CC BY-NC).
- The sealed test sets are bounded by construction, not measured. Measuring them would mean opening them.
