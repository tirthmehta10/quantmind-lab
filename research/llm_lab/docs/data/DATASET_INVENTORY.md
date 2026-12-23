# Dataset inventory (Phase 3.7)

Written 2026-12-21. Sizes in MB are 10^6 bytes. The inventory is computed, not typed. `research/llm_lab/data/audit.py` reads every
dataset receipt and scans every split that is not sealed. It writes
`artifacts/eval/phase_3_7/audit/inventory.{json,md}`:

    .venv-research/bin/python -m research.llm_lab.data.audit

The instruction datasets at the end were built later in the phase. Their counts come from their own
receipts.

## Totals

| Measure | Value |
|---|---|
| Source registry | 40 entries: 13 approved, 3 restricted, 4 needs-user, 15 rejected, 5 reference (decisions in [LICENSING_AUDIT.md](LICENSING_AUDIT.md)) |
| Raw downloads | 4,121,931,934 bytes (4.12 GB), all git-ignored |
| Sealed test sets | 3 (pretrain, SFT, RL test), each opened 0 times by any audit in this phase |
| Money spent | $0 of the $50 budget |

## Built datasets

"Duplicates" counts records whose full text (SHA-1 of the content) repeats an earlier record in the
same split. "Companies" counts records that name a company. TAT-QA records name none.

| Dataset | Size | Split | Records | Mix | Companies | Years | Duplicates | Missing answers |
|---|---|---|---|---|---|---|---|---|
| pretrain v1 | 369.6 MB of text | train | 101,326 chunks | 10-K text | 1,314 | 2016-2018 | 913 (494 under another company) | n/a |
| pretrain v1 | 20.1 MB | dev | 5,492 chunks | 10-K text | 73 | 2019 | 198 (all under another company) | n/a |
| pretrain v1 | 17.4 MB | val | 4,765 chunks | 10-K text | 65 | 2019 | 12 | n/a |
| pretrain v1 | 27.6 MB | val_seen | 7,569 chunks | 10-K text, companies also in train | 110 | 2019 | 32 | n/a |
| pretrain v1 | 17.6 MB | test | sealed 2026-12-17, not opened | | | 2020 | | |
| SFT v1 | 122.7 MB (all splits) | train | 24,312 | FinQA 5,596, ConvFinQA 8,726, TAT-QA 9,990 | 89 | 2000-2019 | 80 | 0 |
| SFT v1 | | dev | 3,106 | FinQA 598, ConvFinQA 840, TAT-QA 1,668 | 10 | 2003-2018 | 7 | 0 |
| SFT v1 | 13.7 MB | test | sealed, not opened | | | | | |
| RL v1 | 49.0 MB (all splits) | train | 4,731 | FinQA 1,358, ConvFinQA 2,045, TAT-QA 1,328 | 22 | 1999-2019 | 10 | 0 |
| RL v1 | | dev | 2,153 | FinQA 598, ConvFinQA 840, TAT-QA 715 | 10 | 2003-2018 | 8 | 0 |
| RL v1 | 12.9 MB | test | sealed, not opened | | | | | |
| reference v1 | 15.5 MB (Parquet) | n/a | 664 companies, 129,124 filings, 123,432 events, 2,230,035 statement figures, 36,257 macro observations, 753 ticker links | SEC, FRB, BLS | | | 0 exact duplicate rows | |
| quant v1 | 1.6 MB | n/a | 388,488 factor values over 131 dates | from reference v1 | | | | |
| graph v1 | 1.5 MB | n/a | 1,793 entities, 124,761 edges | from reference v1 | | | | |
| corrections v1 (new) | 10.2 MB | n/a | 1,381 fact flags; 26,480 revenue resolutions | reads reference v1, never edits it | | | | |
| exclusions v1 (new) | 43 KB | n/a | 2 CIKs, 933 chunk ids, 347 QA dev ids | for checkpoint selection only | | | | |
| instruct pilot_v1 (new) | | train | 100 | 13 task types; 94 real, 6 synthetic | 54 | FY2015-2022 (synthetic: 2028-2030) | 0 | 0 |
| instruct sft_converted_v1 (new) | 116.3 MB | train / dev | 24,270 / 3,102 | SFT v1 in the new format: 46 of 27,418 refused by validation | as SFT v1 | | | |

Notes:

- **reference previous** is the build of 2026-12-17, kept beside v1 (2026-12-18). They differ only in
  the macro series (30,639 against 36,257 observations), after a yield-file refresh.
- **pretrain v1 dev duplicates**: all 198 are the same text filed under two company identifiers
  (co-registrants). The contamination audit treats them as exact copies.
- **RL and SFT split by company.** No company is on both sides of a train and dev pair
  ([CONTAMINATION_AUDIT.md](CONTAMINATION_AUDIT.md)).

## What came from where: the ladder

Each source is placed on the highest rung it has reached: proposed, downloaded, processed (a dataset is
built from it), trained (a model was trained on it) or evaluated.

| Source | Registry | Training | Highest rung | Evidence |
|---|---|---|---|---|
| sec_edgar | approved | allowed | processed | 447 files, 3,066.0 MB; into reference, quant, graph and corrections v1 |
| edgar_corpus | approved | allowed | trained | 5 files, 912.3 MB; into pretrain v1; the scaling study trained on it (44 result files, 0 weight files kept) |
| finqa | approved | allowed | processed | 3 files, 103.6 MB; into SFT v1, RL v1 and the instruct sets |
| convfinqa | approved | allowed | processed | 1 file, 17.5 MB; as above |
| tatqa | approved | research_only | processed | 3 files, 16.7 MB; as above |
| sp500_membership | approved | allowed | processed | 1 file, 5.5 MB; into reference v1 |
| sp500_current | approved | allowed | processed | 1 file, 0.1 MB; into reference v1 |
| frb_h15 | approved | allowed | processed | 1 file, 0.2 MB; into reference and quant v1 |
| bls_api | approved | allowed | processed | 4 files, 0.1 MB; into reference and quant v1 |
| finance_corpus.txt (own text) | n/a | allowed | evaluated | the Phase 1-2 character models were trained and evaluated on it |
| every other registry entry | | | proposed | nothing downloaded |

## Saved models

| Checkpoint | Vocabulary | Window | Step | Trained on |
|---|---|---|---|---|
| char_bigram/model.pt | 65 | 32 | n/a | finance_corpus.txt |
| nano_gpt/best.pt | 65 | 64 | 200 | finance_corpus.txt |
| nano_gpt/last.pt | 65 | 64 | 2,000 | finance_corpus.txt |
| nano_gpt_small/best.pt | 65 | 64 | 800 | finance_corpus.txt |
| nano_gpt_small/last.pt | 65 | 64 | 1,500 | finance_corpus.txt |

The scaling study kept 44 result files and no weights. Its largest training slice was 22,897,124 tokens.
The Phase 3.7 smoke test wrote checkpoints of a 2,106,624-parameter model after 20 steps. They test the
save, load and resume path. They are not a model to evaluate ([PHASE_4_READINESS.md](../evaluation/PHASE_4_READINESS.md)).
No financial model has been trained yet.

## Datasets added in Phase 3.7

| Dataset | What it is | Document |
|---|---|---|
| corrections v1 | Flags on reference facts (84 period ends after the filing date, 549 unexpected units, 165 revenue tags of 0, 583 flow figures without a start date) and both revenue rules for all 26,480 annual revenue groups, judged against the income statements | [FINANCIAL_DATA_QUALITY.md](../evaluation/FINANCIAL_DATA_QUALITY.md) |
| exclusions v1 | Records that must not choose a checkpoint | [CONTAMINATION_AUDIT.md](CONTAMINATION_AUDIT.md) |
| instruct pilot_v1 | 100 grounded instruction records, every figure re-checked against the raw SEC files | [INSTRUCTION_DESIGN.md](INSTRUCTION_DESIGN.md) |
| instruct sft_converted_v1 | SFT v1 train and dev in the same format, kept only where validation passes | [INSTRUCTION_DESIGN.md](INSTRUCTION_DESIGN.md) |

The frozen datasets (pretrain, SFT, RL and reference v1) were not modified in this phase. Every change
is a new versioned dataset that names what it reads.
