# Financial instruction design: quantmind-instruct/1 (Phase 3.7)

Written 2026-12-21. Code: `research/llm_lab/data/instruct.py` (the format, rendering and validation)
and `research/llm_lab/data/build_instruct_pilot.py` (the pilot and the conversion). Tests:
`tests/test_instruct.py`, `tests/test_build_instruct_pilot.py`. No model was trained on these records in
this phase.

## Why a new format

FinQA, ConvFinQA and TAT-QA give a report excerpt, a question and a reference answer. A grounded
financial assistant needs four things those sets do not record:

1. **Where each figure comes from.** The company, the period, the unit, and the filing it was read from.
2. **When it became public.** A question asked on 2017-02-01 must not be answered with a 10-K accepted
   on 2017-02-10.
3. **When not to answer.** A missing input, a period not yet reported, or a request for a forecast.
4. **A program that checks the answer.** Then a reward can be computed instead of judged.

## The record

```text
schema        "quantmind-instruct/1"
id, task      one of 13 task types (below)
synthetic     true only for made-up data; synthetic tickers contain a digit (QX1), sources start "synthetic:"
split         train | dev | test (the test split is sealed)
as_of         the moment the question is asked (UTC); no evidence item may be published after it
question      the user's question
evidence[]    {id "E1", kind, entity {ticker, name, cik}, field, value, unit, period {start, end,
               fiscal_year}, known_at (UTC), source_id (an SEC accession), form}
expected      {answer, unit, display, abstain, reason}
program       FinQA's program language over evidence ids: "subtract(E1, E2), divide(#0, E2)"
answer_text   the reference answer: prose with [E<n>] citations, a Program: line, an Answer: line
turns[]       later questions of a conversation, each with its own expected, program and answer_text
validation    {status, checks, verified_against}
provenance    {builder, built_at, sources, licence}
```

`to_messages()` renders a record as a chat for supervised fine-tuning. This is the first pilot record
exactly as a model would see it:

```text
[system] You are a careful financial analyst. Use only the evidence items given, each marked [E<n>].
Cite the items you use. Show any calculation on a line starting with 'Program:' over evidence ids.
Finish with a line starting with 'Answer:'. If the evidence does not answer the question, say
'Insufficient information' and name what is missing. Do not give buy or sell advice or forecasts.

[user] As of 2017-02-11T22:21:03Z.
Evidence:
[E1] DOVER Corp (DOV) | revenue | FY2016 (2016-01-01 to 2016-12-31) | $6,794.342 million | public 2017-02-10T22:21:03Z | sec:0000029905-17-000011
[E2] DOVER Corp (DOV) | revenue | FY2015 (2015-01-01 to 2015-12-31) | $6,956.311 million | public 2017-02-10T22:21:03Z | sec:0000029905-17-000011

Question: By how much did DOVER Corp's revenue grow from FY2015 to FY2016?

[assistant] DOVER Corp reported revenue of $6,794.342 million for FY2016 [E1] and $6,956.311 million for FY2015 [E2].
Program: subtract(E1, E2), divide(#0, E2)
Answer: -2.33%
```

Check it by hand: (6,794.342 − 6,956.311) / 6,956.311 = −161.969 / 6,956.311 = −0.023284, which prints as
−2.33%.

## The 13 task types

| Task | What it teaches | Pilot records |
|---|---|---|
| revenue_growth | growth of revenue between two fiscal years | 12 |
| margin | a profit margin (gross, operating, net) | 12 |
| cash_flow | operating cash flow, capital expenditure, free cash flow | 10 |
| debt | leverage and liquidity ratios | 10 |
| calculation | a figure computed from two or more evidence values | 8 |
| statement_comparison | the same measure for two companies or two years | 8 |
| multi_turn | a conversation whose later turns depend on earlier answers | 8 |
| earnings_interpretation | what reported results show, without causes the evidence does not state | 6 |
| risk_identification | rule-based risk flags with the values that trigger them | 6 |
| explanation | why a ratio changed, in terms of its parts | 6 |
| daily_briefing | a market briefing from a snapshot (synthetic fixtures only) | 6 |
| missing_information | a needed input is absent: say which, and do not guess | 4 |
| abstention | the question cannot be answered from the evidence (a later period, a forecast, advice) | 4 |

Two real abstentions from the pilot:

```text
Q: What was WELLTOWER INC.'s revenue for the fiscal year ended 2018-12-31?   (as of 2018-03-30)
A: Insufficient information: as of 2018-03-30, the annual report for the fiscal year ended 2018-12-31
   had not been filed; the latest revenue in the evidence is $4,316.641 million for FY2017 [E1].

Q: What was PNC FINANCIAL SERVICES GROUP, INC.'s free cash flow (operating cash flow minus capital
   expenditure) for FY2019?
A: Insufficient information: the evidence gives operating cash flow of $7,363 million [E1] for FY2019
   but no capital expenditure, so free cash flow cannot be calculated.
```

## Validation: what `validate()` refuses

A record is kept only if every check passes:

| Check | Refused when |
|---|---|
| schema | the schema is not `quantmind-instruct/1`, or the task is unknown |
| evidence ids | they are not unique, or not E1, E2, ... |
| evidence fields | a required field is missing |
| future leakage | an evidence item was published after `as_of` |
| synthetic marking | a synthetic record uses a real source id, a real record uses a synthetic one, or a synthetic ticker has no digit |
| units | the expected unit is not a known one |
| abstention | an abstention has an answer or no reason; a non-abstention has no answer |
| program | the program does not run, or gives another answer than `expected` (5-decimal rounding, FinQA's convention) |
| turns | a turn lacks its question, answer or expected value, or its program disagrees |
| grounding | the reference answer fails `eval/grounding.check` ([ANTI_HALLUCINATION.md](../evaluation/ANTI_HALLUCINATION.md)) |
| abstention wording | an abstention does not say "Insufficient information" |
| precision | the answer prints a figure more precisely than the prompt shows it |

The precision rule was added in this phase, after a defect in the first pilot build. The prompts printed
"$6,794 million" while the answers printed "$6,794.342 million". A model trained on that pair learns to
add digits the evidence does not show. Now `human()` prints every value exactly, and `validate()`
refuses any answer whose figure needs more digits than the prompt line shows. The test
`test_an_answer_may_not_print_a_figure_more_precisely_than_the_prompt` checks this.

## The 100-record pilot (`artifacts/datasets/instruct/pilot_v1/`)

| Measure | Value |
|---|---|
| Records | 100: 94 from real SEC filings, 6 synthetic briefings |
| Companies, filings | 54 and 54 |
| Fiscal years | 2015 to 2022 (the synthetic records use 2028 to 2030) |
| Later turns | 16 |
| Abstentions | 8 (4 missing_information, 4 abstention) |
| Built as planned | every task count met (`short_of_plan` is empty) |

Each real record is re-checked by a second code path (`build_instruct_pilot.verify`) against the raw
SEC files, `companyfacts.zip` and `submissions.zip`, not against the reference tables it was built
from. Its checks:

- every figure is found by tag, unit, period and accession;
- the acceptance time matches the submissions file;
- no 10-K/A was public by `as_of`;
- the answer is recomputed from the raw figures.

All 100 records pass `validate()` under the current rules.

## Converting the 27,418 SFT records (`artifacts/datasets/instruct/sft_converted_v1/`)

`from_sft()` turns every SFT v1 train and dev record into the new format and keeps its program. The
existing examples are reused, not rewritten. TAT-QA records carry no date, so their `as_of` is the
conversion time, and the record's checks say so.

The conversion is also a measurement of the grounding verifier on human-written references. "Held out"
here means not read while the verifier's rules were written or fixed. The records are the SFT train and
dev splits; the sealed SFT test split was not opened, so no figure here is a test-set result.

| Pass | Rules | Rejected | Verifier false rejections |
|---|---|---|---|
| First (held out, except every 40th train record) | before the fixes | 108 of 27,418 | 64 of 26,810 held-out records = 0.239% (classified one by one) |
| Current | after the fixes | 46 of 27,418 | 2 of 27,418 (0.007%): the table-header scale and a quoted "price target", both left from the 64. Not held out: these records were read while fixing the rules |

Classification of the first pass's 108 rejections (`artifacts/eval/phase_3_7/convert/first_pass_rejections.json`):

| Class | Records | Now |
|---|---|---|
| verifier defect: leading-dot decimal ("$ .76") | 16 | fixed |
| verifier defect: an average's or a year range's own count used as a divisor | 15 | fixed |
| verifier defect: an input printed with the other sign | 10 | fixed |
| verifier defect: an accounting term or a forecast restated from the source | 9 | fixed |
| verifier defect: two-digit fiscal year ("FY18") | 6 | fixed |
| verifier defect: a year printed in the evidence used as an input | 3 | fixed |
| verifier defect: a currency code against the figure ("HKD373.33") | 2 | fixed |
| verifier defect: years in a sentence answer read as −2020 | 1 | fixed |
| correct: a computed figure with no calculation shown | 40 | still rejected |
| correct: a count with no list or calculation | 1 | still rejected |
| correct: divides by a count the evidence does not give ("1,210/11") | 1 | still rejected |
| correct: a date computed from a term, with no calculation | 1 | still rejected |
| verifier limitation: the scale appears only in a table header | 1 | still rejected |
| kept strict: "price target" quoted from a vesting condition | 1 | still rejected |
| ambiguous: sign convention ("cash used ... increased $43 million" answered −43) | 1 | still rejected |

### From the 64 false rejections to the 2 that remain

| Verifier false rejections in the held-out first pass | Records |
|---|---|
| all | 64 of 26,810 = 0.239% |
| fixed: the eight verifier defects above | 62 |
| remaining: verifier limitation, the scale is only in a table header | 1 (TAT-QA, train) |
| remaining: kept strict, "price target" quoted from a vesting condition | 1 (TAT-QA, dev) |

The 64 came from both splits: 57 train (TAT-QA 42, ConvFinQA 10, FinQA 5) and 7 dev (TAT-QA 6, FinQA 1).
All 108 first-pass rejections, less the 62 fixed, leave the 46 still rejected:

- 43 correct rejections: 39 held out and the 4 of the tuning sample;
- 1 ambiguous answer (the sign convention; TAT-QA dev). It is not counted as a false rejection, because
  the answer is right under one convention and wrong under the other;
- the 2 remaining false rejections.

The scope of the 2 that remain:

- **In the data.** Each is one reference: 1 of 24,312 train references and 1 of 3,106 dev references.
  Both are left out of the converted set, so the 24,270 train and 3,102 dev records do not contain them.
- **As a rate.** The current rules refuse 2 of the 27,418 correct references (0.007%). That rate comes from
  records read while fixing the rules. The held-out figure is the first pass's 0.239%.
- **In the reward.** Reward v2 calls the same check. Under the current rules it refuses 0 of 8,111 correct
  RL dev answers and 0 of 18,149 correct RL train answers, so neither case arose there. A model answer that
  restates a header-scaled figure in full units (620000000 for 620 in a "$m" table), or quotes "price
  target" from a source, would still be refused.

Compared by record id, the 46 still rejected are exactly the first-pass rejections not classed as a fixed
defect, so the fixes added no new rejection. Two intermediate builds each added one:

- "Answer: from 2029 through 2037" became a future-period leak, because the format label "Answer" counted as a
  word of the sentence. The label is now ignored.
- After the one-sentence cause rule (fixed from the RL train misses), a TAT-QA dev answer that copies three
  table row labels, separated by semicolons, was refused. The first label states a cause ("…, primarily due to
  …"), and the cause ran on past the semicolon into the next rows. A cause now ends at a semicolon. The test
  uses invented rows of the same shape, because TAT-QA's text is not republished here.

Each fix has a test.

Programs: 14,320 of the train records and 1,438 of the dev records have one. 13,989 and 1,418 of these
reproduce the stated answer. The rest give another value (115 and 15), or need the table or fail (216
and 5).

Grounding rates of these references, measured on the text as converted:

| Split | References with a violation | Figures with no support |
|---|---|---|
| train | 42 of 24,312 (0.17%) | 41 of 24,161 (0.17%) |
| dev | 4 of 3,106 (0.13%) | 3 of 3,079 (0.10%) |

Almost all come from TAT-QA (41 of the 42 train cases), whose span answers often state a computed
figure without its calculation. These are rates of the human-written references under this verifier.
They are not a model's hallucination rate, and no model has been trained to measure one.

## Limitations

- The pilot covers 54 companies and 8 fiscal years. It tests the format and the verifier, not coverage.
- `daily_briefing` records are synthetic by design ([BRIEFING_SCHEMA.md](BRIEFING_SCHEMA.md)). No price
  data is licensed for training.
- TAT-QA has no dates, so its `as_of` is the conversion time and the future-leakage check is weaker for it.
- The program language is FinQA's. It rounds every step to 5 decimals, so a reference value of 0.019467
  runs as 0.01947. `validate()` allows for this.
