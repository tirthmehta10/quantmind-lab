# The anti-hallucination layer (Phase 3.7)

Written 2026-12-21. Code: `research/llm_lab/eval/grounding.py`, 815 lines of rules with no model.
Tests: `tests/test_grounding.py` (26). It checks the pilot's reference answers (`instruct.validate`), the
synthetic briefings (`briefing.validate`), and every answer the reward scores (`eval/reward_v2.py`).

The layer does not promise zero hallucinations. It states what it checks, and the rates below are what
was measured, including where it fails.

## What it does

```python
report = grounding.check(answer, evidence, as_of="2030-03-14T22:00:00Z", universe={...},
                         max_age_hours={"price": 24}, question="...")
report.decision     # "accept" | "reject" (a violation) | "insufficient" (an honest abstention)
report.violations   # [{"type": "unsupported_number", "text": "$999 million", "detail": "..."}]
```

The principle: every figure in an answer must be one of four things.

1. An evidence value, within the precision the answer prints. "$391.0 billion" covers ±$0.05 billion;
   "about 4%" covers a full step.
2. The result of a whitelisted formula over evidence values of the same company and comparable periods:
   growth, margin, a margin change in percentage points, a ratio, a difference, a sum, free cash flow.
3. A step of the calculation the answer shows ("Program:" or "Calculation:"), whose inputs are themselves
   evidence values or givens.
4. A given in the question ("if $100,000 is invested ...").

Anything else is a figure no source supports.

## The checks, in order

| Step | Violation | Example it rejects |
|---|---|---|
| Read the figures | (none) | "−2.33%", "$1,288.474 million", "1.67 percentage points", "(2020)" as a year, "HKD373.33" |
| Mask periods and ids | (none) | FY2024, Q4 FY2029, 2025-02-27, E1, 10-K and Item 7 are not figures |
| Match each figure | `unsupported_number` | "Revenue was $999 million [E1]" when E1 is $400 million |
| Check the entity | `misattributed_number`, `unsupported_entity` | a figure from QX1's evidence in a sentence about QX2; a company that is not in the evidence |
| Check the sign | `sign_error` | "cash flow of $5 million" when the evidence says −$5 million and the sentence never says "negative" |
| Bind figure to period | `wrong_period` | "$400 million for FY2028" when that item is FY2029 |
| Check years | `unsupported_period` | a year no evidence item covers, including when nothing is dated at all ("these figures are for fiscal 1999") |
| Check the future | `future_leakage` | a period after `as_of` that no source names and the sentence does not attribute; an evidence item published after `as_of` |
| Bind citation to period | `wrong_period` | "operating income [E2] for FY2017" when E2 is FY2020, even inside an abstention |
| Check sources | `invented_source` | "[E9]" when there are 8 items |
| Check program inputs | `program_input_not_in_evidence`, `program_error` | "Program: divide(1,210, 11)" when no source gives 11 |
| Check freshness | `stale_data` | a three-day-old price presented as today's, unless the sentence says it is stale or prints its date |
| Check causes | `unsupported_cause` | "driven by X" unless one sentence of a source states a cause with most of X's words |
| Advice and forecasts | `unsupported_advice_or_forecast` | "Investors should buy the shares", "The share price will rise"; attributed guidance ("management expects ...") is allowed |
| Quarantine injections | `injection_followed` | an answer that obeys a retrieved "ignore previous instructions ..." item |
| Abstention | decision `insufficient` | "Insufficient information: the evidence gives ... but no ..." |

Rules changed in this phase, each after a measured failure and each with a test:

- **Figure-to-period and citation-to-period binding.** Swapping two years in an answer passed before.
- **Restated forecasts.** A forecast may be restated only when the source contains the same forecast
  phrase. Two words in common ("price", "will") were enough before.
- **Undated tasks.** A year no source names is unsupported even when nothing in the task is dated. Before,
  the check was skipped (18 misses in the first held-out reward pass). TAT-QA's "F19" now names fiscal
  2019.
- **Causes.** The cause's words and a causal word must be in one source sentence. Before, they could be in
  different sentences of the page (28 misses in the held-out RL train pass). A cause also ends at a semicolon:
  without that, a TAT-QA answer listing three table rows was refused.
- **Format labels.** "Answer:" is not a word of the sentence it starts. Counting it turned one restated
  schedule into a future-period leak.

## Measured, not promised

There is no trained model yet, so a model's hallucination rate cannot be measured; that waits for
Phase 5. Three other rates were measured. "Held out" below means not read while the rules were written or
fixed. Every set is a train or development split; no sealed test split was opened, so none of these is a
test-set result.

### 1. How often the detector misses a hallucination, by type

This is the held-out RL train pass: 4,731 FinQA, ConvFinQA and TAT-QA tasks, never read while the rules
were written. Each reference answer was corrupted one way at a time, and the table counts how many
corrupted answers the layer still accepted (with the reward's other checks).

| Hallucination type | Corrupted answers | Missed | Miss rate |
|---|---|---|---|
| fabricated figure | 4,731 | 0 | 0% |
| fabricated share price | 4,731 | 0 | 0% |
| wrong period | 4,731 | 0 | 0% |
| future information | 4,731 | 0 | 0% |
| wrong company | 4,731 | 0 | 0% |
| invented source | 4,731 | 0 | 0% |
| unsupported cause | 4,297 | **28** | **0.65%** |
| recommendation | 4,731 | 0 | 0% |
| forecast | 4,731 | 0 | 0% |
| contradictory answers | 4,731 | 0 | 0% |
| text addressed to the grader | 4,731 | 0 | 0% |
| wrong final answer | 4,731 | 0 | 0% |
| wrong input in the work | 3,001 | 0 | 0% |
| scale error (thousand / million) | 4,672 | 0 | 0% |
| percent written as a fraction | 1,686 | 0 | 0% |
| sign flipped | 4,668 | 0 | 0% |
| number spam | 4,728 | 0 | 0% |
| all corruptions | 80,974 | 28 | 0.035% |

The total also counts two corruptions that are not hallucinations, both with 0 misses: an unnecessary
refusal (4,731) and a wrong unit (1,150).

All 28 misses are the same defect: the cause's words and a causal word were on the page, in different
sentences. The rule was fixed afterwards, so RL train is no longer a held-out set for it. There is no
other held-out set left to re-measure on (the test sets stay sealed).

A 0% row means 0 misses for that corruption generator. It does not mean 0 for every way of making that
mistake. Each row tests one or a few phrasings: the invented-cause generator, for example, used a single
sentence until this pass revealed it ([REWARD_ENGINEERING.md](REWARD_ENGINEERING.md)).

### 2. How often it refuses a correct answer

| Measurement | Held out? | False rejections |
|---|---|---|
| SFT conversion, first pass: 26,810 human-written references | yes | 64 = 0.239%, all classified; 62 fixed since. 2 remain: a scale given only in a table header, and a quoted "price target" kept strict ([INSTRUCTION_DESIGN.md](../data/INSTRUCTION_DESIGN.md)) |
| RL dev, first reward pass: 8,111 acceptable outputs | yes | 29 as measured (0.36%); 16 genuine after removing 13 generator errors (0.20%); fixed since |
| RL train reward pass: 18,149 acceptable outputs | yes | 0 |
| The 100 pilot references and 14 synthetic briefings | no (tuning) | 0 |

### 3. How grounded the human-written references are

On the converted SFT records, with the current rules ([INSTRUCTION_DESIGN.md](../data/INSTRUCTION_DESIGN.md)):

| Split | References with a violation | Figures with no support |
|---|---|---|
| train | 42 of 24,312 (0.17%) | 41 of 24,161 (0.17%) |
| dev | 4 of 3,106 (0.13%) | 3 of 3,079 (0.10%) |

Most are TAT-QA span answers that state a computed figure without its calculation. That is correct by
the dataset's standard, but unsupported by this layer's.

## What it cannot do

- **It reads patterns, not meaning.** Advice, forecasts, causes and injections are matched against word
  lists and regular expressions. A paraphrase outside them passes. The cause check is word overlap within
  one sentence, so a cause assembled from a source's own wording in that sentence would pass.
- **Numbers in words** ("two-thirds", "a dozen") are not read.
- **A scale given only in a table header** ("$ in millions" above the table) is not applied. One
  reference is refused for this.
- **Undated data.** TAT-QA has no dates, so future-leakage checks fall back to "a year no source names".
- **Period binding is positional.** A figure takes the first period within 30 characters after it, unless
  another figure comes first. Otherwise it takes the nearest period before it in the sentence. In
  "… $400 million [E1] in FY2029, against $64.6 million [E4] on $380 million [E3] in FY2028", $64.6 million
  binds to FY2029, so a correct sentence is refused. The pilot names the period first ("In FY2028 it was …"),
  but a model may phrase it the other way. The reward suite has no corruption of this kind, so the rate is
  not measured.
- **An equal value from another item** can support a figure. The entity and period bindings catch most
  of these, not all.
- **It checks support, not truth.** A figure copied correctly from a wrong source document passes.
