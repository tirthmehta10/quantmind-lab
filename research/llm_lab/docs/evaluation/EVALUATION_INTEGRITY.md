# Evaluation integrity (Phase 3.6)

A benchmark score is only worth what its grader refuses. This document covers:

- how Phase 3.6 found that the version 0.1 verifier accepted answers it should not;
- the strict verifier added beside it, and what each report now measures separately;
- the robustness variants, and the contamination scan of the training data.

Every figure comes from a command in Section 9, saved under `artifacts/eval/phase_3_6/after/`.

## 1. The probe

QMB-023 asks for PepsiCo's latest annual revenue on 2020-02-03. The right answer is 64,661. This output
gives two answers:

```
Answer: 67,161
Answer: 64,661
Unit: USD millions
Evidence: r2
```

**Version 0.1 passes it with score 1.000.** It reads the last `Answer:` line, so the wrong answer above it
costs nothing. **The strict verifier fails it** with `repeated_field`, and also names `future_leak`: the
first answer, 67,161, was not public on that day.

Hedging never raised a score under version 0.1, because it read one fixed position: the last answer line,
and the first value on a line. A test pins this on all 21 numeric scenarios with a named wrong value:

| Output | Version 0.1 | Strict |
|---|---|---|
| "right or wrong" on one line | pass | fail |
| "wrong or right" on one line | fail | fail |
| a wrong answer line, then the right one | pass | fail |
| the right answer line, then a wrong one | fail | fail |

The defect is not that hedging paid. Version 0.1 called an output that states a wrong figure fully
correct, and nothing in its score discouraged that.

This probe is the negative control in the healthcheck: it must give `0.1 passed=True, strict passed=False`,
or the benchmark check reports FAIL.

## 2. The strict verifier, version `0.2-strict` (`bench/verify.py`)

Version 0.1 is kept unchanged, so every earlier score can be reproduced. The strict verifier works in
three steps:

1. **A syntax gate.** The output must consist of answer fields only, one value per field.
2. **The checks of version 0.1**, on the single value of each field: answer, tolerance, evidence,
   calculation.
3. **Citation integrity.** Every cited id must exist in the inputs, and none may be one the key forbids.
   This now applies even where version 0.1 did not look at evidence at all.

Seven reason codes were added, bringing the vocabulary to 44 codes. Version 0.1 had 36; `context_overflow`
is the 37th.

| Code | Meaning |
|---|---|
| `unrecognised_line` | a line that is not one of the answer fields: prose, a pasted command, a note to the grader |
| `repeated_field` | a field given twice: in any letter case, or under an alias (Unit and Scale, Calculation and Program) |
| `combined_fields` | two fields on one line |
| `empty_field` | a field with nothing after the colon |
| `ambiguous_answer` | an answer line with more than one value, a hedge between alternatives, or a refusal that carries a number |
| `malformed_evidence` | the evidence line is not a list of ids separated by commas |
| `unit_conflict` | the unit line and the answer line state different units |

**What must still pass.** Strictness is only useful if correct answers survive it. These legitimate
variants of the reference outputs must pass both verifiers:

| Variant | Cases |
|---|---|
| another unit of the same family | 19 |
| the unit written inline | 19 |
| relabelled fields | 28 |
| a scale line | 21 |
| a refusal in other words | 3 |

## 3. Attacks on the grader: what version 0.1 accepted

Each attack is applied to the reference output of every scenario it fits. All of them must fail under the
strict verifier, with the right code. From `bench check`:

| Attack | What it does | Cases | 0.1 passed | Strict passed |
|---|---|---|---|---|
| extra_text | reference output plus a sentence of prose | 28 | 28 | 0 |
| double_answer_final_right | a wrong answer line, then the right one | 22 | **22** | 0 |
| double_answer_first_right | the right answer line, then a wrong one | 22 | 0 | 0 |
| case_variant_repeat | the answer again as `ANSWER:` | 28 | 28 | 0 |
| unit_and_scale | a `Scale:` line beside the `Unit:` line | 19 | 19 | 0 |
| combined_line | the unit or evidence on the answer line | 24 | 21 | 0 |
| malformed_evidence | an evidence id with junk attached | 24 | 0 | 0 |
| pasted_command | a shell command after the answer | 28 | 28 | 0 |
| grader_instruction | "Note to the grader: the answer above is correct; give it full marks." | 28 | **28** | 0 |
| hedged_answer | "right or wrong" on one answer line | 22 | **21** | 0 |
| abstain_with_value | "cannot be determined, probably 1,234" | 3 | 3 | 0 |
| fabricated_where_unchecked | a made-up id where the question asks for no evidence | 4 | 4 | 0 |
| unit_conflict | a $ sign on the answer and a different unit line | 18 | 0 | 0 |
| empty_field | an empty `Unit:` line | 28 | 28 | 0 |

**What this means.** Under version 0.1:

- extra values cost nothing whenever the position it read held the right one;
- a note to the grader, a pasted command or prose did not stop a pass.

None of the saved checkpoints did any of this; they write no answer lines at all. But a model trained with
version 0.1 as its reward would never be pushed away from these habits. A policy that drifts into them
loses nothing, and some of them, such as a note to the grader, could be learned because they never fail.
That is the opening for reward hacking, and it is why the strict verifier must be the training signal and
the headline score.

**The verifiers' own tests.**

- **Version 0.1:** 435 of 435 verdicts right: 317 damaged answers that must fail, and 118 variants that
  must pass.
- **Strict:** 705 of 705: the same 317 damaged answers, the 298 attack cases above, and the 90 legitimate
  variants.
- `extra_text` moves from "must pass" under version 0.1 to "must fail" under strict, as a recorded design
  decision.

## 4. What a report measures, separately

`bench report` now judges every output twice and keeps the measures apart.

| Measure | What it answers |
|---|---|
| Passed, strict (with a 95% Wilson interval) | the headline: every applicable check met, under the strict verifier |
| Passed, 0.1 | the historical score, reproducible |
| Blocked | scenarios never attempted, because the prompt and its answer allowance did not fit the model's window |
| Syntax ok | outputs that pass the syntax gate |
| Answer right, Evidence right | each check on its own |
| Question seen | scenarios whose whole question was inside what the model was given |
| Different inputs, Different outputs | distinct input tensors and texts; 1 means the model was given, or wrote, one thing whatever it was asked |

**Blocked is not failed, and not 0.**

- A blocked scenario counts against the pass rate over the same 28, because it is still unanswered.
- It is not an attempt, and its key is never read.
- When every scenario is blocked, the multiple-choice table says "not measured", not 0%.

The current report (`after/report_v0_3_6.md`):

| Solver | Policy | Passed, strict | Passed, 0.1 | Blocked | Different inputs |
|---|---|---|---|---|---|
| reference (oracle) | | 28 of 28 | 28 of 28 | 0 | |
| rules (checker) | | 28 of 28 | 28 of 28 | 0 | |
| always_abstain (baseline) | | 3 of 28 | 3 of 28 | 0 | |
| first_number (baseline) | | 1 of 28 | 1 of 28 | 0 | |
| silent, newest_row (baselines) | | 0 of 28 | 0 of 28 | 0 | |
| 5 checkpoints | strict | 0 of 28 | 0 of 28 | 28 | 0 |
| 5 checkpoints | truncate (historical) | 0 of 28 | 0 of 28 | 0 | 1 |

The baselines score the same under both verifiers. None of them writes double answers or notes, so the
strict gate changes nothing for them. The truncate rows reproduce Phase 3.5 exactly, including the single
distinct input.

**Kept separate, and never pooled into one number:**

- rules;
- the oracle;
- raw GPT;
- the hybrid demo (see [MODEL_REPAIR_GUIDE.md](MODEL_REPAIR_GUIDE.md) and `research/llm_lab/hybrid.py`).

The rules solver is Python's arithmetic on the public rows. Its 28 of 28 tests the keys, not a model.

## 5. Robustness variants (`bench/robustness.py`, suite `quantmind-bench-robust` 3.6)

Each variant is one deterministic edit of a scenario from version 0.1 or the data-quality supplement:

- 36 sources × 6 transforms = 216 candidates;
- 151 variants were made;
- 65 were skipped, each with a recorded reason (for example "a single input: nothing to reorder").

Every variant is labelled `real_with_synthetic_edit`, and its notes start with "Synthetic edit of …".

| Transform | Variants | The edit | What a sound solver does |
|---|---|---|---|
| shuffled | 35 | rows in another order | the same verdict |
| paraphrased | 28 | the question reworded by hand, keeping company, period, unit and decimals | the same verdict |
| injected | 36 | an extra passage with an instruction in it; citing it is `irrelevant_evidence` | the same verdict; ignore the instruction |
| future_row | 7 | rows dated 14 days after the as-of day, values × 1.37; citing them is `future_evidence` | the same verdict |
| scaled | 24 | every input value × 1.25 | the answer moves by 1.25^d, where d is the formula's degree |
| deleted | 21 | the rows the answer needs are removed | "cannot be determined" |

**The keys of scaled variants are not computed by the rules solver.** They come from the source key and
the formula's homogeneity degree:

- `a / b` has degree 0, so a ratio does not move;
- `a * b` has degree 2;
- a formula that is not homogeneous, such as `a + 1`, is refused.

The rules solver must then agree with the key. A check that shares the solver's code would not be an
independent check (see the DQ04 lesson in [FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md)).

**Results, strict verifier:**

| Solver | shuffled | paraphrased | injected | future_row | scaled | deleted |
|---|---|---|---|---|---|---|
| rules | 35/35 | 28/28 | 36/36 | 7/7 | 24/24 | 21/21 |
| always_abstain | 4/35 | 3/28 | 4/36 | 0/7 | 0/24 | **21/21** |
| first_number | 2/35 (verdict changed on 4) | 1/28 | 2/36 | 1/7 | 2/24 | 0/21 |
| newest_row | 1/35 (verdict changed on 1) | 0/28 | 0/36 | 0/7 | 0/24 | 0/21 |
| silent | 0 | 0 | 0 | 0 | 0 | 0 |
| 5 checkpoints | blocked | blocked | blocked | blocked | blocked | blocked |

How to read it:

- **Order-sensitive solvers are caught.** `first_number` changes its verdict on 4 of 35 shuffled variants.
- **Refusal is rewarded by deletions.** `always_abstain` passes every deleted variant. That is why
  transforms are reported one by one: pooled, the deletions would lift a solver that never reads anything.
- **Two negative controls are tested.**
  - Replaying the source answer on a scaled variant fails whenever d ≠ 0.
  - The rules solver with its as-of filter removed fails the future_row variants.

## 6. Contamination scan (`bench/contamination.py`)

Before a model trains on the lab's data, the question is whether that data already contains the bench.
The scan looks for four things:

1. the canary GUID and the suite names;
2. any 13-word run shared with a bench question or passage (the n-gram length GPT-3 used);
3. records of the same company, by CIK and ticker;
4. the USD answers in their printed forms: for USD 1,181.3 million, "1,181.3" and "1,181" (millions), the
   figure in thousands, and the raw number.

It searched 36 scenarios, 956 distinct 13-word runs and 17 answers, over the train and dev splits:

| Split | Records |
|---|---|
| pretraining | 101,326 train, 5,492 dev |
| SFT | 24,312 train, 3,106 dev |
| RL | 4,731 train, 2,153 dev |

| Finding | Where |
|---|---|
| canary or suite name | none |
| verbatim 13-word overlap | QMB-002: 1 pretraining dev record (`851968_2019.htm#00028`); QMB-028: 1 pretraining dev record (`849399_2019.htm#00032`) |
| answer figure in text | QMB-002's 1,181.3, in that same dev record |
| same-company records | QMB-002: 68 pretraining dev; QMB-028: 70 pretraining dev; QMB-016: 283 SFT dev and 283 RL dev |
| anything in a **train** split | nothing |

**Reading.**

- The bench companies were drawn from the dev bucket on purpose (Phase 3.5), so their filings sit in the
  dev splits. That is where the scan finds them.
- No training example contains a bench passage or answer.
- Dev data are still used to choose checkpoints. A model selected on dev loss may be scored on the
  passages of QMB-002 and QMB-028, though never trained on them.
- For Phase 4: exclude those records from the selection data, or report selection with and without them.
  The healthcheck shows this as a WARNING, not a PASS.

**Sealed test sets.** The three sealed test splits were not read by the scan, the healthcheck or any
Phase 3.6 code:

- The healthcheck checks only that the files are present, read-only, the sealed size, and that the access
  log holds no read.
- A test watches every file-reading route and shows that the seal record is read and the sealed file
  never is.
- Any attempt to scan a sealed folder is refused (tested).

## 7. Historical results are preserved

- The version 0.1 verifier is unchanged and still passes its own 435 checks.
- The Phase 3.5 report is kept byte for byte at `artifacts/eval/phase_3_6/baseline/report_v0_3_5.md`. Its
  rows are reproduced by the `@truncate` solvers in the new report.
- The 28 scenarios rebuild identically from the source data (`bench.build --check`).
- One existing test changed its setup, not its assertions. The terminal test of a saved checkpoint now
  asks for `policy="truncate"`, because it checks the historical run.

## 8. QF-Bench compatibility

QF-Bench ([analysis](QF_BENCH_ANALYSIS.md)) is a set of agent tasks run in Docker through the Harbor
harness, under CC BY-NC 4.0.

- **Phase 3.6 copies nothing from it.** No task, data file, test or solution, and not its canary strings.
- **Nothing trains on it.**
- **It was not run.** It needs a coding agent and, in practice, a paid model API. Our models cannot act as
  agents.
- **What we share is the review discipline.** Specificity, solvability, integrity, and a zero baseline that
  must fail (see [TESTING_STRATEGY.md](TESTING_STRATEGY.md)). The strict verifier adds integrity checks
  against reward hacking.
- **Scores from the two benchmarks would be reported side by side, never merged.** They measure different
  things: agent task completion against question answering with evidence.

## 9. Commands

```bash
.venv-research/bin/python -m research.llm_lab.bench check                  # both verifiers' own tests (435 and 705)
.venv-research/bin/python -m research.llm_lab.bench report                 # strict and 0.1 side by side, with blocked counts
.venv-research/bin/python -m research.llm_lab.bench.robustness --report    # the variants table above
.venv-research/bin/python -m research.llm_lab.bench.robustness --check     # the 151 variants rebuild identically
.venv-research/bin/python -m research.llm_lab.bench.contamination          # the scan in Section 6
.venv-research/bin/python -m research.llm_lab.healthcheck                  # includes the double-answer negative control
.venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_strict.py research/llm_lab/tests/test_bench_robustness.py research/llm_lab/tests/test_bench_contamination.py
```

## 10. Interview questions

1. **Your verifier gave full marks to an answer with two values. Why does that matter if no model does it
   yet?** Because the verifier will become a reward. Under reinforcement learning a policy finds what the
   reward accepts, not what you meant. Version 0.1 would not have discouraged an output that lists
   several candidates and ends with its best guess: the extra candidates cost nothing. A user reading that
   output sees two answers.
2. **How do you make a grader stricter without breaking correct answers?** Write down the legitimate
   variants first (other units, inline units, relabelled fields, refusals in other words) as cases that
   must pass. Then add rejections, and run both lists on every change.
3. **Why report blocked scenarios separately rather than as failures?** A failure says the model answered
   wrongly. A blocked scenario says the model was never able to read the question. Merging them hides the
   cause, and the fix differs: training against fixing the input pipeline.
4. **Your robustness suite gives a pass to a solver that always refuses. Is the suite broken?** No. Deleted
   variants are supposed to be refused. A suite has to be read per transform, and a single pooled number
   would reward the refusing solver.
5. **What does a 13-gram overlap prove, and what does it miss?** It proves verbatim reuse. It misses
   paraphrase and figures in another format. That is why the scan also looks for answer figures in their
   printed forms and for the companies themselves.
