# Phase 3.6: why every checkpoint gave the same answer to all 28 questions

Phase 3.5 reported that the five saved checkpoints passed 0 of 28 bench scenarios, and that each one wrote
the same text for all 28. This document explains why. Measurements come first, then the explanation, then
the repairs. Every number here was produced by a command listed at the end.

Companion documents:

- [MODEL_REPAIR_GUIDE.md](MODEL_REPAIR_GUIDE.md): the repairs, with their maths and tests.
- [CONTEXT_WINDOW_EXPLAINED.md](CONTEXT_WINDOW_EXPLAINED.md): what a longer window would cost on this laptop.
- [FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md): the revenue mapping, AvalonBay and PepsiCo.
- [EVALUATION_INTEGRITY.md](EVALUATION_INTEGRITY.md): the strict verifier, robustness variants and contamination.
- [PHASE_4_READINESS.md](PHASE_4_READINESS.md): what is ready for Phase 4, and what is not.
- [QuantMind_Repair.md](QuantMind_Repair.md): the repair brief this phase followed.

## 1. The symptom, reproduced

The baseline was saved before any behaviour changed, in `artifacts/eval/phase_3_6/baseline/`:

- the Phase 3.5 report, regenerated;
- the preflight trace;
- `bench check` (435 of 435);
- `test_guards.py` (54 PASS).

The preflight script from the repair brief (`research/llm_lab/tools/quantmind_preflight.py`) exited with
code 2, which means a blocker. Its trace:

```
Public prompts: 28. Distinct full texts: 28. Distinct final 64 characters: 1.
  nano_gpt:best 0/28 passed, 1 distinct output(s)          (the same for all five checkpoints)
First integer input, nano_gpt:best. 1/28 distinct. Lengths [64]
BLOCKED  Different scenarios share an identical first input. Inspect truncation.
```

## 2. What each checkpoint actually read

For every scenario and checkpoint, `research.llm_lab.bench.context` encodes the real prompt with the real
tokenizer and records which part of it lands inside the model's window. The table covers the four scenarios
the brief named first, for the model `nano_gpt:best`. The other 24 scenarios and the other checkpoints
behave the same way.

| Scenario | Model input, characters | Encoded tokens | Visible tokens | Retained | Question visible | Rows and passages visible | Unknown characters |
|---|---|---|---|---|---|---|---|
| QMB-001 | 2,016 | 2,016 | 64 | 3.2% | no | 0 of 9 rows | 55 |
| QMB-010 | 1,722 | 1,722 | 64 | 3.7% | no | 0 of 6 rows | 40 |
| QMB-023 | 1,301 | 1,301 | 64 | 4.9% | no | 0 of 3 rows | 36 |
| QMB-028 | 2,084 | 2,084 | 64 | 3.1% | no | 0 of 4 rows, 0 of 1 passage | 53 |

The model input is the rendered prompt plus the two-character separator before the answer. A character
model encodes one token per character, so the two counts are equal. "Unknown characters" are characters
that are not in the model's vocabulary; there are 30 to 58 of them per prompt. Over all 28 scenarios the
inputs are 1,086 to 2,084 characters long, and the share retained is 3.1% to 5.9%.

Summary over all 28 scenarios, per checkpoint, under the Phase 3.5 behaviour:

| Checkpoint | Window | Distinct inputs | Distinct responses | Question visible | Evidence visible | Passed |
|---|---|---|---|---|---|---|
| char_bigram:model | 1 | 1 | 1 | 0 of 28 | 0 of 28 | 0 |
| nano_gpt:best | 64 | 1 | 1 | 0 of 28 | 0 of 28 | 0 |
| nano_gpt:last | 64 | 1 | 1 | 0 of 28 | 0 of 28 | 0 |
| nano_gpt_small:best | 64 | 1 | 1 | 0 of 28 | 0 of 28 | 0 |
| nano_gpt_small:last | 64 | 1 | 1 | 0 of 28 | 0 of 28 | 0 |

The input that `nano_gpt:best` received for QMB-023, decoded back to text:

```
" the numbers you used, where the question asks you to show it.\n\n"
```

That is the end of the answer contract that closes every prompt. The PepsiCo question, its as-of date and
its rows were all cut away before the model saw anything.

## 3. The cause, step by step

1. **Every prompt ends with the same text.** Every rendered prompt ends with the answer contract, the
   instructions on how to write `Answer:`, `Unit:`, `Evidence:` and `Calculation:`. Its last 64 characters
   are identical in all 28 prompts.
2. **The solver kept only the last 64 tokens, silently.** The Phase 3.5 model solver did `ids[-context:]`
   before calling the model. The model itself is safe: `QuantMindNanoGPT.forward` raises an error when it
   is given more than `block_size` tokens. The cut happened one layer above it, where nothing checked or
   reported it.
3. **Evaluation was deterministic.** Each run used evaluation mode (dropout off) and greedy decoding, which
   always takes the most likely next token. The output is then a fixed function of the input:

   ```
   output_i = f(input_i)          f deterministic
   input_1 = input_2 = ... = input_28    (step 2)
   =>  output_1 = output_2 = ... = output_28
   ```

   One distinct input can only give one distinct output. The identical answers were never a sign of a
   broken model. They were the expected result of a broken input.

Why it went unnoticed: the score was 0 of 28 either way. A model that cannot answer and a model that never
saw the question look the same in a pass rate. Only an audit of the input tells them apart.

## 4. Confirmed defects, and what was done

| # | Defect | Evidence | Repair |
|---|---|---|---|
| D1 | Silent truncation of prompts in the model solver | 1 distinct input of 28 for every checkpoint | Strict context policy: a prompt that does not fit, with its answer allowance, is blocked before generation with the code `context_overflow`, and counted over the same denominator. The old behaviour survives as a labelled historical solver (`name@truncate`) |
| D2 | The Phase 3 scaling study saved no model weights | Its `.npz` files hold per-chunk losses (`*_nll`, `*_tokens`, `*_bytes`, `*_cik`) and no tensors; `run_arm` kept the best state in memory only | `training/checkpointing.py` (best and latest, optimizer, schedule, RNG, step, config, tokenizer and dataset identity, atomic writes, safe loading) and `scaling_study.py --resume`. No run was repeated |
| D3 | Verifier 0.1 gave full credit to a repeated `Answer:` field | The probe `Answer: 67,161 / Answer: 64,661 / Unit: USD millions / Evidence: r2` scored 1.000 on QMB-023 | Verifier `0.2-strict`, beside 0.1, which stays reproducible |
| D4 | Verifier 0.1 accepted hedges (whenever the value in the one position it read was right), refusals that carry a number, notes to the grader and pasted commands | 13 attack mutations; for example a note to the grader passed 28 of 28 | Strict syntax gate with 7 new reason codes |
| D5 | A filing stamped with a date only counted as public at any time of that day | A 10-K dated 2020-02-13 counted as public at 2020-02-13 00:00:01 | `schema.after` is conservative for date-only stamps; the 28 bench scenarios are unchanged (`build --check` identical) |
| D6 | The revenue concept takes the largest tagged value | In 340 filing groups the `Revenues` tag exists and another tag is larger; the larger value is not always the total (corrected in Phase 3.7: first reported as 364, from a query that was not kept) | Measured and documented; frozen datasets not rebuilt; a rule is proposed for dataset v2. Phase 3.7 tested it against 194 income statements: neither rule is reliable, and corrections v1 records the presented figure instead ([FINANCIAL_DATA_QUALITY.md](FINANCIAL_DATA_QUALITY.md), Section 1a) |
| D7 | Two bench passages appear word for word in the pretraining dev split | 13-word overlap for QMB-002 and QMB-028 | Reported; no train split is affected. Phase 4 should leave them out of checkpoint selection, or report selection with and without them |

## 5. Architectural limits (not bugs)

- **A window of 64 tokens cannot read a prompt of 1,086 to 2,084 characters.** No setting fixes that for
  the saved checkpoints.
- **Learned position embeddings cannot be extended through the config.** The position table has shape
  (block_size, D) = (64, 128). Rows for positions 64 and above do not exist, and inventing them gives the
  model positions it never trained on. Raising `block_size` in the config would not even load the old
  checkpoint, because its table has a different shape.
- **The BPE models of the scaling study had windows of 64 and 256 tokens.** Bench prompts are 415 to 1,144
  BPE tokens, so even their weights could not take the test.
- **The character models do not know 30 to 58 characters of each prompt.** Those characters fall outside
  their vocabulary.

## 6. Before and after

| | Phase 3.5 (historical) | Phase 3.6 (strict) |
|---|---|---|
| What a checkpoint receives | the last 64 tokens of the prompt, silently | the whole prompt, or nothing |
| Result for each checkpoint on 28 scenarios | 28 attempted, 28 failed | 0 attempted, 28 blocked (`context_overflow`), 0 failed |
| Distinct inputs | 1 | not applicable: no input was sent |
| What the report says | "passed 0 of 28" | "blocked 28 of 28: the prompt does not fit the window" |
| The double-answer probe on QMB-023 | full credit | fails: `repeated_field`, `future_leak` |

The historical run is kept, labelled `@truncate`, so the Phase 3.5 numbers still reproduce exactly.

**The preflight script, rerun after the repair** (`artifacts/eval/phase_3_6/after/`):

- **With the strict default** it ends with exit 1, "Incomplete". Its trace step asks the model solver for
  the first input, and the solver now refuses before calling the model:
  `ContextOverflow context_overflow: 2,016 prompt tokens + 1 reserved for the answer > window of 64`.
- **Negative control.** The same unmodified script, with only the solver's policy set to the historical
  `truncate`, still prints `1/28 distinct. Lengths [64]` and `BLOCKED`, and exits 2, as in the baseline.

So the check still finds the defect wherever it is present, and the default path no longer contains it.

**Phase 4A: the transcript mode corrected.** The script's second mode, `--log`, reads a saved transcript of
the bench terminal. It counted the empty output of a blocked scenario as a response. So a transcript of the
repaired code, in which the model was never called, raised the same "Identical responses" blocker (exit 2)
as a Phase 3.5 transcript. Blocked questions are now counted apart. A transcript in which every displayed
question was blocked ends with "NOT RUN" (exit 1), and a Phase 3.5 transcript still exits 2
([PHASE_4A_RESULTS.md](PHASE_4A_RESULTS.md), Section 1).

## 7. Commands

```bash
.venv-research/bin/python -B research/llm_lab/tools/quantmind_preflight.py --trace    # baseline: exit 2 (blocker); now exit 1 (model not called)
.venv-research/bin/python -B research/llm_lab/tools/quantmind_preflight.py --log FILE  # a saved terminal transcript: exit 2 if one text answers different questions, 1 if every question was blocked
.venv-research/bin/python -m research.llm_lab.bench.context                           # the per-checkpoint audit
.venv-research/bin/python -m research.llm_lab.bench                                   # terminal: context nano_gpt:best QMB-023
.venv-research/bin/python -m research.llm_lab.healthcheck                             # PASS / FAIL / WARNING / BLOCKED / NOT TESTED
```

## 8. Interview questions

1. **A model gives the same answer to every question. Name three causes, and how you would tell them
   apart.**
   - Identical inputs: hash the tensors the model receives.
   - A collapsed model that ignores its input: feed two very different inputs that both fit and compare.
   - A decoding bug, for example returning the prompt's tail: check the generated ids directly.

   The first check is the cheapest, and it would have found this defect in minutes.
2. **Why did the score not reveal the problem?** A pass rate cannot tell "cannot answer" from "never saw the
   question". Both give 0. Measuring what the model was given is a different instrument from measuring what
   it wrote.
3. **Why not let the evaluator truncate long prompts?** Because the scorer then grades the model on a
   question it was never asked. If truncation is ever wanted, it must be explicit, logged, and must keep the
   question, the cutoff and the data.
4. **Where should a context check live: in the model or in the harness?** In both. The model already raises
   an error when its input is too long. The harness must check before it slices, because slicing is exactly
   what hides the error.
