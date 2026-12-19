# Phase 3.5: evaluation before training

Phase 3.5 builds the instrument before the experiment: a way to tell whether a model's answer to a financial
question is right, why it is wrong, and whether one checkpoint is better than another. It comes before
Phase 4 because a model trained without that instrument can only be judged by its loss, and a low loss says
nothing about whether an answer uses the right period, cites real figures or leaks the future.

Status checked against the repository on 18 December 2026.

## 1. The brief, step by step

| Step | State | Evidence |
|---|---|---|
| 1. Research and gap analysis | Done | [QF_BENCH_ANALYSIS.md](QF_BENCH_ANALYSIS.md), [BENCHMARK_ARCHITECTURE.md](BENCHMARK_ARCHITECTURE.md), [TESTING_STRATEGY.md](TESTING_STRATEGY.md), this page |
| 2. QuantMind Bench | Done: version 0.1, 28 scenarios, 2 in each of 14 categories. 26 use real data only, 1 is a synthetic fixture, and 1 uses real data with one synthetic edit; each of the last two is labelled | `bench/`, `bench/suites/v0_1/` |
| 3. Verify the evaluation system | Done: 435 of 435 damaged or rewritten answers judged correctly, all with the expected reason | `bench/mutations.py`, the report |
| 4. Interactive terminal | Done: choose, show, inspect the key, run, compare, scores, why, report, plus `try`, `choice` and `check` | `bench/terminal.py` |
| 5. Teaching | Done | [LEARNING_GUIDE.md](LEARNING_GUIDE.md) |

Constraints of the brief:

- Nothing from QF-Bench was trained on or copied.
- No sealed test set was opened.
- No paid API was called, and nothing was bought.
- The WhatsApp bot was not touched, and its security self-check still passes.
- No Phase 4 training was started.

## 2. First results

`bench report`, 18 December 2026:

| Solver | Kind | Passed | 95% interval | Mean score |
|---|---|---|---|---|
| reference | oracle | 28 of 28 | 88–100% | 1.000 |
| rules (independent recomputation) | checker | 28 of 28 | 88–100% | 1.000 |
| silent | baseline | 0 of 28 | 0–12% | 0.000 |
| always_abstain | baseline | 3 of 28 | 4–27% | 0.132 |
| first_number | baseline | 1 of 28 | 1–18% | 0.065 |
| newest_row | baseline | 0 of 28 | 0–12% | 0.032 |
| char_bigram:model | model | 0 of 28 | 0–12% | 0.000 |
| nano_gpt:best, nano_gpt:last | model | 0 of 28 each | 0–12% | 0.000 |
| nano_gpt_small:best, nano_gpt_small:last | model | 0 of 28 each | 0–12% | 0.000 |

Multiple choice: each question offers 2 to 4 options: the right answer, named wrong answers, and
"cannot be determined" in every list. Blind guessing averages 28%.

| Model | Right | 95% interval | Reading |
|---|---|---|---|
| char_bigram:model | 2 of 28 | 2–23% | below guessing: a fixed preference, not knowledge |
| nano_gpt:best | 5 of 28 | 8–36% | compatible with guessing |
| nano_gpt:last | 2 of 28 | 2–23% | below guessing |
| nano_gpt_small:best | 3 of 28 | 4–27% | below guessing |
| nano_gpt_small:last | 3 of 28 | 4–27% | below guessing |

**What this means.** The lab's checkpoints have shown no financial ability on this benchmark.

- Each of them wrote one identical text for all 28 scenarios.
- They are character models trained on 3.5 KB. They read at most the last 64 characters of a prompt of
  1,084 to 2,082 characters, and those last characters are the same answer-format lines in every
  scenario.
- Nothing is wrong with the models or the benchmark. The models cannot see the question.

What the result does show is that the benchmark separates the extremes:

- the two reference solvers pass everything;
- shortcuts stay at or near the floor;
- the reasons for each failure are named.

## 3. What was not done, and why

- **QF-Bench was not run.** It evaluates coding agents in Docker through the Harbor harness, normally with
  a paid model API. Our models cannot write code. Its licence (CC BY-NC 4.0) also keeps its tasks out of
  this MIT repository.
- **No hosted model was compared.** This phase calls no paid API. `solvers.py` takes any function from
  prompt to text, so such a comparison can be added later as an optional run.
- **No held-out benchmark yet.** The 28 keys are public and the companies come from the dev bucket, so
  every result above is a development result.
- **No claim of financial reasoning** for any model of this lab.
- **Phase 4 has not started.**

## 4. Next steps, in order

1. **Review by the maintainer.** Open each scenario with `open`, then `show` and `key`, and record agreement
   or a correction. The keys have so far been checked only by the process that built them.
2. **A sealed held-out version.**
   - The same 14 categories, built from companies of the val bucket that pass the same company rule.
   - Written once and sealed with `data/locked.py`.
   - Read only through a logged function, never printed, and scored once per milestone.
   - This turns the benchmark from a development tool into a measurement.
3. **Version 0.2.**
   - More scenarios per category: at least 10 each, so a rate per category carries an interval narrower
     than about ±30 points.
   - Two more checks: a second, independently written formulation of each question, and company-reported
     cross-checks wherever the filing tags the figure.
   - Version 0.1 stays frozen, so old results stay comparable.
4. **A canary filter in the data builders**, before any pipeline reads repository or web text: drop any
   document that contains a benchmark canary.
5. **Evaluate the next models** as they appear:
   - the Phase 4 GPT;
   - a small open pretrained model, scored first so later gains are measured;
   - the Phase 5 fine-tuned model.

   A model can only be judged in answer mode once its context holds the whole prompt and its answer. Measured
   with the lab's 4,096-entry BPE tokenizer:
   - prompts are 415 to 1,144 tokens long;
   - the longest prompt with its answer is 1,163 tokens;
   - the tokenizer reads these prompts at only 1.97 bytes per token, because tables of figures, dates and
     row ids split into short tokens.

   The 256-token context planned for Phase 4 would hold less than a quarter of the longest prompt. A
   context of at least 1,200 tokens, or a shorter prompt format, is needed first. Until then, multiple
   choice is the only fair mode.
6. **Verdicts as rewards (Phase 6).** The verdict score is a verifiable reward. Training uses the
   reinforcement-learning task set of Phase 3, never this benchmark. The benchmark stays the exam, and the
   mutation suite audits the reward before a policy can exploit it.
7. **Process isolation** for solvers that run their own code, only when such a solver exists.
8. **Optional:** an export to the Harbor task format, if a code-running agent is ever evaluated.

## 5. Exit criteria for Phase 3.5

- [x] Suite frozen, with a manifest, SHA-256 hashes and a canary
- [x] Reference and rule solvers pass 28 of 28
- [x] Verifier self-test: 435 of 435
- [x] Shortcut baselines at the floor (best: 3 of 28)
- [x] Keys read while a solver was running: 0
- [x] Lab tests: 475 passed; bot self-check passed
- [x] Docs: analysis, architecture, testing strategy, this roadmap, learning guide
- [ ] The maintainer's review of the 28 keys
- [x] Committed and tagged `v0.3.5`

## 6. Commands

```bash
.venv-research/bin/python -m research.llm_lab.bench                  # the interactive desk
.venv-research/bin/python -m research.llm_lab.bench list             # every scenario
.venv-research/bin/python -m research.llm_lab.bench open QMB-023     # one scenario: question and input rows
.venv-research/bin/python -m research.llm_lab.bench run rules        # run one solver over the suite
.venv-research/bin/python -m research.llm_lab.bench check            # the verifier's own test
.venv-research/bin/python -m research.llm_lab.bench report           # everything, written to artifacts/eval/bench/
```
