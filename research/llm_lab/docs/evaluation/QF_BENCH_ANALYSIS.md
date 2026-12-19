# QF-Bench: what it is, how it scores, and what we take from it

Reviewed on 17 December 2026, as the repository stood after its last push on 5 December 2026.

**How this review was done.** The repository was read through the GitHub API: the file tree, the
documents, and for each of the 86 tasks its `task.toml`, `instruction.md`, `tests/test.sh`,
`tests/test_outputs.py` and `solution/solve.sh`. Nothing was cloned, built or run. Every count below was
made by us over those files; where a count depends on a text pattern, the pattern is named.

**Licence.** QF-Bench is published under CC BY-NC 4.0 (attribution, non-commercial). This repository is
MIT. So no task text, data file, test or solution of QF-Bench is copied here, none is used to train
anything, and our benchmark shares no scenario with it. QF-Bench marks each task with a canary string so
that training pipelines can filter it out; we do not reproduce those strings. The authors of QF-Bench
took no part in QuantMind Lab, and we have not reproduced any result they report.

## 1. Summary

- QF-Bench is a **dataset of agent tasks**, not a program. It runs on Harbor, the framework behind
  Terminal-Bench: an agent is placed in a Docker container with data and an instruction, writes output
  files, and a pytest script decides whether it succeeded.
- It holds **86 tasks**, mostly quantitative computation: option pricing, risk measures, yield curves,
  backtests, factor models. About ten touch company filings or corporate events.
- The reward is **all or nothing** for 72 of the 86 tasks. A failed run says which assertions failed in
  a log, but the score itself carries no reason.
- Its strongest part is its **process**: a written review guideline, a reference solution that must
  pass, a deliberately weak baseline that must fail, and a canary in every task.
- Its weakest parts, for our purpose: it cannot be run without Docker and Harbor, real agents need paid
  model access, and it barely tests what a financial language model most often gets wrong in practice:
  reading the right period, respecting what was known on a date, refusing when the data is missing, and
  citing evidence.

## 2. What it is

| Fact | Value |
|---|---|
| Repository | `QF-Bench/QuantitativeFinance-Bench` on GitHub |
| Created / last push | 7 February 2026 / 5 December 2026 |
| Size | 978 files, about 190 MB (950 of the files are under `tasks/`) |
| Stars / forks | 66 / 43 |
| Licence | CC BY-NC 4.0 |
| Open issues / open pull requests | 4 / 90 |

The repository describes itself as a state-aware, interactive benchmark for agents that act like
quantitative analysts: they work in a stateful environment, meet dirty data, debug their own errors and
must produce numbers a program can check.

### How a task runs

```
 instruction.md + data in /app      the agent works       /app/output/ files
        │                               │                        │
        ▼                               ▼                        ▼
   Docker sandbox  ───────────────  agent loop  ──────────►  tests/ is uploaded
   (Python 3.11, NumPy, Pandas,     (any model)              only now; test.sh
    SciPy, statsmodels, TA-Lib;                              runs pytest and
    2 CPUs, 4 GB, no network)                                writes reward.txt
```

Harbor does the orchestration: it builds the image, gives the agent the instruction, enforces the time
limit, uploads the tests after the agent has finished, runs them and collects the reward. QF-Bench
supplies the tasks and the base image.

One task is one directory:

| File | Role |
|---|---|
| `task.toml` | difficulty, category, tags, time limits, CPU and memory |
| `instruction.md` | what the agent is told |
| `environment/` | the Dockerfile and the input data |
| `tests/test.sh` | entry point of the verifier; writes the reward |
| `tests/test_outputs.py` | pytest assertions over the agent's output files |
| `solution/solve.sh` | the reference solution |

Two layouts of `task.toml` are in use: 75 tasks keep their description under `[metadata]`, 11 under an
older `[task]` section with different field names. Limits, as declared in the 75: verifier time 300
seconds in 70 tasks (180 to 900 in the rest); agent time 1,800 seconds in 51 tasks and 2,400 in 18
(1,200 to 5,400 in the rest); 2 CPUs and 4 GB of memory in 67 tasks, 4 CPUs and 8 GB in 8.

## 3. Task categories

**Difficulty**, from the task files of both layouts: hard 47, medium 29, easy 5, very hard 1,
"medium-hard" 1, not stated 3.

**Category** is free text: 34 different labels over 82 tasks, and 4 tasks without one. The most frequent
are `cross-domain` (16), `derivatives-pricing` (13), `risk-management` (8) and `fixed-income` (5).
Near-duplicates exist (`derivatives-pricing`, `derivatives_pricing`, `derivatives`, `pricing`). A
free-text label cannot be used to report results by subject without cleaning it first.

**Our own grouping**, by task name and instruction (approximate, since several tasks span two groups):

| Subject | Tasks (about) | Examples of what is asked |
|---|---|---|
| Option and derivative pricing | 23 | American options by finite differences, barrier and lookback options, local volatility, swaptions, variance swaps |
| Risk measurement | 16 | value at risk and expected shortfall by several methods, GARCH, extreme value theory, credit portfolio risk, copulas |
| Strategies, factors, portfolios | 17 | momentum and crossover backtests, Fama-French regressions, double sorts, attribution, risk parity |
| Rates, bonds and currencies | 9 | curve bootstrapping, immunisation, forward cross rates, cross-currency basis |
| Filings, earnings and corporate events | 10 | figures from a 10-K, 8-K event returns, 13F amendments, insider sales, earnings surprise, corporate-action adjustment |
| Execution, market microstructure, crypto | 7 | transaction-cost analysis, order-book signals, funding-rate carry, realised volatility |
| Stochastic processes and one code migration | 4 | first passage times, jump diffusions, porting a script to another library |

What the instructions ask for, by keyword (case-insensitive search over the 86 instruction files):

| Theme | Instructions that mention it | Pattern searched |
|---|---|---|
| Dirty or missing data | 77 | missing, NaN, dirty, duplicate, outlier, malformed, corrupt |
| Look-ahead or point-in-time | 7 to 10 | look-ahead, point-in-time, as-of, "no future" |
| Restatement or amendment | 2 | restat, amended, amendment |
| Evidence or citation | 2 | evidence, cite, provenance |
| Permission to answer "cannot be determined" | 1 to 4 | "cannot be determined", "insufficient data", "not enough information" |
| Hallucination or fabrication | 0 to 1 | hallucinat, fabricat, "do not invent" |

The ranges show how much such a count moves with the wording of the pattern. The picture does not move:
data cleaning is nearly universal, and the last five rows are rare.

Instruction length: 1,873 to 15,822 characters, median 5,412.

## 4. Verification scripts

Each task has a `test_outputs.py`. Over all 86:

| Measure | Value |
|---|---|
| Test functions in total | 2,240 |
| Per task | minimum 1, median 24, mean 26.0, maximum 102 |
| Tasks with more than 25 test functions | 38 |
| Tasks whose tests compare numbers with a tolerance | roughly three in four (64 to 73, depending on the pattern) |
| Tasks whose tests read reference values from a separate file | at least 11 |
| Tasks carrying a canary | 86 |

QF-Bench's own contribution guide suggests 5 to 10 tests for an easy task and 15 to 25 for a hard one,
and asks for review above 25. By that standard 38 tasks are over the line.

**Tolerances** are chosen task by task. The most frequent absolute tolerances are 1e-6 (about 120
uses), 1e-10 and 1e-12 (about 40 each, which is exact arithmetic for practical purposes), and 0.001,
0.01 and 0.02 (30 to 40 each). The most frequent relative tolerances are 1e-6, 0.1%, 1%, 0.01%, 2%, 5%
and 10%. We found no rule that ties a tolerance to the unit or to the precision the instruction asked
for; the author of each task picks it.

Three tasks looked at closely, as examples of the range:

| Task | Tests | How it compares |
|---|---|---|
| `sec-10k-report-long` | 2 | fields extracted from a real 10-K are compared with reference values |
| `corporate-action-adjustment` | 7 | adjusted prices and factors with relative tolerances of 0.1% and 1% |
| `earnings-surprise-calculator` | 8 | surprise figures with an absolute tolerance of 0.01 |

## 5. Reference solutions

Every task has a `solution/solve.sh`: 86 files, 5 to 787 lines, median 202. In 72 of them the solution is
a Python program written inline; the other 14 call a script that lies next to it.

The reference solution has one job: the **oracle agent** runs it in the sandbox, and the task is
accepted only if the tests then pass. That proves the task can be solved and that the tests accept a
correct output. It does not prove that the expected values are right, because the solution and the
tests come from the same author; if both hold the same mistake they still agree.

## 6. Reward mechanism

The verifier writes one number to `/logs/verifier/reward.txt`.

- **72 of 86** test scripts write a plain 1 or 0: 1 only if every pytest assertion passed.
- **14** compute the reward another way. Ten of them say in a comment that the verifier or a
  `conftest.py` writes a partial-credit score; one averages the scores of several stages; the other
  three write the file from Python or elsewhere.

84 of the 86 test scripts also write a machine-readable pytest report (which assertions failed), and
Harbor's result file records the agent's token use and cost. What a run does not record is a **reason
in a fixed vocabulary**: nothing says "wrong period" or "unit error", so
failures cannot be counted by cause across tasks without reading logs.

## 7. Quality process

This is where QF-Bench is most worth learning from.

**Three criteria for every task** (our wording):

| Criterion | Meaning |
|---|---|
| Specificity | the tests pass exactly when the output is acceptable: no correct solution fails, no wrong one passes |
| Solvability | a human-written reference solution passes all tests, deterministically |
| Integrity | the agent cannot obtain the answer from the environment: tests and solution are uploaded only after it finishes |

**A review pipeline in six stages:** automated checks, the author's own review against a checklist, the
oracle run, difficulty calibration, a human review, and an audit after merging.

**Difficulty calibration with a weak baseline.** "Finance-Zero" makes one model call, takes one Python
script from the reply and runs it once, with no retries. If that passes, the task is judged too easy
and is sent back. At least one strong agent is also run.

**Defences against cheating:** no network in the sandbox, tests invisible during the run, numbers
chosen so that they cannot be guessed as round values, a canary per task, and a check that canaries are
unique.

**Stated reasons for rejecting a task** include: the weak baseline passes, the oracle fails, too many
tests, synthetic data, an ambiguous output format, non-deterministic results, and a missing canary.
QF-Bench asks for real data only.

## 8. Limitations we observed

1. **It cannot be run cheaply here.** It needs Docker and Harbor, and every real agent it documents is
   a paid coding agent. Only the oracle (no model) and the weak baseline (a free model tier) cost
   nothing. Our brief forbids paid APIs, so we cannot produce QF-Bench scores for our own models, and
   our models cannot act as agents in a sandbox anyway.
2. **Most rewards are all or nothing.** One failing assertion among 24 gives the same 0 as an empty
   output. For measuring an agent this is defensible. For a training signal it is too coarse.
3. **No vocabulary of failure.** See section 6.
4. **Coverage is narrow where language models are fragile.** Point-in-time correctness, restatements,
   refusing to answer, and evidence are each mentioned in ten instructions or fewer out of 86.
5. **Categories are free text** (34 labels for 86 tasks), with two file layouts in use.
6. **Test counts exceed the project's own guideline** in 38 tasks (up to 102 in one).
7. **Tolerances are ad hoc**, from 1e-12 to 10%, with no stated link to units or requested precision.
8. **The harness can produce false failures.** An open issue (#226) reports 21 of 21 runs of one task
   failing because the harness had checked out a stale specification, not because the agents were
   wrong.
9. **A large review backlog.** 90 pull requests are open, among them one publishing the owner's review
   comments on 72 tasks (#242), one strengthening the grading of 14 tasks (#239), one restoring 11
   earlier tasks (#240), one removing formulas from an instruction so that the task matches its "hard"
   label (#235), and many task proposals waiting since April 2026. The task set is still moving.
10. **We found no test of the verifiers themselves.** The oracle shows that a right output passes.
    Nothing we saw shows systematically that wrong outputs are rejected, which is the kind of gap
    pull request #239 addresses after the fact.
11. **The licence is non-commercial**, so nothing from it can be placed in an MIT repository.

## 9. Open issues

Four issues are open: a mapping to another evaluation platform (#237), the stale-specification false
failures (#226), a proposal for a community chat (#83), and permissions of an automated review action
(#82). GitHub's counter shows 94 because it adds the 90 open pull requests.

## 10. What we had, what was missing, what we do differently

**What QuantMind Lab already had before Phase 3.5**

| Piece | Where | What it measures |
|---|---|---|
| Language-model scores | `eval/lm_eval.py`, `eval/corpus_eval.py` | loss, bits per byte, bootstrap intervals over companies, copying |
| Baseline comparisons | `eval/baseline_study.py`, `eval/compare_models.py` | n-gram against GPT on identical data |
| A reward a program can check | `eval/verifiable.py` | answers and programs of the question-answering tasks; grounding of numbers |
| Split and sealing discipline | `data/splits.py`, `data/locked.py` | company and time splits; sealed test sets with an access log |
| A licence gate | `data/registry.py` | whether a source may be used for a purpose |
| 429 tests | `tests/` | the code of all of the above |

**What was missing**

- No benchmark of *financial tasks*: every score was a language-modelling score or a dataset reward.
- No scenario about what was known on a date, about restated figures, or about refusing to answer.
- No check of evidence: which rows an answer rests on.
- No unit handling: `eval/verifiable.py` compares numbers, it does not know dollars from percent.
- No named reasons for failure, and no test that the scoring code rejects wrong answers.
- No way to look at one case, its expected answer and a model's output side by side.

**What QuantMind Bench does differently from QF-Bench**

| Topic | QF-Bench | QuantMind Bench 0.1 |
|---|---|---|
| What is evaluated | an agent that writes and runs code in a sandbox | a text answer in a fixed four-line format |
| Size | 86 tasks | 28 scenarios |
| Reward | 1 or 0 in 72 of 86 tasks | pass or fail, a score from four checks, and reasons from a fixed list of 36 codes |
| Evidence | not checked | every input row has an id; the answer must cite the rows it used, and only rows it was allowed to use |
| Time | few tasks | four scenarios built on it, and every row carries the date it became public |
| Refusal | rarely allowed | "cannot be determined" and "conflict" are answers with their own scenarios |
| Tolerance | chosen per test | derived from the unit and the decimals the question asks for |
| Expected values | reference solution by the task author | builder arithmetic, an independent recomputation from the public rows, and where possible the company's own reported figure |
| Is the verifier tested? | oracle must pass | oracle must pass, and 435 deliberately damaged or rewritten answers must be judged correctly |
| To run it | Docker, Harbor, usually a paid model | one Python command, no network, no model needed |
| Data | real data required | real SEC and BLS data; one synthetic fixture and one synthetic edit, both labelled |
| Licence | CC BY-NC 4.0 | MIT code; data from sources whose terms allow republication |

**What QF-Bench does that we do not**, and should not pretend to:

- It tests *agents*: planning, writing code, recovering from errors. We test answers.
- It covers quantitative finance in depth (pricing, risk, curves). We cover reading and reasoning over
  reported figures.
- It has three times as many tasks, human review by several people, and difficulty calibration with
  real agents. Our 28 scenarios were written and checked by one process.
- Its sandbox really isolates the answer from the agent. Our key vault guards against mistakes in our
  own code; it is not a security boundary (see `BENCHMARK_ARCHITECTURE.md`).

**Ideas adopted from QF-Bench**, in our own implementation:

| Idea | Where it went |
|---|---|
| A reference output that must pass | the `reference` oracle run: 28 of 28 |
| A weak baseline that must fail | four baselines; the best passes 3 of 28 |
| Tests and answers out of the solver's reach | keys in a separate file behind a vault that refuses reads while a solver runs |
| A canary so that benchmark text can be filtered from training data | our own canary string in both suite files |
| Specificity, solvability, integrity as acceptance criteria | the checklist in `TESTING_STRATEGY.md` |
| "No wrong solution passes" | made measurable with the mutation suite |

## 11. Standing rules about QF-Bench

1. Never train on its instructions, data, tests or solutions.
2. Never copy any of them into this repository.
3. Never reproduce its canary strings.
4. If we ever run it, results are reported as ours, on a stated commit, without implying its authors'
   involvement.

## Sources

- QF-Bench repository: https://github.com/QF-Bench/QuantitativeFinance-Bench (README, `docs/architecture.md`,
  `docs/task_review_guideline.md`, `docs/task_contribution.md`, `docs/debugging.md`,
  `docs/model_reference.md`, `agents/finance_zero.py`, and the files of all 86 tasks)
- Its issue and pull-request lists, read on 17 December 2026
- Harbor: https://github.com/laude-institute/harbor
- Creative Commons BY-NC 4.0: https://creativecommons.org/licenses/by-nc/4.0/
