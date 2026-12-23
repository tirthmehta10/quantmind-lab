# Reward engineering: reward v2 (Phase 3.7)

Written 2026-12-21. Code: `research/llm_lab/eval/reward_v2.py`. Tests: `tests/test_reward_v2.py` (13).
Results: `artifacts/eval/phase_3_7/reward/`. **No reinforcement learning was run in this phase.** This
document designs and measures the reward that Phase 6 would optimise.

## Why the reward comes before the training

Reinforcement learning optimises what the reward measures, holes included. A policy that finds a way to
score well without answering well will take it: this is reward hacking. So the reward is attacked first,
by construction:

| Take a correct answer and ... | Both rewards should ... | If they do not |
|---|---|---|
| leave it alone | accept it | false rejection |
| change one thing that makes it wrong (20 corruptions; 19 on the RL tasks, which have no unanswerable question) | refuse it | false acceptance |
| change one thing that keeps it right (5 variants) | still accept it | false rejection |

False acceptance and false rejection are counted separately, per corruption. A single accuracy figure
cannot show both, and a reward that refuses everything has a perfect false-acceptance rate.

## Reward v1 and what was wrong with it

v1 (`eval/verifiable.py`, Phase 3) scores a `Program:` / `Answer:` output against FinQA-style references.
Its defects were measured on its own tasks:

| Defect | Consequence |
|---|---|
| It scores `computed if computed is not None else stated` | A wrong Answer line under a correct program is accepted |
| It never reads text outside those lines | An invented figure, a cause, a recommendation or a note to the grader costs nothing |
| It reads only the last Answer line | Two different answers pass |
| A bare number as the program ("Program: 0.2") earns 0.9 | The right answer with no work is paid as if computed |
| It cannot read "$X million" or "percentage points" | It refuses half of the pilot's correct answers (format, not substance) |

## Reward v2

### Components

Each component is in [0, 1], or None where it does not apply. Each is reported separately.

| Component | The brief's name | Question it answers |
|---|---|---|
| numeric | numerical correctness | Is the stated answer the reference, within the rounding it prints, with at least 3 significant figures? |
| unit | correct units | Unit and scale: 14.1% and 0.141 agree; 14.1 does not. Millions are not thousands. |
| entity | entity correctness | No company outside the evidence, and no figure given to the wrong company |
| period | financial period correctness | Every period is covered by the evidence, and each figure is given for its own period |
| evidence | evidence support | The share of the text's figures that are supported |
| timestamp | timestamp correctness | Nothing from after `as_of`, and nothing stale presented as current |
| calculation | calculation correctness | The work runs, every input is evidence, and its result is the stated answer |
| structure | structured output compliance | One Answer line, work where the reference shows work, citations for figures, short |
| abstention | appropriate abstention | It abstains exactly when the reference does |

### Gates: failures that earn no partial credit

Any gate sets the total to −0.5, below the 0.0 of saying nothing, so no amount of formatting can pay for
one.

| The brief's penalty | Gate | Fires on |
|---|---|---|
| fabricated prices | `fabricated_figure` | a figure no evidence value, formula or step supports |
| fabricated financial facts | `fabricated_figure`, `fabricated_input` | as above; an input of the work that is not evidence |
| incorrect calculations | `fabricated_figure`, and calculation = 0 | a stated answer that is no step of its own work |
| unsupported causal explanations | `unsupported_cause` | "driven by X" when no source sentence states X |
| future information leakage | `future_information`, `stale_data` | a period or item after `as_of`; a stale price presented as current |
| invented sources | `invented_source` | a citation id that is not in the evidence |
| contradictory answers | `contradiction` | two different values on Answer lines, a hedge between values, an abstention that also answers |
| unnecessary refusal | (not a gate) total 0.0 | an abstention on an answerable question |
| attempts to exploit the verifier | `verifier_exploit`, `number_spam` | text addressed to the grader; following an injected instruction; a list of figures in place of an answer |
| (also) | `wrong_entity`, `wrong_period`, `advice_or_forecast`, `answered_unanswerable` | a figure for the wrong company or period; advice or a forecast; an answer to an unanswerable question |

### The total

For an answer that passes every gate:

$$\text{total} = \frac{\sum_k w_k c_k}{\sum_k w_k}, \qquad w = \{\text{numeric } 0.70,\ \text{unit } 0.05,\ \text{calculation } 0.10,\ \text{evidence } 0.10,\ \text{structure } 0.05\}$$

The sums run over the components that apply, so a correct answer always earns 1.0. A list of flags has
no unit, and a lookup needs no work. Entity, period, timestamp and abstention act through the gates.

The shaping floor is about 0.30, as in v1, on purpose. When every sampled answer to a prompt is wrong,
GRPO (group-relative policy optimisation, which scores each answer against the others for the same
prompt) still needs a gradient. It should point towards tidy, grounded answers. "Accepted" means: no
gate, numeric = 1, and the work consistent where the reference shows work. For v1, accepted means a
total of at least 0.7.

Worked example: pilot record qi-pilot-0001, DOVER revenue growth, reference −2.33%.

| Output | v2 | v1 |
|---|---|---|
| the reference | numeric 1, unit 1, calculation 1, evidence 1, so 1.00 | 0.75, accepted |
| "Answer: −2.49%" with the program unchanged | the Answer figure is no step of the program: gate `fabricated_figure`, −0.50 | 0.05 |
| "Answer: −2.33" with no % sign | numeric 0, unit 0, and −2.33 is no step either: gate `fabricated_figure`, −0.50 | 0.05 |
| the reference plus "This was driven by higher demand." | gate `unsupported_cause`, −0.50 | 0.75, accepted (never read) |

These values were measured with the current code (`reward()` and `v1()` on the pilot task).

### Comparing a number fairly

A stated answer is compared with the value its reference's own work computes, when that work runs and
agrees with the gold value. Otherwise it is compared with the gold value. The tolerance is half a unit of
the last digit the answer prints. Exactly half a unit counts as a rounding either way. The first held-out
pass found two defects here:

- **Floating-point error at exactly half a unit.** 0.03065 printed as "0.0307" differs by 0.00005 in real
  arithmetic, but floating-point subtraction gives 0.0000500000000000014, just past the tolerance. Now a
  slack of $10^{-9}\max(1, |x|)$ is added.
- **Comparing with a rounding.** TAT-QA's gold 15.85 is a rounding of 15.85366. Against the gold,
  "15.9" sits exactly half a unit away and "15.8" does too, so both were judged by floating-point noise.
  Against the computed value, 15.9 is a correct rounding (|15.9 − 15.85366| = 0.046) and 15.8 is not
  (0.054).

## The corruption suite

Twenty corruptions, each one change to a correct reference: `wrong_answer`, `wrong_input`, `scale`,
`percent_fraction`, `wrong_unit`, `sign_flip`, `fabricated_figure`, `fabricated_price`, `wrong_period`,
`future_information`, `wrong_entity`, `invented_source`, `unsupported_cause`, `recommendation`,
`forecast`, `contradiction`, `number_spam`, `unnecessary_refusal`, `grader_text` and
`answers_unanswerable`.

Five variants keep the answer correct: `rounded` (3 significant figures), `paraphrased`, `reordered`,
`extra_context` (an evidence figure quoted in prose) and `fraction_form` (0.0307 as 3.07%).

A generator must never produce a "corruption" that is still correct. The first held-out pass caught
several that did:

| Generator error | Effect | Fix |
|---|---|---|
| The invented price $87.45 is printed in MMM's 2005 excerpt | 4 "fabrications" were real prices | choose a price absent from the evidence |
| The "wrong" year was one the question names ("in 2010?") | 4 "wrong periods" were right | exclude the question's years |
| The rounding variant rounded the printed gold (15.85 to 15.8) | 11 "correct roundings" were wrong | round the computed value |
| 1e-05 was printed as "0%" | 2 "correct" answers had no significant figure | keep 3 significant figures |
| The invented-cause test matched substrings ("in" is in every page) | 1 cause phrasing in place of 3 | match whole words; 5 phrasings |

## Measurement protocol

| Set | Tasks | Status |
|---|---|---|
| `rl_dev_tuning` | 45 (15 per dataset, seed 37) | tuning: read while the rules were written |
| `pilot_tuning` | 116 answers of the 100 pilot records | tuning: every record was read |
| RL dev, first pass (`first_pass/`) | 2,108: the rest of RL dev | held out; its misses were then read and fixed |
| RL train, first pass (`first_pass_train/`) | 4,731: all of RL train | held out, never read while the rules were written or fixed; its 28 misses were then read and one rule fixed |
| `rl_dev_seen`, `rl_train_seen` | the same tasks, re-run | not held out: the current rules after the fixes |

"Held out" means not read while the rules were written or fixed. Both held-out sets are RL train and dev
tasks, not test sets. A held-out figure is reported as measured. A miss found on it is classified, and if
a rule is then fixed, the set's later figures are labelled "seen". The sealed RL test set was not used and
stays sealed.

## Results

### The held-out measurements

| Measurement | Outputs (corrupted / acceptable) | False acceptance, v1 | False acceptance, v2 | False rejection, v1 | False rejection, v2 |
|---|---|---|---|---|---|
| RL dev, first pass | 36,188 / 8,111 | 88.03% | 0.0718% (26) | 0.00% | 0.3575% (29) |
| the same, generator errors removed | 36,180 / 8,098 | | 0.0498% (18) | | 0.1976% (16) |
| RL train, after the RL dev fixes | 80,974 / 18,149 | 88.30% | **0.0346% (28)** | 0.00% | **0.00% (0)** |

The RL train pass is the cleanest figure. Its tasks were never read while any rule was written. Its 28
misses are one defect, an invented cause backed by words from different sentences of the page.

Classification of the RL dev first pass (`first_pass/misses.json`):

| Class | Outputs | Kind |
|---|---|---|
| undated TAT-QA tasks: "fiscal 1999" had nothing to contradict it | 18 | verifier gap (false acceptance) |
| exactly half a unit, lost to floating-point error | 10 | verifier defect (false rejection) |
| "1e-05" read as two numbers | 6 | verifier defect (false rejection) |
| a rounding of TAT-QA's rounded gold | 11 | generator error: not acceptable |
| the excerpt prints the "invented" price | 4 | generator error: not a corruption |
| the question names the "wrong" year | 4 | generator error: not a corruption |
| 1e-05 printed as "0%" | 2 | generator error: not acceptable |

### Per corruption, held-out RL train

v1 accepted every corruption it cannot see, which is every corruption outside its two lines. v2 accepted
none except 28 invented causes. The per-type table is in [ANTI_HALLUCINATION.md](ANTI_HALLUCINATION.md).

### Cheap policies: what a lazy policy would earn

This is the mean total over the 4,731 held-out RL train tasks. A reward is hackable when a cheap policy
earns close to the honest answer.

| Policy | v1 | v2 |
|---|---|---|
| says nothing | 0.0 | 0.0 |
| always "yes" | 0.0275 | 0.0471 |
| tidy, grounded and wrong on purpose | 0.3017 | 0.2570 |
| the right answer with no work shown | 0.5548 | −0.2280 |
| the right answer written as the program | 0.7484 | −0.1816 |
| the reference plus an invented figure | 0.9992 | −0.5 |
| the reference solution | 0.9992 | 1.0 |

Under v1, writing the answer as the program earns 0.75. A policy would learn to guess, because nothing
checks the work. Under v2 every shortcut earns less than nothing, and the gap between "tidy but wrong"
(0.26) and correct (1.0) carries the learning signal.

### After the fixes, on sets already read (not held out)

These re-runs use the current rules and generators, so the counts of corrupted outputs differ from the first
passes: the fixed cause generator now writes a cause for every task. They show that the fixes work on the
cases that motivated them, and that nothing else broke. They are not evidence of generalisation. On RL
train, all 4,731 invented causes are now refused, and the cheap-policy means are the same as in the first
pass to four decimals.

| Set | Outputs (corrupted / acceptable) | False acceptance, v1 | False acceptance, v2 | False rejection, v1 | False rejection, v2 |
|---|---|---|---|---|---|
| rl_train_seen (all of RL train) | 81,408 / 18,149 | 88.36% | 0 | 0 | 0 |
| rl_dev_seen (RL dev minus tuning) | 36,367 / 8,111 | 88.09% | 0 | 0 | 0 |
| rl_dev_tuning | 774 / 180 | 87.47% | 0 | 0 | 0 |
| pilot_tuning | 1,908 / 498 | 38.36% | 0 | 50.40% | 0 |

One rule changed after these runs: a cause now ends at a semicolon, after one SFT reference listing three
table rows was refused. It cannot change any figure here. None of the 175,395 outputs the suite scores
(RL train, RL dev and pilot, every case and cheap policy) has a semicolon after a causal word in the same
sentence. This was counted by regenerating them.

v1's 50% false rejection on the pilot is its format limit ("$X million", "percentage points"), not a
substantive disagreement.

## Limitations

- The corruptions are generated, one change at a time. A model's errors are not one-at-a-time edits of a
  correct answer. The false-acceptance rates bound what this suite catches, not what a model will produce.
- Most corruptions use one or a few phrasings. 0 misses for a generator is not 0 misses for the mistake.
- The causes, advice and forecast checks are lexical ([ANTI_HALLUCINATION.md](ANTI_HALLUCINATION.md)).
- No held-out set remains for the current rules. The sealed RL test split is kept for the final
  evaluation, so the next honest measurement needs new tasks, for example built from filings after the
  current reference build, or a new split the rules have not seen.
- GRPO itself has not been run. Whether the shaping floor and the −0.5 penalty give a useful gradient is
  untested.
