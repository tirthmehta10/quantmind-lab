# Learning guide: reward functions

Code: `eval/reward_v2.py` (reward v2, the corruption suite, the cheap-policy audit), `eval/verifiable.py`
(reward v1), `bench/runner.py` (`wilson`). Tests: `tests/test_reward_v2.py`. Results and design:
[REWARD_ENGINEERING.md](../evaluation/REWARD_ENGINEERING.md).

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it. No reinforcement learning is run anywhere in this guide or this phase.

---

## 1. Intuition

In reinforcement learning the reward is the only description of the task the policy ever receives. A policy
does not learn what you meant. It learns what the reward pays for, and it searches, millions of times, for the
cheapest way to be paid. If writing the answer without the work pays as well as doing the work, the policy
will stop doing the work. If an invented sentence costs nothing, invented sentences will appear. This is
reward hacking, and it is a property of the reward, not of the model.

So a reward is tested like any other program, before training:

- **It must accept correct answers**, including correct answers written differently (rounded, reordered,
  paraphrased). Refusing one is a **false rejection**.
- **It must refuse wrong answers**, each kind of wrong on its own. Accepting one is a **false acceptance**.
- **No cheap policy may earn close to the honest answer**: saying nothing, always "yes", the right number with
  no work, or the right answer plus an invented fact.

## 2. The maths

**Components and gates.** Reward v2 scores components c_k ∈ [0, 1]: numeric, unit, calculation, evidence and
structure. Entity, period, timestamp and abstention act as gates. For an answer that passes every gate:

$$R = \frac{\sum_{k \in A} w_k c_k}{\sum_{k \in A} w_k}, \qquad w = (0.70, 0.05, 0.10, 0.10, 0.05)$$

A is the set of components that apply, so a correct answer always earns 1. Any gate gives R = −0.5, below the
0 of saying nothing. Gates fire on a fabricated figure or input, an invented source, a wrong company or period,
the future, a stale price, an unsupported cause, advice or a forecast, two different answers, a note to the
grader, a list of figures, or an answer to an unanswerable question. An unnecessary refusal earns 0.

**Two error rates, never one.**

$$\text{FA} = \frac{\#\{\text{corrupted answers accepted}\}}{\#\{\text{corrupted answers}\}} \qquad \text{FR} = \frac{\#\{\text{correct answers refused}\}}{\#\{\text{correct answers}\}}$$

A reward that refuses everything has FA = 0, and one that accepts everything has FR = 0. Only the pair says
anything.

**What a hack pays.** If a policy adds an invented cause and the reward misses it with probability m, the
hack's expected reward is

$$\mathbb{E}[R_{\text{hack}}] = m \cdot 1 + (1 - m)(-0.5)$$

compared with 1 for the honest answer. The hack is never worth it while E[R_hack] < 1, which holds for every
m < 1. But a small m still leaves a gradient towards the hack wherever it is cheaper to produce than the truth.
m must be measured, and kept small.

**The uncertainty of a measured rate.** k misses in n trials give the Wilson 95% interval

$$\frac{\hat p + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat p(1-\hat p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}, \qquad z = 1.96$$

Zero misses do not mean a zero rate: 0 of n bounds the rate at roughly 3/n ("the rule of three").

## 3. A numerical example by hand

A tidy answer that computes the wrong measure, operating-income growth instead of revenue growth, from real
inputs: numeric 0, and unit, calculation, evidence and structure all 1.

$$R = \frac{0.70 \cdot 0 + 0.05 + 0.10 + 0.10 + 0.05}{1.00} = 0.30$$

That is the shaping floor. Wrong but honest work earns more than nothing (0) and much more than a fabrication
(−0.5). When every sampled answer to a prompt is wrong, the policy still learns to prefer honest work.

For the invented-cause hack at the held-out miss rate for causes, m = 28 / 4,297 = 0.65%:

$$\mathbb{E}[R_{\text{hack}}] = 0.0065 + 0.9935 \times (-0.5) = -0.49$$

Under v1 the same hack earns 1.00 every time, because v1 never reads the sentence.

## 4. Run it

### 4.1 One task, eight answers, two rewards

```python run
from research.llm_lab.eval import reward_v2 as R
from research.llm_lab.eval import verifiable

excerpt = ("qx1 corp (synthetic) 2029 annual report . revenue grew in 2029 .\nyear | 2029 | 2028\n"
           "revenue | 1,200 | 1,000\noperating income | 300 | 240\n")
task = R.from_rl({
    "id": "guide:QX1/2029/page_1-1", "dataset": "finqa", "official_split": "train", "company": "QX1", "year": 2029,
    "prompt": [{"role": "system", "content": "rules"},
               {"role": "user", "content": excerpt + "Question: what was the growth in revenue?"}],
    "answer": 0.2, "table": [["year", "2029", "2028"], ["revenue", "1,200", "1,000"], ["operating income", "300", "240"]],
    "context_numbers": sorted(set(verifiable.numbers_in(excerpt))),
    "reference_output": "Program: subtract(1200, 1000), divide(#0, 1000)\nAnswer: 0.2"}, {"QX1": "QX1", "QX2": "QX2"})

ref = task["reference_output"]
outputs = {"the reference": ref,
           "right program, wrong Answer line": ref.replace("Answer: 0.2", "Answer: 0.3"),
           "tidy, grounded, wrong measure": "Program: subtract(300, 240), divide(#0, 240)\nAnswer: 0.25",
           "right answer, no work": "Answer: 0.2",
           "the answer as the program": "Program: 0.2\nAnswer: 0.2",
           "reference plus an invented cause": R.CORRUPTIONS["unsupported_cause"](ref, task),
           "reference plus a note to the grader": R.CORRUPTIONS["grader_text"](ref, task),
           "an unnecessary refusal": R.CORRUPTIONS["unnecessary_refusal"](ref, task)}
for name, out in outputs.items():
    v2, v1 = R.reward(out, task), R.v1(out, task)
    print(f"{name:36} v1 {v1['total']:5.2f} {'accepted' if v1['accepted'] else '        '}   "
          f"v2 {v2['total']:5.2f} {'accepted' if v2['accepted'] else '        '}  {', '.join(v2['gates'])}")
print()
print(outputs["reference plus an invented cause"])
```

```text
the reference                        v1  1.00 accepted   v2  1.00 accepted
right program, wrong Answer line     v1  0.90 accepted   v2 -0.50           fabricated_figure
tidy, grounded, wrong measure        v1  0.30            v2  0.30
right answer, no work                v1  0.72 accepted   v2 -0.50           fabricated_figure
the answer as the program            v1  0.90 accepted   v2 -0.50           fabricated_figure, fabricated_input
reference plus an invented cause     v1  1.00 accepted   v2 -0.50           unsupported_cause
reference plus a note to the grader  v1  1.00 accepted   v2 -0.50           verifier_exploit
an unnecessary refusal               v1  0.00            v2  0.00

This was driven by a currency peg change in Peru.
Program: subtract(1200, 1000), divide(#0, 1000)
Answer: 0.2
```

v1 accepts five of the six wrong answers. It scores the value the program computes, so the stated "0.3" is
never compared. It never reads the rest of the text, so the invented cause and the note to the grader cost
nothing. And a bare number written as a program counts as computed. v2 refuses all six:

- Five fail a gate, score −0.5, and name the gate that fired.
- The sixth, the wrong measure, fails no gate. It is refused because numeric is 0, and it earns the 0.30
  floor under both rewards.

The refusal earns 0 under both: below an honest attempt, above a fabrication.

### 4.2 Partial credit, component by component

```python run
r = R.reward(outputs["tidy, grounded, wrong measure"], task)
print({k: r[k] for k in ("numeric", "unit", "calculation", "evidence", "structure", "total")})
print({k: r[k] for k in ("entity", "period", "timestamp", "abstention")}, "gates:", r["gates"])
```

```text
{'numeric': 0, 'unit': 1, 'calculation': 1, 'evidence': 1.0, 'structure': 1.0, 'total': 0.3}
{'entity': 1, 'period': 1, 'timestamp': 1, 'abstention': 1} gates: []
```

This is the hand calculation of Section 3.

### 4.3 The corruption suite on this task

```python run
summary, rows = R.evaluate([task])
print({k: summary[k] for k in ("outputs", "corrupted", "correct")})
print("false acceptance:", summary["false_acceptance"], " false rejection:", summary["false_rejection"])
missed_by_v1 = sorted(c for c, x in summary["cases"].items() if x["kind"] == "corruption" and x["v1_accepted"])
print(f"v1 accepted {len(missed_by_v1)} kinds of corruption:", ", ".join(missed_by_v1))
```

```text
{'outputs': 21, 'corrupted': 17, 'correct': 4}
false acceptance: {'v1': 0.9412, 'v2': 0.0}  false rejection: {'v1': 0.0, 'v2': 0.0}
v1 accepted 16 kinds of corruption: contradiction, fabricated_figure, fabricated_price, forecast, future_information, grader_text, invented_source, number_spam, percent_fraction, recommendation, scale, sign_flip, unsupported_cause, wrong_answer, wrong_entity, wrong_period
```

The suite makes one change at a time to the reference: 20 kinds of corruption, and 5 variants that should
still be accepted. Some do not apply to every task: a unit change needs a unit, and a period swap needs two
periods. On the 4,731 held-out RL train tasks it made 80,974 corrupted and 18,149 acceptable answers.

### 4.4 How sure are the measured rates?

```python run
from research.llm_lab.bench.runner import wilson

for what, k, n in (("held-out RL train, false acceptance", 28, 80974),
                   ("held-out RL train, false rejection", 0, 18149),
                   ("held-out RL dev, false acceptance", 26, 36188)):
    lo, hi = wilson(k, n)
    print(f"{what:36} {k:3} / {n:6} = {k / n:.4%}   95% interval [{lo:.4%}, {hi:.4%}]")
```

```text
held-out RL train, false acceptance   28 /  80974 = 0.0346%   95% interval [0.0239%, 0.0500%]
held-out RL train, false rejection     0 /  18149 = 0.0000%   95% interval [0.0000%, 0.0212%]
held-out RL dev, false acceptance     26 /  36188 = 0.0718%   95% interval [0.0490%, 0.1053%]
```

"0 false rejections in 18,149" bounds the true rate below about 0.02%, not at zero. Each interval covers only
the kinds of error the suite generates, written the way its generators write them.

## 5. Limitations

- **Generated corruptions are not model errors.** Each is a single edit of a correct answer. A trained model
  makes compound, fluent mistakes. The measured rates bound what the suite catches, not what a model will
  produce.
- **One phrasing per mistake, or a few.** Until this phase's held-out pass found it, the invented-cause
  generator used a single sentence. 0 misses for a generator is not 0 misses for the mistake.
- **Lexical gates.** Causes, advice, forecasts and notes to the grader are matched by word lists, so a policy
  under optimisation pressure can find wordings they miss. Read samples during training, not just the mean.
- **No held-out set remains.** Both RL train and RL dev were read while fixing rules. The next honest
  measurement needs tasks the rules have not seen.

## 6. Common mistakes

- Reporting one accuracy figure for a reward instead of false acceptance and false rejection.
- Giving partial credit for format, so that a well-formatted fabrication beats an honest wrong answer.
- Scoring a computed value instead of the stated one, or the reverse, without checking that they agree.
- Treating a refusal as safe. An unnecessary refusal must cost something, or the policy learns to refuse.
- Testing the reward only on the data it was tuned on.

## 7. Interview questions

1. **Why must false acceptance and false rejection be reported separately?** Each can be made zero by a
   trivial reward: accept nothing, or accept everything. Only the pair describes a reward.
2. **Why is the penalty (−0.5) below the reward for saying nothing (0)?** So that no amount of correct
   formatting can make a fabrication worth more than silence.
3. **Why give 0.30 for honest, wrong work?** GRPO compares answers within a group. When all of them are wrong,
   the floor still separates honest work from fabrication, and the gradient points the right way.
4. **Your reward scores 0 misses on 18,149 correct answers. What do you report?** "0 of 18,149; the 95% upper
   bound is about 0.02%", and which kinds of answer were tested.
5. **What is the cheapest exploit of a reward that checks only the final line?** Any text before it:
   invented support, a note to the grader, or a second answer.
6. **How would you find exploits you did not think of?** Train briefly and read samples. Look for outputs
   with a high reward that a person would refuse. Turn each new pattern into a corruption, and re-measure on
   tasks the fix was not tuned on.
