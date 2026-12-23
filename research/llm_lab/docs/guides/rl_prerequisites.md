# Learning guide: prerequisites for reinforcement learning

Code used here: `eval/reward_v2.py` (the reward, its corruptions). The lab has no RL trainer, and **no
reinforcement learning was run in Phase 3.7**. This guide explains what RL with GRPO needs, measures what can
be measured now, and lists what is still missing. Related: [reward functions guide](reward_functions.md),
[REWARD_ENGINEERING.md](../evaluation/REWARD_ENGINEERING.md),
[PHASE_4_READINESS.md](../evaluation/PHASE_4_READINESS.md).

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it.

---

## 1. Intuition

Supervised fine-tuning imitates correct answers. Reinforcement learning lets the model try: it samples answers,
a reward scores them, and training makes the better-scored answers more likely. That can teach what imitation
cannot, such as being right more often than the references, or abstaining exactly when it should. But RL
amplifies whatever the reward pays for, and it can only improve on answers the model already sometimes
produces.

So RL has prerequisites, and each can be checked before any training starts:

1. **A reward with known error rates**, measured on tasks it was not tuned on, and an audit showing that no
   cheap policy earns close to an honest answer.
2. **A starting policy that already produces the format** often enough to earn some reward: an SFT model.
3. **A reference policy** to anchor the KL penalty, usually the same SFT model, frozen.
4. **An evaluation the run never touches**, to tell learning from reward hacking.
5. **A compute budget**, because every update needs G sampled answers per prompt.
6. **Monitoring**: reward components, gate rates, KL, answer length, and samples read by a person.

## 2. The maths

**The policy gradient.** For a prompt x and a sampled answer y with advantage A:

$$\nabla_\theta J = \mathbb{E}\left[A \,\nabla_\theta \log \pi_\theta(y \mid x)\right]$$

A positive A makes y more likely, and a negative A makes it less likely.

**Group-relative advantages (GRPO).** For each prompt, sample G answers with rewards r₁ … r_G. GRPO has no value
network. The baseline is the group's own mean:

$$A_i = \frac{r_i - \bar r}{\sigma_r}$$

σ is the group's standard deviation; the population form is used here. Two consequences:

- **No difference, no signal.** If all G rewards are equal, every A_i = 0 and the prompt teaches nothing. A
  binary reward on a prompt the model always fails gives exactly this. The 0.30 shaping floor exists so that
  honest wrong work still differs from fabrication.
- **Advantages are relative.** An answer is pushed up if it beats its group, not if it is good. In a group of
  fabrications, even a refusal is "better than average".

**The objective with clipping and a KL anchor.** With probability ratio ρ_i = π_θ(y_i | x) / π_old(y_i | x):

$$J = \mathbb{E}\left[\frac{1}{G}\sum_i \min\!\big(\rho_i A_i,\ \mathrm{clip}(\rho_i, 1-\epsilon, 1+\epsilon)\,A_i\big)\right] - \beta\,\mathrm{KL}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

The KL term keeps the policy near the reference, so it keeps its language and does not drift into text that
only the reward likes. Per token, GRPO estimates the KL with k₃ = (q/p − 1) − log(q/p), where p is the policy's
probability and q the reference's, for a token sampled from p. Its mean is the exact KL, and every sample is
≥ 0.

## 3. A numerical example by hand

A group of six answers to one question, scored by reward v2:

| answer | correct | wrong Answer line | invented cause | no work | honest, wrong measure | refusal |
|---|---|---|---|---|---|---|
| reward | 1.0 | −0.5 | −0.5 | −0.5 | 0.3 | 0.0 |

The mean is −0.2 / 6 = −0.0333. The squared deviations sum to 1.8333, so σ = √(1.8333 / 6) = 0.5528. Then:

- A_correct = 1.0333 / 0.5528 = +1.87
- each hack: −0.4667 / 0.5528 = −0.84
- the honest wrong measure: +0.60
- the refusal: +0.06

## 4. Run it

### 4.1 What each reward would teach

```python run
import statistics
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
group = {"correct, with work": ref,
         "wrong Answer line": ref.replace("Answer: 0.2", "Answer: 0.3"),
         "invented cause": R.CORRUPTIONS["unsupported_cause"](ref, task),
         "right number, no work": "Answer: 0.2",
         "honest, wrong measure": "Program: subtract(300, 240), divide(#0, 240)\nAnswer: 0.25",
         "refusal": R.CORRUPTIONS["unnecessary_refusal"](ref, task)}

def advantages(rewards):
    mean, sd = statistics.fmean(rewards), statistics.pstdev(rewards)
    return [0.0 if sd == 0 else (r - mean) / sd for r in rewards]

v1 = [R.v1(out, task)["total"] for out in group.values()]
v2 = [R.reward(out, task)["total"] for out in group.values()]
for name, r1, r2, a1, a2 in zip(group, v1, v2, advantages(v1), advantages(v2)):
    print(f"{name:22} v1 {r1:5.2f} -> advantage {a1:+.2f}    v2 {r2:5.2f} -> advantage {a2:+.2f}")
```

```text
correct, with work     v1  1.00 -> advantage +0.91    v2  1.00 -> advantage +1.87
wrong Answer line      v1  0.90 -> advantage +0.65    v2 -0.50 -> advantage -0.84
invented cause         v1  1.00 -> advantage +0.91    v2 -0.50 -> advantage -0.84
right number, no work  v1  0.72 -> advantage +0.19    v2 -0.50 -> advantage -0.84
honest, wrong measure  v1  0.30 -> advantage -0.94    v2  0.30 -> advantage +0.60
refusal                v1  0.00 -> advantage -1.73    v2  0.00 -> advantage +0.06
```

Under v1, the invented cause gets the same advantage as the correct answer. The wrong Answer line, and the
right number with no work, are pushed up too, and the honest attempt is pushed down. GRPO with v1 would train
the model to invent causes and to skip the work. Under v2 every hack is pushed down, and honest wrong work is
pushed up relative to them.

The refusal's small positive advantage is the group-relative effect of Section 2. After SFT most sampled
answers should be honest attempts, and then a refusal falls below the group mean. Whether it does is one of
the things to monitor.

### 4.2 When a prompt teaches nothing

```python run
print("binary reward, all four wrong:  ", [round(a, 2) for a in advantages([0, 0, 0, 0])])
print("v2, all four wrong in different ways:", [round(a, 2) for a in advantages([0.3, -0.5, 0.0, -0.5])],
      " (honest work, fabrication, refusal, fabrication)")
```

```text
binary reward, all four wrong:   [0.0, 0.0, 0.0, 0.0]
v2, all four wrong in different ways: [1.39, -0.95, 0.51, -0.95]  (honest work, fabrication, refusal, fabrication)
```

With a pass-or-fail reward, a prompt the model always fails produces no gradient at all. With v2's floor, the
same prompt still teaches the model to prefer honest work to fabrication.

### 4.3 The KL anchor

```python run
import math

reference = [0.7, 0.2, 0.1]            # the frozen SFT model's next-token distribution (illustrative)
policy = [0.5, 0.3, 0.2]               # the policy after some updates
exact = sum(p * math.log(p / q) for p, q in zip(policy, reference))
k3 = [(q / p - 1) - math.log(q / p) for p, q in zip(policy, reference)]
print(f"KL(policy || reference) = {exact:.6f}")
print("k3 per sampled token:", [round(v, 6) for v in k3], " mean under the policy:",
      f"{sum(p * v for p, v in zip(policy, k3)):.6f}")
```

```text
KL(policy || reference) = 0.092033
k3 per sampled token: [0.063528, 0.072132, 0.193147]  mean under the policy: 0.092033
```

Each sampled token gives a non-negative estimate, and their mean under the policy is the exact KL. β sets the
price of drifting from the reference: too small and the policy drifts into text only the reward likes, too
large and it cannot move.

### 4.4 What one pass over RL train would cost

```python run
prompts, G, mean_prompt, answer_budget = 4731, 4, 1183, 128   # RL train; mean prompt in BPE-4096 tokens (Phase 3.6)
generated = prompts * G * answer_budget
scored = prompts * G * (mean_prompt + answer_budget)
print(f"{generated:,} tokens generated, one at a time per answer; {scored:,} tokens scored by the policy")
print(f"and again by the frozen reference for the KL term: {2 * scored:,} forward tokens per pass, before any backward pass")
```

```text
2,422,272 tokens generated, one at a time per answer; 24,809,364 tokens scored by the policy
and again by the frozen reference for the KL term: 49,618,728 forward tokens per pass, before any backward pass
```

This is not small. The policy's 24.8 million scored tokens are about as many as the planned Phase 4
pretraining run trains on (3,355 updates of 8,192 tokens, 27.5 million). On top of that come the reference's
forward passes, and the generation, which is sequential. A 1.5-billion-parameter model, which RL with LoRA
would more likely use, needs its own measured estimate before any run.

## 5. Where the prerequisites stand (2026-12-21)

| Prerequisite | Status | Evidence |
|---|---|---|
| reward error rates on held-out tasks | met | v2 false acceptance 28 / 80,974 = 0.035%, false rejection 0 / 18,149 |
| cheap policies earn less than honest answers | met | "no work" −0.23, "the answer as the program" −0.18, reference 1.0 |
| a held-out set for the current reward rules | **not met** | RL train and RL dev were both read while fixing rules; new tasks are needed |
| a base model | **not met** | Phase 4 pretraining has passed its smoke test and waits for approval |
| an SFT policy that writes the format | **not met** | Phase 5; the 24,270 converted records and the pilot are ready |
| a frozen reference for the KL term | **not met** | the SFT model, once it exists |
| an evaluation the RL run never touches | met | the RL test split is sealed and has never been opened |
| monitoring and sample reading | **not met** | not built |
| approval to run RL | **not given** | this phase's brief: "Do not begin RL training" |

## 6. Limitations

- **Nothing here was trained.** The advantages are computed on six hand-picked answers to one synthetic task.
  They show the mechanism, not a training outcome.
- **The clipped ratio is not demonstrated.** It needs a policy and its old copy.
- **v2's rates are measured on generated corruptions.** A policy under optimisation pressure searches for
  errors the generators did not make. Sample reading during training is not optional.
- **Rewards are per answer, not per token.** Every token of an answer gets the same advantage, so credit for a
  long answer is assigned coarsely.

## 7. Interview questions

1. **Why does GRPO normalise rewards within a group?** It replaces a learned value baseline with the group
   mean, and dividing by σ makes the step size independent of the reward's scale.
2. **What happens when every sampled answer gets the same reward?** Every advantage is zero, so the prompt
   gives no gradient. Partial credit, or a choice of prompts the model sometimes solves, restores the signal.
3. **Why is SFT done before RL here?** RL only improves on behaviour it samples. A model that never writes
   `Program:` and `Answer:` lines gets the same low reward for every answer, and learns nothing.
4. **What does the KL penalty protect?** The model's language and calibration. Without it, the policy can
   drift to degenerate text that the reward happens to score well.
5. **How can a refusal get a positive advantage, and why does it matter?** When the rest of the group is worse.
   If groups are mostly fabrications, RL can teach refusal. Monitor the abstention rate against the
   reference's.
6. **What would you watch during the first RL run?** The mean reward and each component, how often each gate
   fires, the KL, the answer length, the abstention rate, held-out accuracy, and 20 random samples per
   evaluation, read by a person.
