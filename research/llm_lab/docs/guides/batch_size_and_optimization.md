# Batches, gradient noise and the optimizer, with Phase 4B and Phase 4C

Written for the owner of this lab: someone who trains the models here and wants to understand why two runs
on the same tokens can end differently. It uses the lab's own numbers: Phase 4B (4 sequences of 2,048 tokens
per update, 3,355 updates) and Phase 4C (1 sequence per update, 13,420 updates), the same initial weights and
the same 27,484,160 training tokens in the same order ([PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md)).

It covers batch, stochastic and mini-batch gradient descent, gradient noise, accumulation, clipping, AdamW's
weight decay, learning-rate schedules, dataset coverage, sampling with and without replacement, the
end-of-text token and effective context length.

## 1. Intuition

**Three ways to take a step.** The loss of a language model is an average over every position of the
training text. Its exact gradient, the *batch* gradient, would need a pass over all 27.5 million tokens for
one step. *Stochastic* gradient descent takes a step after every example instead; here an example is one
window of 2,048 tokens. *Mini-batch* descent averages a few examples per step: Phase 4B averaged 4 windows,
Phase 4C used 1.

**Each window's gradient is the true gradient plus noise.** Averaging 4 windows divides the noise variance by
4 but costs 4 windows of compute. With a fixed budget of tokens, you choose between fewer, more accurate steps
and more, noisier ones. Which is better depends on how noisy one window's gradient is compared with the
signal. When the noise dominates, the extra windows of a big batch mostly average noise away, a job that
several small steps would also have done. Then the batch hardly matters per token, and the small batch
reaches the same loss in fewer tokens but more updates. When the signal dominates, the small batch wastes
its extra steps going the same way. The **noise scale** is the batch size where the two balance. Below it,
per token, the batch barely matters.

**Clipping** caps the length of a step's gradient. It guards against a rare huge gradient. When most
gradients are longer than the cap, it shortens nearly all of them. With an optimizer like Adam, which
divides by the recent size of the gradients, a shortening that is the same for every update cancels out.
What clipping changes is the weighting: long gradients count for less than short ones.

**AdamW's weight decay** shrinks every weight matrix a little at each update, by a fraction equal to the
learning rate times 0.1. More updates at the same rate mean more shrinking: over the same tokens, Phase 4C
decays its weights four times as often as Phase 4B.

**The schedule** is a function of the update count. To give two runs with different batches the same rate at
the same token count, the warm-up and the cosine must be counted in tokens. Phase 4C warms up for 400 updates
of 2,048 tokens, the same 819,200 tokens as Phase 4B's 100 updates of 8,192.

**Coverage.** Both runs draw windows at random positions, with replacement. After as many tokens as the text
holds, 36.8% of the positions have never been a target (e⁻¹), and some have been one four times. One pass
in order, without replacement, would reach every position exactly once.

**End-of-text** is a token the model learned like any other: it closes every 4 KB chunk of training text.
A model that has learned when text ends will end a prompt that looks like the end of a chunk.

**Effective context** is the part of the window the model's predictions actually use. A 2,048-token window
lets it see far back. It does not make the model use what it sees.

## 2. The maths

**Gradients.** Let gᵢ be the gradient of the loss on window i, and G = E[gᵢ] the true gradient. The
mini-batch gradient of B windows is ḡ_B = (1/B) Σ gᵢ. It is unbiased, E[ḡ_B] = G, and its noise shrinks
with B:

  E‖ḡ_B‖² = ‖G‖² + S/B,  where S = E‖gᵢ − G‖² (the trace of the per-window covariance).

**The noise scale.** B_simple = S/‖G‖² (McCandlish et al., 2018, "An Empirical Model of Large-Batch
Training"). In their model, the updates S_upd and examples E needed to reach a given loss trade off as
(S_upd/S_min − 1)(E/E_min − 1) = 1, so that E = E_min(1 + B/B_noise) and S_upd = S_min(1 + B_noise/B). Far
below B_noise, the examples needed hardly depend on B. The updates needed then scale as 1/B.

**Estimating ‖G‖² and S from N gradients** (what `eval/gradient_probe.py` does with N = 128 windows):

  ‖G‖² ≈ (N‖ḡ_N‖² − mean‖gᵢ‖²)/(N − 1),  S ≈ (mean‖gᵢ‖² − ‖ḡ_N‖²) · N/(N − 1).

Both follow from E‖ḡ_N‖² = ‖G‖² + S/N and E‖gᵢ‖² = ‖G‖² + S.

**Accumulation.** With k micro-batches of equal size, (1/k) Σⱼ ḡ⁽ʲ⁾ = ḡ_B: the gradient is the same as one
batch of B, at the memory cost of one micro-batch. Phase 4B used 2 passes of 2 windows.

**Clipping.** g ← g · min(1, c/‖g‖), here with c = 1.0. Adam's step is lr · m̂/(√v̂ + ε), where m and v are
running averages of g and g² (β₁ = 0.9 and β₂ = 0.99, horizons of about 10 and 100 updates). Multiply every
gradient by a constant a and both m̂ and √v̂ scale by a: the step is unchanged (up to ε). A clip factor that
changes from update to update does not cancel. It reweights each gradient in the averages.

**AdamW's decay.** Each update multiplies every decayed weight by (1 − lrₜ · λ), λ = 0.1, before the
gradient step. Over a run: Π(1 − lrₜλ) ≈ exp(−λ Σ lrₜ). Phase 4B: Σ lr = 1.8412, factor 0.8318.
Phase 4C: Σ lr = 7.3620, factor 0.4789. The rates per token are equal, so the sum is four times as large.

**The schedule.** lr(t) = lr_max (t + 1)/W during the warm-up of W updates, then
lr_min + ½(lr_max − lr_min)(1 + cos(π (t − W)/(U − W))) to the last update U (`train_gpt.lr_at`). Written in
tokens, with τ = t × tokens per update, both runs follow the same curve after the warm-up.

**Coverage with replacement.** A position is the target of a random window of T with probability about T/N
per draw, over N positions. After n draws it was never a target with probability (1 − T/N)ⁿ ≈ e^(−x), where
x = nT/N is the number of passes by count. Covered: 1 − e^(−x). Without replacement: min(x, 1).

**End-of-text and temperature.** Sampling at temperature τ draws from softmax(z/τ). Greedy decoding takes the
argmax, which no temperature changes. The benchmark decodes greedily and stops when end-of-text is the most
probable token. A probability of 0.5 for end-of-text therefore gives an empty answer every time, not half the
time.

## 3. A numerical example by hand

**Noise scale.** Phase 4B at update 250 (2.0 M tokens): ‖G‖ = 0.240, √S = 0.987. So ‖G‖² = 0.0576 and
S = 0.974, and B_simple = 0.974/0.0576 = 16.9 windows (the probe's 17.0 uses unrounded values). The predicted
norm of one window's gradient is √(0.0576 + 0.974) = 1.016, just above the clip at 1.0. For four windows it
is √(0.0576 + 0.974/4) = 0.549. So at the same weights, a batch of 1 clips about half of its updates and a
batch of 4 clips almost none.

**Token saving.** With B_noise = 17, batch 1 needs (1 + 1/17)/(1 + 4/17) = 1.0588/1.2353 = 0.857 times the
tokens of batch 4: 14.3% fewer. With B_noise = 73 (Phase 4B's last checkpoint), 0.961: 3.9% fewer.

**Decay.** With a constant rate of 5.488 × 10⁻⁴ (Phase 4B's mean rate per token), 3,355 updates decay a weight
by (1 − 5.488 × 10⁻⁵)^3,355 = e^(−0.1841) = 0.832, and 13,420 updates by e^(−0.7365) = 0.479: the factor of
the first run to the fourth power.

**Coverage.** 13,420 windows of 2,048 tokens over a view of 27,483,606 tokens: x = 27,484,160/27,483,606 =
1.00002 passes. Expected coverage 1 − e^(−1.00002) = 63.2%. Both runs measured 63.31%.

**End-of-text.** After a benchmark prompt, the 4B model gives end-of-text a probability of 0.515 (the median of
the 28 prompts). At temperature 1, sampling picks end-of-text first with that probability, so about half
of the sampled answers are empty (measured: 55 of 112, section 6). Greedy decoding makes it 100%. At temperature 2, the median probability falls to 0.049 (measured, section 6).

## 4. Run it

Each block runs from the repository root with `.venv-research/bin/python`, in order, in one namespace (`tests/test_guides.py`
checks that it prints exactly what follows it). None of them reads a data file.

### 4.1 Gradient noise and the batch

A linear regression with 4,096 examples stands in for the windows. Far from the answer, the signal is large and B_simple is about 12. Close to it, the signal is small and B_simple is over 1,000. In both places the measured mean of ‖ḡ_B‖² follows ‖G‖² + S/B.

```python run
import numpy as np

rng = np.random.default_rng(0)
N, d = 4096, 8
X = rng.normal(size=(N, d))
w_true = rng.normal(size=d)
y = X @ w_true + rng.normal(scale=2.0, size=N)


def per_example(w):
    """(N, d): the gradient of 0.5 * (x.w - y)^2 for each example."""
    return (X @ w - y)[:, None] * X


for label, w in (("far from the answer, w = 0", np.zeros(d)), ("close to it, w = 0.95 w*", 0.95 * w_true)):
    g = per_example(w)
    G = g.mean(axis=0)                                   # the full-batch gradient
    S = ((g - G) ** 2).sum(axis=1).mean()                # the noise: trace of the per-example covariance
    print(f"{label}: |G|^2 = {G @ G:.3f}, S = {S:.2f}, B_simple = {S / (G @ G):.1f}")
    for B in (1, 4, 64):
        idx = rng.integers(0, N, size=(20000, B))
        mean_sq = np.square(g[idx].mean(axis=1)).sum(axis=1).mean()
        print(f"  B = {B:2d}: mean |g_B|^2 = {mean_sq:8.3f}   |G|^2 + S/B = {G @ G + S / B:8.3f}")
```

```text
far from the answer, w = 0: |G|^2 = 9.904, S = 124.27, B_simple = 12.5
  B =  1: mean |g_B|^2 =  135.441   |G|^2 + S/B =  134.173
  B =  4: mean |g_B|^2 =   41.091   |G|^2 + S/B =   40.971
  B = 64: mean |g_B|^2 =   11.903   |G|^2 + S/B =   11.846
close to it, w = 0.95 w*: |G|^2 = 0.031, S = 33.63, B_simple = 1092.6
  B =  1: mean |g_B|^2 =   33.068   |G|^2 + S/B =   33.663
  B =  4: mean |g_B|^2 =    8.504   |G|^2 + S/B =    8.439
  B = 64: mean |g_B|^2 =    0.555   |G|^2 + S/B =    0.556
```

### 4.2 The probe's estimator

`eval/gradient_probe.py` sees only a sample of gradients. The same formulas, on 128 of the examples at w = 0, come close to the exact values above (9.904, 124.27, 12.5).

```python run
g = per_example(np.zeros(d))
sample = g[rng.integers(0, N, size=128)]                 # 128 'windows', one gradient each
q = np.square(sample).sum(axis=1)                        # |g_i|^2 of each
m = np.square(sample.mean(axis=0)).sum()                 # |mean of the 128|^2
n = len(sample)
G2 = (n * m - q.mean()) / (n - 1)
S_hat = (q.mean() - m) * n / (n - 1)
print(f"estimated from 128 gradients: |G|^2 = {G2:.3f}, S = {S_hat:.2f}, B_simple = {S_hat / G2:.1f}")
```

```text
estimated from 128 gradients: |G|^2 = 10.056, S = 133.47, B_simple = 13.3
```

### 4.3 Accumulation gives the batch gradient

Two passes of 2, each loss divided by 2, leave the same gradient as one pass of 4.

```python run
import torch

torch.manual_seed(0)
model = torch.nn.Linear(3, 1)
x, t = torch.randn(4, 3), torch.randn(4, 1)
loss = torch.nn.functional.mse_loss(model(x), t)         # one pass of 4
grads_full = torch.autograd.grad(loss, list(model.parameters()))
model.zero_grad()
for part in (slice(0, 2), slice(2, 4)):                  # two passes of 2, each scaled by 1/2
    (torch.nn.functional.mse_loss(model(x[part]), t[part]) / 2).backward()
print("accumulated = one batch:", all(torch.allclose(a, p.grad) for a, p in zip(grads_full, model.parameters())))
```

```text
accumulated = one batch: True
```

### 4.4 What clipping does to Adam

Multiplying every gradient by the same 0.37 leaves Adam's path unchanged up to rounding and ε. Clipping each gradient to norm 1 (they are about 4.5 long, by different amounts) changes it: after 200 steps a coordinate differs by 0.072, seven times one step's size.

```python run
def adam_path(clip=None, scale: float = 1.0, steps: int = 200) -> torch.Tensor:
    torch.manual_seed(1)
    w = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([w], lr=1e-2, betas=(0.9, 0.99), eps=1e-8)
    for _ in range(steps):
        opt.zero_grad()
        w.grad = scale * (w.detach() - 1.0 + 2.0 * torch.randn(5))     # a noisy gradient
        if clip is not None:
            torch.nn.utils.clip_grad_norm_([w], clip)                   # scaled down to norm `clip` when longer
        opt.step()
    return w.detach()


plain = adam_path()
print(f"every gradient times 0.37: max change in w after 200 steps {(adam_path(scale=0.37) - plain).abs().max():.1e}")
print(f"every gradient clipped to norm 1: max change {(adam_path(clip=1.0) - plain).abs().max():.1e} "
      f"(one step moves w by at most {1e-2:.0e} per coordinate)")
```

```text
every gradient times 0.37: max change in w after 200 steps 6.0e-08
every gradient clipped to norm 1: max change 7.2e-02 (one step moves w by at most 1e-02 per coordinate)
```

### 4.5 The two schedules and their decay

From the lab's own `lr_at`. Inside the warm-up the rates at equal tokens differ slightly (the steps are coarser in Phase 4B). After it they are equal.

```python run
import math
from research.llm_lab.training.train_gpt import TrainConfig, lr_at

runs = {"Phase 4B": TrainConfig(steps=3355, warmup_steps=100), "Phase 4C": TrainConfig(steps=13420, warmup_steps=400)}
for name, cfg in runs.items():
    rates = [lr_at(s, cfg) for s in range(cfg.steps)]
    product = math.prod(1 - r * cfg.weight_decay for r in rates)
    print(f"{name}: {cfg.steps:,} updates, sum of rates {sum(rates):.4f}, decay factor {product:.4f}, "
          f"exp(-0.1 x sum) {math.exp(-cfg.weight_decay * sum(rates)):.4f}")
for tokens in (409_600, 2_048_000, 13_742_080, 27_475_968):
    print(f"at {tokens:>10,} tokens: 4B rate {lr_at(tokens // 8192, runs['Phase 4B']):.3e}, "
          f"4C rate {lr_at(tokens // 2048, runs['Phase 4C']):.3e}")
```

```text
Phase 4B: 3,355 updates, sum of rates 1.8412, decay factor 0.8318, exp(-0.1 x sum) 0.8318
Phase 4C: 13,420 updates, sum of rates 7.3620, decay factor 0.4789, exp(-0.1 x sum) 0.4789
at    409,600 tokens: 4B rate 5.100e-04, 4C rate 5.025e-04
at  2,048,000 tokens: 4B rate 9.953e-04, 4C rate 9.953e-04
at 13,742,080 tokens: 4B rate 5.719e-04, 4C rate 5.717e-04
at 27,475,968 tokens: 4B rate 1.000e-04, 4C rate 1.000e-04
```

### 4.6 Coverage with and without replacement

On 100,000 positions and windows of 100.

```python run
rng = np.random.default_rng(1)
n_positions, T = 100_000, 100
for passes in (0.5, 1.0, 2.0):
    windows = int(passes * n_positions / T)
    hit = np.zeros(n_positions, dtype=bool)
    for start in rng.integers(0, n_positions - T + 1, size=windows):   # random windows, with replacement
        hit[start:start + T] = True
    print(f"{passes:.1f} passes by count: with replacement {hit.mean():.3f} (1 - e^-x = {1 - math.exp(-passes):.3f}), "
          f"without replacement {min(passes, 1.0):.3f}")
```

```text
0.5 passes by count: with replacement 0.401 (1 - e^-x = 0.393), without replacement 0.500
1.0 passes by count: with replacement 0.628 (1 - e^-x = 0.632), without replacement 1.000
2.0 passes by count: with replacement 0.873 (1 - e^-x = 0.865), without replacement 1.000
```

### 4.7 Temperature cannot change a greedy answer

Five logits with end-of-text first: the temperature moves its probability, but never the argmax.

```python run
z = torch.tensor([2.0, 1.2, 0.9, 0.5, 0.1])               # logits: end-of-text first, then four other tokens
for tau in (0.5, 1.0, 1.3, 2.0):
    p = torch.softmax(z / tau, dim=-1)
    pick = "end-of-text" if int(p.argmax()) == 0 else "text"
    print(f"temperature {tau}: p(end-of-text) {p[0]:.3f}, a sampled answer is empty {p[0]:.0%} of the time; greedy picks {pick}")
```

```text
temperature 0.5: p(end-of-text) 0.722, a sampled answer is empty 72% of the time; greedy picks end-of-text
temperature 1.0: p(end-of-text) 0.464, a sampled answer is empty 46% of the time; greedy picks end-of-text
temperature 1.3: p(end-of-text) 0.397, a sampled answer is empty 40% of the time; greedy picks end-of-text
temperature 2.0: p(end-of-text) 0.322, a sampled answer is empty 32% of the time; greedy picks end-of-text
```

### 4.8 The token saving the noise scale predicts

For batch 1 against batch 4, at the noise scales Phase 4B measured (11 to 73 windows).

```python run
for b_noise in (11, 17, 26, 73):
    tokens = (1 + 1 / b_noise) / (1 + 4 / b_noise)         # tokens needed by batch 1 over tokens needed by batch 4
    updates = 4 * tokens                                    # updates: four per batch-4 update, times the token ratio
    print(f"B_noise {b_noise:2d}: batch 1 needs {1 - tokens:.1%} fewer tokens and {updates:.2f} times the updates of batch 4")
```

```text
B_noise 11: batch 1 needs 20.0% fewer tokens and 3.20 times the updates of batch 4
B_noise 17: batch 1 needs 14.3% fewer tokens and 3.43 times the updates of batch 4
B_noise 26: batch 1 needs 10.0% fewer tokens and 3.60 times the updates of batch 4
B_noise 73: batch 1 needs 3.9% fewer tokens and 3.84 times the updates of batch 4
```

## 5. What happened in our two runs

Section 4 measured each mechanism on a toy. This section measures them in the two real runs:

| | Phase 4B (2026-12-26) | Phase 4C (2026-12-27) |
|---|---|---|
| Sequences of 2,048 tokens per update | 4 (2 accumulated passes of 2) | 1 |
| Updates | 3,355 | 13,420 |
| Warm-up | 100 updates = 819,200 tokens | 400 updates = 819,200 tokens |
| Sum of learning rates; decay product | 1.8412; 0.8318 | 7.3620; 0.4789 |
| Adam's horizons (β₁, β₂) in tokens | 81,920 and 819,200 | 20,480 and 204,800 |
| Time; power | 12.8 minutes; mains | 15.8 minutes; battery |

Everything else is identical and was checked before the second run: the initial weights (same SHA-256),
the tokenizer, the 120 MB of training text, the 27,484,160 training tokens in the same windows and the same
order (one fingerprint over all 13,420 windows), the evaluation windows, the exclusions, the peak and floor
learning rates, the weight decay, the clip and the precision. The numbers come from the runs' reports and
`eval/phase_4c.py`. Every chart is drawn by `eval/phase_4c.py --only figures` and has its numbers in a
table under it. [PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md) has the intervals and the
predictions written before the run.

### 5.1 Loss against tokens

![Dev loss against tokens processed: Phase 4C's curve lies below Phase 4B's at every point, and the gap widens toward the end](figures/phase_4c_loss_vs_text_read.svg)

| Tokens processed | Phase 4B: update, dev loss | Phase 4C: update, dev loss | 4C minus 4B (nats per token) |
|---:|---|---|---:|
| 2.0 M | 250: 5.0035 | 1,000: 4.7515 | −0.252 |
| 4.1 M | 500: 4.5940 | 2,000: 4.5281 | −0.066 |
| 8.2 M | 1,000: 4.3164 | 4,000: 4.2389 | −0.078 |
| 12.3 M | 1,500: 4.1258 | 6,000: 4.0122 | −0.114 |
| 16.4 M | 2,000: 3.9763 | 8,000: 3.8264 | −0.150 |
| 20.5 M | 2,500: 3.8735 | 10,000: 3.6909 | −0.183 |
| 24.6 M | 3,000: 3.8118 | 12,000: 3.6117 | −0.200 |
| 27.5 M | 3,355: 3.7813 | 13,420: 3.5712 | −0.210 |

Both runs evaluate the same 32 dev windows, so the comparison is exact. Phase 4C is lower at every pair.
The gap is largest at the start, where Phase 4C had already made four times as many updates. It narrows to
0.06 at 4 to 6 M tokens, then grows steadily to 0.21 at the end. Phase 4C reached Phase 4B's final loss
(3.7813) at update 8,500, after 17.4 M tokens: 63% of the budget.

Read as a token saving: to reach the losses Phase 4C had at 4.1, 8.2, 12.3 and 16.4 M tokens, Phase 4B
needed 5.1, 9.8, 15.4 and 23.4 M. That is 19%, 16%, 20% and 30% fewer tokens for Phase 4C. Section 2's
model predicts 14% with B_noise = 17 (section 3) and 20% with B_noise = 11: it fits the middle of the run. It
does not fit the end. B_simple rose to 73 during Phase 4B (section 5.7), where the model predicts 4%, while
the saving grew. The model assumes a learning rate tuned for each batch size; here both runs use the same
rate per update. Section 5.8 lists what else changed with the batch.

### 5.2 Loss against updates

![Dev loss against optimizer updates: Phase 4B's short curve lies below Phase 4C's long one at every update both made](figures/phase_4c_loss_vs_updates.svg)

| Update | 250 | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,250 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 4B | 5.0035 | 4.5940 | 4.3164 | 4.1258 | 3.9763 | 3.8735 | 3.8118 | 3.7911 |
| Phase 4C | 5.9518 | 5.1669 | 4.7515 | 4.5978 | 4.5281 | 4.4609 | 4.3960 | 4.3504 |
| 4C minus 4B | +0.948 | +0.573 | +0.435 | +0.472 | +0.552 | +0.587 | +0.584 | +0.559 |

At equal updates, Phase 4C is behind at every pair: it has read a quarter of the tokens. So neither axis
lines the two curves up. Per token, one sequence per update did better; per update, four did. The loss
followed neither the update count alone nor the token count alone.

### 5.3 Gradient norms

![Median gradient norm before clipping, per fiftieth of the run: Phase 4C's stays near 1.0 until about 8 M tokens, then climbs to 2.0; Phase 4B's stays near 0.6 and climbs to 1.1](figures/phase_4c_grad_norm.svg)

| Tokens processed (end of stretch) | Phase 4B median norm | Phase 4C median norm | Phase 4B updates clipped | Phase 4C updates clipped |
|---:|---:|---:|---:|---:|
| 2.8 M | 0.602 | 0.939 | 0% | 30% |
| 5.5 M | 0.623 | 0.931 | 0% | 25% |
| 8.2 M | 0.665 | 0.996 | 0% | 49% |
| 11.0 M | 0.718 | 1.131 | 0% | 91% |
| 13.7 M | 0.821 | 1.336 | 2% | 100% |
| 16.5 M | 0.893 | 1.454 | 10% | 100% |
| 19.2 M | 0.949 | 1.640 | 22% | 100% |
| 22.0 M | 1.026 | 1.809 | 67% | 100% |
| 24.7 M | 1.068 | 1.913 | 93% | 100% |
| 27.5 M | 1.128 | 2.038 | 100% | 100% |

(Each row is one fiftieth of the run, ending at the tokens shown; the chart has all fifty.) One sequence's
gradient is the mean gradient plus the noise of one window; four sequences average four noises. Section
2's formula predicts a norm of √(‖G‖² + S) against √(‖G‖² + S/4): when the noise dominates, the ratio
approaches √4 = 2. The measured ratio rises from 1.5 to 1.8. The two runs are at different weights at the
same token count, so the clean comparison is the probe in section 5.7, which measures both batch sizes at
the same weights. Both runs' norms rise as the learning rate falls (Spearman −0.93 and −0.90 after the
warm-up). Phase 4B's probe shows which part grew: the mean gradient's norm stayed between 0.24 and 0.46,
while the noise √S rose from 0.99 to 2.22 (section 5.7).

### 5.4 Clipping

![Share of updates clipped per fiftieth of the run: Phase 4C clips 23% to 43% of its updates until about 8 M tokens and every update from 12.3 M; Phase 4B clips almost none until about 14 M tokens, then rises to 100%](figures/phase_4c_clipping.svg)

The numbers are the last two columns of the table in section 5.3. Over the whole run, Phase 4B clipped
26.5% of its 3,355 updates and Phase 4C 77.7% of its 13,420. Phase 4C clipped every update from 12.3 M
tokens on, with an average factor of 0.54 in its last third. Its gradients then reached Adam at a length
of exactly 1.0.

Is that instability? Section 4's toy says what clipping does under Adam: a constant factor cancels, and a
varying one reweights updates, so that long gradients count for less. The usual signs of instability were
absent. No update's norm exceeded 4.5 times the run's median after the warm-up (the watch rule was 10).
Only 4 updates exceeded 3 times their running median. The worst fiftieth of the run raised the mean
training loss by 0.033, and the dev loss fell at every one of the 54 evaluations. Like Phase 4B's (section
1.4 of the results), this is ordinary behaviour: the noise grew as the signal shrank, and the clip, set at
1.0 for both runs and not changed, cut more of the noisier single-window gradients.

### 5.5 Coverage

![Share of the training view's positions that were ever a target: random windows with replacement reach 63%, one pass without replacement would reach 100%](figures/phase_4c_coverage.svg)

| Tokens processed | Passes by count | With replacement, measured | 1 − e⁻ˣ | Without replacement |
|---:|---:|---:|---:|---:|
| 2.7 M | 0.1 | 9.62% | 9.52% | 10% |
| 5.5 M | 0.2 | 18.33% | 18.13% | 20% |
| 8.2 M | 0.3 | 26.00% | 25.92% | 30% |
| 11.0 M | 0.4 | 33.20% | 32.97% | 40% |
| 13.7 M | 0.5 | 39.43% | 39.35% | 50% |
| 16.5 M | 0.6 | 45.14% | 45.12% | 60% |
| 19.2 M | 0.7 | 50.38% | 50.34% | 70% |
| 22.0 M | 0.8 | 55.13% | 55.07% | 80% |
| 24.7 M | 0.9 | 59.34% | 59.34% | 90% |
| 27.5 M | 1.0 | 63.31% | 63.21% | 100% |

Both runs read exactly these windows, so this chart is the same for both. Section 2's 1 − e⁻ˣ predicts the
measured curve to within 0.23 points everywhere. That is the spread of one random draw: 30 simulated draws
of 13,420 windows over the same length gave coverages with a standard deviation of 0.24 points (62.64% to
63.68%). 36.7% of the text was never a target, in either run. Section 10.2 of the results designs the run
that would read all of it.

### 5.6 Against the baselines

![Validation bits per byte at every kept checkpoint: Phase 4C below Phase 4B at every token count, both above the Phase 3 nano at 1.001 and the n-gram at 0.940](figures/phase_4c_val_bpb.svg)

| Model, on the 59 validation companies (E09 scoring) | Bits per byte | Minus the 120 MB n-gram [95%] |
|---|---:|---:|
| The same GPT, untrained | 2.7646 | |
| Phase 4B, 3,355 updates of 4 sequences | 1.2474 | +0.3070 [+0.2825, +0.3327] |
| Phase 4C, 13,420 updates of 1 sequence | 1.1689 | +0.2285 [+0.2041, +0.2541] |
| Phase 3 nano (64-token window, 100 MB) | 1.0012 | |
| Kneser-Ney n-gram, order 8, fitted to the same 120 MB | 0.9404 | 0 |

Phase 4C minus Phase 4B on validation: −0.0785 bits per byte [−0.0810, −0.0765], paired over the same
chunks. The difference is about the same on every view: −0.0797 on the training sample, −0.0771 on dev,
−0.0784 on the second validation set. It also holds at every one of the 14 matched checkpoints, from
−0.026 at 4.1 M tokens. Phase 4C closed a quarter of Phase 4B's gap to the n-gram and a third of its gap
to the Phase 3 nano (+0.1677 [+0.1642, +0.1715]). It is still behind both.

### 5.7 The noise scale, measured in both runs

`eval/gradient_probe.py` takes a checkpoint and computes the gradient of 128 fixed training windows, one at
a time, then estimates ‖G‖² and S with section 2's formulas and B_simple = S/‖G‖², with a jackknife
error. It ran on both runs at the same token counts.

| Tokens processed | 4B: ‖G‖ | 4B: √S | 4B: B_simple | 4C: ‖G‖ | 4C: √S | 4C: B_simple |
|---:|---:|---:|---:|---:|---:|---:|
| 0 (the same initial weights) | 1.382 | 1.126 | 0.7 | 1.382 | 1.126 | 0.7 |
| 2.0 M | 0.240 | 0.987 | 17.0 ± 1.8 | 0.274 | 0.952 | 12.1 ± 0.8 |
| 6.1 M | 0.264 | 1.120 | 18.0 ± 1.2 | 0.281 | 0.941 | 11.2 ± 0.6 |
| 10.2 M | 0.371 | 1.333 | 12.9 ± 0.9 | 0.521 | 1.114 | 4.6 ± 0.3 |
| 14.3 M | 0.464 | 1.591 | 11.8 ± 0.9 | 0.444 | 1.325 | 8.9 ± 0.7 |
| 18.4 M | 0.368 | 1.785 | 23.5 ± 1.1 | 0.567 | 1.612 | 8.1 ± 0.4 |
| 22.5 M | 0.276 | 1.997 | 52.4 ± 4.5 | 0.574 | 1.851 | 10.4 ± 0.5 |
| 27.5 M (the end) | 0.258 | 2.215 | 73.5 ± 3.9 | 0.631 | 2.067 | 10.7 ± 0.5 |

(Every 2 M tokens is in `artifacts/eval/phase_4c/gradients_4b.json` and `gradients_4c.json`; the table
shows every other row.) The step-0 rows agree to every digit, as they must: same weights, same windows.

Three things stand out.

1. **Both batches are below the noise scale everywhere.** B_simple never fell below 3.9 windows in either
   run: 11.3 to 73.5 in Phase 4B, 3.9 to 12.1 in Phase 4C. One window's gradient is mostly noise. At the
   last checkpoints, the mean gradient makes up 8.5% of one window's squared norm in Phase 4C and 1.3% in
   Phase 4B (27% and 5.2% for a batch of 4).
2. **The noise scale belongs to the point in weight space, not to the configuration.** The two runs went to
   different weights, and there the probe finds different noise scales. Phase 4C's mean gradient stayed
   larger (‖G‖ 0.27 to 0.75 against 0.24 to 0.46) while its noise was a little smaller (√S 0.94 to 2.07
   against 0.99 to 2.22). Phase 4B's end sits where the mean gradient is small and the noise large; Phase
   4C's does not. Section 2's token-saving formula needs one B_noise for both runs, and there is none.
3. **The probe predicts the clipping.** At each checkpoint it computes the expected norm of a batch of 1
   and of 4 at the same weights. At Phase 4C's end these are 2.16 and 1.21: a single window is above the
   clip at 1.0 nearly always, as in section 5.4.

The weights also moved further in Phase 4C, although they decayed more. Their total norm went from 44.6 at
the start to 97.1, against 84.2 for Phase 4B. The token embedding ended at 44.0 against 34.4, the final
layer norm at 31.1 against 22.3, and the attention of the last two blocks at 15.6 to 18.0 against 10.8.
Only the position table (7.9 against 10.2), the first two blocks' layer norms (13.4 and 14.8 against 16.1
and 16.5) and the first block's attention (10.0 against 10.2) ended smaller.

### 5.8 What changed with the batch

The batch was the only setting changed by hand. These moved with it:

| Quantity | Phase 4B | Phase 4C | Why it moved |
|---|---:|---:|---|
| Noise of each update's gradient | S/4 | S | one window instead of four |
| Updates | 3,355 | 13,420 | the same tokens in smaller pieces |
| Sum of learning rates | 1.8412 | 7.3620 | the same rate per update, four times the updates |
| Decay product Π(1 − ηλ) | 0.8318 | 0.4789 | the same, compounded four times as often |
| Adam's β₂ horizon in tokens | 819,200 | 204,800 | β counts updates, not tokens |
| Updates clipped | 26.5% | 77.7% | noisier gradients against the same clip |

The decay product is measured, not only computed. The 108 embedding rows that no input ever read change
only through the decay. In Phase 4C they ended at 0.478917 to 0.478920 of their initial values; the
schedule predicts 0.47892. In Phase 4B they ended at 0.83183, as predicted.

With Adam, each update moves each weight by about the learning rate, whatever the gradient's size. So
four times the updates at the same rate give four times the total step length, and Phase 4C's weights did
travel further (section 5.7). A step budget that limits Phase 4B would explain why its loss lags per
token, and most of all late in the run, where the rate is small. That is a hypothesis, not a result: the
larger step budget, the stronger decay, the shorter Adam horizons and the reweighting by the clip all came
together. One explanation is already ruled out. Stronger decay could have helped by keeping the weights
small, which raises the effective step of weights that feed a layer norm; but Phase 4C's weights ended
larger, not smaller. Section 10.6 of [the results](../evaluation/PHASE_4C_RESULTS.md) designs the runs that
separate the rest.

## 6. End-of-text and effective context

The benchmark's answers are empty for both runs ([PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), section 7). This
section finds out why, with `eval/end_of_text.py`. It is a diagnostic: the benchmark is unchanged, nothing
suppresses end-of-text, and none of these numbers is a score.

### 6.1 How a prompt reaches the model

`bench/solvers.py` encodes `render_prompt(view) + "\n\n"`: the scenario's text, then a blank line. Nothing
marks a document start; no end-of-text comes before the prompt. The last eight tokens of QMB-001 are `s`,
` you`, ` to`, ` sh`, `ow`, ` it`, `.` and `\n\n`. The tokenizer has one special token, end-of-text (id
4,095), and the training text has it after every chunk. Typed as text, the string `<|endoftext|>` encodes
to 8 ordinary tokens, so no prompt can contain the id by accident.

### 6.2 What end-of-text means in the training text

| Fact (the 120 MB training view) | Value |
|---|---|
| End-of-text tokens | 32,944 of 27,483,606 (0.12%) |
| Chunk length in tokens | median 834, 95th percentile 1,071, longest 1,963 (median 3,789 bytes) |
| The token before an end-of-text | "\n" 93.0% of the time, "\n\n" 5.4% |
| P(end-of-text next, after "\n") | 0.071 |
| P(end-of-text next, after "\n\n") | 0.188 (9,490 blank lines) |

A chunk is a piece of about 4 KB of a filing, and 98.4% of chunks end at a line break. So a model can
learn two cues for an ending: the current token (a line break, above all a blank line) and how far the
text has run since the last end-of-text (90% of chunks end between 596 and 1,071 tokens; only 1% of
training positions are 1,024 or more tokens past one). The benchmark prompts are 409 to 1,138 tokens long
(median 805.5) and end with a blank line, so both cues say "end".

### 6.3 The first token after a prompt

`first_tokens` runs each prompt once, (1, T) → logits (1, T, V), and keeps the last row: the distribution
of the first answer token. In both runs end-of-text is the most probable token after every one of the 28
prompts.

| | Phase 4B | Phase 4C |
|---|---:|---:|
| End-of-text is the most probable first token | 28 of 28 | 28 of 28 |
| Its probability: median (range) | 0.515 (0.453 to 0.622) | 0.448 (0.241 to 0.715) |
| Spearman correlation of that probability with the prompt's length | +0.13 | +0.93 |
| At the 91 blank lines inside the prompts: median | 0.262 | 0.217 |
| The same, before token 256 / from token 512 | 0.300 / 0.158 | 0.216 / 0.247 |

Phase 4B's probability hardly depends on how long the prompt is. Phase 4C's follows it closely: 0.26 for
the shortest prompt (409 tokens), 0.70 for the longest (1,138). Each change below to how the prompt ends
removes or adds one cue (median probability of end-of-text, then what greedy decoding does):

| Prompt ending | What it tests | Phase 4B | Phase 4C |
|---|---|---|---|
| A blank line (the benchmark) | the benchmark as it is | 0.515; 28 stop at once | 0.448; 28 stop at once |
| One newline | the blank-line cue weakened | 0.031; 28 write bullets ("•\n•\n…") | 0.112; 27 stop at once, 1 writes text |
| Nothing after the format line | no line-break cue | 0.0002; 28 write | 0.0001; 27 write only whitespace, then stop |
| A blank line, then "Answer:" | an answer cue | 0.0003; 28 write | 0.0006; 22 write, 6 write only whitespace, then stop |
| A blank line, then "Answer: " | the same, ending in a space | 0.0003; 28 write | 0.0003; 28 write |
| End-of-text before the prompt | a document start, as in training | 0.491; 28 stop at once | 0.396; 24 stop, 4 write 10-K headings |
| Only the prompt's last 256 tokens | the length cue removed | 0.430; 28 stop at once | 0.285; 18 write 10-K headings, 10 stop |

Phase 4B stops because of the blank line: take it away and it writes; shorten the prompt and it still
stops. Phase 4C uses both cues: shortening the prompt to 256 tokens lowers the probability and makes 18 of
28 continue. Without a blank line it writes whitespace and then stops (27 of 28), which fits a length cue
strong enough on its own after 409 tokens or more. What either model writes when it does not stop
is not an answer: bullets, fragments ("/s"), 10-K headings. "Answer:" is a cue that neither has seen.

### 6.4 Temperature

Sampling at temperature τ draws from softmax(z/τ), where z are the logits. τ < 1 sharpens the distribution
toward its argmax; τ > 1 flattens it. The argmax itself never moves (block 4.7), so the official, greedy
answer is empty at every temperature.

| Temperature | Phase 4B: median p | Phase 4C: median p | Phase 4B: empty samples | Phase 4C: empty samples |
|---:|---:|---:|---:|---:|
| 0.5 | 0.955 | 0.897 | | |
| 0.7 | | | 96 of 112 | 77 of 112 |
| 0.8 | 0.723 | 0.636 | | |
| 1.0 | 0.515 | 0.448 | 55 of 112 | 54 of 112 |
| 1.3 | 0.258 | 0.224 | 30 of 112 | 25 of 112 |
| 2.0 | 0.049 | 0.043 | | |

The probabilities are exact, from the logits. The samples are 4 seeds for each of the 28 prompts, and at
temperature 1 their empty share (49% and 48%) is close to the probabilities above, as it should be. A high
temperature makes answers non-empty by making every token more likely, including wrong ones: it does not
teach the model to answer.

### 6.5 Calibration: does the model end text where text ends?

A model is calibrated for an event when the probability it gives the event matches how often the event
happens. `calibration` runs 223 windows of the val view and, at every position, compares the predicted
probability of end-of-text with whether one comes next.

| Where | Positions | Observed rate | Phase 4B predicts | Phase 4C predicts |
|---|---:|---:|---:|---:|
| After a blank line | 149 | 0.134 | 0.114 | 0.157 |
| After a newline | 7,051 | 0.0733 | 0.0716 | 0.0753 |
| 0 to 255 tokens since the last end-of-text | 133,440 | 0.0000225 | 0.00079 | 0.00013 |
| 256 to 511 | 114,026 | 0.0000877 | 0.00120 | 0.00072 |
| 512 to 767 | 87,196 | 0.00107 | 0.00129 | 0.00192 |
| 768 to 1,023 | 28,147 | 0.00703 | 0.00186 | 0.00393 |
| 1,024 to 1,535 | 2,990 | 0.00803 | 0.00176 | 0.00438 |

By current token, both models are close to the truth. By distance, the truth rises about 360-fold from the
start of a chunk to past 1,024 tokens. Phase 4B's prediction rises 2.2-fold, Phase 4C's 35-fold: Phase 4C
has learned the length cue, too weakly but far better. On the same windows, greedy decoding stops at 22.4%
of the true chunk ends for Phase 4B (123 of 550) and 64.2% for Phase 4C (353 of 550), and falsely at 0.18%
and 0.30% of the other positions.

### 6.6 Effective context, and the two scores

A model's window is how much it can see; its effective context is how much it uses. Two measurements give
it, both on the val view (E09's scoring, bits per byte):

**The same tokens, scored with a shorter window.** A window of K tokens slides by K/2, so each scored token
sees at least K/2 tokens before it. Each row is that score minus the full window's, with a 95% interval
over companies:

| Window (context at least) | Phase 4B | Phase 4C |
|---|---:|---:|
| 64 (32) | +0.0065 [+0.0050, +0.0078] | +0.0164 [+0.0154, +0.0175] |
| 256 (128) | −0.0053 [−0.0064, −0.0044] | +0.0008 [+0.0001, +0.0013] |
| 1,024 (512) | −0.0050 [−0.0061, −0.0040] | −0.0022 [−0.0026, −0.0018] |

Phase 4B's effective context is at most 256 tokens: more never helped. Phase 4C's reaches about 1,000:
1,024 tokens beat 256 by about 0.003. Neither gains from its full 2,048, on these measures.

**Loss by position**, in fixed windows of 2,048 tokens (position p has p tokens of context):

| Position | 0 | 1 to 3 | 4 to 15 | 16 to 63 | 64 to 255 | 256 to 1,023 | 1,024 to 2,047 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 4B | 1.7155 | 1.4535 | 1.3436 | 1.2847 | 1.2528 | 1.2529 | 1.2361 |
| Phase 4C | 1.7237 | 1.4276 | 1.2794 | 1.2214 | 1.1811 | 1.1779 | 1.1569 |

Most of the drop happens in the first 64 positions, in both runs, and most of Phase 4C's gain over Phase 4B
is in place by positions 4 to 15 (−0.064, against −0.079 at the end). The text at each position is
different, so this table mixes context with what kind of text sits where; the shorter-window scores above
compare the same tokens.

**Why Phase 4B reported 1.2550 and 1.2474.** The in-training dev score reads 32 fixed windows of the dev
selection view and scores every position, including the first ones with little context. E09 scores every
token of a view once with at least 1,024 tokens of context. For Phase 4B's best checkpoint, changing only
the scoring moves the dev score from 1.2550 to 1.2485 (−0.0065), and then changing only the text from dev
to val moves it to 1.2474 (−0.0011). For Phase 4C: 1.1852, 1.1733, 1.1689. Both steps are well inside the
in-training score's standard error of 0.029: the 32 windows are a sample. Compare in-training numbers with
each other, and E09 numbers with each other ([PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md),
section 6).

## 7. Where it is in the code

| What | Where |
|---|---|
| The update: one pass, or accumulated passes, then the clip and one AdamW step | `training/pretrain.py` `update`, which calls `train_gpt.training_step` or `train_gpt.accumulated_step` (`clip_grad_norm_` with `max_norm` 1.0) |
| The learning rate at each update | `training/train_gpt.py` `lr_at`; the warm-up and length in updates come from the config (`warmup_steps`, `steps`) |
| Which parameters decay | `training/train_gpt.py` `make_optimizer`: weight decay 0.1 on tensors with two or more dimensions, none on biases and norms |
| Drawing 4 windows and serving them one at a time | `training/pretrain.py` `WindowSource` (`draw_size` 4, `batch_size` 1 in `configs/pretrain_nano_2048_b1.json`) |
| The fingerprint of the windows served | `training/pretrain.py` `chain`; the same hash without training in `training/coverage.py` `fingerprint` |
| Saving and resuming in the middle of a draw | `training/pretrain.py` `save_latest` and `resume` (the source's position, its random state and the fingerprint so far) |
| The dev score during training (32 fixed windows) | `training/pretrain.py` `dev_loss`; split by position in `eval/phase_4c.py` `window_scores` |
| Every token once with at least 1,024 tokens of context | `eval/pretrain_eval.py` `gpt_scorer` (stride T/2) through `eval/corpus_eval.py` `score_stream` |
| The pre-run checks: initial weights, tokenizer, corpus, evaluation windows, exclusions, budget, schedule in tokens, decay, Adam horizons | `training/integrity.py` (`compare`, `schedule_in_tokens`, `decay`, `horizons`) |
| Coverage of the training text | `training/coverage.py` `run_windows` and `target_counts`; the curve in `eval/phase_4c.py` `coverage_rows` |
| Per-window gradients, ‖G‖², S, B_simple, by parameter group | `eval/gradient_probe.py` `probe` and `estimates` |
| Adam's update against the weights, by group | `eval/gradient_probe.py` `adam_update` |
| Clipping and norms over the run | `eval/gradient_probe.py` `run_record`; both clipped-share definitions in `eval/phase_4c.py` `clipping` |
| The end-of-text diagnostics | `eval/end_of_text.py`: `training_stats`, `prompt_ids`, `first_tokens`, `variants`, `temperature_part`, `calibration` |
| The two runs compared | `eval/phase_4c.py` `dev_pairs`, `matched_steps`, `paired_rows`, `verdict_p1`, `predictions` |
| Checkpoint loading, inference and the resume test | `eval/phase_4c.py` `file_record`, `resumed_leg` and `resume_check` |
| Whether the device repeats an update: one update twice, the resumed leg twice | `eval/phase_4c.py` `update_twice`, `largest_difference` and `run_determinism` |
| A paired difference with the lower run named | `eval/phase_4c.py` `phase_4c_minus_4b`, around `eval/corpus_eval.py` `paired_difference` |

## 8. Limitations

- **One seed per configuration.** Every comparison of the two runs is one pair. The intervals cover the
  sampling of validation companies, not a second seed, and this lab has measured a seed spread only on a
  smaller model (0.001 bits per byte, E07).
- **A bundle, not a cause.** Changing the batch changed the noise, the update count, the sum of the learning
  rates, the decay product, Adam's horizons in tokens and the clipping together. The guide's maths explains
  each part; the two runs cannot say which part produced Phase 4C's lead
  ([PHASE_4C_RESULTS.md](../evaluation/PHASE_4C_RESULTS.md), section 10.6 designs the runs that can).
- **One small model, one text.** B_simple depends on the model, the loss and the data. The noise scales
  here (4 to 74 windows) belong to a 2.1 M-parameter GPT on 10-K text; a larger model's are different.
- **The noise-scale model is an approximation.** 1 + B/B_noise comes from SGD on a locally quadratic loss,
  with the best step size at each batch size. These runs used Adam, a warm-up, a cosine decay, clipping and
  the same learning rate at both batch sizes, so it gives the size of an effect, not its value: the measured
  token saving (16% to 38% where it could be measured) went beyond its 4% to 20%.
- **The probe is an estimate.** 128 windows per checkpoint and a jackknife over 8 groups. Where ‖G‖² is
  small, late in a run, B_simple's error is largest.
- **The toy blocks are toys.** Section 4's regression and five-logit examples show the mechanisms exactly,
  but their numbers are not the lab model's.
- **28 prompts, one format.** The end-of-text findings describe these prompts and this serialization.
- **The Apple GPU does not repeat itself bit for bit.** One update from the same state differs by about
  10⁻⁹ between executions, so neither run would repeat in every digit. The differences in this guide are
  far larger.

## 9. Common mistakes

- **Keeping the warm-up in updates when the batch changes.** Phase 4C with Phase 4B's 100 warm-up updates
  would have warmed up over 204,800 tokens instead of 819,200, and its whole cosine would have been out of
  step with Phase 4B's at equal tokens. Count the schedule in tokens, then convert.
- **Forgetting that AdamW's decay compounds per update.** Four times the updates at the same rate square
  the decay twice: 0.8318 became 0.4789. Every unread embedding row of Phase 4C ended at that fraction of
  its start (section 5.8).
- **Reading clipping frequency as instability.** Phase 4C clipped every update from 12.3 M tokens on and
  was stable: no spike above 4.5 times the median norm, and the dev loss never rose. Instability shows as
  spikes against a running median and as loss jumps.
- **Comparing an in-training dev number with an E09 score.** 1.2550 and 1.2474 are different texts and
  different scorings (section 6.6). Compare in-training numbers with each other, E09 numbers with each other.
- **Calling one pass by count one epoch.** With random windows, one pass by count reaches 63% of the text.
- **Concluding from one seed.** Both runs here are one seed each. A paired interval over companies is not
  an interval over seeds.
- **Suppressing end-of-text to pass a format check.** It changes the decoder, not the model, and a
  benchmark score that needs it no longer measures the model. Section 6 measures the end-of-text
  behaviour instead.
- **Expecting temperature to change a greedy answer.** Greedy decoding takes the argmax, which no
  temperature moves.

## 10. Interview questions

1. **You cut the batch from 4 sequences to 1 and keep the token budget. Which hyperparameters change without
   you touching them?** The update count (×4). With the same rate per update: the sum of the rates (×4),
   so AdamW's decay product goes from p to about p⁴; Adam's averaging horizons in tokens (÷4, since β counts
   updates); the warm-up in tokens unless it is rescaled; and how often and how hard the clip acts, because
   one sequence's gradient is noisier.
2. **Derive E‖ḡ_B‖² = ‖G‖² + S/B.** ḡ_B = G + (1/B)Σεᵢ with independent εᵢ of mean zero. The cross terms
   vanish in expectation, and E‖(1/B)Σεᵢ‖² = (1/B²) · B · E‖ε‖² = S/B.
3. **How would you estimate the critical batch size of a run?** From per-example gradients at a
   checkpoint: unbiased ‖G‖² and S from N independent windows, B_simple = S/‖G‖², with a jackknife for its
   error. Repeat at several checkpoints: it grows as the loss falls (Phase 4B: 17 to 73).
4. **Why can gradient clipping be almost a no-op under Adam, and when is it not?** Adam divides m̂ by √v̂,
   so multiplying every gradient by one constant cancels. A clip factor that varies between updates
   reweights them inside m and v: long gradients count for less.
5. **A run clips 100% of its updates late in training. Is it unstable?** Not by itself. Look for spikes
   against a running median, loss jumps and a rising dev loss. In Phase 4C the norms rose smoothly as the
   learning rate fell, and nothing else moved.
6. **Is gradient accumulation exactly a bigger batch?** The gradient is the same for a mean loss over
   equal micro-batches with no batch-dependent layers (no batch norm), clipped once after accumulating.
   Rounding differs slightly.
7. **After one "epoch" of random windows, how much of the data has been a target?** 1 − e⁻¹ ≈ 63.2% with
   replacement (measured: 63.31%); 100% without. The rest is never read, and some positions are read four
   times.
8. **The model gives end-of-text a probability of 0.515 after a prompt. How often is a greedy answer
   empty? A sampled one at temperature 1?** Greedy: every time, since 0.515 is the argmax. Sampled: about
   half the time (measured, Phase 4B: 55 of 112 samples).
9. **Why is forbidding end-of-text not a fix?** The model still believes the text has ended. With it
   forbidden, both runs wrote 10-K headings ("Item 1A."), not answers. The fix is training that teaches what
   follows a question: instruction tuning, with end-of-text after each answer.
10. **How do you measure how much context a model uses?** Loss by position in the window; scoring the same
    tokens with a shorter window (Phase 4B: 256 tokens did as well as 2,048; Phase 4C gained up to 1,024);
    targeted probes such as the end-of-text rate by distance from the last boundary.
11. **One run beats another by 0.08 bits per byte, with a paired interval of ±0.01 over companies. What can
    you claim?** That this pair of runs differs on this text. Not that the configuration is better in
    general: the interval does not include seed-to-seed variance, which needs more seeds.
12. **Why compare two batch sizes both at equal tokens and at equal updates?** Equal tokens equalize data
    and compute; equal updates equalize optimizer steps. A model whose loss followed only one of them would
    line up on that axis. Phase 4C lined up on neither.
