# Learning guide: training performance on a laptop GPU

Code: `training/throughput.py` (`flops_per_token`, `percentiles`, `sustained_summary`, `run_budget`, `update`
and the benchmark itself), `training/train_gpt.py` (`training_step`, `accumulated_step`),
`training/pretrain.py` (the driver). Tests: `tests/test_throughput.py`. Measured on this MacBook Air:
[PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md) (Phase 4A).

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it. They run on the CPU with a tiny model, so they show the arithmetic and the
mechanics. The timings come from the benchmark, which needs the Apple GPU and about 20 minutes.

---

## 1. Intuition

Before a long training run, three questions decide whether it is planned or merely hoped for:

- **How long will it take?** The run's time is its tokens divided by the speed, plus its evaluations and
  checkpoint writes. A speed measured badly gives a plan that is wrong by a factor.
- **Will it slow down?** This MacBook Air has no fan. A chip that stays hot is slowed by macOS, so the
  speed of the first minute need not be the speed of the fifteenth.
- **What is cheap to fix?** A small model at a long window spends its time on many things besides
  arithmetic. These include kernel launches, memory traffic, the optimizer, and the moments when Python
  waits for the GPU. Some of that can be removed without changing what the model learns.

Speed on a GPU is easy to measure wrongly. The GPU runs asynchronously. A Python line that "runs" a
matrix product returns as soon as the work is queued, so a timer that does not wait for the device
measures how fast Python queues work, not how fast the GPU does it. The first updates of a process include
one-off costs: compiling kernels and allocating memory. A laptop's timings have long tails, from background
programs and from heat. So the benchmark waits for the device around every timed region, discards
warm-up updates, reports medians with percentiles, and runs long enough to see the heat.

## 2. The maths

**The run's time.** For U updates of t seconds each, E evaluations of e seconds and S checkpoint writes
of s seconds,

$$\text{time} \approx U\,t + E\,e + S\,s + \text{opening the data}$$

The driver evaluates at step 0, every `eval_interval` and the last step. It writes `latest.pt` every
`save_interval` and at the last step, and `best.pt` whenever the dev loss improves. `run_budget` counts
`best.pt` at every evaluation, the worst case.

**FLOPs per token.** A product of an (m × k) and a (k × n) matrix costs 2mkn FLOPs: one multiply and
one add for each term. For one token in a block of width D with an MLP of width F:

- q, k, v and the output projection hold 4D² weights: 8D² FLOPs;
- the MLP holds 2DF weights: 4DF FLOPs;
- attention: the token at position t (counting from 1) compares its query with t keys (2D FLOPs each)
  and adds t value vectors (2D each), so 4Dt. Averaged over t = 1 … T that is 2D(T + 1);
- the output layer, once per token: 2DV.

$$\text{forward} = L\,(8D^2 + 4DF) + L \cdot 2D\,(T+1) + 2DV$$

Training costs about 3 times the forward pass. For every product Y = XW of the forward pass, the
backward pass computes two: the gradient for the input, dX = dY Wᵀ, and the one for the weights,
dW = Xᵀ dY. LayerNorm, softmax, GELU, the embedding lookup and the optimizer add few FLOPs. They still
cost time, because each of them reads and writes whole tensors.

**Achieved FLOP/s and utilisation.**

$$\text{achieved} = \text{tokens per second} \times \text{training FLOPs per token}, \qquad
\text{utilisation} = \frac{\text{achieved}}{\text{ceiling}}$$

The ceiling here is measured, not taken from a specification: it is what this GPU reaches on large square
matrix products. Model FLOPs utilisation (MFU) is usually quoted against the vendor's peak. A measured
ceiling is a fairer bar, and it is also lower.

**Why small matrices fall short of the ceiling.** A product of (M × D) by (D × D) does 2MD² FLOPs and moves
at least (2MD + D²) numbers of 4 bytes. For large M that is about D / 4 FLOPs per byte: 32 for D = 128. An
elementwise operation such as GELU does about one FLOP per 8 bytes moved. Below a device's ratio of FLOP/s
to memory bandwidth, the memory sets the speed, not the arithmetic. The benchmark times the model's own
matrix shapes next to large squares to show this directly (Section 3.3 of the results).

**Gradient accumulation.** An update of B sequences can be made in k passes of B/k. Each pass's mean loss
is divided by k before `backward()`, and gradients add up in `.grad`:

$$\sum_{i=1}^{k} \frac{1}{k}\,\nabla \bar{\ell}_i = \nabla \bar{\ell}_{\text{batch}}$$

This holds when the k pieces have equal token counts, and it is exact up to float rounding. The
activations kept for the backward pass scale with B/k, so memory falls with k. Time usually rises with k:
more, smaller kernels, each with a fixed cost.

**Host syncs.** `loss.item()` makes the CPU wait until the GPU has computed the loss. While the CPU waits,
it queues nothing. When it resumes, the GPU's queue is empty until new work arrives, so the GPU idles: a
bubble. `accumulated_step` reads every pass's loss and then the gradient norm: k + 1 waits per update
(`training_step`, k = 1: 2). Summing the losses on the device and reading the loss and the norm together,
after the optimizer step, leaves 1 wait per update. The arithmetic is unchanged.

**Timing statistics.** The median of n timings, and the nearest-rank p-th percentile, the
⌈p · n⌉-th smallest. A mean is pulled by one slow update. The median is not, and the 10th to 90th
percentile range shows the spread.

**Thermal throttling.** A fanless laptop sheds heat only through its case. When the chip gets hot, macOS
lowers its clocks, and the same update takes longer. The sustained share s is the late speed divided by the
early speed. A plan for a long run uses the late speed.

**bf16.** bfloat16 keeps fp32's 8 exponent bits, so the same range, but only 7 fraction bits instead of 23:
a relative precision of 2⁻⁸ ≈ 0.4%. Autocast runs the matrix products in bf16 and keeps softmax,
normalisation and the loss in fp32. The weights and AdamW's moments stay fp32. It saves time only where
fp32 arithmetic was the limit, so a small, memory-bound model gains little. Parity with fp32 is a
measurement, not an assumption.

**Training memory.** fp32 weights, their gradients, and AdamW's two moments m and v take 4 + 4 + 4 + 4 = 16
bytes per parameter. The activations come on top. A checkpoint holds the weights, m and v: 12 bytes per
parameter, plus the small random and schedule states.

## 3. A numerical example by hand

The Phase 4 setup: D = 128, L = 4, F = 512, V = 4,096, T = 2,048, and 8,192 tokens per update (4 sequences
in 2 passes). The measured figures are from [PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md).

- **FLOPs per token, forward.** Projections and MLP 4 × (8 × 128² + 4 × 128 × 512) = 1,572,864; attention
  4 × 2 × 128 × 2,049 = 2,098,176; output layer 2 × 128 × 4,096 = 1,048,576. That makes 4,719,616 in all,
  and attention is 44.5% of it.
- **One update.** Training costs 3 × 4,719,616 = 14,158,848 FLOPs per token, so an update of 8,192 tokens
  costs 116.0 GFLOP.
- **Against the ceiling.** This GPU reaches 2.898 TFLOP/s on fp32 products of 4,096 × 4,096 matrices, so
  116.0 GFLOP would take 40.0 ms. The driver's update takes 222.8 ms on the real text: 0.521 TFLOP/s, or
  18.0% of the ceiling. The model's own products are smaller. A q, k or v projection, (4,096 × 128) by
  (128 × 128), reaches only 0.517 TFLOP/s.
- **Where the time goes.** Timed alone, the fused attention kernel takes 23.0 ms per layer and pass, forward
  and backward. Over 4 layers that is 91.9 ms of a 125.1 ms pass: 73% of the time, for 44.5% of the FLOPs.
- **The run.** 3,355 updates at 222.8 ms take 747.5 s. 15 evaluations at 0.33 s and 29 checkpoint writes
  at 0.097 s add 7.8 s, so about 12.6 minutes in all. At the speed of the hot machine, 31,628 tokens/s, it
  is 14.6 minutes.
- **Memory.** The training state is 2,106,624 × 16 bytes = 32.1 MiB. The measured peak after a forward
  pass is 869 MiB, so the activations kept for the backward pass take more than 25 times the state.

## 4. Run it

### 4.1 Where one token's arithmetic goes, by window

```python run
from research.llm_lab.training import throughput as tp

for T in (256, 512, 1024, 2048, 4096):
    f = tp.flops_per_token(n_embd=128, n_layer=4, ff_dim=512, vocab_size=4096, block_size=T)
    print(f"T = {T:5,}   forward {f['forward']:>9,} FLOPs per token   attention {100 * f['attention_share']:4.1f}%   "
          f"training {f['training'] / 1e6:4.1f} MFLOP")
```

```text
T =   256   forward 2,884,608 FLOPs per token   attention  9.1%   training  8.7 MFLOP
T =   512   forward 3,146,752 FLOPs per token   attention 16.7%   training  9.4 MFLOP
T = 1,024   forward 3,671,040 FLOPs per token   attention 28.6%   training 11.0 MFLOP
T = 2,048   forward 4,719,616 FLOPs per token   attention 44.5%   training 14.2 MFLOP
T = 4,096   forward 6,816,768 FLOPs per token   attention 61.5%   training 20.5 MFLOP
```

The projections, the MLP and the output layer cost the same at every window. Only attention grows with T,
and at 2,048 tokens it is close to half of the arithmetic. Here a token is charged only for the keys it
can see. The [context windows](context_windows.md) guide charges every token for all T keys (4DT), which is
what a kernel that also computes the masked half does. On that count attention passes the rest of a layer
at T = 6D = 768. On this one it passes it at T = 12D − 1 = 1,535.

### 4.2 From the measured speed to utilisation

The two speeds and the ceiling are measurements from [PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md),
typed in here. The arithmetic is the guide's.

```python run
f = tp.flops_per_token(128, 4, 512, 4096, 2048)
ceiling = 2.898                    # TFLOP/s: fp32 products of two 4,096 x 4,096 matrices on this GPU
measured = {"the driver, real text": 36_768, "with torch.compile": 56_052}             # tokens per second
per_update = 8192 * f["training"]
print(f"one update of 8,192 tokens: {per_update / 1e9:.1f} GFLOP; at the ceiling it would take {1000 * per_update / (ceiling * 1e12):.1f} ms")
for name, tokens_per_second in measured.items():
    achieved = tokens_per_second * f["training"] / 1e12
    print(f"{name:22} {1000 * 8192 / tokens_per_second:5.1f} ms per update   {achieved:.3f} TFLOP/s   {achieved / ceiling:.1%} of the ceiling")
```

```text
one update of 8,192 tokens: 116.0 GFLOP; at the ceiling it would take 40.0 ms
the driver, real text  222.8 ms per update   0.521 TFLOP/s   18.0% of the ceiling
with torch.compile     146.2 ms per update   0.794 TFLOP/s   27.4% of the ceiling
```

Neither figure is near the ceiling. The model is narrow: at D = 128 its products are too small to keep the
GPU busy. And the attention kernel takes most of the time: 73% of a pass, for 44.5% of the counted FLOPs.
Whether it also computes the masked half was not checked. `torch.compile` took a third off the update in
a short run, with the same memory and the same first loss. Where that gain comes from was not measured.

### 4.3 Counting the host's waits

The driver's step reads values from the device with `.item()`. On the GPU, each read is a wait. This block
counts the reads made by the step function itself, for one update in k passes, as the driver makes it and
with one sync per update.

```python run
import sys
import torch
from dataclasses import asdict
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT

tiny = GPTConfig(vocab_size=50, block_size=16, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.0, attention="sdpa")
spec = {"model": asdict(tiny), "precision": "fp32", "optimizer": "default", "lr": 1e-3, "weight_decay": 0.1, "grad_clip": 1.0}
STEPS = ("update", "training_step", "accumulated_step")
reads = {"n": 0}
item, tolist = torch.Tensor.item, torch.Tensor.tolist

def counted(read):
    def wrapper(self, *args, **kwargs):
        reads["n"] += sys._getframe(1).f_code.co_name in STEPS        # a read made by the step itself
        return read(self, *args, **kwargs)
    return wrapper

g = torch.Generator().manual_seed(0)
x, y = torch.randint(0, 50, (4, 16), generator=g), torch.randint(0, 50, (4, 16), generator=g)   # (B, T) each
torch.Tensor.item, torch.Tensor.tolist = counted(item), counted(tolist)
try:
    for k in (1, 2, 4):
        for syncs in ("per_pass", "once"):
            s = {**spec, "micro_batches": k, "syncs": syncs}
            torch.manual_seed(0)
            model = QuantMindNanoGPT(tiny)
            optimizer = tp.make_optimizer(model, s)
            reads["n"] = 0
            loss, norm = tp.update(model, model, optimizer, x, y, s)
            print(f"k = {k}  {syncs:8}  reads {reads['n']}   loss {loss:.4f}   gradient norm {norm:.4f}")
finally:
    torch.Tensor.item, torch.Tensor.tolist = item, tolist
```

```text
k = 1  per_pass  reads 2   loss 3.9391   gradient norm 0.9793
k = 1  once      reads 1   loss 3.9391   gradient norm 0.9793
k = 2  per_pass  reads 3   loss 3.9391   gradient norm 0.9793
k = 2  once      reads 1   loss 3.9391   gradient norm 0.9793
k = 4  per_pass  reads 5   loss 3.9391   gradient norm 0.9793
k = 4  once      reads 1   loss 3.9391   gradient norm 0.9793
```

The losses and norms agree, so the arithmetic is the same. Only the number of waits changes. On the CPU a
read costs almost nothing. On the GPU each read drains the queue, so the benchmark measured what removing
them is worth. On this setup, at about 0.23 s per update, it was worth nothing measurable: 35,358 tokens/s
with one sync, 35,245 with three ([results](../evaluation/PHASE_4A_RESULTS.md), Section 3.4). The waits
are short next to the work between them. They matter more when the work per update is small.

### 4.4 The same update in 1, 2 or 4 passes

```python run
grads = {}
for k in (1, 2, 4):
    s = {**spec, "micro_batches": k, "syncs": "per_pass"}
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny)
    loss, _ = tp.update(model, model, tp.make_optimizer(model, s), x, y, s)
    grads[k] = torch.cat([p.grad.flatten() for p in model.parameters()])     # the clipped gradient of this update
    print(f"k = {k}   loss {loss:.6f}   largest gradient difference from k = 1 below 1e-6: "
          f"{bool((grads[k] - grads[1]).abs().max() < 1e-6)}")
```

```text
k = 1   loss 3.939090   largest gradient difference from k = 1 below 1e-6: True
k = 2   loss 3.939090   largest gradient difference from k = 1 below 1e-6: True
k = 4   loss 3.939090   largest gradient difference from k = 1 below 1e-6: True
```

The update is the same, so k is free to trade memory for time. On the GPU at T = 2,048, the measured peak
after a forward pass was 1,578 MiB for 1 pass of 4 sequences, 869 MiB for 2 passes of 2 and 451 MiB for
4 passes of 1. The speeds were 35,836, 35,245 and 34,706 tokens/s: 1.7% faster and 1.5% slower than 2
passes, inside the 2.6% by which two measurements of the same configured update differed.

### 4.5 Medians, not means

Synthetic timings, in seconds: two warm-up updates, then twelve timed ones, one of them slowed by a
background program.

```python run
warmup = [2.95, 0.41]
timed = [0.201, 0.203, 0.199, 0.202, 0.200, 0.350, 0.201, 0.204, 0.200, 0.202, 0.198, 0.201]
everything = warmup + timed
print(f"mean of everything {sum(everything) / len(everything):.3f} s   mean of the timed {sum(timed) / len(timed):.4f} s")
print("timed:", tp.percentiles(timed))
print(f"tokens/s from the median {8192 / tp.percentiles(timed)['median']:,.0f}; from the mean of everything "
      f"{8192 / (sum(everything) / len(everything)):,.0f}")
```

```text
mean of everything 0.423 s   mean of the timed 0.2134 s
timed: {'n': 12, 'median': 0.201, 'p10': 0.199, 'p90': 0.204}
tokens/s from the median 40,756; from the mean of everything 19,370
```

The two warm-up updates double the mean, and the speed computed from it is less than half the real one.
The slow update moves the mean of the timed updates by 6%. It moves neither the median nor the 90th
percentile, which is the 11th of 12 values by nearest rank.

### 4.6 Reading a throttling curve

Synthetic: 0.200 s per update for five minutes, then 0.230 s once the chip is hot.

```python run
rows, t = [], 0.0
while t < 600:
    seconds = 0.200 if t < 300 else 0.230
    t += seconds
    rows.append((round(t, 3), seconds))
s = tp.sustained_summary(rows, tokens_per_update=8192)
print(f"early {s['early_tokens_per_second']:,} tokens/s   late {s['late_tokens_per_second']:,}   "
      f"sustained share {s['late_over_early']:.1%}   first minute 10% slower: {s['first_minute_10_percent_slower']}")
```

```text
early 40,960 tokens/s   late 35,617   sustained share 87.0%   first minute 10% slower: 5
```

A 20-second benchmark of this machine would report the early figure, 15% above the speed of the hot
machine (40,960 / 35,617 = 1.150), and every minute of the plan after the fifth would be too short. So the
benchmark runs the configured update for 15 minutes, from a cool machine, before it compares anything.

### 4.7 The run's time

The configured run is 3,355 updates, evaluated and saved every 250. The speeds, the evaluation time
(32 windows), the checkpoint write and the time to open the token files are measurements from the results.

```python run
for name, tokens_per_second in (("cool, the first 3 minutes", 37_260), ("hot, the last 3 minutes", 31_628)):
    b = tp.run_budget(3355, eval_interval=250, save_interval=250, seconds_per_update=8192 / tokens_per_second,
                      eval_seconds=0.33, save_seconds=0.097, open_seconds=0.07)
    print(f"{name:26} {b['total_minutes']:4} min: updates {b['seconds']['updates']} s, {b['evaluations']} evaluations "
          f"{b['seconds']['evaluations']} s, best and latest saves {b['seconds']['best_and_latest_saves']} s")
```

```text
cool, the first 3 minutes  12.4 min: updates 737.6 s, 15 evaluations 5.0 s, best and latest saves 2.8 s
hot, the last 3 minutes    14.6 min: updates 869.0 s, 15 evaluations 5.0 s, best and latest saves 2.8 s
```

The run starts cool and ends hot. The 15-minute sustained measurement ran the same update and passed its
3,355th update at 795 s, so the run should take about 13.4 minutes, between the two figures. The updates
are 99% of it, so the speed is what has to be right.

### 4.8 What the training state weighs

```python run
from research.llm_lab.models.gpt import expected_parameter_count

nano = GPTConfig(vocab_size=4096, block_size=2048, n_embd=128, n_head=4, n_layer=4, ff_dim=512)
n = expected_parameter_count(nano)["total"]
MiB = 2 ** 20
print(f"{n:,} parameters")
print(f"weights, gradients, AdamW m and v, fp32: 16 bytes each = {16 * n / MiB:.1f} MiB")
print(f"a checkpoint (weights, m and v): 12 bytes each = {12 * n / MiB:.1f} MiB, before the small states")
```

```text
2,106,624 parameters
weights, gradients, AdamW m and v, fp32: 16 bytes each = 32.1 MiB
a checkpoint (weights, m and v): 12 bytes each = 24.1 MiB, before the small states
```

Measured: `latest.pt` is 24.2 MiB and takes 0.097 s to write, so the prediction holds. A checkpoint every
250 updates costs nothing worth planning around. The memory is a different matter. At T = 2,048 the
activations, not the state, fill it: the measured peak is 869 MiB, of which the state is 32.1 MiB.

## 5. What was measured on this laptop

On 2026-12-26, awake on mains power, with the full tables in
[PHASE_4A_RESULTS.md](../evaluation/PHASE_4A_RESULTS.md):

| Question | Answer |
|---|---|
| The speed of the driver's update on the real text | 36,768 tokens/s (0.2228 s per update; 10th to 90th percentile 0.2209 to 0.2282 s) |
| Earlier figures | 38,815 (Phase 3.6, 5-update runs of 3 sequences in one pass); 15,286 (Phase 3.7 smoke test, on battery and mostly asleep) |
| Does it hold for 15 minutes? | No. 37,000 to 37,600 tokens/s for 6 minutes, then two steps down as the chip heated, at 6 and at 8.5 minutes; 31,628 over the last 3 minutes, 84.9% of the first |
| What does the GPU reach? | 2.898 TFLOP/s on large fp32 products, 12.19 in bf16; the driver's update uses 18.0% of the fp32 figure |
| What helps? | `torch.compile`, 1.59 times the speed in a short run (1.70 with fused AdamW and one sync). Nothing else measurably |
| What hurts? | Hand-written attention, 0.86 times; the CPU, 0.78 times |
| bf16? | The same losses within 0.00047 over 40 updates, but 2% to 5% slower |
| The full run | About 13.4 minutes, 12.4 to 14.6 |

## 6. Limitations

- **One machine, one afternoon.** The heat a fanless laptop builds depends on the room, the surface it
  stands on and what else is running (here, a browser in the background). Other days will differ by a
  few percent.
- **Short comparisons.** Each variant ran 20 timed updates in its own process, from a cool machine. The
  configured update, measured first and again last, differed by 2.6%, so smaller differences are not
  resolved.
- **`torch.compile` was measured for 25 updates only**, from a cool machine, with its default settings. Its
  sustained speed and its losses beyond the first update are not measured.
- **The bf16 parity covers 40 updates.** It says nothing about the end of a long run.
- **macOS's thermal state is coarse.** It has four levels. The speed fell by 7% at 6 minutes, while macOS
  still read nominal at 7 minutes and first read fair at 7.5. The chip's temperature itself needs
  administrator rights to read, and was not read.
- **Random tokens.** The variants and the sustained part used random tokens. The speed does not depend on
  the token values, but reading the data is then not in those numbers. The real-text part includes it: a
  batch read takes 0.36 ms.

## 7. Common mistakes

- Timing a GPU without waiting for it. Without `torch.mps.synchronize()` (or `torch.cuda.synchronize()`)
  around the timed region, the timer measures how fast Python queues work.
- Counting the warm-up updates. The first update of a process includes kernel compilation and memory
  allocation, and with `torch.compile` the compilation itself.
- Reporting a mean that includes a compile, or one slow update.
- Planning a 15-minute run from a 20-second benchmark on a fanless laptop.
- Comparing variants measured minutes apart without a control. The machine may have warmed up in between,
  so repeat the baseline at the end.
- Changing two things at once, then crediting one of them.
- Reading `.item()` inside the inner loop, for example to log every micro-batch.
- Assuming bf16 halves the time. It halves the bytes of the products it covers. A model this narrow is
  limited by memory traffic and launch overheads, which it barely touches.
- Quoting a vendor's peak as the ceiling. Measure what the device reaches on large products.
- Benchmarking on battery, in Low Power Mode, or while the machine may sleep. The Phase 3.7 smoke test ran
  on battery and mostly asleep: it measured 15,286 tokens/s, 42% of the 36,768 measured awake on mains
  power.

## 8. Interview questions

1. **Your training step takes 2 ms by your timer, but an epoch takes ten minutes. What is wrong?** The
   GPU runs asynchronously, so the timer measured how fast Python queued the work. Synchronize the device
   before reading the clock, at both ends of the timed region.
2. **How many FLOPs does training cost per token, and why about three times the forward pass?** For a
   dense transformer, about 6 × the parameters in the products, plus attention's 6 × L × D × (T + 1). The
   backward pass computes two products for each product of the forward pass: one for the input's
   gradient and one for the weights'.
3. **Your model reaches 18% of the GPU's measured ceiling. Is that a bug?** Not necessarily. Narrow
   matrices do few FLOPs per byte moved, so memory traffic and kernel launches set the speed. Time the
   pieces before blaming the code, and compare them with a large product on the same device.
4. **When is gradient accumulation not equal to the full batch?** When the pieces have different token
   counts and each is averaged on its own, when a layer uses batch statistics (batch normalisation), and
   when dropout draws different masks. Otherwise it is equal up to float rounding.
5. **Why report the median and percentiles, not the mean?** Warm-up updates and background programs make
   long tails. One compile can double a mean, while the median does not move.
6. **A 20-second benchmark says 37,000 tokens/s. What do you plan with for a 15-minute run on a fanless
   laptop?** The speed after it heats up. Here the speed fell in two steps, at 6 and at 8.5 minutes, and
   settled at about 85% of the start.
7. **When does bf16 make training faster, and what must you check first?** When large matrix products
   limit the speed. Check the loss against fp32 from the same weights on the same batches. Here the loss
   matched, but the update was slower, because the products were not the limit.
8. **Why does `.item()` in a training loop cost time on a GPU?** The CPU waits for the GPU, and then the
   GPU waits for the CPU to queue the next work. Read values once per update, or less often.
