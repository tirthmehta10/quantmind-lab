# Learning guide: context windows

Code: `models/gpt.py` (`GPTConfig.block_size`, `expected_parameter_count`), `training/long_context.py`
(`estimate_bytes`), `tokenizer/bpe.py`, `bench/context.py` (the strict fitting policy). Tests:
`tests/test_gpt.py`, `tests/test_long_context.py`, `tests/test_bench_context.py`. Measured lengths, memory and step
times on this MacBook Air: [CONTEXT_WINDOW_EXPLAINED.md](../evaluation/CONTEXT_WINDOW_EXPLAINED.md) (Phase 3.6).

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it.

---

## 1. Intuition

A transformer reads a fixed number of tokens at once: its context window, `block_size` in our code. Whatever
is outside the window does not exist for the model. It cannot recall it, and it cannot know that it is missing.
For a financial assistant that matters twice:

- **The evidence must fit.** If the item holding FY2020 revenue is cut off, a model asked for growth since
  FY2020 will answer anyway, with a number it made up.
- **Length is expensive.** Attention compares every token with every earlier one. Doubling the window
  roughly quadruples the cost of the attention scores.

So the window is a design decision with three costs to weigh: what must fit, what it costs to train, and what
it costs to run. The Phase 3.6 measurements chose 2,048 BPE tokens for Phase 4. Every bench prompt fits with
room for the answer, and so do 98.2% of SFT conversations.

## 2. The maths

**A learned position table has T rows.** Position p is a learned vector P[p] ∈ ℝᴰ, added to the token vector.
The table is (T, D), so there is no vector for position T or beyond: the window is a hard limit, not a soft
one. Rotary embeddings (`position="rope"`) remove the table, but a model still works best at the lengths it
was trained on.

**Attention scores grow with T².** Per layer, the scores QKᵀ/√d form a (B, H, T, T) tensor. The hand-written
attention keeps three tensors of that size for the backward pass (softmax output, dropout mask, dropout
output):

$$\text{bytes}_{\text{scores}} = 3 \times 4 \times B\,H\,T^2 \quad \text{per layer (fp32)}$$

A fused kernel (`F.scaled_dot_product_attention`) recomputes them in tiles and keeps nothing of size T².

**Compute: attention against the rest.** Per layer and token, the projections and the feed-forward network
(F = 4D) cost about 24·D² FLOPs. Attention's QKᵀ and AV cost about 4·T·D:

$$\frac{\text{attention}}{\text{rest}} = \frac{4TD}{24D^2} = \frac{T}{6D}$$

They are equal at T = 6D. For D = 128 that is T = 768; beyond it, attention dominates.

**Memory at generation time.** Generating token by token keeps every layer's keys and values, the KV cache:

$$\text{KV cache} = 2 \times L \times T \times D \times 4 \text{ bytes per sequence (fp32)}$$

**The token budget.** A prompt of n tokens fits when n + r ≤ T, where r is the reserve for the answer.

## 3. A numerical example by hand

Take the Phase 4 shape: D = 128, H = 4, L = 4, T = 2,048, B = 4.

- **Scores, hand-written attention:** 3 × 4 × 4 × 4 × 2,048² = 805,306,368 bytes ≈ 768 MB per layer, or
  3,072 MB for four layers. The fused kernel keeps none of it.
- **Compute ratio:** T / 6D = 2,048 / 768 = 2.67. Attention is about 73% of each layer's FLOPs.
- **KV cache:** 2 × 4 × 2,048 × 128 × 4 = 8,388,608 bytes = 8 MB per sequence.
- **Position table:** 2,048 × 128 = 262,144 parameters, 12% of the model's 2,106,624.

## 4. Run it

### 4.1 The window is a hard limit

```python run
import torch
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT, expected_parameter_count

torch.manual_seed(0)
tiny = QuantMindNanoGPT(GPTConfig(vocab_size=257, block_size=16, n_embd=32, n_head=4, n_layer=2, ff_dim=128, dropout=0.0))
logits, _ = tiny(torch.randint(0, 257, (1, 16)))
print("16 tokens ->", tuple(logits.shape), "  position table", tuple(tiny.position_embedding.weight.shape))
try:
    tiny(torch.randint(0, 257, (1, 17)))
except ValueError as error:
    print("17 tokens -> ValueError:", error)
```

```text
16 tokens -> (1, 16, 257)   position table (16, 32)
17 tokens -> ValueError: sequence length 17 exceeds block_size 16
```

### 4.2 What the window costs in parameters

```python run
for name, cfg in (("Phase 4 nano, learned positions", GPTConfig(vocab_size=4096, block_size=2048, n_embd=128, n_head=4, n_layer=4, ff_dim=512)),
                  ("same, tied embeddings", GPTConfig(vocab_size=4096, block_size=2048, n_embd=128, n_head=4, n_layer=4, ff_dim=512, tie_weights=True)),
                  ("same, rotary positions", GPTConfig(vocab_size=4096, block_size=2048, n_embd=128, n_head=4, n_layer=4, ff_dim=512, position="rope"))):
    count = expected_parameter_count(cfg)
    print(f"{name:32} total {count['total']:>9,}   position table {count.get('position embedding', 0):>7,}")
```

```text
Phase 4 nano, learned positions  total 2,106,624   position table 262,144
same, tied embeddings            total 1,582,336   position table 262,144
same, rotary positions           total 1,844,480   position table       0
```

### 4.3 What it costs in memory: the T² term

```python run
from research.llm_lab.training import long_context

shape = {"n_embd": 128, "n_head": 4, "n_layer": 4, "ff_dim": 512}
MB = 2 ** 20
for T in (512, 1024, 2048, 4096):
    hand = long_context.estimate_bytes(shape, B=4, T=T, attention="manual", vocab=4096)["total"] / MB
    fused = long_context.estimate_bytes(shape, B=4, T=T, attention="sdpa", vocab=4096)["total"] / MB
    print(f"T = {T:4}   hand-written attention {hand:8,.0f} MB   fused attention {fused:6,.0f} MB   attention/rest FLOPs {T / (6 * 128):.2f}")
```

```text
T =  512   hand-written attention      357 MB   fused attention    165 MB   attention/rest FLOPs 0.67
T = 1024   hand-written attention    1,070 MB   fused attention    302 MB   attention/rest FLOPs 1.33
T = 2048   hand-written attention    3,648 MB   fused attention    576 MB   attention/rest FLOPs 2.67
T = 4096   hand-written attention   13,412 MB   fused attention  1,124 MB   attention/rest FLOPs 5.33
```

These are predictions for one fp32 training step, made before running it. Phase 3.6 checked them against
measured peaks on this machine ([CONTEXT_WINDOW_EXPLAINED.md](../evaluation/CONTEXT_WINDOW_EXPLAINED.md),
Section 3). At T = 4,096 the hand-written attention would need more than the 10–11 GB this 16 GB Mac can
spare, while the fused kernel needs about a gigabyte. This is why Phase 4 uses `attention="sdpa"`.

### 4.4 What happens when a prompt does not fit

```python run
import re
from research.llm_lab.data import instruct
from research.llm_lab.tokenizer import bpe

def revenue(i):
    year = 2019 + i
    return {"id": f"E{i}", "kind": "fact", "entity": {"ticker": "QX1", "name": "QX1 Corp (synthetic)"}, "field": "revenue",
            "value": 300e6 + 10e6 * i, "unit": "USD", "period": {"start": f"{year}-01-01", "end": f"{year}-12-31", "fiscal_year": year},
            "known_at": f"{year + 1}-02-20T21:00:00Z", "source_id": "synthetic:guide"}

prompt = ("Evidence:\n" + "\n".join(instruct.evidence_line(revenue(i)) for i in range(1, 11)) +
          "\n\nQuestion: By how much did QX1 Corp's revenue grow from FY2020 to FY2029?")
byte_tokens = bpe.bytes_tokenizer()
ids = byte_tokens.encode(prompt)
print(f"{len(ids)} byte tokens; about {len(prompt.encode()) / 1.97:.0f} BPE-4096 tokens at the 1.97 bytes per token measured on bench prompts")

capacity, reserve = 1024, 128
print("fits", capacity, "with", reserve, "for the answer:", len(ids) + reserve <= capacity)
kept = byte_tokens.decode(ids[-(capacity - reserve):])          # what silently cutting the start would leave
print("cutting the start keeps", re.findall(r"\[(E\d+)\]", kept), "- the question needs E1 (FY2020) and E10 (FY2029)")
```

```text
1494 byte tokens; about 758 BPE-4096 tokens at the 1.97 bytes per token measured on bench prompts
fits 1024 with 128 for the answer: False
cutting the start keeps ['E6', 'E7', 'E8', 'E9', 'E10'] - the question needs E1 (FY2020) and E10 (FY2029)
```

Cutting the start of a prompt to make it fit is the default in many pipelines, and here it removes the
evidence the question is about. The model would still be asked for growth since FY2020, without FY2020. The
lab's policy (`bench/context.py`, `policy="strict"`) refuses to build an input that does not fit with its
reserve. The scenario must then be shortened deliberately, or a larger window used. The smoke test of Phase 3.7
checked this on the real data: 187 of 187 prompts fit in 2,048 BPE tokens, the longest at 1,635
([PHASE_4_READINESS.md](../evaluation/PHASE_4_READINESS.md)).

## 5. Limitations

- **The estimates are for fp32 training of this model family.** Other precisions, optimisers or kernels
  change the constants, but not the T² term of hand-written attention.
- **Bytes per token varies by text.** It is 4.37 for filings but 1.97 for bench prompts, which are dense with
  figures, dates and ids. A budget in bytes converts to tokens only with a ratio measured on that kind of text.
- **A longer window is not more understanding.** A model trained at 2,048 tokens has learned to use positions
  up to 2,048. Whether it uses distant evidence well must be measured, for example by moving the needed item
  through the prompt.
- **Nothing here is trained.** The Phase 4 run that would show how a 2,048-token model uses its window waits
  for approval.

## 6. Common mistakes

- Truncating prompts silently, from either end.
- Measuring prompt length in characters or words instead of the model's own tokens.
- Forgetting the answer's reserve: a prompt that exactly fills the window leaves no room to answer.
- Extending a trained model's window by editing its config. A 64-row position table has no row 64.
- Comparing losses across tokenizers per token instead of per byte.

## 7. Interview questions

1. **Why does attention memory grow with T² while the MLP's grows with T?** Every token attends to every
   earlier token, so the scores form a T × T matrix. The MLP processes each token on its own.
2. **At what length does attention cost more compute than the rest of a layer?** At about T = 6D: 768 tokens
   for D = 128.
3. **What does a fused attention kernel save, and what does it cost?** It saves the T² activations, by
   recomputing the scores in tiles during the backward pass. It costs some extra compute, and it needs a
   kernel for the device.
4. **A prompt is 1,900 tokens and the window is 2,048. Is it safe?** Only if the answer fits in 148 tokens.
   Set the reserve from the longest expected answer, then refuse prompts that leave less.
5. **What is a KV cache, and how big is it here?** The keys and values of every earlier token, kept during
   generation so they are not recomputed: 2 × L × T × D values, 8 MB per sequence for this model at 2,048.
6. **Why not simply use a 32k window?** Cost (attention, KV cache, data that long), and evidence: a model does
   not use distant context well just because it fits. Choose the window from measured lengths.
