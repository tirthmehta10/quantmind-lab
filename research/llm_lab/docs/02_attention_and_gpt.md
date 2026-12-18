# Phase 2: from bigram to GPT

Phase 1 ended with a hard limit: a bigram model predicts the next character
from the current one only, so its loss can never go below the bigram entropy
of the data (**2.256** nats on our training text). Every idea in this phase
exists to break that limit by letting a prediction use *all* the earlier
characters.

Code: `models/attention.py`, `models/gpt.py`, `training/train_gpt.py`,
`eval/lm_eval.py`, `eval/compare_models.py`, `demos/attention_demo.py`,
`demos/playground.py` (type prompts to the saved model), and for the baselines
in section 8, `models/ngram.py` and `eval/baseline_study.py`.

Notation (same letters as Phase 1): **B** batch, **T** sequence length,
**V** vocabulary (65), **D** model width (128), **H** heads (4),
**hs** head size = D/H (32), **L** blocks (4), **F** feed-forward width (512).

---

## 0. The whole model in one picture

```
 "The VIX jumped"  ──tokenizer──▶  idx (B, T)            integers 0..64
                                     │
             token_embedding (65×128)│   position_embedding (64×128)
                     (B, T, 128) ────┼──── (T, 128)       added together
                                     ▼
                              x (B, T, 128)
                                     │  dropout
        ┌────────────────────────────▼──────────────────────────── × 4 blocks ┐
        │   ┌──────────┐   ┌───────────────────────────┐                      │
        │ x ─┤LayerNorm├──▶│ 4-head causal attention    │──▶ + ─▶ x            │
        │ │  └──────────┘   └───────────────────────────┘    ▲                 │
        │ └──────────────────── residual ──────────────────┘                  │
        │   ┌──────────┐   ┌───────────────────────────┐                      │
        │ x ─┤LayerNorm├──▶│ feed-forward 128→512→128   │──▶ + ─▶ x            │
        │ │  └──────────┘   └───────────────────────────┘    ▲                 │
        │ └──────────────────── residual ──────────────────┘                  │
        └──────────────────────────────────────────────────────────────────────┘
                                     │  final LayerNorm
                                     ▼  lm_head (128 → 65)
                          logits (B, T, 65)  ──softmax──▶  next-character probabilities
```

Remove the blocks and the position embedding and what remains (token
embedding → lm_head) is exactly the Phase 1 bigram model. The test
`test_zero_block_gpt_cannot_use_context_like_a_bigram` checks this: with
zero blocks, changing earlier characters does not change a prediction.

---

## 1. Self-attention

### Why it is needed
To predict the character after "The V", it helps to know it follows
"The " (probably a capital, probably a ticker like VIX). The bigram model
sees only "V". We need a way for position t to **collect information from
positions 0..t**, where the model itself **learns which positions matter**.

### Queries, keys and values
Each position produces three vectors from its own embedding, using three
learned matrices:

| Vector | Formula | Plain meaning |
| --- | --- | --- |
| query `q` | `x · Wq` | "what kind of information am I looking for?" |
| key `k`   | `x · Wk` | "what kind of information do I have?" |
| value `v` | `x · Wv` | "what I hand over if someone attends to me" |

Think of a library: your **query** is the search you type, each book's
**key** is its catalogue entry, and its **value** is its content. A good
match between query and key means you read more of that book.

### The maths

```
Q = X Wq,  K = X Wk,  V = X Wv                    X: (T, D)   Wq, Wk, Wv: (D, hs)
scores  = Q Kᵀ / √hs                              (T, T)
scores[i, j] = -∞  for every j > i                causal mask
A       = softmax(scores) row by row              (T, T), each row sums to 1
out     = A V                                     (T, hs)
```

`scores[i, j]` is the dot product of token i's query with token j's key:
large when the two vectors point the same way. Softmax turns each row into
weights. The output for token i is a weighted average of the values,
weighted by how well each earlier key matched its query.

### Shapes in our model (one head, one batch of training data)

```
x                       (32, 64, 128)
q, k, v                 (32, 64, 32)      each Linear is 128 → 32
q @ kᵀ                  (32, 64, 32) @ (32, 32, 64) → (32, 64, 64)
weights                 (32, 64, 64)      printed on step 0 of the training run
weights @ v             (32, 64, 64) @ (32, 64, 32) → (32, 64, 32)
```

The (64 × 64) attention matrix per sequence is why cost grows with the
square of the context length.

### Worked example (run it: `python -m research.llm_lab.demos.attention_demo`)

Four tokens "G o l d", width D = 3, head size 2, hand-picked weights:

```
x = G [1 0 1]     Wq = [1 0]   Wk = [1 0]   Wv = [1 0]
    o [0 1 0]          [0 1]        [1 1]        [0 2]
    l [1 1 0]          [1 1]        [0 1]        [1 1]
    d [0 0 1]

Q = x·Wq = G [2 1]    K = x·Wk = G [1 1]    V = x·Wv = G [2 1]
           o [0 1]               o [1 1]               o [0 2]
           l [1 1]               l [2 1]               l [1 2]
           d [1 1]               d [0 1]               d [1 1]
```

Row "l" of the scores: `q_l · k_G = 1·1 + 1·1 = 2`, `q_l · k_o = 2`,
`q_l · k_l = 1·2 + 1·1 = 3`, `q_l · k_d = 1` →  `[2, 2, 3, 1]`.

```
scale by √2          [1.414, 1.414, 2.121, 0.707]
mask the future      [1.414, 1.414, 2.121,  -inf]      ("d" comes after "l")
exp                  [4.11,  4.11,  8.34,   0   ]      sum 16.57
softmax              [0.248, 0.248, 0.503,  0   ]
output = 0.248·[2 1] + 0.248·[0 2] + 0.503·[1 2]  =  [1.000, 1.752]
```

So "l" takes half its information from itself and a quarter each from "G"
and "o". The demo prints every matrix and confirms the `Head` class
produces exactly this.

### How the parameters are learned
`Wq`, `Wk`, `Wv` start as small random numbers. The loss gradient flows back
through `A V` (which values were useful?), through the softmax, and through
`Q Kᵀ` (which query–key matches should have been stronger?). If attending
from "V" back to "The " would have lowered the loss, the gradient adjusts
`Wq` and `Wk` so those two vectors point more in the same direction next
time. Nobody tells a head what to look for: it discovers whatever lowers the loss.

### Why the three projections have no bias
`Head` uses `nn.Linear(..., bias=False)` three times. Each bias would do
something different, and it is worth seeing exactly what:

| Bias on | Adds to the score or output | Effect |
| --- | --- | --- |
| key, `k_j + b` | `q_i · b` to every score in row i | **None.** Softmax ignores a constant added to a whole row. |
| query, `q_i + b` | `b · k_j` to column j of every row | A fixed preference for certain keys, whoever is asking. Real but small. |
| value, `v_j + b` | `+b` to every output (the weights sum to 1) | Already covered by the bias of the output projection. |

Check of the first row with numbers: softmax([1, 2] + 5) = softmax([6, 7])
= [0.269, 0.731] = softmax([1, 2]).

### Why divide by √hs
If q and k have entries of variance 1, their dot product sums hs terms and
has variance **hs**. With hs = 64 the scores have a standard deviation of 8,
softmax becomes almost one-hot, and gradients through it nearly vanish.
`test_score_spread_does_not_grow_with_head_size` checks on the real `Head`
class that the spread of the scores is the same for hs = 16, 64 and 256:

```
scores [8, 0]  → softmax [0.9997, 0.0003]   (saturated: tiny gradients)
scores [1, 0]  → softmax [0.731,  0.269 ]   (after dividing by √64: healthy)
```

### Causal masking
Training predicts every position at once. Without the mask, position 5 could
simply look at position 6, which is the answer. The mask sets those scores
to −∞ before softmax, so their weight is exactly 0 (`exp(−∞) = 0`).
`test_no_future_token_leakage` changes every token in the second half of a
sequence and checks that the predictions for the first half do not move at
all. It runs for sequences of 5, 11 and 16 tokens (block size 16), because
a mask that is sliced wrongly only fails when T is shorter than the block.

### Common mistakes
- Softmax over the wrong axis (`dim=-2`): columns sum to 1 instead of rows.
  `test_head_shapes_and_weights_sum_to_one` catches it.
- Masking *after* softmax (multiplying by 0): rows no longer sum to 1, and
  the future still shaped the normalisation.
- Using `mask[:T, :T]` wrong, or forgetting it at generation time when T is
  shorter than block_size.
- Forgetting the √hs scale: training still runs but learns slower and less stably.
- Masking with a large negative number in float16 that overflows. `-inf` in
  float32 is safe here.

### Experiment
In `models/attention.py`, comment out the `masked_fill` line and run the
tests: `test_causal_mask_puts_zero_weight_on_the_future` and
`test_no_future_token_leakage` fail. Then train (`--steps 400 --no-save`).
Measured result of doing exactly that:

```
step   with mask (train / val)    without mask (train / val)
 100     2.325 / 2.429              2.282 / 2.372
 200     1.937 / 2.416              0.092 / 0.052
 400     1.174 / 2.633              0.052 / 0.042
```

Without the mask, train **and validation** loss both fall to ~0.05: the
model has learned to copy the answer from the next position, and that trick
works on any text. A validation loss that looks too good to be true usually
means leakage, not a breakthrough. Restore the line afterwards.

---

## 2. Multi-head attention

### Why
One head produces one weighted average per position, which is one "question"
it can ask of the past. Language needs several at once: *what was the
previous character?*, *where did this word start?*, *was there a digit
recently (so "%" is likely)?* H heads run in parallel, each with its own
`Wq, Wk, Wv`, so each can learn a different relationship.

### Maths and shapes
```
head_h(x) = softmax(mask(x Wq_h (x Wk_h)ᵀ / √hs)) x Wv_h       (B, T, hs) = (B, T, 32)
concat(head_1 … head_4)                                         (B, T, 4·32) = (B, T, 128)
out = concat · Wo + bo                                          Wo: (128, 128)
```

Splitting D = 128 into 4 heads of 32 costs the same as one head of 128:
the q/k/v parameters are `3 · 128 · 128 = 49,152` either way. The output
projection (`16,512` parameters) mixes what the heads found.

### What our trained heads did
`--trained "Gold climbed as the dollar fell."` on the best checkpoint (block 0):

```
pos char  head0     head1     head2     head3
  4 ' '    'd' 35%   'd' 32%   'd' 30%   'd' 28%     all four look at the previous letter
 17 'h'    't' 10%   't' 20%   'l' 13%   'G'  9%
 18 'e'    't'  9%   'c' 13%   ' '  8%   'h' 23%
```

After 200 steps of training on 3 KB, the heads are only partly specialised.
At the first space (position 4) all four put most weight on the letter just
before it. At the later spaces that pattern is weak or gone, and elsewhere
the weights are spread thinly (around 10–20% on the top character).
Specialised heads like "previous-token" or "start-of-word" heads emerge with
much more data. Read these tables as hints, not proof.

### Common mistakes
- `n_embd` not divisible by `n_head` (we raise an error).
- Concatenating on the wrong axis (`dim=1` joins along time, not features).
- Leaving out the output projection: the heads' outputs can then never be
  combined with each other before the next layer.

### Experiment
In `configs/nano_gpt.json`, set `"n_head": 1` (head size 128), then 8 (head
size 16). Run `train_gpt --steps 400 --no-save` for each and compare the best
val loss. The parameter count stays the same each time. Why?

---

## 3. Positional embeddings

### Why
Attention is a weighted average, and averages do not care about order.
Take one attention layer with no position information and compare "abc"
with "bac". The last token "c" has the same query in both, sees the same
set of keys and values {a, b, c}, and so produces exactly the same output:
it cannot tell which of "a" and "b" came first. Position embeddings give
every token a "where am I" signal so that order can matter.

(With a causal mask and several layers some order leaks in anyway: position
1 has seen two tokens where position 0 has seen one, so their vectors differ
by layer 2. See the experiment below for how far that gets.)

### Maths and shapes
A second learned table, one row per position:

```
position_embedding: (block_size, D) = (64, 128)        8,192 parameters
x = token_embedding[idx]  +  position_embedding[0..T-1]
     (B, T, 128)          +  (T, 128)    → broadcasts → (B, T, 128)
```

Example: the "V" at position 4 gets `E_token["V"] + E_pos[4]`. The same "V"
at position 10 gets `E_token["V"] + E_pos[10]`, a different vector. Each
position row is learned exactly like a token row: it receives a gradient
whenever a sequence uses that position.

### Consequence
The model has no row for position 64, so it **cannot** read more than 64
characters at once. `generate()` therefore keeps only the last 64
(`test_generate_reads_the_newest_block_and_its_last_position`).

Other designs do not need a fixed table. Sinusoidal encodings are a formula,
so every position has a vector, although models rarely work well far beyond
the lengths they were trained on. RoPE and ALiBi put the *distance* between
two tokens into the attention scores instead of adding an absolute position
to the input; ALiBi was designed specifically to keep working on longer
sequences. A good Phase 3+ topic.

### Common mistakes
- Positions that start at 1, or that don't restart for each sequence.
- Creating `torch.arange(T)` on the CPU while the model is on MPS (we pass
  `device=idx.device`).
- Feeding a sequence longer than `block_size` (we raise an error rather than
  index out of range).

### Experiment
In `QuantMindNanoGPT.forward`, temporarily drop `+ self.position_embedding(positions)`
and train 400 steps. Measured result: best val **2.431** without positions
against **2.416** with them, which is no real difference on this corpus
(the validation set is only 355 characters). By step 400 the version
without positions is a little worse (2.75 vs 2.63). Two things to take
from it: the causal mask plus four layers leaks enough order for
character-level prediction on short patterns, and a 3 KB corpus is too small
to show what positions are worth. Repeat this experiment in Phase 4 on a
real corpus.

---

## 4. Feed-forward network

### Why
Attention *moves* information between positions. Once the weights are
decided, its output is just a weighted average of value vectors, which is
linear in those values. The feed-forward network then **processes** each
position's collected information on its own, with a non-linearity. It is
where most of the model's parameters sit:
**131,712 of the 197,888 parameters in each block (67%)**.

### Maths and shapes
```
FFN(x) = W2 · GELU(W1 · x + b1) + b2
(B, T, 128) → W1 (128→512) → (B, T, 512) → GELU → W2 (512→128) → (B, T, 128)
```

GELU(x) = x · Φ(x), where Φ is the standard normal CDF. It is a smooth
version of ReLU:

```
GELU(-2) = -0.0455    GELU(-1) = -0.1587    GELU(0) = 0    GELU(1) = 0.8413    GELU(2) = 1.9545
```

Without the non-linearity, `W2 (W1 x)` is just one matrix `(W2 W1) x`, and
512 hidden units would add nothing.

### Attention vs feed-forward
| | Attention | Feed-forward |
| --- | --- | --- |
| Mixes positions? | Yes, that is its job | No, each position separately |
| What changes with the input? | The mixing weights A, recomputed for every sequence from Q and K. The parameters Wq, Wk, Wv stay fixed | Only which hidden units switch on. W1 and W2 are fixed and no other position is consulted |
| Share of block parameters | 33% | 67% |

A common summary: **attention = communication, feed-forward = computation.**

`test_feed_forward_is_linear_gelu_linear` rebuilds this formula from the
layer's own weights and also checks that f(2x) ≠ 2·f(x), which two Linears
without the GELU could not manage.

### Common mistakes
- No activation between the two layers.
- Hidden width smaller than D (it is usually 4 × D; we use 512 = 4 × 128).

### Experiment
Set `"ff_dim": 128` (1×) and then 1024 (8×). Count the parameters with
`expected_parameter_count` and compare the best val loss after 400 steps.

---

## 5. The transformer block: pre-norm, residuals, dropout

```python
x = x + attn(ln1(x))
x = x + ffwd(ln2(x))
```

### Residual connections: why
Each sub-layer *adds* a correction to x instead of replacing it. In
backpropagation, the derivative of `x + f(x)` is `I + f'(x)`. The `I` is a
direct path for the gradient, all the way back to the embeddings, however
many blocks there are. A rough numerical picture with 8 layers that each
scale the gradient by 0.1:

```
without residuals   0.1⁸ ≈ 0.00000001       the early layers barely learn
with residuals      (1 + 0.1)⁸ ≈ 2.1        the signal survives
```

At initialisation each block adds only a small change, so a deep model
starts close to "embeddings → head" (the bigram!) and learns what each block
should add.

### Layer normalisation: why and how
LayerNorm rescales each token's vector to mean 0 and variance 1, then applies
a learned gain γ and shift β (2 × 128 = 256 parameters per norm):

```
y = γ · (x − mean(x)) / √(var(x) + ε) + β

x = [1, 2, 3, 6]:  mean 3, variance 3.5, std 1.871
   → [−1.069, −0.535, 0.000, 1.604]   (then × γ + β, both learned)
```

It keeps each sub-layer's inputs in a stable range, whatever the earlier
blocks did, so a single learning rate works for every layer.

**Pre-norm** (normalise *inside* the residual branch, as here and in GPT-2)
leaves the residual path itself untouched. The alternative, **post-norm**
(`x = LN(x + f(x))`, the original 2017 transformer), normalises the main path
and is harder to train when the model is deep.

A property you can test: silence both branches (set the last Linear of the
attention and of the feed-forward to zero) and a pre-norm block returns its
input *exactly*, because nothing sits on the residual path. A post-norm
block would return LN(x). `test_block_is_pre_norm_with_an_untouched_residual_path`
does this.

### Dropout
During training, dropout zeroes each value with probability p = 0.1 and
scales the rest by 1/0.9, so the expected value is unchanged. The model cannot
rely on any single connection. It is applied to attention weights, to each
sub-layer's output before it joins the residual, and to the embeddings.
`model.eval()` turns it off (`test_dropout_is_off_in_eval_mode`).
Forgetting `eval()` during evaluation gives noisy, pessimistic scores, so
`full_split_loss`, `completion_accuracy` and `generate()` each switch to eval
mode themselves and put the previous mode back afterwards.

### Common mistakes
- `x = attn(ln1(x))` without the `x +`: deep models stop training.
- Applying LayerNorm to the wrong axis (it must be the last, the D features).
- Leaving out the final LayerNorm before `lm_head` in a pre-norm model.
- Evaluating in train mode (dropout on).

---

## 6. QuantMind Nano GPT: parameter count

| Component | Formula | Parameters |
| --- | --- | ---: |
| token embedding | V·D = 65·128 | 8,320 |
| position embedding | T·D = 64·128 | 8,192 |
| per block: ln1 | 2D | 256 |
| per block: q, k, v (no bias) | 3·D·D | 49,152 |
| per block: attention output projection | D·D + D | 16,512 |
| per block: ln2 | 2D | 256 |
| per block: feed-forward 128→512 | D·F + F | 66,048 |
| per block: feed-forward 512→128 | F·D + D | 65,664 |
| **one block** | | **197,888** |
| 4 blocks | | 791,552 |
| final LayerNorm | 2D | 256 |
| lm_head | D·V + V | 8,385 |
| **total** | | **816,705** |

This is 193× the bigram's 4,225. The formula is in
`models/gpt.expected_parameter_count` and is tested against the real model
for three different shapes.

**Hardware need:** 816,705 × 4 bytes = 3.3 MB of weights. Training also
holds gradients and AdamW's two running averages, so ~13 MB in total, plus
roughly 100 MB of activations for a 32 × 64 batch. That is trivial on 16 GB.
The limit on this Mac is data and time, not memory.

**Initialisation:** every weight ~ N(0, 0.02²), biases 0. Logits start near
zero, softmax near uniform, and the step-0 loss was **4.1743** against
ln 65 = 4.1744. A good first sanity check for any language model.

---

## 7. Training and what actually happened

### Setup
Same tokenizer, same corpus, same 90/10 split as Phase 1 (3,192 training,
355 validation characters). AdamW (β = 0.9, 0.99), peak learning rate 1e-3
with 100 warm-up steps and cosine decay to 1e-4, weight decay 0.1 on every
2-D parameter (weight matrices and the two embedding tables) but not on
biases or LayerNorm gains, gradient clipping at 1.0, batch 32 × 64, 2,000
steps, on MPS.

**Evaluation** scores *every* character of each split exactly once
(`eval/lm_eval.full_split_loss`), in eval mode, in 64-character chunks.
Every other model in this document is scored on exactly the same positions.

**The code has three layers** (`training/train_gpt.py`): `training_step`
does one update (set the learning rate, forward, backward, clip, step) and
returns the loss and the gradient norm *before* clipping; `run_training` is
the loop around it and knows nothing about the GPT, so the bigram is trained
by the same loop in section 8; `train` builds the GPT experiment and saves
`best.pt`, `last.pt`, the metrics and text samples from both.

### The loss curve

```
step     train   val     val ppl   lr        grad-norm
   0     4.174   4.182    65.5        -         -
 100     2.325   2.429    11.4     1.0e-03    1.30
 200     1.936   2.415    11.2     9.9e-04    1.14   ← best val, saved
 300     1.294   2.658    14.3     9.8e-04    1.80
 500     0.384   3.317    27.6     9.1e-04    2.90
1000     0.151   4.359    78.2     5.9e-04    1.73
2000     0.100   5.043   154.9     1.0e-04    0.92
```

- **Train loss passed the bigram floor (2.256) before step 200.** Only a
  model that uses context can do that. But it is not evidence of
  generalisation on its own.
- **Val loss bottomed at step 200 and then got much worse**, ending *above*
  the "knows nothing" value of 4.17. The model became confidently wrong on new
  text.
- **Gradient norm** (mean before clipping) climbed to ~2.9 while the model
  memorised, then fell as the learning rate decayed. It stayed above the
  clip threshold of 1.0 for most of training, so clipping was active on most
  steps: a sign the learning rate is on the high side for this setup.
- The `lr` column is the rate of the update just made. Two runs with the
  same seed are identical bit for bit on CPU; on MPS they agree to about four
  decimal places (the largest difference we saw over 2,000 steps was 0.00006).

### Memorisation, measured directly
`python -m research.llm_lab.eval.compare_models`:

| | neural bigram (Phase 1) | count 2-gram | count 6-gram | GPT, best (step 200) | GPT, final (step 2000) |
| --- | ---: | ---: | ---: | ---: | ---: |
| parameters (stored counts) | 4,225 | 523 | 9,266 | 816,705 | 816,705 |
| train loss | 2.2724 | 2.2965 | 1.1292 | 1.9359 | 0.1003 |
| **val loss** | 2.5296 | 2.4441 | **2.0768** | 2.4155 | 5.0430 |
| val perplexity | 12.55 | 11.52 | **7.98** | 11.19 | 154.93 |
| next-char accuracy, train sentences | 25.4% | 25.8% | 77.4% | 40.0% | **99.8%** |
| next-char accuracy, val sentences | 22.8% | 24.6% | **39.3%** | 29.5% | 31.3% |
| exact recall of training sentences | 0% | 0% | 0% | 0% | **95.8%** |
| exact recall of unseen sentences | 0% | 0% | 0% | 0% | 0% |
| generated 20-grams copied from training text | 0% | 0% | 0% | 0% | **99.9%** |
| longest copied span in samples | 10 chars | 10 chars | 15 chars | 10 chars | **309 chars** |

The two "count" columns are n-gram models built by counting, explained in
section 8. Look first at the two GPT columns.

The final model reproduces 46 of the 48 training sentences word for word
from their first 15 characters, and recalls none of the unseen ones. Its
fluent output is the training text read back:

```
"Gold climbed to a record high as the dollar weakened.\nInvestors rotated out of
 growth stocks and into defensive sectors.\nUtilities and consumer staples ..."
```

Those are corpus lines 6, 7 and 8, in order. **Fluent output from a model
trained on a tiny corpus is evidence of memorisation, not understanding.**

The best checkpoint (step 200) is honest but unimpressive:

```
"The yon slous.\nHd oved icks rothe daraninte y ind sly sthans antherers wal areanfly."
```

Its letter patterns are a little more word-like than the bigram's, and it
copies nothing.

**Try it yourself.** The playground loads a saved checkpoint and its tokenizer
(nothing is retrained) and lets you type prompts:

```bash
.venv-research/bin/python -m research.llm_lab.demos.playground                # best.pt, step 200
.venv-research/bin/python -m research.llm_lab.demos.playground --which last   # last.pt, step 2000
```

After each completion it prints the longest run of new characters that also
appears word for word in the training text. Real output for the same prompt
and seed from the two checkpoints (`--prompt "Gold " --tokens 120 --seed 0`):

```
best.pt
Gold storelges.
The roksed cthe tdan rouncce fenrs stFedorted fasems agrolly sind s rangr r 4.
Theandirecos fexpor he ouiligh
  [longest run copied word for word from the training text: 9 of 120 new characters]

last.pt
Gold climbed to a record high as the dollar weakened.
Investors rotated out of growth stocks and into defensive sectors.
Util
  [longest run copied word for word from the training text: 120 of 120 new characters]
```

Inside a session, `/next TEXT` lists the five most likely next characters with
their probabilities, `/temp 0.3` changes the temperature, and `/help` shows
the rest.

**What reciting needs.** The count 6-gram has stored every 6-character
sequence of the training text, and it predicts training text well (77% of
next characters). Yet it recites no sentence: five characters of context
are not enough to know *which* sentence it is in, so it wanders from one to
another:

```
"Gold conong downvesto poves the inflation asdaluativing.\nHare thrstadssets 20000 gained in ates ..."
```

Give a count model more context and remove its smoothing, and it turns into
the over-trained GPT (same recall test: first 15 characters, greedy decoding):

| model | training sentences recited | val loss |
| --- | ---: | ---: |
| count 6-gram, almost no smoothing (α = 0.001) | 0 / 48 | 7.45 |
| count 10-gram, α = 0.001 | 25 / 48 | 8.57 |
| count 16-gram, α = 0.001 | 44 / 48 | 8.83 |
| GPT, step 2000 | 46 / 48 | 5.04 |

So after 2,000 steps the GPT behaves like a lookup table keyed on a long
context: nearly perfect on text it has seen, worse than guessing (4.17) on
text it has not. Memorising whole examples takes both the capacity to store
them and enough context to tell them apart. The count rows come from:

```python
from research.llm_lab.data.dataset import load_corpus, prepare, train_val_split
from research.llm_lab.eval.compare_models import greedy_line, split_sentences
from research.llm_lab.eval.lm_eval import full_split_loss
from research.llm_lab.models.ngram import CountNGram

text = load_corpus(); tok, data = prepare(); train, val = train_val_split(data, 0.9)
lines, _ = split_sentences(text, len(train))
for order in (6, 10, 16):
    model = CountNGram(order, 65, alpha=1e-3).fit(train)
    recited = sum(greedy_line(model, tok, line[:15], block_size=64) == line for line in lines)
    print(order, f"{recited}/{len(lines)}", round(full_split_loss(model, val, 64)["loss"], 2))
```

### A smaller, more regularised model
`configs/nano_gpt_small.json`: D = 64, 2 blocks, F = 256, dropout 0.3,
**112,193** parameters.

| | big GPT, best (step 200) | small GPT, best (step 800) | small GPT, final (step 1500) |
| --- | ---: | ---: | ---: |
| train loss | 1.9359 | 1.7808 | 1.5163 |
| val loss | 2.4155 | 2.3882 | 2.4742 |
| train–val gap | 0.48 | 0.61 | 0.96 |
| exact recall of training sentences | 0% | 0% | 0% |
| generated 20-grams copied from training text | 0% | 0% | 0% |
| longest copied span in samples | 10 chars | 10 chars | 11 chars |

The smaller model overfits slowly enough that its best point comes later and
slightly lower. Within 1,500 steps it shows no verbatim memorisation, but
its train–val gap is still widening (0.61 → 0.96): it is overfitting too,
just more slowly.

### How much to trust these numbers
Not much yet. Every number in this section comes from a single run, the
"best" checkpoints were chosen with the validation text, and the only
baseline was a bigram network trained for a fixed 3,000 steps. Section 8
redoes the comparison properly, and the conclusion changes.

### CPU vs MPS
`train_gpt --benchmark` times the same `training_step` that training uses.

| model | CPU | MPS | MPS speed-up |
| --- | ---: | ---: | ---: |
| Phase 1 bigram (4K params) | 2,149 steps/s | 831 steps/s | 0.4× (slower) |
| Nano GPT small (112K params) | 93 steps/s | 100–173 steps/s | 1.1–1.9× |
| Nano GPT (817K params) | 29 steps/s | 59–76 steps/s | 2.0–2.6× |

The GPU wins once each step has enough arithmetic to hide its launch
overhead. MPS timings wander by 20–30% from one run to the next on this
fanless laptop, so they are given as ranges. The full 2,000-step run
averaged 59 steps/s (34 s of training, 37 s with evaluation).

---

## 8. Is the transformer actually better? An honest comparison

Section 7 put one GPT run (val 2.4155) next to the Phase 1 bigram (2.5296)
and it looked like a clear win. That comparison has three flaws. Fixing them
is the most important lesson of this phase. Run it yourself (about 5 minutes):

```bash
.venv-research/bin/python -m research.llm_lab.eval.baseline_study
```

### Flaw 1: the baseline was weak

**It was over-trained.** The Phase 1 bigram ran for a fixed 3,000 steps and
we kept the last one. Its validation loss was lowest somewhere in steps
75–300 and then crept up to 2.53. A baseline deserves the same care as the
model you hope will beat it.

**A bigram does not need a network at all.** Count how often each character
followed each other character, and divide:

```
p(c | h) = count(h followed by c) / count(h)
```

That is `models/ngram.py`, and nothing stops the context h from being two,
three or five characters instead of one (a 3-gram, 4-gram, 6-gram model).
The catch is unseen text. In the training text "VI" occurs 3 times and is
followed by "X" all 3 times, so the plain formula says p(X | VI) = 1 and
gives every other character probability 0. The first time validation text
continues "VI" differently, the loss is −log 0 = ∞.

**Smoothing** fixes this by letting each context length lean on the next
shorter one:

```
p_0(c)        = 1 / V                                           uniform
p_m(c | h_m)  = (count(h_m, c) + α · p_{m-1}(c | h_{m-1})) / (count(h_m) + α)
```

Read α as "α imaginary observations, spread the way the shorter context
predicts". With α = 8, for "X" after "VI" (real counts from our training text):

```
unigram   p1(X)      = (3 + 8 · 1/65)   / (3192 + 8) = 0.0010      "X" is 3 of 3,192 characters
bigram    p2(X | I)  = (3 + 8 · 0.0010) / (4 + 8)    = 0.2507      "I" occurred 4 times, 3 followed by "X"
trigram   p3(X | VI) = (3 + 8 · 0.2507) / (3 + 8)    = 0.4550      instead of the unsmoothed 1.0
```

Three sightings are not enough to be certain, so the model says 45%, not
100%. With more evidence the counts win: "th" occurred 38 times, 22 of them
followed by "e" (58%), and the smoothed 3-gram says 56%. With no evidence
at all the formula returns the shorter context unchanged: "ir" never occurs
in the training text, so p3(d | ir) = p2(d | r) = 0.0125.

Smoothing matters more the longer the context, because long contexts are
rarely repeated in 3 KB of text:

| n | distinct n-grams in the training text | validation n-grams never seen in training |
| ---: | ---: | ---: |
| 2 | 459 | 2.8% |
| 3 | 1,360 | 21.0% |
| 4 | 2,114 | 49.7% |
| 5 | 2,519 | 67.5% |
| 6 | 2,750 | 78.0% |

How it connects to Phase 1: the count 2-gram with α → 0 *is* the model the
bigram network was converging to, and its training loss is exactly the
"bigram floor" of 2.256 (`test_unsmoothed_bigram_reaches_the_phase1_entropy_floor`).
The network stopped early is a smoothed bigram by accident; the count model
is one on purpose.

### Flaw 2: the checkpoint was chosen with the validation text

"Save the checkpoint with the best validation loss" is the right thing to
*do*. Reporting that same loss as your result is the mistake. Each
checkpoint's validation loss is its true quality plus noise from the 354
characters we happen to score. Picking the lowest of many picks partly for
quality and partly for lucky noise, and the luck will not repeat on new
text. (For scale: if 10 checkpoints were equally good and their noise were
independent, the lowest would sit about 1.5 standard deviations of that noise
below the true value. Checkpoints of one run are scored on the same text and
share most of their noise, so the real effect is smaller. It is measured
below.)

The fix is to make every choice on text that is not the reported text:

```
corpus ─┬─ train (first 90%) ─┬─ fit (first 90% of train)   gradient steps, counts
        │                     └─ dev (last 10% of train)    every choice: stopping step, α
        └─ val (last 10%)        scored for the report, never used to choose

stage 1   train on fit; score dev at every checkpoint step; pick the step with the lowest dev loss
stage 2   retrain from the same seed on all of train; report val at THAT step
```

Stage 2 also records the lowest val loss on its curve, which is what "best
validation checkpoint" would have reported. The difference between the two
is the optimism we were carrying. The count models get the same treatment:
α is chosen on dev, then the counts are redone on all of train.

### Flaw 3: one seed

Change the random seed and the result moves. If two models differ by less
than their own seed-to-seed spread, one run each tells you nothing. Every
neural model below is run with 5 seeds and reported as mean ± standard
deviation.

### Results

Count models (no randomness, so no ± column):

| model | context it sees | α (chosen on dev) | train loss | val loss | val perplexity |
| --- | --- | ---: | ---: | ---: | ---: |
| count 1-gram | none | 64 | 3.167 | 3.061 | 21.35 |
| count 2-gram | 1 character | 4 | 2.297 | 2.444 | 11.52 |
| count 3-gram | 2 characters | 8 | 1.713 | 2.184 | 8.88 |
| count 4-gram | 3 characters | 8 | 1.277 | 2.113 | 8.27 |
| count 5-gram | 4 characters | 16 | 1.281 | 2.087 | 8.06 |
| count 6-gram | 5 characters | 16 | 1.129 | 2.077 | 7.98 |

Neural models, 5 seeds each. "Nano GPT tiny" is a third size added for this
study (`configs/nano_gpt_tiny.json`: D = 32, 2 blocks, F = 64, no dropout,
learning rate 5e-3):

| model | parameters | val, step chosen on dev (honest) | val, step chosen on val | optimism | dev-chosen steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| neural bigram | 4,225 | **2.471 ± 0.012** | 2.446 ± 0.017 | 0.024 | 75–300 |
| nano GPT tiny | 23,233 | **2.404 ± 0.030** | 2.389 ± 0.026 | 0.015 | 150–200 |
| nano GPT small | 112,193 | **2.406 ± 0.026** | 2.378 ± 0.015 | 0.028 | 550–850 |
| nano GPT | 816,705 | **2.418 ± 0.006** | 2.402 ± 0.010 | 0.016 | 125–150 |

Is a gap real, or noise from a 354-character test? `paired_bootstrap`
resamples the validation positions 10,000 times and reports how far the
difference in mean loss moves (neural rows use the mean of the 5 seeds at
each position). Negative means A is better; an interval that includes 0
means the data cannot tell the two apart.

| A − B | mean difference | 95% interval, resampling characters | 95% interval, resampling sentences |
| --- | ---: | ---: | ---: |
| nano GPT tiny − neural bigram | −0.066 | [−0.122, −0.012] | [−0.088, −0.044] |
| nano GPT small − neural bigram | −0.064 | [−0.136, +0.010] | [−0.102, −0.017] |
| nano GPT − neural bigram | −0.053 | [−0.106, −0.001] | [−0.079, −0.020] |
| neural bigram − count 2-gram | +0.027 | [−0.008, +0.061] | [−0.023, +0.067] |
| nano GPT tiny − count 2-gram | −0.040 | [−0.106, +0.025] | [−0.094, +0.014] |
| nano GPT small − count 2-gram | −0.038 | [−0.117, +0.046] | [−0.113, +0.041] |
| nano GPT − count 2-gram | −0.026 | [−0.094, +0.039] | [−0.101, +0.042] |
| neural bigram − count 3-gram | +0.287 | [+0.200, +0.374] | [+0.217, +0.370] |
| nano GPT tiny − count 3-gram | +0.220 | [+0.123, +0.319] | [+0.138, +0.318] |
| nano GPT small − count 3-gram | +0.223 | [+0.122, +0.328] | [+0.122, +0.346] |
| nano GPT − count 3-gram | +0.234 | [+0.133, +0.335] | [+0.148, +0.343] |
| neural bigram − count 6-gram | +0.394 | [+0.294, +0.498] | [+0.333, +0.467] |
| nano GPT tiny − count 6-gram | +0.327 | [+0.220, +0.436] | [+0.249, +0.416] |
| nano GPT small − count 6-gram | +0.330 | [+0.221, +0.442] | [+0.246, +0.430] |
| nano GPT − count 6-gram | +0.341 | [+0.231, +0.453] | [+0.277, +0.420] |
| nano GPT tiny − nano GPT small | −0.002 | [−0.057, +0.051] | [−0.033, +0.026] |
| nano GPT tiny − nano GPT | −0.014 | [−0.051, +0.025] | [−0.040, +0.014] |
| nano GPT small − nano GPT | −0.012 | [−0.065, +0.043] | [−0.036, +0.011] |

Two ways of resampling are shown because characters inside a sentence are
not independent of each other. Resampling whole sentences respects that, but
there are only 6 sentences, too few for that interval to be reliable either
(in several rows it comes out *narrower* than the per-character one). Treat a
gap as established only when both intervals exclude 0.

### What the evidence supports

1. **Counting beats all three GPTs here, by a wide margin.** The 3-gram
   scores 2.18 and the 6-gram 2.08, against 2.40–2.42 for the GPTs. Both
   intervals are far from 0.
2. **The GPTs cannot be told apart from a smoothed count bigram.** They are
   0.03–0.04 nats better on average and every interval includes 0. (The GPT is
   ahead in 14 of the 15 runs, so this is not seed noise. What the intervals
   say is that a different 354 characters could reverse it.)
3. **The GPTs do beat the bigram *network*, by about 0.05–0.07 nats.** Five of
   the six intervals exclude 0, some only just. That is modest
   evidence that attention learned to use a little context.
4. **Model size made no measurable difference.** 23K, 112K and 817K
   parameters land within 0.014 nats of each other, and every interval
   includes 0.
5. **Choosing on val was worth 0.015–0.028 nats of flattery**, which is
   larger than the differences between the three GPTs. Section 7's "small
   model 2.3882 beats big model 2.4155" was this effect plus seed noise: the
   honest figures are 2.406 ± 0.026 and 2.418 ± 0.006.
6. **About half of the original "win over the bigram" was the over-trained
   baseline.** 2.5296 becomes 2.471 when the bigram's stopping step is chosen
   on dev like everyone else's.

### Why counting wins here, and why it should not keep winning

A count model is handed the right idea for free: *look at the last few
characters; if you have seen them before, predict what followed; if not,
shorten the context.* The GPT has to discover useful attention patterns by
gradient descent from 3,192 characters. At its dev-chosen stopping step
(about 150) the big GPT's training loss is 2.15, only just under the bigram
floor of 2.256: it has barely started to use context. Training longer does
not teach it better n-gram statistics. With 817K parameters, the cheapest
way to keep lowering the training loss is to memorise the sentences
(section 7).

Counting has its own wall, visible in the table above: 78% of the 6-grams
in the validation text were never seen, so the 6-gram model mostly falls
back to shorter contexts. Going from 5 to 6 characters gains only 0.01, and
a 10-gram reaches just 2.070.
A count table also cannot share what it learned between similar contexts
("rose 2%" teaches it nothing about "fell 2%"). A neural model can, through
its embeddings, and that is why neural language models overtake n-grams
once there is enough text. **That is a prediction to test in Phases 3–4 with
this same script, not something shown here.**

### How much context does the GPT actually use?

A direct check that came out of the review of this phase. Score the
validation text again, but let each prediction see only its last k
characters (normally it sees up to 64):

| checkpoint | k = 1 | k = 2 | k = 3 | k = 5 | k = 8 | k = 16 | k = 64 (normal) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| nano GPT, best (step 200) | 2.571 | 2.368 | **2.331** | 2.344 | 2.363 | 2.352 | 2.415 |
| nano GPT small, best (step 800) | 2.483 | 2.355 | **2.277** | 2.282 | 2.301 | 2.383 | 2.388 |
| nano GPT, last (step 2000) | 2.470 | **2.297** | 2.506 | 3.469 | 4.241 | 4.767 | 5.043 |

- **Two or three characters do nearly all the work.** From k = 1 to k = 3 the
  best checkpoint improves by 0.24 nats. Beyond that, nothing improves.
- **More context gives no measurable benefit.** Both best checkpoints score
  0.08–0.11 nats *worse* with all 64 characters than with 3. On 354
  characters a gap of that size is within the noise (see the intervals
  above), so the safe reading is "no benefit beyond three characters", not
  "context hurts".
- **The memorised model is two models in one.** With 2 characters of context
  it scores 2.30, better than the count bigram's 2.44. With all 64 it scores
  5.04. Its short-range statistics are sound. The damage comes from long
  contexts, where it commits to reciting a training sentence.

Do not read 2.33 as a better score for the GPT: k was not chosen on dev, and
the count 3-gram (2.18) is still ahead. This is a diagnosis. It says that 64
characters of context are not yet an advantage on 3 KB of text, which is the
conclusion above reached from another direction. The table comes from:

```python
import torch
import torch.nn.functional as F
from research.llm_lab.data.dataset import prepare, train_val_split
from research.llm_lab.training.train_gpt import load_checkpoint

_, data = prepare(); _, val = train_val_split(data, 0.9)
for name in ("nano_gpt/best.pt", "nano_gpt_small/best.pt", "nano_gpt/last.pt"):
    model = load_checkpoint(f"research/llm_lab/artifacts/checkpoints/{name}")
    row = []
    for k in (1, 2, 3, 5, 8, 16, 64):
        losses = []
        with torch.no_grad():
            for start in range(0, len(val) - 1, 64):           # the same 64-character chunks as full_split_loss
                x, y = val[start : start + 64], val[start + 1 : start + 65]
                for i in range(len(y)):
                    logits, _ = model(x[max(0, i - k + 1) : i + 1].unsqueeze(0))   # only the last k characters
                    losses.append(F.cross_entropy(logits[0, -1:], y[i : i + 1]).item())
        row.append(f"{sum(losses) / len(losses):.3f}")
    print(name, row, len(losses))
```

### What this protocol still does not fix
- The validation text is 354 characters in 6 sentences. All intervals are wide.
- The configurations were picked by hand, not searched. The result is "these
  three GPTs on this text", not a statement about transformers.
- The validation text was looked at many times while building this phase.
  The tiny configuration is an example: it was added because a similar model
  in the unit tests scored 2.29 on one seed with the checkpoint picked on
  val. Under the honest protocol it scores 2.40. A final, untouched test set
  needs more data, which is Phase 3.

---

## 9. Five exercises

1. **Break the mask on purpose.** Remove `masked_fill` in `Head.forward`.
   Which tests fail? Train 300 steps: what happens to the training loss, and
   why is it meaningless?
2. **Count by hand, then check.** Work out the parameters for D = 96, H = 3,
   L = 6, F = 384, T = 64 with the table in section 6, then check with
   `expected_parameter_count(GPTConfig(n_embd=96, n_head=3, n_layer=6, ff_dim=384))`.
3. **Smooth by hand.** Using the counts in section 8, compute p3(X | VI) for
   α = 1 and for α = 64. Which one trusts the three sightings more? Check
   with `CountNGram(3, 65, alpha).fit(train).next_probs(tok.encode("VI"))[tok.encode("X")[0]]`.
   Then explain why the 6-gram chose a larger α (16) than the 2-gram (4).
4. **Close the gap to counting.** Copy `configs/nano_gpt_tiny.json`, change
   one thing (dropout 0.3, or tie `lm_head.weight` to the token embedding as
   GPT-2 does, or a lower learning rate), add it to
   `configs/baseline_study.json` and run the study. Decide whether it helped
   from the dev-selected column only. Can you get below the count 3-gram's 2.18?
5. **Read the attention.** Run the demo with `--trained` on three different
   sentences. Find a head that consistently attends to the previous
   character. Then load `last.pt` (`--checkpoint .../nano_gpt/last.pt`): do
   the memorising model's heads look different?

## 10. Five interview questions

1. Why are attention scores divided by √d_k, and what would happen to the
   gradients without it?
2. How does a decoder-only transformer train on every position of a sequence
   in parallel without seeing the answer? What exactly enforces this?
3. Attention is permutation-equivariant. What does that mean, and which
   component fixes it? Name an alternative to learned position embeddings and
   one advantage it has.
4. Explain pre-norm vs post-norm and why residual connections make deep
   transformers trainable.
5. Your model's training loss is 0.1 and its validation loss is 5.0, above
   the uniform-guess loss. What is happening, and why can validation be
   *worse than guessing*? Then: you report the lowest validation loss seen
   during training as your result. Why is that number too optimistic, and
   what protocol fixes it?

## 11. Commands

```bash
.venv-research/bin/python -m pytest                                              # 119 tests, about 10 s
.venv-research/bin/python -m research.llm_lab.demos.attention_demo               # Q, K, V step by step
.venv-research/bin/python -m research.llm_lab.demos.attention_demo --trained "The VIX jumped 12%."
.venv-research/bin/python -m research.llm_lab.training.train_gpt --steps 50 --no-save   # smoke test
.venv-research/bin/python -m research.llm_lab.training.train_gpt                 # full run (~40 s)
.venv-research/bin/python -m research.llm_lab.training.train_gpt --benchmark     # CPU vs MPS
.venv-research/bin/python -m research.llm_lab.training.train_gpt --config research/llm_lab/configs/nano_gpt_small.json
.venv-research/bin/python -m research.llm_lab.eval.compare_models                # one run: bigram vs n-gram vs GPT, memorisation
.venv-research/bin/python -m research.llm_lab.eval.baseline_study                # the comparison to quote: 5 seeds, ~5 min
.venv-research/bin/python -m research.llm_lab.eval.baseline_study --seeds 1337   # one seed, ~1 min
.venv-research/bin/python -m research.llm_lab.demos.playground                   # type prompts to best.pt (no training)
.venv-research/bin/python -m research.llm_lab.demos.playground --which last      # the memorised model
.venv-research/bin/python -m research.llm_lab.demos.playground --prompt "The VIX " --next   # next-character probabilities
```
