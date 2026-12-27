# Learning guide: pretraining our financial GPT

Code: `models/gpt.py` (`QuantMindNanoGPT.forward`), `models/attention.py` (`Head`, attention written out by
hand), `models/fused_attention.py` (the same weights through one fused kernel; the run uses it),
`training/train_gpt.py` (`training_step`, `accumulated_step`, `lr_at`, `make_optimizer`), `training/pretrain.py`
(the driver: `train`, `update`, `dev_loss`, `check_finite`, `progress`), `data/stream.py` (`TokenStream.batch`),
`training/coverage.py` (which text the run saw) and `eval/pretrain_eval.py` (the evaluation after the run).
Tests: `tests/test_pretrain.py`, `tests/test_coverage.py`, `tests/test_pretrain_eval.py`. Results:
[PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md) (Phase 4B).

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it. They run on the CPU in about three seconds, with toy models small enough to
check by hand. Section 5 gives the same quantities measured in the real run: 2,106,624 parameters and 3,355
updates on the Apple GPU.

---

## 1. Intuition

Pretraining teaches a model one skill: given some text, give a probability to every possible next token.
Nothing else is asked of it. It is not told what revenue is, which numbers are true, or how to answer a
question. It reads windows of 2,048 tokens of annual-report text, predicts each next token, and is corrected
after every four windows.

The correction is arithmetic. The loss is the average surprise, −ln p(the token that actually came next).
Backpropagation computes, for each of the model's 2,106,624 numbers, how much the loss would change if that
number moved a little. The optimizer, AdamW, then moves every number a small step in the direction that
lowers the loss. One such step is an *update*. The run makes 3,355 of them, each on 8,192 tokens.

What comes out is a model of which tokens tend to follow which contexts in this corpus. That includes the
grammar, the vocabulary of filings ("fiscal", "subsidiaries", "pursuant to"), the shape of a sentence about
revenue, and numbers that look like the numbers in such sentences. A number the model writes is a plausible
continuation, drawn from the numbers that followed similar text in training. It is not looked up, and nothing
in pretraining ties it to a company or a year. That is the root of hallucination, and the reason the
playground labels every generated figure as unverified.

Two losses keep the process honest. The *training* loss is measured on the text being learned from, and a
model can lower it by memorising. The *development* (dev) loss is measured on filings of companies the model
never trained on, so only a fall in dev is evidence of something general. The run keeps the checkpoint with
the lowest dev loss as `best.pt`. *Validation* (val) text, a third set, is scored once at the end to report
the result.

Supervised fine-tuning (SFT), the next phase, keeps the same loss but changes the text. It trains on pairs
of a prompt and the answer we want, and counts the loss on the answer only. That changes what the model does
with a prompt: for example, it learns to copy the figure given in the data instead of writing a frequent one.
It does not give the model a way to check a fact it was never given.

---

## 2. The maths

### 2.1 The loss

A window of T tokens x₁ … x_T comes with the targets y_t = x_{t+1}. From the tokens up to t, the model
computes V scores, the logits z_t, and turns them into probabilities with the softmax:

    p_t(v) = exp(z_t[v]) / Σ_u exp(z_t[u])

The loss of one update is the mean negative log-probability of the right next tokens, over the B × T
positions:

    L = −(1 / BT) Σ_b Σ_t ln p_t(y_t)

Its unit is nats per token. Three conversions are used throughout this guide:

- A model that knows nothing gives every token 1/V, so L = ln V = ln 4,096 = 8.318 nats.
- Perplexity = e^L: the number of equally likely tokens that would be just as uncertain.
- Bits per byte = Σ nats / (ln 2 × Σ bytes of the target tokens). Of the three, only this one can be compared
  across tokenizers, so the n-gram baseline is scored in it.

### 2.2 The forward pass, with our run's shapes

One pass holds B = 2 sequences (two passes make an update), with T = 2,048, D = 128, H = 4 heads of size 32,
L = 4 blocks and V = 4,096:

    x                      (B, T)       token ids
    E[x] + P[0 .. T−1]     (B, T, D)    token embedding (V, D) plus learned position embedding (T, D)
    4 blocks, each:
      h ← h + Attention(LN(h))           (B, T, D)
      h ← h + MLP(LN(h))                 (B, T, D)    the MLP is D → 512 → D, with a GELU between
    LN, then lm_head       (B, T, V)    logits

The residual form h + f(h) matters for learning. Its derivative is I + ∂f/∂h, so the gradient reaches the
embeddings through the identity, even when a block's own derivative is small.

### 2.3 Backpropagation

Backpropagation is the chain rule, applied from the loss back to every weight. Its first link has a closed
form. For one position whose right answer is y:

    ∂L/∂z[v] = (p(v) − 1[v = y]) / BT

The right token's logit is pushed up by 1 − p(y). Every other logit is pushed down by its own probability.
The output layer z = W h + b then gives

    ∂L/∂W = Σ_positions (p − onehot(y)) hᵀ / BT      (V, D)
    ∂L/∂h = Wᵀ (p − onehot(y)) / BT                    (D,) per position, passed down to the blocks

Each layer below repeats the pattern. The gradient of its output arrives; the layer computes the gradient of
its own weights, and the gradient of its input for the layer below. The embedding table is a lookup, so its
gradient is a sum: row v of ∂L/∂E adds up the input gradients of the positions where token v appears. A row
whose token is absent from the batch gets exactly zero (4.4).

### 2.4 How attention is learned

A head of size d = 32 computes, at each position t:

    q_t = W_q h_t,   k_j = W_k h_j,   v_j = W_v h_j
    s_tj = q_t · k_j / √d    for j ≤ t;   −∞ for j > t   (the causal mask: no looking ahead)
    a_tj = softmax over j of s_tj                      (each row sums to 1)
    out_t = Σ_j a_tj v_j

Write g_tj = (∂L/∂out_t) · v_j: how much the loss would fall if position t took more of v_j. The derivative of
the softmax then gives

    ∂L/∂s_tj = a_tj (g_tj − Σ_k a_tk g_tk)

A score rises when its position's value helps more than the current weighted average does, and falls when it
helps less. The scores are made from W_q and W_k, so these gradients teach the head which positions to
match, for every query. Nothing tells the head where to look. It learns to look where the information that
predicts the next token sits (4.5).

### 2.5 Clipping

If the gradient's total length ‖g‖, over all 2.1 million numbers, is above c = 1, every component is
multiplied by c / ‖g‖. The direction is kept and the length is capped, so one unusual batch cannot throw the
weights far. The driver logs ‖g‖ before clipping, the number that shows how often clipping acts.

### 2.6 AdamW

For each parameter θ with gradient g at update t (counted from 1), with learning rate η, β₁ = 0.9,
β₂ = 0.99, ε = 10⁻⁸ and weight decay λ:

    θ ← θ (1 − ηλ)                            decoupled weight decay
    m ← β₁ m + (1 − β₁) g                     running mean of the gradient
    v ← β₂ v + (1 − β₂) g²                    running mean of its square
    m̂ = m / (1 − β₁ᵗ),   v̂ = v / (1 − β₂ᵗ)    bias correction: m and v start at 0
    θ ← θ − η m̂ / (√v̂ + ε)

Each parameter's step is η times its gradient's running mean divided by its root mean square, a ratio of
size about 1 or less. So every parameter moves by at most about η per update, whatever the scale of its
gradient: a rare token's embedding and a busy attention matrix learn at comparable speeds. On the first
update m̂ / √v̂ = g / |g|, so the step is exactly η, in the direction against the gradient (4.6).

The decay is applied to the weight, not added to the gradient. As an L2 term in the loss, it would pass
through the division by √v̂ and become strong for parameters with small gradients and weak for the others.
Decoupled, it shrinks every decayed weight by the same factor 1 − ηλ per update. We decay the 2-D parameters
(the matrices and the embedding tables) with λ = 0.1 and leave the biases and LayerNorm gains alone
(`make_optimizer`).

### 2.7 The learning rate schedule

`lr_at` with W = 100 warm-up updates and S = 3,355 updates in all, numbered s = 0 … 3,354:

    η(s) = η_max (s + 1) / W                                             for s < W
    η(s) = η_min + ½ (η_max − η_min) (1 + cos(π (s − W) / (S − W)))      for s ≥ W

with η_max = 10⁻³ and η_min = 10⁻⁴. The warm-up starts small for two reasons. The first m̂ / √v̂ are computed
from one or two gradients, so they are unreliable. And the random initial weights give large gradients that
mostly agree, so full-size steps would overshoot. The cosine then spends most updates at a high rate, where
the loss falls fastest, and the last ones at a low rate, where each step's noise is small enough for the
weights to settle into a lower loss.

### 2.8 Why the loss falls, and where it must stop

For a small step u, L(θ − ηu) ≈ L(θ) − η ∇L · u. For AdamW's step, ∇L · u ≈ Σᵢ gᵢ² / √v̂ᵢ, which is positive,
so the loss on the batch falls. That holds while the step is small enough that the curvature, the next term
of the expansion, does not dominate, and the learning rate controls that trade.

On new text the loss has a floor. If the text comes from a distribution P and the model predicts Q, the
expected loss is the cross-entropy

    H(P, Q) = H(P) + KL(P ‖ Q) ≥ H(P)

The entropy H(P) of the text itself is the best any model can do; training can only remove the KL term. A
training loss below H(P) is possible only by memorising the training text, and then the dev loss rises (4.9).

### 2.9 Validation and selection

The run scores dev every 250 updates, always on the same 16 × 2 windows (65,536 tokens) drawn from their own
generator (seed 2026), so two scores differ only because the model changed. `best.pt` is the checkpoint
with the lowest dev loss. Choosing by dev and then reporting dev would flatter the model a little, because
the choice uses dev's noise. So the result is reported on val, with the protocol of Phase 3 (E09): the first
2 MB of val, scored in windows that overlap by half, so that every token after the first half-window has at
least 1,024 tokens of context; bits per byte; and company-level bootstrap intervals for paired differences.

### 2.10 Why a pretrained model hallucinates

Sampling draws the next token from p(· | context). For "revenue increased by", that distribution spreads over
the numbers that followed similar contexts in training. The model has no table of facts to look up and no
notion of which company or year a figure belongs to, and its loss never rewarded a true figure over a
plausible one. A fluent sentence with a confident number is exactly what the objective produces (4.10).
Greedy decoding does not fix this. It returns the most frequent continuation, which is a fact about the
corpus, not about the company.

### 2.11 Supervised fine-tuning

SFT keeps the loss of 2.1, but trains on (prompt, answer) pairs and masks the prompt. The targets at prompt
positions are set to −100, which `F.cross_entropy` ignores, so

    L_SFT = −(1 / |A|) Σ_{t ∈ A} ln p(y_t | x_≤t)

over the answer positions A only. The model is not trained to reproduce the prompt, only the response to
it. If the prompts contain the data and the answers use it, the gradient rewards attending to the data. SFT
moves p(answer | prompt) from "a frequent continuation" to "the continuation the examples showed" (4.11).
The same gradient also moves the weights away from what raw text needs, so the loss on raw text rises. That
is forgetting, measured in 4.11.

---

## 3. A numerical example by hand

**One softmax and its gradient.** Three tokens, "increased", "decreased" and "by", have logits z = (2, 1, 0),
and the right next token is "decreased". Then e^z = (7.389, 2.718, 1), the sum is 11.107, and
p = (0.6652, 0.2447, 0.0900). The loss is −ln 0.2447 = 1.4076 nats (2.031 bits). The gradient p − onehot is
(0.6652, −0.7553, 0.0900). One step of size 1 against it gives z = (1.3348, 1.7553, −0.0900),
p = (0.3619, 0.5511, 0.0871) and a loss of 0.5959. The right token gained, and each wrong token lost in
proportion to the probability it had.

**Two AdamW updates by hand.** θ = 0.5, η = 10⁻³ (the peak rate), λ = 0.1.

| | update 1, g = 0.2 | update 2, g = −0.1 |
|---|---|---|
| decay θ(1 − ηλ) | 0.5 × 0.9999 = 0.49995 | 0.49895 × 0.9999 = 0.4989001 |
| m = 0.9 m + 0.1 g | 0.02 | 0.018 − 0.01 = 0.008 |
| v = 0.99 v + 0.01 g² | 0.0004 | 0.000396 + 0.0001 = 0.000496 |
| m̂ = m / (1 − 0.9ᵗ) | 0.02 / 0.1 = 0.2 | 0.008 / 0.19 = 0.042105 |
| v̂ = v / (1 − 0.99ᵗ) | 0.0004 / 0.01 = 0.04 | 0.000496 / 0.0199 = 0.024925 |
| step η m̂ / √v̂ | 10⁻³ × 0.2 / 0.2 = 0.001 | 10⁻³ × 0.042105 / 0.157875 = 0.000267 |
| θ | 0.49895 | 0.498633 |

The first step has length exactly η, as 2.6 says. In the second, the gradient changed sign, but θ kept moving
down, by 0.27 η: the momentum m still remembers the first gradient.

**The learning rate at update 1,000.** The cosine has progressed (1,000 − 100) / (3,355 − 100) = 0.276498
of its way. cos(π × 0.276498) = 0.645863, so η = 10⁻⁴ + ½ × 9 × 10⁻⁴ × 1.645863 = 0.00084064 (4.7 prints
0.000841).

**From nats per token to bits per byte.** The training text of the run has 119,999,482 bytes in 27,483,606
tokens: 4.3662 bytes per token. At that ratio a loss of 3.0 nats per token is 3.0 / (0.6931 × 4.3662) = 0.9913
bits per byte, and the 120 MB n-gram's 0.940 bits per byte on val corresponds to 2.845 nats per token, a
perplexity of 17.2. Val's own ratio differs a little; the evaluation converts with the real byte counts.

---

## 4. Run it

### 4.1 One forward pass, by hand

```python run
import math

import torch
import torch.nn.functional as F

from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT

WORDS = ["<eot>", "revenue", "income", "cash", "increased", "decreased", "by", "2", "5", "7", "9", "%", ".", "data"]
ID = {w: i for i, w in enumerate(WORDS)}
V = len(WORDS)


def sentences(n, seed):
    """n sentences '<subject> <increased|decreased> by <number> % .', every choice uniform: a toy annual report."""
    g = torch.Generator().manual_seed(seed)
    words = []
    for _ in range(n):
        words += [("revenue", "income", "cash")[torch.randint(3, (1,), generator=g).item()],
                  ("increased", "decreased")[torch.randint(2, (1,), generator=g).item()],
                  "by", ("2", "5", "7", "9")[torch.randint(4, (1,), generator=g).item()], "%", "."]
    return torch.tensor([ID[w] for w in words])                       # (N,) token ids


def windows(stream, B, T, g):
    """B windows at uniformly random starts, as TokenStream.batch draws them."""
    starts = torch.randint(len(stream) - T, (B,), generator=g)
    x = torch.stack([stream[s:s + T] for s in starts])                # (B, T) the tokens
    y = torch.stack([stream[s + 1:s + T + 1] for s in starts])        # (B, T) the token after each one
    return x, y


train_text, val_text = sentences(2000, seed=1), sentences(300, seed=2)
cfg = GPTConfig(vocab_size=V, block_size=12, n_embd=32, n_head=2, n_layer=1, ff_dim=64, dropout=0.0, attention="manual")
torch.manual_seed(0)
model = QuantMindNanoGPT(cfg)
x, y = windows(train_text, 4, 12, torch.Generator().manual_seed(3))
print("window 0:", " ".join(WORDS[i] for i in x[0].tolist()))
h = model.token_embedding(x) + model.position_embedding(torch.arange(12))   # (B, T, D): what each token is + where it is
print("x", tuple(x.shape), "-> embeddings", tuple(h.shape))
for block in model.blocks:
    h = block(h)                                                      # (B, T, D): attention mixes positions, the MLP each one
h = model.ln_f(h)                                                     # (B, T, D)
logits = model.lm_head(h)                                             # (B, T, V): a score for every possible next token
print("logits", tuple(logits.shape), "  equal to model(x):", torch.allclose(logits, model(x)[0]))
loss = F.cross_entropy(logits.view(-1, V), y.view(-1))               # mean of -ln p(next token) over the B x T positions
print(f"loss {loss.item():.4f}   ln V = {math.log(V):.4f}   parameters {model.num_parameters():,}")
```

```text
window 0: % . revenue decreased by 5 % . income decreased by 2
x (4, 12) -> embeddings (4, 12, 32)
logits (4, 12, 14)   equal to model(x): True
loss 2.6373   ln V = 2.6391   parameters 9,806
```

The toy has the run's architecture at a small size: a 14-word vocabulary, windows of 12 tokens, D = 32, two
heads, one block and 9,806 parameters. Its text is a made-up annual report of 6-word sentences in which every
choice (subject, direction, number) is uniform. Window 0 starts in the middle of a sentence, as the run's
windows start at uniformly random tokens. At initialisation the loss is 2.6373, next to ln 14 = 2.6391: the
small initial weights (standard deviation 0.02) make every logit nearly 0, so the softmax is nearly uniform.
The real run checks its step-0 loss against ln 4,096 = 8.318 in the same way (Section 5). The forward pass
written out by hand gives exactly the model's logits, so the shapes of 2.2 are the ones the code uses.


### 4.2 The output layer's gradient, by hand

```python run
model.zero_grad()
logits, loss = model(x, y)
loss.backward()
p = torch.softmax(logits.detach().view(-1, V), dim=-1)               # (B*T, V) the predicted distributions
onehot = F.one_hot(y.view(-1), V).float()                             # (B*T, V) the right answers
dlogits = (p - onehot) / y.numel()                                    # dL/dlogits of the MEAN loss
hidden = h.detach().view(-1, cfg.n_embd)                              # (B*T, D) what lm_head reads
print("dL/dW  by hand = autograd:", torch.allclose(dlogits.T @ hidden, model.lm_head.weight.grad, atol=1e-7))
print("dL/db  by hand = autograd:", torch.allclose(dlogits.sum(0), model.lm_head.bias.grad, atol=1e-7))
right = y[0, 0].item()
print(f"position 0: p(right token) = {p[0, right]:.4f}; its logit's gradient x B*T = {dlogits[0, right] * y.numel():+.4f}"
      f" = p - 1; a wrong token's = {dlogits[0, (right + 1) % V] * y.numel():+.4f} = its p")
```

```text
dL/dW  by hand = autograd: True
dL/db  by hand = autograd: True
position 0: p(right token) = 0.0656; its logit's gradient x B*T = -0.9344 = p - 1; a wrong token's = +0.0713 = its p
```

autograd computes exactly the formula of 2.3. At initialisation the right token has p = 0.0656, near
1/14 = 0.0714. Its logit's gradient is p − 1 = −0.9344, so the step raises it; a wrong token's gradient is its
own p, so the step lowers it a little. The gradient is divided by B × T = 48 because the loss is a mean. The
printout multiplies that back.


### 4.3 One update, as the driver makes it

```python run
from research.llm_lab.training.train_gpt import TrainConfig, make_optimizer, training_step

optimizer = make_optimizer(model, TrainConfig(learning_rate=3e-3, weight_decay=0.1))
before = {name: p.detach().clone() for name, p in model.named_parameters()}
loss_before, grad_norm, _ = training_step(model, optimizer, x, y, lr=3e-3, grad_clip=1.0)
with torch.no_grad():
    loss_after = model(x, y)[1].item()
changed = sum(not torch.equal(before[name], p) for name, p in model.named_parameters())
print(f"loss on this batch {loss_before:.4f} -> {loss_after:.4f}   gradient norm before clipping {grad_norm:.3f}")
print(f"{changed} of {len(before)} parameter tensors changed")
```

```text
loss on this batch 2.6373 -> 2.4479   gradient norm before clipping 2.095
22 of 22 parameter tensors changed
```

One update lowers the loss of this batch from 2.6373 to 2.4479. Before clipping, the gradient's length was
2.095, so `training_step` scaled it down by 1 / 2.095. Large gradients at the start are normal, and the
reason the real run's warm-up starts at η = 10⁻⁵. Every parameter tensor changed, including the embedding rows
of tokens that were not in the batch. The next block shows why.


### 4.4 Which embedding rows the update moved

```python run
E0, E1 = before["token_embedding.weight"], model.token_embedding.weight.detach()   # (V, D) before and after
shrunk = E0 * (1 - 3e-3 * 0.1)                                        # what decoupled weight decay alone gives
present = sorted(set(x.flatten().tolist()))
stepped = [WORDS[i] for i in range(V) if not torch.equal(E1[i], shrunk[i])]
only_decayed = [WORDS[i] for i in range(V) if torch.equal(E1[i], shrunk[i])]
print("tokens in the batch:      ", [WORDS[i] for i in present])
print("rows with a gradient step:", stepped)
print("rows only shrunk by decay:", only_decayed)
```

```text
tokens in the batch:       ['revenue', 'income', 'cash', 'increased', 'decreased', 'by', '2', '5', '7', '9', '%', '.']
rows with a gradient step: ['revenue', 'income', 'cash', 'increased', 'decreased', 'by', '2', '5', '7', '9', '%', '.']
rows only shrunk by decay: ['<eot>', 'data']
```

Only the rows of the 12 tokens in the batch got a gradient step. "<eot>" never occurs in the toy text, and
"data" occurs only in the fine-tuning examples of 4.11, so their rows were only multiplied by
1 − ηλ = 0.9997. Their Adam averages m and v are still 0, so the Adam part of their update is
0 / (0 + ε) = 0. The output layer behaves differently: every softmax pushes the logits of absent tokens down,
so the rows of `lm_head` for "<eot>" and "data" do get gradients. The real run has the same situation at
scale. Some of the 4,096 token ids never occur in its training windows, so their input rows should end at
exactly the decay product of 4.7 times their initial values. Section 5 checks that on the trained
checkpoint.


### 4.5 Attention learns where to look

```python run
def copy_batch(B, g):
    """[0, a, b, c, d, 0, a, b, c, d]: the second half repeats the first, which is random."""
    content = torch.randint(1, 9, (B, 4), generator=g)                # (B, 4)
    marker = torch.zeros(B, 1, dtype=torch.long)
    seq = torch.cat([marker, content, marker, content], dim=1)        # (B, 10)
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()          # x, y: (B, 9)


torch.manual_seed(0)
copier = QuantMindNanoGPT(GPTConfig(vocab_size=9, block_size=9, n_embd=32, n_head=1, n_layer=1, ff_dim=64,
                                    dropout=0.0, attention="manual"))
copy_opt = make_optimizer(copier, TrainConfig(learning_rate=3e-3, weight_decay=0.1))
cx, cy = copy_batch(256, torch.Generator().manual_seed(2))            # a fixed batch to look at
g_copy = torch.Generator().manual_seed(1)


def look(tag):
    copier.eval()
    with torch.no_grad():
        nll = F.cross_entropy(copier(cx)[0].transpose(1, 2), cy, reduction="none")   # (B, T)
        weights = copier.blocks[0].attn.heads[0].last_weights                      # (B, T, T), rows sum to 1
    copier.train()
    row = weights[:, 7].mean(0)                                       # where position 7 looks, averaged over the batch
    print(f"{tag:>9}: loss on the copied half {nll[:, 5:].mean():.3f}, on the random half {nll[:, :4].mean():.3f};"
          f" position 7 looks at", " ".join(f"{w:.2f}" for w in row.tolist()))


look("untrained")
for step in range(1, 401):
    training_step(copier, copy_opt, *copy_batch(32, g_copy), lr=3e-3, grad_clip=1.0)
    if step in (100, 400):
        look(f"{step} steps")
print(f"ln 8 = {math.log(8):.3f}: the best possible loss on a random token")
```

```text
untrained: loss on the copied half 2.207, on the random half 2.212; position 7 looks at 0.13 0.12 0.13 0.12 0.13 0.13 0.12 0.12 0.00
100 steps: loss on the copied half 0.055, on the random half 2.085; position 7 looks at 0.00 0.00 0.03 0.96 0.00 0.00 0.00 0.00 0.00
400 steps: loss on the copied half 0.005, on the random half 2.092; position 7 looks at 0.00 0.00 0.01 0.98 0.00 0.00 0.00 0.00 0.00
ln 8 = 2.079: the best possible loss on a random token
```

Position 7 holds the second copy of b and must predict c. The only place c can be read is position 3, four
tokens back. Untrained, position 7 spreads its attention evenly over positions 0 to 7 (1/8 each), and it
gives 0 to position 8, which the causal mask hides. After 100 updates, 96% of its attention is on position 3,
and the loss on the copied half has fallen from 2.207 to 0.055. The random half stays near ln 8 = 2.079,
because nothing can predict a random token. Nobody wrote "look four back". The gradient of 2.4 found it,
because attending to position 3 was what lowered the loss. The heads of the real model learn the same way.
What lowers the loss in filings is more varied: the previous token, the start of the sentence, a number
written earlier, the company's name.


### 4.6 AdamW, by hand

```python run
def adamw_by_hand(p, grads, lr=1e-3, betas=(0.9, 0.99), eps=1e-8, wd=0.1):
    m = v = torch.zeros_like(p)
    for t, g in enumerate(grads, 1):
        p = p * (1 - lr * wd)                                         # decoupled weight decay: a shrink, not a gradient
        m = betas[0] * m + (1 - betas[0]) * g                         # running mean of the gradient
        v = betas[1] * v + (1 - betas[1]) * g * g                     # running mean of its square
        m_hat, v_hat = m / (1 - betas[0] ** t), v / (1 - betas[1] ** t)   # undo the pull toward 0 of the first steps
        p = p - lr * m_hat / (v_hat.sqrt() + eps)
    return p


start = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
grads = [torch.tensor(g, dtype=torch.float64) for g in ([0.5, 0.1, -3.0], [0.4, -0.2, -2.0], [0.3, 0.3, -1.0])]
w = start.clone().requires_grad_()
torch_adamw = torch.optim.AdamW([w], lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
for g in grads:
    w.grad = g.clone()
    torch_adamw.step()
print("by hand = torch.optim.AdamW:", torch.allclose(adamw_by_hand(start, grads), w.detach(), rtol=0, atol=1e-15))
print("after 3 steps:", [round(v, 6) for v in w.detach().tolist()])
for g in (5e-4, 0.5, 500.0):
    first = adamw_by_hand(torch.zeros(1, dtype=torch.float64), [torch.tensor([g], dtype=torch.float64)], wd=0.0)
    print(f"gradient {g:>6g}: first update {first.item():+.6f}")
```

```text
by hand = torch.optim.AdamW: True
after 3 steps: [0.996748, -2.000377, 0.502717]
gradient 0.0005: first update -0.001000
gradient    0.5: first update -0.001000
gradient    500: first update -0.001000
```

After three updates, the update written out by hand equals PyTorch's to 10⁻¹⁵ in float64. The last three
lines show Adam's scale invariance: gradients of 0.0005, 0.5 and 500 all give a first step of 0.001 = η.
Plain gradient descent would have moved them by 5 × 10⁻⁷, 5 × 10⁻⁴ and 0.5.


### 4.7 The learning rate of our run

```python run
from research.llm_lab.training import pretrain as pt
from research.llm_lab.training.train_gpt import lr_at

model_cfg, run_cfg = pt.load_config(pt.lab_path("configs/pretrain_nano_2048.json"))
schedule = pt.train_config(run_cfg)
for step in (0, 1, 49, 99, 100, 1000, 1727, 2500, 3354):          # the updates are numbered 0 .. 3,354
    print(f"update {step:>5,}: lr {lr_at(step, schedule):.6f}")
total = sum(lr_at(s, schedule) for s in range(run_cfg.steps))
kept = math.prod(1 - lr_at(s, schedule) * run_cfg.weight_decay for s in range(run_cfg.steps))
print(f"sum of the {run_cfg.steps:,} learning rates {total:.4f}; a weight that never gets a gradient ends at {kept:.4f} x its start"
      f" (exp(-0.1 x sum) = {math.exp(-run_cfg.weight_decay * total):.4f})")
```

```text
update     0: lr 0.000010
update     1: lr 0.000020
update    49: lr 0.000500
update    99: lr 0.001000
update   100: lr 0.001000
update 1,000: lr 0.000841
update 1,727: lr 0.000550
update 2,500: lr 0.000245
update 3,354: lr 0.000100
sum of the 3,355 learning rates 1.8412; a weight that never gets a gradient ends at 0.8318 x its start (exp(-0.1 x sum) = 0.8318)
```

The configuration file of our run gives η = 10⁻⁵ at update 0 and 10⁻³ at update 99. Halfway through the
cosine (update 1,727) η is 0.00055, and at the last update, 3,354, it is 10⁻⁴. A weight that never gets a
gradient is multiplied 3,355 times by (1 − 0.1 η(s)). The product is 0.8318, the same as
exp(−0.1 × 1.8412) to four places, because each factor is close to 1. That is a prediction about the trained
weights, checked in Section 5.


### 4.8 Learning the patterns of the text

```python run
def train_toy(net, text, steps, lr, seed, every):
    """The driver's loop in miniature: warm-up then cosine (lr_at), AdamW, clipping at 1, losses at fixed steps."""
    sched = TrainConfig(steps=steps, learning_rate=lr, min_lr=lr / 10, warmup_steps=steps // 15, weight_decay=0.1)
    opt = make_optimizer(net, sched)
    g = torch.Generator().manual_seed(seed)
    rows = []
    for step in range(steps + 1):
        if step % every == 0:
            rows.append((step, estimate(net, text), estimate(net, val_text)))
        if step < steps:
            training_step(net, opt, *windows(text, 16, 12, g), lr=lr_at(step, sched), grad_clip=1.0)
    return rows


@torch.no_grad()
def estimate(net, text, batches=8):
    """Mean loss over the same 8 x 32 windows every time (a separate generator, as dev_loss uses)."""
    net.eval()
    g = torch.Generator().manual_seed(9)
    mean = sum(net(*windows(text, 32, 12, g))[1].item() for _ in range(batches)) / batches
    net.train()
    return mean


entropy = (math.log(3) + math.log(2) + math.log(4)) / 6               # nats per token of the toy text
torch.manual_seed(0)
lm = QuantMindNanoGPT(cfg)
for step, tr, va in train_toy(lm, train_text, steps=300, lr=3e-3, seed=3, every=50):
    print(f"step {step:3}: train {tr:.4f}  val {va:.4f}")
print(f"ln V = {math.log(V):.4f}; the text's own entropy {entropy:.4f}: no model can do better on new text")


@torch.no_grad()
def next_word(net, words, top=4):
    ids = torch.tensor([[ID[w] for w in words.split()]])              # (1, T)
    p = torch.softmax(net.eval()(ids)[0][0, -1], dim=-1)              # (V,) after the last word
    net.train()
    best = torch.topk(p, top)
    return "  ".join(f"{WORDS[i]} {v:.2f}" for v, i in zip(best.values.tolist(), best.indices.tolist()))


for context in ("cash", "income increased", ". revenue decreased by", "by 7"):
    print(f"after '{context}': {next_word(lm, context)}")
```

```text
step   0: train 2.6436  val 2.6392
step  50: train 0.6121  val 0.6095
step 100: train 0.5485  val 0.5509
step 150: train 0.5423  val 0.5434
step 200: train 0.5375  val 0.5367
step 250: train 0.5375  val 0.5341
step 300: train 0.5357  val 0.5363
ln V = 2.6391; the text's own entropy 0.5297: no model can do better on new text
after 'cash': decreased 0.52  increased 0.47  % 0.00  <eot> 0.00
after 'income increased': by 1.00  % 0.00  . 0.00  income 0.00
after '. revenue decreased by': 9 0.26  2 0.25  5 0.24  7 0.24
after 'by 7': % 1.00  by 0.00  . 0.00  increased 0.00
```

The loss falls from 2.6436 to within 0.005 of the toy text's entropy, 0.5297, by step 250, and train and val
stay together: there is far more text (12,000 tokens) than the model can memorise. The next-word
probabilities show what was learned. After "cash", "decreased" gets 0.52 and "increased" 0.47 (the text has
0.5 each). After "income increased" comes "by" with probability 1, after "by" each number gets about 0.25,
and after a number comes "%". That is all the text contains: its grammar, its fixed phrases and the
frequencies of its choices. The model did not learn whose revenue rose, because the text never says. The
real corpus has the same kinds of pattern in far greater number: "fiscal" is followed by "year" or a year, a
sentence that opens with "Net income" tends to go on with "increased", "decreased" or "was", and a dollar
sign is followed by digits.


### 4.9 Why the validation loss decides

```python run
torch.manual_seed(0)
big = QuantMindNanoGPT(GPTConfig(vocab_size=V, block_size=12, n_embd=64, n_head=2, n_layer=2, ff_dim=128,
                                 dropout=0.0, attention="manual"))
few = sentences(20, seed=5)                                           # 120 tokens: small enough to memorise
print(f"{big.num_parameters():,} parameters, {len(few)} training tokens")
rows = train_toy(big, few, steps=400, lr=3e-3, seed=3, every=50)
for step, tr, va in rows:
    print(f"step {step:3}: train {tr:.4f}  val {va:.4f}")
best_step = min(rows, key=lambda r: r[2])[0]
print(f"lowest val at step {best_step}: the checkpoint best.pt would hold. Train below {entropy:.4f} is memorisation.")
```

```text
69,262 parameters, 120 training tokens
step   0: train 2.6340  val 2.6312
step  50: train 0.5201  val 0.5798
step 100: train 0.4751  val 0.5763
step 150: train 0.3908  val 0.6474
step 200: train 0.3197  val 0.8053
step 250: train 0.2807  val 0.9081
step 300: train 0.2543  val 1.0233
step 350: train 0.2412  val 1.0926
step 400: train 0.2279  val 1.1222
lowest val at step 100: the checkpoint best.pt would hold. Train below 0.5297 is memorisation.
```

A model of 69,262 parameters with only 120 tokens to learn from keeps lowering its training loss. It is
below the text's entropy, 0.5297, by step 50 and reaches 0.2279 by step 400: the model has learned which
number follows which in these 20 particular sentences. Val, fresh sentences from the same grammar, is lowest
at step 100 and then rises to 1.1222. The memorised details are wrong for new text, and a confident wrong
guess costs more than a uniform one. The driver's rule, to keep `best.pt` at the lowest dev loss, would keep
step 100. Our real run has far more text per parameter: 27.5 million training tokens for 2.1 million
parameters, read about once. So this toy is a warning, not a forecast. The dev curve in Section 5 is what
tells.


### 4.10 A fluent number is not a fact

```python run
@torch.no_grad()
def complete(net, words, n, seed):
    g = torch.Generator().manual_seed(seed)
    ids = [ID[w] for w in words.split()]
    net.eval()
    for _ in range(n):
        p = torch.softmax(net(torch.tensor([ids[-12:]]))[0][0, -1], dim=-1)   # (V,)
        ids.append(torch.multinomial(p, 1, generator=g).item())
    net.train()
    return " ".join(WORDS[i] for i in ids)


for seed in range(4):
    print(complete(lm, ". revenue increased by", 3, seed))
print("after '. revenue increased by':", next_word(lm, ". revenue increased by"))
print("after '. cash decreased by':   ", next_word(lm, ". cash decreased by"))
```

```text
. revenue increased by 7 % .
. revenue increased by 9 % .
. revenue increased by 9 % .
. revenue increased by 9 % .
after '. revenue increased by': 9 0.26  2 0.25  5 0.24  7 0.24
after '. cash decreased by':    9 0.26  2 0.25  5 0.24  7 0.24
```

Four samples give four fluent sentences, with increases of 7, 9, 9 and 9 per cent. Three of them say 9 by
chance: each draw gives 9 with probability 0.26. The distributions after "revenue increased by" and after
"cash decreased by" are the same, because the toy text never links a subject to its number, so the model
cannot either. None of the four is a fact. Each number is a draw from the frequencies of the training text.
When the real model writes "net sales increased by 12%", it is the same kind of draw from a richer
distribution: the figure can be plausible for the industry and the decade and still have no connection to
the company in the prompt.


### 4.11 What supervised fine-tuning changes

```python run
NUMBERS = torch.tensor([ID[k] for k in ("2", "5", "7", "9")])


def sft_batch(B, g):
    """Prompt 'data <n> <subject> <verb> by', answer '<n> % .': the right number is IN the prompt."""
    n = NUMBERS[torch.randint(4, (B,), generator=g)]
    subject = torch.tensor([ID["revenue"], ID["income"], ID["cash"]])[torch.randint(3, (B,), generator=g)]
    verb = torch.tensor([ID["increased"], ID["decreased"]])[torch.randint(2, (B,), generator=g)]
    fill = lambda w: torch.full((B,), ID[w])
    seq = torch.stack([fill("data"), n, subject, verb, fill("by"), n, fill("%"), fill(".")], dim=1)   # (B, 8)
    x, y = seq[:, :-1].contiguous(), seq[:, 1:].clone()               # (B, 7) each
    y[:, :4] = -100                                                   # ignore_index: no loss on the prompt's own tokens
    return x, y


sx, sy = sft_batch(256, torch.Generator().manual_seed(7))
logits, masked = lm(sx, sy)
answer_nll = F.cross_entropy(logits[:, 4:].reshape(-1, V), sy[:, 4:].reshape(-1))
print(f"masked loss {masked.item():.4f} = mean over the 3 answer tokens only {answer_nll.item():.4f}")


@torch.no_grad()
def uses_the_data(net, tag):
    p = torch.softmax(net.eval()(sx)[0][:, 4], dim=-1)                # (B, V) after '... by'
    net.train()
    print(f"{tag:>15}: p(the number given in the prompt) {p.gather(1, sy[:, 4:5]).mean():.3f};"
          f" val loss on raw text {estimate(net, val_text):.4f}")


uses_the_data(lm, "before SFT")
sft_opt = make_optimizer(lm, TrainConfig(learning_rate=1e-3, weight_decay=0.1))
g_sft = torch.Generator().manual_seed(8)
for step in range(1, 201):
    training_step(lm, sft_opt, *sft_batch(32, g_sft), lr=1e-3, grad_clip=1.0)
    if step in (50, 200):
        uses_the_data(lm, f"{step} SFT steps")
```

```text
masked loss 0.4670 = mean over the 3 answer tokens only 0.4670
     before SFT: p(the number given in the prompt) 0.249; val loss on raw text 0.5363
   50 SFT steps: p(the number given in the prompt) 0.549; val loss on raw text 0.5612
  200 SFT steps: p(the number given in the prompt) 0.976; val loss on raw text 0.7417
```

The masked loss is the mean over the three answer tokens only. Most of it is the number's
ln 4 / 3 ≈ 0.46, because "%" and "." are nearly certain after it. Before fine-tuning, the pretrained model
gives the number written in the prompt a probability of 0.249, about 1/4: it ignores the data and writes a
frequent number. After 200 SFT updates it gives 0.976. Information moves between positions only through
attention, so what changed is where the answer position looks, as in 4.5. The cost shows on raw text, where
the loss rose from 0.5363 to 0.7417: fine-tuning specialised the model. The same will hold in Phase 5.
Fine-tuning on grounded question-and-answer pairs can teach the model to use the figures it is given, and to
say when a figure is missing. It cannot make the figures stored in its weights reliable, and its cost on raw
text has to be measured, not assumed.

---

## 5. What happened in our run

Section 4 measured each mechanism on a toy. This section measures the same things in the real run: 2,106,624
parameters, 3,355 updates of 8,192 tokens, 12.8 minutes on the Apple GPU (Phase 4B, 2026-12-26). The numbers
come from the run's report and the evaluation after it (`training/pretrain.py --report`,
`eval/pretrain_eval.py`). [PHASE_4B_RESULTS.md](../evaluation/PHASE_4B_RESULTS.md) has every table in full,
with intervals. Each chart below is drawn from the same files by `eval/pretrain_eval.py --only figures`, and
each has its numbers in a table under it.

### 5.1 The loss

![Training and dev loss in nats per token against tokens processed, both falling from ln 4,096](figures/phase_4b_loss.svg)

| Update | Tokens processed | Training loss (mean of 25 updates) | Dev loss | Dev perplexity |
|---:|---:|---:|---:|---:|
| 0 | 0 | 8.3504 (the first update alone) | 8.3488 | 4,225.3 |
| 250 | 2.0 M | 4.9501 | 5.0035 | 148.9 |
| 500 | 4.1 M | 4.5008 | 4.5940 | 98.9 |
| 1,000 | 8.2 M | 4.1944 | 4.3164 | 74.9 |
| 1,500 | 12.3 M | 4.0325 | 4.1258 | 61.9 |
| 2,000 | 16.4 M | 3.8672 | 3.9763 | 53.3 |
| 2,500 | 20.5 M | 3.8243 | 3.8735 | 48.1 |
| 3,000 | 24.6 M | 3.6686 | 3.8118 | 45.2 |
| 3,355 | 27.5 M | 3.5790 | 3.7813 | 43.9 |

The first loss, 8.3504, is ln 4,096 = 8.3178 plus a little. It is block 4.1's check at full size: random
weights give every token about the same probability. The first 250 updates removed 40% of the loss, and the
remaining 3,105 removed less than a quarter of what was left. Block 4.8's toy fell steeply and then slowly
too, but it reached its text's entropy. Filings hold far more than the toy's grammar, and this loss was
still falling at the end. A perplexity of 43.9 means that on companies it never saw, the model is on average
as unsure as a fair choice among 44 of the 4,096 tokens.

The n-gram fitted to the same 120 MB puts this in scale. On the same dev text, the GPT's 3.757 nats per
token is worse than a model of the previous two tokens (order 3: 3.233) and better than a model of the
previous one (order 2: 4.177). The order-8 model reaches 2.737.

Training loss stayed below dev by 0.05 to 0.14 nats, and by 0.20 at the last evaluation. Dev fell at all 14
evaluations after update 0, so the lowest dev loss is the last one, and `best.pt` holds the same weights as
the final state. Block 4.9 showed the opposite case, a model that memorises. Section 5.8 checks that this one
did not.

### 5.2 The learning rate

![The learning rate on a log scale: linear warm-up to 0.001 over 100 updates, then cosine decay to 0.0001](figures/phase_4b_lr.svg)

| Update | 0 | 1 | 49 | 99 | 500 | 1,000 | 1,727 | 2,000 | 2,500 | 3,000 | 3,354 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Rate | 1.0e-5 | 2.0e-5 | 5.0e-4 | 1.0e-3 | 9.67e-4 | 8.41e-4 | 5.50e-4 | 4.33e-4 | 2.45e-4 | 1.26e-4 | 1.00e-4 |

The driver used `lr_at` of section 2.7 at every update, to the printed digit. Block 4.7 computed the same
rates on the CPU, and their sum, 1.8412. The decay that every weight matrix felt depends only on this curve:
Π(1 − η_s λ) = 0.83183 over the 3,355 updates. Section 5.6 finds that number in the trained weights.

### 5.3 Gradients and clipping

![Gradient norm before clipping, mean of 25 updates: high in warm-up, lowest around update 500, rising above the clip level of 1.0 late in the run](figures/phase_4b_grad_norm.svg)

| Updates | Median norm before clipping | Updates clipped |
|---|---:|---:|
| 0 to 99 (warm-up) | 0.871 | 13 of 100 |
| 100 to 1,217 | 0.640 | 2 of 1,118 |
| 1,218 to 2,335 | 0.851 | 85 of 1,118 |
| 2,336 to 3,354 | 1.063 | 790 of 1,019 |

In warm-up the gradients of random weights are large and agree with each other (section 2.6), which is why
the rate starts at 10⁻⁵. Then the norm fell, and from about update 500 it rose steadily. From update 2,382
on, more than half of every 100 updates were clipped (section 2.5): their gradient was scaled down to length
1.0 before AdamW saw it. The largest norm, 1.873, was 2.2 times the median, far from any explosion, and the
loss kept falling. Clipping this frequent changes AdamW's steps less than it seems. AdamW divides each step
by the root of a running average of squared gradients (β₂ = 0.99, roughly the last 100 updates). When most
gradients in that window are scaled down alike, numerator and denominator shrink together, and the step
hardly changes. What clipping still does is weigh a long gradient less than its neighbours. The run did not
measure how much that mattered. Why the norm rose is not settled either. Weight decay shrinking weights ahead of LayerNorm is one explanation
offered in the literature, and this run did not test it.

### 5.4 Speed

![Tokens per second against minutes of training: about 37,000 for 7 minutes, then falling to about 33,000 as the laptop heats; the Phase 4A sustained test for comparison](figures/phase_4b_throughput.svg)

| Updates | 0–249 | 250–2,499 | 2,500–2,749 | 2,750–2,999 | 3,000–3,249 | 3,250–3,354 |
|---|---:|---:|---:|---:|---:|---:|
| Tokens per second (median of the block) | 36,490 | 37,085 to 37,699 | 35,364 | 34,069 | 33,396 | 33,287 |

One update took 0.2207 s at the median: 37,118 tokens per second. The Mac's thermal state went from nominal
to fair 7 minutes in, and the last block ran 11% slower. This laptop has no fan, so a long run gets slower
as it heats. Phase 4A's sustained test (orange in the chart) lost 15% the same way. The memory was never a
concern: 869 MiB at the peak of an update, against a cap of 6,062 MiB.

### 5.5 The answer: validation on unseen companies

![Bits per byte on the validation text at every kept checkpoint, falling from 2.76 to 1.25, above the dashed n-gram line at 0.940](figures/phase_4b_val_bpb.svg)

| Update | 0 | 250 | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 | 3,355 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Val bits per byte | 2.7646 | 1.6452 | 1.5219 | 1.4303 | 1.3657 | 1.3179 | 1.2797 | 1.2568 | 1.2474 |

The run asked whether this GPT predicts the filings of companies it never saw better than the n-gram fitted
to the same 120 MB. It does not: 1.247 bits per byte against 0.940, a paired difference of +0.3070
[+0.2825, +0.3327]. It is also behind the Phase 3 nano, which had a 64-token window and made 24,000 updates
(1.001).

The curve explains part of it: it is still falling at the last checkpoint. The Phase 3 nano gives the rest.
After 1,000, 2,000 and 3,000 updates, the two models had about the same dev score, although each update here
carried four times as many tokens. More tokens per update bought little, so the run was short of updates.
The n-gram's lead is largest where the validation text repeats the training text, which it stores (+0.590 on
chunks that are half or more repeated text, +0.204 on new text).

### 5.6 What the embeddings learned

Block 4.4 showed that an update moves only the embedding rows of tokens in its batch, and that weight decay
shrinks every row. In the run, 108 of the 4,096 rows were never read as an input. The pieces are explained
in the results, section 4.7: 31 control characters, the delete character, 57 lone bytes, 18 BPE pieces that
never stand alone, and one token met once outside every window. Those rows received no gradient in 3,355
updates, so Adam's step for them was always zero, and only decay acted:

| | Value |
|---|---|
| Predicted factor, Π(1 − η_s λ) over the schedule | 0.83183 |
| Measured: each never-read row, final ÷ initial | 0.831829 to 0.83183 |
| Largest difference from the prediction | 6 × 10⁻⁶ of the row (float32 rounding) |

The other 3,988 rows moved far. Their median change is 2.3 times their initial length, and the median cosine
with their starting direction is 0.29. Where they moved shows what was learned:

| Token | Its nearest tokens after training (cosine) |
|---|---|
| " increased" | " decreased" 0.834, " reduced" 0.732, " increasing" 0.631 |
| " million" | " billion" 0.768, "000" 0.575 |
| " customers" | " clients" 0.775, " suppliers" 0.698, " partners" 0.690 |
| " revenue" | " revenues" 0.690, " expense" 0.617, "Revenue" 0.556 |
| " fiscal" | " calendar" 0.689, "iscal" 0.582, " Fiscal" 0.541 |

Before training, every token's nearest neighbours were unrelated fragments at a cosine of about 0.3. A row
moves with the gradients of the contexts its token appears in, so tokens used in the same places end up
pointing the same way. That is why " increased" and " decreased" are each other's nearest neighbours. They
follow the same words and precede the same numbers. The embedding puts them together, so which of the two is
right has to come from the rest of the sentence. Block 4.10's toy gave the same distribution of numbers after
"increased by" as after "decreased by", for the same reason.

### 5.7 What attention learned

Block 4.5 trained one head on a copying task, and its weight moved from uniform to 0.96 on the right position.
The real run's heads, measured on 4 windows of 2,048 validation tokens (layers and heads numbered from 0):

| | Mean distance looked back (tokens) | Weight within 16 tokens | Weight 256 or more back | Entropy (bits) |
|---|---|---|---|---|
| Untrained, every head | 512 | 4.5% | 61.6% | 9.56 |
| Trained, layer 0 | 72.5 to 94.6 | 22% to 24% | 4.0% to 8.0% | 6.2 to 6.6 |
| Trained, layer 1 | 64.2 to 78.3 | 21% to 27% | 2.5% to 4.5% | 5.2 to 6.1 |
| Trained, layer 2 | 21.0 to 48.6 | 31% to 55% | 0.03% to 0.9% | 4.1 to 5.8 |
| Trained, layer 3 | 43.9 to 107.2 | 18% to 39% | 0.8% to 10.2% | 4.6 to 7.2 |

An untrained head gives every earlier position the same weight. Query t then spreads 1/(t + 1) over t + 1
positions: the mean distance is t/2, about 512 averaged over the window, and the entropy is log₂(t + 1),
about 9.56 bits. Training made every head local, layer 2 most of all: its head 3 keeps 55% of its weight
within 16 tokens. No head became as sharp as the toy's. At most 4.8% of any head's weight is on the previous
token. The copy task had one right position to find. Next-token prediction in filings rewards a soft average
over the recent words.

### 5.8 Context, and copying

The same weights, scoring the validation text with shorter windows:

| Window | 64 | 256 | 1,024 | 2,048 (trained) |
|---|---:|---:|---:|---:|
| Bits per byte | 1.2539 | 1.2421 | 1.2425 | 1.2474 |

Context up to about 256 tokens helps. More does not: the full window is 0.005 worse than a 256-token window,
paired on the same tokens with an interval that excludes zero. The attention table says the same, from the
inside. Training with a 2,048-token window does not by itself teach a model to use 2,048 tokens.

The model does not copy its training text. In 32 free samples, none of the 12,090 windows of 50 bytes occurs
in the 120 MB it read, while 15.9% of real unseen filings do. And training chunks it predicted in full are
recalled no better than chunks it never reached (3.6% against 4.5% of tokens). Block 4.9's model memorised
120 tokens. This one is far from its data: 2.1 M parameters for 27.5 M tokens, read about once.

### 5.9 What it writes, and why it still hallucinates

Two completions from the playground (seed 0, temperature 0.8, top-k 40). **Both are unverified model
generations. The numbers in them were generated, not looked up, and are not facts.**

- "Net income decreased because" → "of $6.1 million in 2014% in 2016 was primarily due to $5.0 million and
  $35.4 million for the year ended December 31, 2015, $38.8 million, respectively. …"
- "Operating cash flow for the fiscal year" → "ended December 31, 2016, respectively.↵Segment↵In
  accordance with GAAP, the Company’s and other accounting pronouncements, …" (↵ marks a line break)

The phrases are the corpus's own ("was primarily due to", "for the year ended December 31"), and the numbers
have the shapes of its numbers. After "The company's total revenue increased", the model gives " $" 24.2%,
" to" 4.6%, " sales" 3.8% and " by" 2.8%. A dollar figure comes next because one usually does in filings.
Which figure comes is drawn from the same habits, with no lookup and no tie to a company or a year. This is
section 2.10 at full size, and why the playground labels every generated number.

The benchmark shows the other half. Given a whole scenario (a question, the table rows and the answer format;
409 to 1,138 tokens, nothing cut), the model's most probable next token is end-of-text in all 28 scenarios,
with p = 0.45 to 0.62. To a model of 10-K text, a block of instructions followed by a blank line looks like the
end of a document. It answers nothing, so the benchmark scores 0 of 28. Its multiple-choice rate, 11 of 28, is
compatible with guessing.

That is the job of supervised fine-tuning (section 2.11 and block 4.11). The loss stays the same, but it is
counted on answers written after prompts like these. The model then learns that an answer line follows the
answer format, and, in block 4.11's toy, to copy the figure given in the prompt (p from 0.249 to 0.976 in 200
steps) instead of writing a frequent one. SFT does not make the figures stored in the weights reliable. A
grounded answer has to come from the data in the prompt.

### 5.10 What to try next

The run's clearest lesson is that it was short of updates, not of tokens. The next experiment changes only
that. It trains the same model on the same 27.5 M tokens with one sequence per update instead of four, so
13,420 updates instead of 3,355, in about 14 minutes. If the validation score moves clearly toward the Phase 3
nano's, the number of updates was the limit. The results document (section 8) gives the plan and what each
outcome would mean. Like this run, it waits for the owner's approval.

---

## 6. Limitations

- **The toys are grammars.** The models of Section 4 learn text with a handful of fixed patterns, small enough
  to check by hand. Filings have long-range structure (a figure in a table repeated in the text, a defined
  term reused fifty pages later) that no toy here has. The toys show the mechanisms, not the sizes of their
  effects.
- **One run, one seed.** Section 5 has no estimate of how much a second seed would change the curves. A
  difference between `best.pt` and the final checkpoint that is smaller than the dev noise means nothing.
- **About one pass by count, over 120 MB.** The run processed as many tokens as its training text holds, but
  its windows are drawn at random, with replacement. So 36.7% of the positions were never a target, and the
  other 249.6 MB of the 369.6 MB corpus were not read at all.
- **Dev is checked every 250 updates.** `best.pt` is the best of 15 evaluations, not the best of all 3,355
  states, and each evaluation reads 65,536 tokens.
- **Attention averages hide detail.** The head profiles of Section 5 are means over 4 windows of val. A head
  whose average looks diffuse can still be sharp on particular tokens, such as numbers or names.
- **Bits per byte depend on what counts as a byte.** End-of-text tokens carry a loss but no bytes, in every
  model alike. Only bits per byte compare across tokenizers; nats per token do not.
- **The SFT example teaches one behaviour,** copying a number from the prompt, and its forgetting is measured
  on the toy's own text. Phase 5 has to measure both on real data.

---

## 7. Common mistakes

| Mistake | What goes wrong | What the code does |
|---|---|---|
| Comparing nats per token across tokenizers | A tokenizer with longer tokens has a higher loss per token on the same text | report bits per byte (`dev_loss`, `corpus_eval`) |
| Scoring dev on new random windows each time | Two scores differ by the windows as well as by the model | one generator seeded with `eval_seed` for every evaluation |
| Logging the gradient norm after clipping | It reads 1.0 whenever clipping acts, so nothing can be learned from it | `clip_grad_norm_` returns the length before clipping, and that is what is logged |
| Weight decay on biases and LayerNorm gains | Pulls the gains toward 0, against the normalisation | `make_optimizer` decays the 2-D parameters only |
| L2 in the loss with Adam | The penalty is divided by √v̂, so it is uneven across parameters | AdamW's decoupled decay |
| Adam at full rate from update 0 | Early steps from unreliable m̂ / √v̂, large and in agreement, can diverge | warm-up from 10⁻⁵ over 100 updates |
| Calling one pass by count an epoch | Random windows with replacement cover about 63% of positions | `training/coverage.py` replays the sampler and counts |
| Choosing a checkpoint on val, then reporting val | The choice uses val's noise; the score is optimistic | choose on dev, report on val |
| Slicing targets without `.contiguous()` | `view` in the model's loss raises an error on a non-contiguous tensor (4.5) | `TokenStream.batch` returns contiguous windows |
| SFT without masking the prompt | The model is also trained to write prompts | targets −100 on prompt positions (4.11) |
| Reading a generated number as a fact | It is a draw from the training text's frequencies (4.10) | the playground labels every generated figure as unverified |

---

## 8. Interview questions

1. **A new language model starts training at a loss of 12.4 with V = 4,096. What do you check?** ln 4,096 =
   8.318, so the initial logits are far from uniform. Check the initialisation scale (std 0.02 here), the
   output bias, and whether the loss is a sum where a mean was meant.
2. **Derive the gradient of softmax cross-entropy with respect to the logits.** ∂L/∂z[v] = p(v) − 1[v = y],
   divided by the number of positions in the mean. The right logit rises by 1 − p(y), and each other logit
   falls by its own p.
3. **Which rows of the token embedding does one update change?** Its gradient changes only the rows of
   tokens in the batch. AdamW's decoupled decay shrinks every row by 1 − ηλ, so a token never read ends at
   the product of those factors: 0.8318 of its start in our run's schedule.
4. **Why is Adam's first step exactly η long, whatever the gradient's size?** After bias correction,
   m̂ = g and v̂ = g², so m̂ / √v̂ = g / |g|, a step of η in the direction against the gradient.
5. **L2 regularisation and weight decay are the same for SGD. Why not for Adam?** For Adam, an L2 term goes
   through the division by √v̂, so parameters with large gradients are barely regularised. Decoupled decay
   shrinks every decayed weight by the same factor.
6. **Why warm up, and why decay the rate at the end?** Early Adam statistics come from a few gradients, and
   the random weights' gradients are large and agree, so full-size steps overshoot. At the end, a smaller
   step has less noise, and the weights settle into a lower loss.
7. **The training loss is below the entropy of the text. What happened?** No model can do better than the
   entropy on new text, so the model is memorising its training text. The dev loss will rise, and the
   checkpoint to keep is the one with the lowest dev loss (4.9).
8. **Why choose the checkpoint on dev and report on val?** The choice exploits the noise of the set it is
   made on. A set that played no part in any choice gives an unbiased score.
9. **Why does a pretrained model state wrong figures confidently, and does greedy decoding help?** It
   samples from the distribution of continuations in its training text, with no lookup and no tie to a
   company or a year. Greedy decoding returns the most frequent continuation: a fact about the corpus, not
   about the company.
10. **What does masking the prompt in SFT do, and what does SFT not fix?** The loss counts only the answer
    tokens, so the model learns to respond rather than to imitate prompts. SFT can teach the model to use
    the data it is given (4.11). It cannot make the figures stored in its weights reliable, and it costs
    some loss on raw text.
11. **A run processes exactly as many tokens as its training text holds. What share of the text did it
    predict?** With random windows drawn with replacement, the times a position is a target is close to
    Poisson(1). 1 − e⁻¹ = 63.2% of positions are reached; our replay measured 63.3%.
12. **The dev loss is flat while the training loss falls, from the first evaluations on. Name three
    causes.** Dev text unlike the training text (another domain or tokenizer), a bug that scores dev
    differently (dropout left on, other windows each time, the wrong targets), or memorisation of a
    training set too small for the model.
