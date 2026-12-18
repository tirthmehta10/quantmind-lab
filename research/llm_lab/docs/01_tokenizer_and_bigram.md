# Phase 1: how a next-token model works

The goal: given some text, predict the next character. Everything a large
language model does is this same task at a much larger scale. This page
follows one model from raw text to trained weights, using the real numbers
from the run on this Mac.

Code: `tokenizer/char_tokenizer.py`, `models/bigram.py`, `data/dataset.py`,
`training/train_char_lm.py`.

---

## 1. Text becomes numbers (the tokenizer)

The model can only do arithmetic, so text is first turned into integers.
The character tokenizer collects every distinct character in the corpus,
sorts them, and numbers them:

```
vocabulary: 0 "<unk>", 1 "\n", 2 " ", 3 "$", 4 "%", 5 "&", ... 64 "z"
V = 65 tokens (64 characters + <unk>)

encode("S&P") = [id("S"), id("&"), id("P")]      3 characters -> 3 ids
decode(encode(text)) == text                      lossless (tested)
```

Any character not seen in training (an emoji, say) becomes id 0, `<unk>`.

The 3,547-character corpus becomes a 1-D tensor of 3,547 ids. The first 90%
(3,192 ids) is for training; the last 10% (355 ids) is held out to check
whether the model generalises.

## 2. Training examples

Pick a window of `T = 32` ids as the input `x`. The target `y` is the same
window shifted one step to the right, so `y[t]` is the character that
actually followed `x[t]`:

```
x:  T  h  e  _  S  &  P
y:  h  e  _  S  &  P  _        (one prediction per position)
```

A batch stacks `B = 32` random windows:

```
x  (B, T) = (32, 32)   integers in [0, 65)
y  (B, T) = (32, 32)
```

That is 1,024 "given this character, what comes next?" questions per step.

## 3. The forward pass

The model has two learned pieces.

**Token embedding**, a table `E` of shape `(V, D) = (65, 32)`. Each token id
picks one row: a 32-number vector that the model learns to make useful.

```
x (32, 32)  --lookup rows of E-->  h (32, 32, 32)      h[b,t] = E[x[b,t]]
```

**Output head**, a linear layer with weight `W (D, V) = (32, 65)` and bias
`b (V,) = (65,)`. It turns each vector into 65 scores, one per possible next
character:

```
logits = h @ W + b          (32, 32, 32) @ (32, 65)  ->  (32, 32, 65)
```

PyTorch stores `W` transposed, as `(65, 32)`, which is why the training log
prints the head weight as `(65, 32)`. The maths is the same.

Parameters: `65·32 + 32·65 + 65 = 4,225`. This matches the log.

## 4. Scores become probabilities (softmax)

For one position with scores `z_1 … z_V`:

```
p_v = exp(z_v) / Σ_j exp(z_j)
```

All `p_v` are positive and sum to 1. A higher score means a more likely next
character.

## 5. The loss (cross-entropy)

The model is graded on the probability it gave the character that really came
next:

```
loss for one position   = −log p_target
loss for the batch      = mean over all B·T = 1,024 positions   (a single number, shape ())
```

- If it puts probability 1 on the right answer: `−log 1 = 0`.
- If it guesses uniformly over 65 characters: `−log(1/65) = ln 65 = 4.174`.
  This is the "knows nothing" reference.
- Our untrained model scored **4.31**, slightly worse than uniform, because
  random initial weights are confidently wrong about a few characters.

A useful way to read a loss is **perplexity = e^loss**, roughly "how many
characters the model is choosing between". e^4.174 = 65 at the start;
e^2.27 ≈ 9.7 after training.

The test `test_loss_matches_cross_entropy_by_hand` computes this formula
manually and checks it equals PyTorch's `F.cross_entropy`.

## 6. The backward pass (gradients)

`loss.backward()` computes, for every parameter, how much the loss would
change if that parameter changed slightly: `∂loss/∂p`, a tensor with the
same shape as `p`.

The key result for softmax + cross-entropy is simple. For one position, the
gradient with respect to the scores is:

```
∂loss/∂z_v = p_v − 1[v = target]
```

That is, "predicted probability minus the truth": `p − 1` for the right
character (push its score up) and `p` for every other character (push their
scores down, most strongly for the confident wrong guesses). The chain rule
carries this back:

```
∂loss/∂W = hᵀ · (p − onehot)        same shape as W
∂loss/∂b = Σ (p − onehot)           same shape as b
∂loss/∂E[row] = (p − onehot) · Wᵀ   only for rows whose token appears in the batch
```

Only embedding rows of characters that appeared in this batch get a
non-zero gradient. The other rows wait for a batch that contains them.

## 7. The parameter update

Plain gradient descent moves every parameter a small step downhill:

```
p ← p − lr · ∂loss/∂p
```

The test `test_one_optimizer_step_changes_parameters_and_lowers_loss`
checks exactly this rule, and that the loss drops after one step.

The training run uses **AdamW** (learning rate 0.01), which improves on
this rule. For each parameter it keeps a running average of the gradient
(`m`, momentum) and of the squared gradient (`v`), and steps by `m / √v`:

```
m ← 0.9·m + 0.1·g
v ← 0.999·v + 0.001·g²
p ← p − lr · m̂ / (√v̂ + ε)        (m̂, v̂: early-step bias corrections)
```

So each parameter gets its own step size: parameters with consistently
large gradients take moderate steps, and rarely updated ones (embedding rows
of rare characters) are not left behind.

Then `optimizer.zero_grad()` clears the gradients, because PyTorch adds new
gradients onto old ones otherwise.

## 8. What happened in the actual run

```
reference: uniform guess 4.174 · best possible bigram on train 2.256

step     0  train 4.308  val 4.296
step   300  train 2.290  val 2.463   <- most learning happens here
step  3000  train 2.271  val 2.535
3,000 steps in 1.4 s on CPU (2,149 steps/s); MPS: 3.6 s
```

**Why it stops at ~2.27.** A bigram model only sees the current character.
The best any such model can do is the conditional entropy of the data,
`H(next | current) = −Σ P(a,b) · log P(b|a)`, computed from character-pair
counts: **2.256** on the training text. The model reached 2.271, within
0.015 of that ceiling. More steps or more parameters cannot help. Only
seeing more context can, and that is what attention adds in Phase 2.

**Why validation is worse (2.54) and creeps up after step 300.** The model
learns the exact character-pair frequencies of the training text. The
validation sentences use some pairs differently, and as training sharpens the
training statistics, validation gets slightly worse. That is overfitting in
its smallest form. With a 3.5 KB corpus it is expected, and the fix is
more data (Phase 3), not a different model.

Phase 2 comes back to this and measures it properly
([section 8 of the Phase 2 guide](02_attention_and_gpt.md)): stopped at a
step chosen on a held-out slice of the training text, this same model
scores 2.47 on validation instead of 2.53, and a bigram built by counting
character pairs, with smoothing, scores 2.44 without any training at all.

**The generated text** looks like this:

```
The ioy VIX s.
Hiedare ingay rthed arme ane yens os pand ins ay s rsus inapainenfly ...
```

It has realistic letter pairs, word lengths, spaces, full stops, "VIX" and
"4%", but no words, because each letter is chosen knowing only the one before
it. Phase 2's attention lets each prediction use the whole preceding sentence.

**Why CPU beat the GPU.** Each step multiplies a (1024 × 32) by a (32 × 65)
matrix, about 2 million operations. That is far too little work to cover the
cost of sending it to the GPU. MPS becomes worthwhile once the model has
millions of parameters.

## 9. Try it yourself

```bash
# a different random seed: losses change slightly, the floor does not
.venv-research/bin/python -m research.llm_lab.training.train_char_lm --seed 7 --no-save

# lower temperature (0.8 -> e.g. 0.3) in configs/char_bigram.json: duller, more repetitive text
# embed_dim 32 -> 4: does the loss still reach 2.26? (a bigram needs only a 65×65 table)
```
