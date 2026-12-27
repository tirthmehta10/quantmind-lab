# Learning guide: supervised fine-tuning

Code used here: `data/instruct.py` (records and `to_messages`), `tokenizer/bpe.py` (`bytes_tokenizer`),
`models/gpt.py` (`QuantMindNanoGPT`). The lab has no SFT trainer yet; it is Phase 5 work, and nothing is
fine-tuned in this phase. The examples below are a minimal sketch of the recipe, on one synthetic record, so
that each part can be seen and checked.

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it. They train a 2-layer model on CPU for 60 steps, which takes about a second.

---

## 1. Intuition

A pretrained model has read a lot of text and continues it well. Supervised fine-tuning (SFT) shows it
examples of the behaviour wanted, here a prompt with evidence and a question followed by a checked answer,
and trains it to produce the answer given the prompt. It is the same next-token loss as pretraining, with one
change: only the answer's tokens are scored. The prompt is read, but the model is not trained to write
prompts.

What SFT can teach well is format and habits: cite `[E1]`, show the program, end with `Answer:`, and say
"Insufficient information" when that is right. What it cannot teach well is facts it was not given in the
prompt, or how to recover from its own mistakes, because it only ever sees correct examples. Reinforcement
learning, later, scores the model's own outputs ([RL prerequisites guide](rl_prerequisites.md)).

## 2. The maths

A chat is rendered into one token sequence x₁ … x_N. A is the set of positions that belong to assistant
turns. The SFT loss is the mean negative log-likelihood over A only:

$$\mathcal{L}(\theta) = -\frac{1}{|A|} \sum_{t \in A} \log p_\theta(x_t \mid x_{<t})$$

In code, the label at every position outside A is set to −100, and `F.cross_entropy(..., ignore_index=-100)`
leaves it out of both the sum and the count. Gradients still flow through the prompt's hidden states, because
the answer attends to them. The prompt is used, but not predicted.

**Why the mask matters.** Without it, the loss is a weighted mix:

$$\mathcal{L}_{\text{all}} = \frac{|P|\,\mathcal{L}_{\text{prompt}} + |A|\,\mathcal{L}_{\text{answer}}}{|P| + |A|}$$

The prompt is usually most of the sequence, so most of the gradient would go into predicting evidence lines,
which the model never has to write.

**Sanity checks.** An untrained model's loss is near ln V, the loss of a uniform guess. A model that cannot
drive the loss of one repeated example to near zero has a bug: the one-batch overfit test.

**Teacher forcing.** At training time the input at position t is the correct token x_{t−1}, never the model's
own guess. At generation time it is the model's own output. The mismatch is called exposure bias. It is one
reason models make compounding errors, and one reason to follow SFT with training on the model's own samples.

## 3. A numerical example by hand

The example record below renders to 940 byte tokens, of which 135 are the answer (14.4%). Suppose training
memorises the answer (L_answer → 0) while the prompt loss stays at 4.4. Then:

$$\mathcal{L}_{\text{all}} = \frac{805 \times 4.4 + 135 \times 0}{940} = 3.77, \qquad \mathcal{L}_{\text{masked}} = 0$$

The unmasked number would make a perfect answer look like a failed run. The masked number measures what was
trained.

## 4. Run it

### 4.1 From a record to tokens and labels

```python run
import math
import torch
import torch.nn.functional as F
from research.llm_lab.data import instruct
from research.llm_lab.tokenizer import bpe
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT

FY29 = {"start": "2029-01-01", "end": "2029-12-31", "fiscal_year": 2029, "fiscal_period": "FY"}
FY28 = {"start": "2028-01-01", "end": "2028-12-31", "fiscal_year": 2028, "fiscal_period": "FY"}

def revenue(i, value, period, known):
    return {"id": i, "kind": "fact", "entity": {"ticker": "QX1", "name": "QX1 Corp (synthetic)"}, "field": "revenue",
            "value": value, "unit": "USD", "period": period, "known_at": known, "source_id": "synthetic:guide"}

record = {
    "schema": instruct.SCHEMA, "id": "qi-guide-sft", "task": "revenue_growth", "synthetic": True, "split": "train",
    "as_of": "2030-03-14T22:00:00Z", "question": "By how much did QX1 Corp's revenue grow from FY2028 to FY2029?",
    "evidence": [revenue("E1", 400e6, FY29, "2030-02-20T21:00:00Z"), revenue("E2", 380e6, FY28, "2029-02-20T21:00:00Z")],
    "turns": [], "expected": {"answer": 0.052632, "unit": "fraction", "display": "5.26%", "abstain": False, "reason": None},
    "program": "subtract(E1, E2), divide(#0, E2)",
    "answer_text": ("Revenue grew from $380 million [E2] in FY2028 to $400 million [E1] in FY2029.\n"
                    "Program: subtract(E1, E2), divide(#0, E2)\nAnswer: 5.26%"),
    "validation": {"status": "synthetic", "checks": [], "verified_against": "the program"},
    "provenance": {"builder": "guide", "built_at": None, "sources": ["synthetic"], "licence": "synthetic"},
}
assert instruct.validate(record) == []          # never train on a record the validator refuses

tok = bpe.bytes_tokenizer()                     # one token per byte, 257 with end-of-text
ids, labels = [], []
for message in instruct.to_messages(record):
    head = tok.encode(f"<{message['role']}>\n")
    body = tok.encode(message["content"] + "\n")
    ids += head + body
    labels += [-100] * len(head) + (body if message["role"] == "assistant" else [-100] * len(body))
ids.append(tok.eot_id)
labels.append(tok.eot_id)                       # the model must also learn to stop
answer_tokens = sum(label != -100 for label in labels)
print(f"{len(ids)} tokens, {answer_tokens} of them scored ({answer_tokens / len(ids):.1%})")
```

```text
940 tokens, 135 of them scored (14.4%)
```

The role tags here are plain text, and the tokenizer has one token per byte, to keep the example
self-contained. A real chat template uses special tokens for the roles, and the Phase 4 BPE tokenizer would
make it about half as long: prompts dense with figures and ids run at 1.97 bytes per token
([CONTEXT_WINDOW_EXPLAINED.md](../evaluation/CONTEXT_WINDOW_EXPLAINED.md)).

### 4.2 The masked loss, checked by hand

```python run
torch.manual_seed(0)
model = QuantMindNanoGPT(GPTConfig(vocab_size=tok.vocab_size, block_size=len(ids), n_embd=32, n_head=4, n_layer=2,
                                   ff_dim=128, dropout=0.0))
x = torch.tensor(ids[:-1])[None]                # (1, T): inputs
y = torch.tensor(labels[1:])[None]              # (1, T): the next token where scored, -100 elsewhere
y_every = torch.tensor(ids[1:])[None]           # (1, T): the next token everywhere
logits, _ = model(x)                            # (1, T, V)
flat = logits.view(-1, logits.size(-1))         # (T, V)
masked = F.cross_entropy(flat, y.view(-1), ignore_index=-100)
scored = y[0] != -100
by_hand = -torch.log_softmax(logits[0], dim=-1)[scored].gather(1, y[0][scored][:, None]).mean()
unmasked = F.cross_entropy(flat, y_every.view(-1))
print(f"masked {masked.item():.4f}   by hand {by_hand.item():.4f}   unmasked {unmasked.item():.4f}   ln V {math.log(tok.vocab_size):.4f}")
```

```text
masked 5.5734   by hand 5.5734   unmasked 5.5592   ln V 5.5491
```

`ignore_index` computes exactly the mean over scored positions. At step 0 both losses are close to ln 257,
as an untrained model should be.

### 4.3 Training on the answer only

```python run
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
for step in range(61):
    logits, _ = model(x)
    flat = logits.view(-1, logits.size(-1))
    loss = F.cross_entropy(flat, y.view(-1), ignore_index=-100)
    with torch.no_grad():
        prompt_loss = F.cross_entropy(flat[~scored], y_every.view(-1)[~scored])
    if step % 10 == 0:
        print(f"step {step:2}   answer loss {loss.item():.2f}   prompt loss (not trained) {prompt_loss.item():.2f}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

```text
step  0   answer loss 5.57   prompt loss (not trained) 5.56
step 10   answer loss 4.16   prompt loss (not trained) 4.82
step 20   answer loss 2.97   prompt loss (not trained) 4.31
step 30   answer loss 1.96   prompt loss (not trained) 4.15
step 40   answer loss 1.13   prompt loss (not trained) 4.17
step 50   answer loss 0.57   prompt loss (not trained) 4.29
step 60   answer loss 0.28   prompt loss (not trained) 4.46
```

The answer loss falls towards zero: the model memorises the one answer it is shown. This is the one-batch
overfit test, and it shows that the loss, the mask and the optimiser are wired correctly. It says nothing about
generalisation.

The prompt loss falls at first, because the model learns which bytes are common. Then it stops falling, and
rises a little as the model specialises. Nothing asks it to predict evidence lines. A real run would train on
the 24,270 converted records, and measure on dev records from companies not in train.

## 5. Limitations

- **No SFT trainer exists in the lab yet.** This guide is the recipe, not a result. Phase 5 needs a pretrained
  base model first. Phase 4B trained the first one ([pretraining.md](pretraining.md)); it predicts 10-K text
  but answers no benchmark question. Fine-tuning a model that has not been pretrained teaches it
  little more than the format.
- **One example memorises; it does not learn.** The numbers above check the machinery only.
- **Byte tokens and text role tags** keep the example self-contained. The Phase 4 model uses BPE-4096, and a
  template would add special role tokens.
- **SFT imitates its references.** Their habits are learned with their content. For example, TAT-QA states
  computed figures without the calculation, which is why the converted set refuses 41 such answers.

## 6. Common mistakes

- Training on the prompt tokens too. The loss looks bad, and the gradient goes into predicting evidence.
- Forgetting the end-of-text label, so that the model never learns to stop.
- Masking by character position instead of token position, which is off by a few tokens at every boundary.
- Judging a run by train loss alone. Watch dev loss, on companies not in train, and stop when it rises.
- Measuring the fine-tuned model without measuring the base model first. The gain is then assumed, not
  measured.

## 7. Interview questions

1. **Why mask the prompt in the SFT loss?** The model must learn to answer, not to write prompts. Unmasked,
   the prompt dominates the loss and the gradient, because it is most of the tokens.
2. **What does `ignore_index=-100` do, exactly?** It drops those positions from both the sum and the count of
   the mean. The result is the average over scored tokens only.
3. **Your step-0 loss is 9.1 with V = 257. What is wrong?** ln 257 = 5.55. A much higher loss means badly
   scaled initial logits or a bug in the labels, such as an off-by-one shift.
4. **What is exposure bias?** Training always conditions on correct previous tokens, but generation conditions
   on the model's own. Errors compound in ways training never showed.
5. **The model overfits one example perfectly. What have you learned?** That the forward pass, loss, mask and
   optimiser are wired correctly, and nothing more.
6. **What can SFT not teach that RL can?** To improve on its own sampled outputs, and to trade off behaviours,
   such as abstaining against answering, by a measured reward rather than by imitation.
