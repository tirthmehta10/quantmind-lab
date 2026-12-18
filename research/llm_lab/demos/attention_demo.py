"""
Watch one attention head work, step by step.

    .venv-research/bin/python -m research.llm_lab.demos.attention_demo
    .venv-research/bin/python -m research.llm_lab.demos.attention_demo --trained "The VIX jumped"

Default: 4 tokens, width D=3, head size 2, with small hand-picked weights so
every number can be checked by hand. It runs the real `Head` class from
models/attention.py and checks the printed result equals Head's output.

--trained TEXT: loads the best Nano GPT checkpoint and shows, for each
character of TEXT, which earlier character each head of block 0 attends to.
"""

from __future__ import annotations

import argparse
import math

import torch

from research.llm_lab.models.attention import Head

torch.set_printoptions(precision=3, sci_mode=False)


def show(title: str, t: torch.Tensor, note: str = "") -> None:
    print(f"\n{title}  shape {tuple(t.shape)}{'   ' + note if note else ''}")
    print(t)


def hand_example() -> None:
    tokens = ["G", "o", "l", "d"]
    # Each row: one token's vector (in a real model, token + position embedding).
    x = torch.tensor([[1.0, 0.0, 1.0],
                      [0.0, 1.0, 0.0],
                      [1.0, 1.0, 0.0],
                      [0.0, 0.0, 1.0]])
    # Projection matrices written as (D, hs) so that Q = x @ Wq.
    Wq = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    Wk = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    Wv = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])

    head = Head(n_embd=3, head_size=2, block_size=4)
    with torch.no_grad():  # nn.Linear stores weights as (out, in), so transpose
        head.query.weight.copy_(Wq.T)
        head.key.weight.copy_(Wk.T)
        head.value.weight.copy_(Wv.T)

    print("tokens:", tokens)
    show("x: token vectors", x)
    Q, K, V = x @ Wq, x @ Wk, x @ Wv
    show("Q = x @ Wq  (what each token is looking for)", Q)
    show("K = x @ Wk  (what each token offers to be found by)", K)
    show("V = x @ Wv  (what each token passes on if attended to)", V)

    raw = Q @ K.T
    show("raw scores = Q @ Kᵀ", raw, "row i, column j: how well token i's query matches token j's key")
    scaled = raw / math.sqrt(2)
    show("scaled = raw / √2", scaled, "divide by √head_size")
    mask = torch.tril(torch.ones(4, 4))
    masked = scaled.masked_fill(mask == 0, float("-inf"))
    show("masked (future = -inf)", masked, "token i may only look at j <= i")
    probs = torch.softmax(masked, dim=-1)
    show("attention probabilities = softmax(masked) per row", probs, "each row sums to 1")
    print("row sums:", probs.sum(-1))
    out = probs @ V
    show("output = probabilities @ V", out, "row i: weighted average of the values it attends to")

    real = head(x.unsqueeze(0))[0]
    print("\nHead class output equals the step-by-step result:", torch.allclose(real, out, atol=1e-6))
    for i, tok in enumerate(tokens):
        best = int(probs[i].argmax())
        print(f"  '{tok}' attends most to '{tokens[best]}' ({probs[i, best]:.0%})")


@torch.no_grad()
def trained_example(text: str, checkpoint: str) -> None:
    from research.llm_lab.data.dataset import prepare
    from research.llm_lab.training.train_gpt import load_checkpoint

    tokenizer, _ = prepare()
    model = load_checkpoint(checkpoint)
    ids = torch.tensor([tokenizer.encode(text[: model.cfg.block_size])])
    model(ids)  # fills last_weights in every head
    chars = list(text[: model.cfg.block_size])
    print(f"checkpoint: {checkpoint}")
    print("For each character, the earlier character each block-0 head attends to most:\n")
    print("pos char  " + "  ".join(f"head{h}" for h in range(len(model.blocks[0].attn.heads))))
    for t, c in enumerate(chars):
        cells = []
        for head in model.blocks[0].attn.heads:
            w = head.last_weights[0, t]
            j = int(w.argmax())
            cells.append(f"{chars[j]!r:>4}{w[j]:.0%}".rjust(9))
        print(f"{t:3d} {c!r:5}" + "".join(cells))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained", metavar="TEXT", help="inspect a trained model on this text")
    parser.add_argument(
        "--checkpoint", default="research/llm_lab/artifacts/checkpoints/nano_gpt/best.pt")
    args = parser.parse_args(argv)
    if args.trained:
        trained_example(args.trained, args.checkpoint)
    else:
        hand_example()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
