"""
Turning a text file into training examples for next-token prediction.

The whole corpus becomes one long 1-D tensor of token ids. A training example
is any window of block_size ids (the input x) paired with the same window
shifted one step to the right (the target y):

    text     "The S&P"
    ids      [t0, t1, t2, t3, t4, t5, t6]
    x        [t0, t1, t2, t3]          block_size = 4
    y        [t1, t2, t3, t4]          y[i] is the token that follows x[i]

So one window gives block_size predictions at once: after t0 predict t1,
after t1 predict t2, and so on. A batch stacks B random windows into
x, y of shape (B, block_size).

The split is by position (first 90% train, last 10% validation), never by
random characters, so validation text is text the model has never seen.
"""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import torch

from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer

DEFAULT_CORPUS = Path(__file__).with_name("finance_corpus.txt")


def load_corpus(path: str | Path = DEFAULT_CORPUS) -> str:
    return Path(path).read_text(encoding="utf-8")


def train_val_split(data: torch.Tensor, train_fraction: float = 0.9) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1")
    cut = int(len(data) * train_fraction)
    return data[:cut], data[cut:]


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return x, y of shape (batch_size, block_size), y being x shifted by one."""
    if len(data) <= block_size:
        raise ValueError("data is shorter than one block")
    starts = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


def bigram_entropy(ids: list[int]) -> float:
    """
    The best loss ANY bigram model can reach on this data (nats per token).

    It is the conditional entropy H(next | current) computed from counts:
        H = - sum over pairs (a, b) of  P(a, b) * log P(b | a)
    A bigram model's training loss can approach this number but never beat
    it, so it tells us how close to "fully trained" the model is.
    """
    pairs = Counter(zip(ids[:-1], ids[1:]))
    firsts = Counter(ids[:-1])
    total = len(ids) - 1
    return -sum(n / total * math.log(n / firsts[a]) for (a, _), n in pairs.items())


def prepare(path: str | Path = DEFAULT_CORPUS) -> tuple[CharTokenizer, torch.Tensor]:
    text = load_corpus(path)
    tokenizer = CharTokenizer.train(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    return tokenizer, data
