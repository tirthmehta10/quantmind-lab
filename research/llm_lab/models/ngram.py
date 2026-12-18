"""
Count-based n-gram language model: the baseline a neural model has to beat.

There is no training loop and there are no gradients: fitting is counting.
An order-n model predicts the next character from the previous n-1:

    p(c | h) = count(h followed by c) / count(h)      maximum-likelihood estimate

Order 2 with that formula is exactly what the Phase 1 bigram network was
trying to learn by gradient descent; its training loss is the "bigram floor"
of 2.256 nats (data.dataset.bigram_entropy).

The plain formula breaks on new text: a pair it never saw gets probability 0,
and the loss -log(0) is infinite. Smoothing fixes that. Here every order
leans on the next shorter context:

    p_0(c)        = 1 / V                                    uniform
    p_m(c | h_m)  = (count(h_m, c) + alpha * p_{m-1}(c | h_{m-1}))
                    / (count(h_m) + alpha)

h_m is the last m-1 characters. Read alpha as "alpha imaginary observations,
spread the way the shorter context predicts". When h_m was seen often, the
real counts dominate. When it was never seen, the formula returns p_{m-1}
unchanged, so the model backs off to the shorter context. alpha is the only
hyper-parameter and is chosen on held-out text (eval/baseline_study.py).

Why it sits next to the GPT: on a few kilobytes of text a smoothed 3- or
4-gram is a strong model. A transformer that does not beat it has not yet
learned anything counting could not.

The class imitates the small part of nn.Module that the evaluation code
uses (calling it on (B, T) ids, eval(), train(), generate()), so it is scored
by exactly the same functions, on exactly the same positions, as the GPT.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


class CountNGram:
    training = False  # evaluation code asks model.training; a count model has no training mode

    def __init__(self, order: int, vocab_size: int, alpha: float = 1.0) -> None:
        if order < 1:
            raise ValueError("order must be at least 1 (1 = unigram, 2 = bigram, ...)")
        if alpha <= 0:
            raise ValueError("alpha must be positive (alpha = 0 gives probability 0 to unseen characters)")
        self.order = order
        self.vocab_size = vocab_size
        self.alpha = float(alpha)
        # counts[m][h] is a (V,) vector: how often each character followed the
        # (m-1)-character context h, for m = 1 .. order. counts[1] has one key, ().
        self.counts: list[dict[tuple[int, ...], torch.Tensor]] = [{} for _ in range(order + 1)]
        self._cache: dict[tuple[int, ...], torch.Tensor] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, data) -> "CountNGram":
        ids = data.tolist() if isinstance(data, torch.Tensor) else list(data)
        for m in range(1, self.order + 1):
            table: dict[tuple[int, ...], torch.Tensor] = {}
            for i in range(m - 1, len(ids)):
                context = tuple(ids[i - m + 1 : i])               # the m-1 ids before position i
                if context not in table:
                    table[context] = torch.zeros(self.vocab_size, dtype=torch.float64)
                table[context][ids[i]] += 1
            self.counts[m] = table
        self._cache = {}
        return self

    def with_alpha(self, alpha: float) -> "CountNGram":
        """The same counts with a different smoothing strength (no recounting)."""
        other = CountNGram(self.order, self.vocab_size, alpha)
        other.counts = self.counts
        return other

    # -------------------------------------------------------------- predict
    def next_probs(self, context: list[int]) -> torch.Tensor:
        """p(next character | context) as a (V,) tensor. Only the last order-1 ids are used."""
        context = tuple(context[max(0, len(context) - (self.order - 1)):])
        cached = self._cache.get(context)
        if cached is not None:
            return cached
        p = torch.full((self.vocab_size,), 1.0 / self.vocab_size, dtype=torch.float64)   # p_0: uniform
        for m in range(1, min(self.order, len(context) + 1) + 1):   # no order longer than the context allows
            seen = self.counts[m].get(context[len(context) - (m - 1):])
            if seen is None:
                break               # context never seen: p_m = p_{m-1}, and every longer context is unseen too
            p = (seen + self.alpha * p) / (seen.sum() + self.alpha)
        self._cache[context] = p
        return p

    def __call__(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """
        idx (B, T) -> log-probabilities (B, T, V), and the mean loss if targets are given.

        Position t is predicted from idx[b, :t+1] only, the same causal rule as
        the GPT. The log-probabilities are returned in the "logits" slot:
        cross_entropy applies log-softmax, which leaves an already normalised
        log-distribution unchanged, so the loss is exactly -log p(target).
        """
        B, T = idx.shape
        log_probs = torch.empty(B, T, self.vocab_size)
        for b in range(B):
            row = idx[b].tolist()
            for t in range(T):
                log_probs[b, t] = self.next_probs(row[: t + 1]).log()
        loss = None
        if targets is not None:
            loss = F.cross_entropy(log_probs.view(B * T, -1), targets.view(B * T))
        return log_probs, loss

    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        for _ in range(max_new_tokens):
            rows = []
            for b in range(idx.shape[0]):
                p = self.next_probs(idx[b].tolist())                       # (V,), every entry > 0 because alpha > 0
                # log p plays the part of the logits. (p ** (1 / temperature) is the same maths,
                # but it underflows to all zeros for a small temperature and the division gives NaN.)
                rows.append(torch.softmax(p.log() / temperature, dim=0))
            next_id = torch.multinomial(torch.stack(rows).float(), 1, generator=generator)   # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    # ------------------------------------------- nn.Module look-alike parts
    def eval(self) -> "CountNGram":
        return self

    def train(self, mode: bool = True) -> "CountNGram":
        return self

    def num_parameters(self) -> int:
        """Numbers the model stores: one count per distinct n-gram seen, over all orders."""
        return sum(int((row > 0).sum()) for table in self.counts for row in table.values())
