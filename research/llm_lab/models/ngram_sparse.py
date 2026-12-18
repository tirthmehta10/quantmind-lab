"""
Count n-gram that scales: the baseline for corpora of megabytes.

models/ngram.py (Phase 2) keeps a dense vector of V counts for every context.
That is fine for 3 KB of text and 65 characters. With a 4,096-token vocabulary
and millions of tokens it would need tens of gigabytes. This version stores
only what was seen, as sorted arrays of 64-bit hashes, and looks things up
with binary search. Fitting is a handful of sorts; no Python loop over tokens.

The model: interpolated Kneser-Ney smoothing with one discount d.

    P_m(w | h) = max(c(h, w) - d, 0) / c(h)  +  d * T(h) / c(h) * P_(m-1)(w | h')

    h      the last m tokens          h'     the same context without its oldest token
    c(h,w) how often w followed h     c(h)   how often h was followed by anything
    T(h)   how many DIFFERENT tokens followed h

Read it as: take d away from every count that was seen (the first term), and
hand the collected mass d * T(h) to the shorter context's opinion (the second
term). A context followed by many different tokens (large T) is unpredictable,
so it leans more on the shorter context. The recursion ends at the uniform
distribution 1/V, so no token ever has probability zero.

Kneser-Ney's twist is in what the SHORTER contexts count. Used as a fallback,
a token should be rated by how many different contexts it completes, not by
how often it occurs. The classic example is "Francisco": frequent, but only
after "San". Its raw unigram count is high, yet as a guess after an unfamiliar
word it is a poor one. So every level below the top counts "distinct tokens
seen just before this (context, token)" instead of occurrences.

Probabilities sum to 1 for every context (tested), so the loss is a true
cross-entropy and can be compared with a neural model's on the same text.

Hashing: a context of up to `order - 1` token ids is reduced to one 64-bit
number. Two different contexts collide with probability about n^2 / 2^65 for
n distinct contexts, around one in ten thousand at 50 million contexts; a
collision merges the counts of two contexts and nothing else.
"""

from __future__ import annotations

import math

import numpy as np

_MASK = (1 << 64) - 1
_P = 0x9E3779B97F4A7C15            # odd multiplier for the position weights
_G = 0xC2B2AE3D27D4EB4F            # odd multiplier that folds the next token into a pair key


def _mix(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser: spreads nearby inputs over all 64 bits. Works on uint64 arrays (overflow wraps)."""
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def _lookup(keys: np.ndarray, values: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """values[i] where keys[i] == query, else 0. keys must be sorted."""
    if len(keys) == 0:
        return np.zeros(len(queries), dtype=np.float64)
    pos = np.searchsorted(keys, queries)
    pos[pos == len(keys)] = len(keys) - 1
    return np.where(keys[pos] == queries, values[pos], 0).astype(np.float64)


class HashedNGram:
    def __init__(self, order: int, vocab_size: int, discount: float = 0.75) -> None:
        if order < 1:
            raise ValueError("order must be at least 1 (1 = unigram, 2 = bigram, ...)")
        if not 0 < discount <= 1:
            raise ValueError("discount must be in (0, 1]")
        self.order, self.vocab_size, self.discount = order, vocab_size, float(discount)
        self._powers = [pow(_P, j, 1 << 64) for j in range(order + 1)]
        # raw[m] / cont[m]: tables for contexts of m tokens, counting occurrences / distinct predecessors.
        self.raw: list[dict | None] = [None] * order
        self.cont: list[dict | None] = [None] * order
        self.n_tokens = 0

    # ------------------------------------------------------------------ keys
    def _context_keys(self, tokens: np.ndarray, m: int, previous: np.ndarray | None) -> np.ndarray:
        """
        Unmixed hash of the m tokens before each position i >= m, as an array
        aligned with tokens (entries below m are unused):
            key_m[i] = sum_{j=1..m} (tokens[i-j] + 1) * P^j      (mod 2^64)
        Built from key_(m-1) by adding the next-older token.
        """
        if m == 0:
            return np.zeros(len(tokens), dtype=np.uint64)
        keys = previous.copy()
        keys[m:] += (tokens[:-m].astype(np.uint64) + np.uint64(1)) * np.uint64(self._powers[m])
        return keys

    @staticmethod
    def _pair_keys(context_keys: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        return _mix(_mix(context_keys) + (tokens.astype(np.uint64) + np.uint64(1)) * np.uint64(_G))

    @staticmethod
    def _table(pair_keys: np.ndarray, pair_counts: np.ndarray, context_of_pair: np.ndarray) -> dict:
        """pair_keys sorted and unique, with their counts and each pair's (mixed) context key."""
        by_context = np.argsort(context_of_pair, kind="stable")
        contexts, start, types = np.unique(context_of_pair[by_context], return_index=True, return_counts=True)
        totals = np.add.reduceat(pair_counts[by_context], start)
        return {"pair_keys": pair_keys, "pair_counts": pair_counts.astype(np.int64),
                "context_keys": contexts, "context_totals": totals.astype(np.int64), "context_types": types.astype(np.int64)}

    # ------------------------------------------------------------------- fit
    def fit(self, tokens) -> "HashedNGram":
        """tokens: 1-D array of ids, (N,). Builds every level 0 .. order-1 in one pass per level."""
        tokens = np.asarray(tokens)
        if tokens.ndim != 1 or len(tokens) < 2:
            raise ValueError("need a 1-D array of at least 2 tokens")
        self.n_tokens = len(tokens)
        keys = None
        lower_pairs = lower_context = None            # level m-1 arrays, aligned with tokens
        for m in range(self.order):
            if m >= len(tokens):
                break
            keys = self._context_keys(tokens, m, keys)
            context = _mix(keys)
            pairs = self._pair_keys(keys, tokens)
            unique, first, counts = np.unique(pairs[m:], return_index=True, return_counts=True)
            first += m                                 # index into tokens of each pair's first occurrence
            self.raw[m] = self._table(unique, counts, context[first])
            if m > 0:
                # Kneser-Ney counts for level m-1: each DISTINCT (older token, context, w) adds one to (context, w).
                low, low_first, low_counts = np.unique(lower_pairs[first], return_index=True, return_counts=True)
                self.cont[m - 1] = self._table(low, low_counts, lower_context[first][low_first])
            lower_pairs, lower_context = pairs, context
        return self

    # --------------------------------------------------------------- predict
    def _combine(self, p: np.ndarray, table: dict, pair_keys: np.ndarray, context_keys: np.ndarray,
                 valid: np.ndarray | None, d: float) -> np.ndarray:
        c_pair = _lookup(table["pair_keys"], table["pair_counts"], pair_keys)
        c_ctx = _lookup(table["context_keys"], table["context_totals"], context_keys)
        types = _lookup(table["context_keys"], table["context_types"], context_keys)
        seen = c_ctx > 0
        if valid is not None:
            seen &= valid
        safe = np.where(seen, c_ctx, 1.0)
        return np.where(seen, (np.maximum(c_pair - d, 0.0) + d * types * p) / safe, p)

    def _tables(self, order: int) -> list[dict]:
        """Level m uses raw counts if it is the top level of an order-`order` model, Kneser-Ney counts below it."""
        if not 1 <= order <= self.order or self.raw[order - 1] is None:
            raise ValueError(f"order must be between 1 and the fitted order {self.order}")
        return [self.raw[m] if m == order - 1 else self.cont[m] for m in range(order)]

    def log_probs(self, tokens, order: int | None = None, discount: float | None = None) -> np.ndarray:
        """
        ln P(tokens[i] | the up to order-1 tokens before it) for i = 1 .. N-1,
        shape (N-1,). Position 0 is skipped because it has no context, exactly
        as the neural models are scored. `order` may be any value up to the
        fitted one, so the order can be chosen on held-out text without refitting.
        """
        tokens = np.asarray(tokens)
        order = order or self.order
        d = self.discount if discount is None else float(discount)
        tables = self._tables(order)
        p = np.full(len(tokens), 1.0 / self.vocab_size)
        index = np.arange(len(tokens))
        keys = None
        for m, table in enumerate(tables):
            keys = self._context_keys(tokens, m, keys)
            p = self._combine(p, table, self._pair_keys(keys, tokens), _mix(keys), index >= m, d)
        return np.log(p[1:])

    def loss(self, tokens, order: int | None = None, discount: float | None = None) -> float:
        """Mean cross-entropy in nats per token."""
        return float(-self.log_probs(tokens, order, discount).mean())

    def next_distribution(self, context, order: int | None = None, discount: float | None = None) -> np.ndarray:
        """P(next token | context) for every token: (V,). Only the last order-1 ids of context are used."""
        order = order or self.order
        d = self.discount if discount is None else float(discount)
        context = [int(t) for t in context][-(order - 1):] if order > 1 else []
        candidates = np.arange(self.vocab_size)
        p = np.full(self.vocab_size, 1.0 / self.vocab_size)
        key = 0
        for m, table in enumerate(self._tables(order)):
            if m > len(context):
                break
            if m > 0:
                key = (key + (context[-m] + 1) * self._powers[m]) & _MASK
            keys = np.full(self.vocab_size, key, dtype=np.uint64)
            p = self._combine(p, table, self._pair_keys(keys, candidates), _mix(keys), None, d)
        return p

    def size(self) -> dict:
        """What is stored: distinct (context, token) pairs per level, and the memory they take."""
        pairs = [len(t["pair_keys"]) if t else 0 for t in self.raw]
        arrays = [a for t in self.raw + self.cont if t for a in t.values()]
        return {"pairs_per_level": pairs, "megabytes": sum(a.nbytes for a in arrays) / 1e6}


def choose(model: HashedNGram, dev_tokens, orders=None, discounts=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> dict:
    """
    Pick the order and discount with the lowest loss on dev_tokens. The counts
    are not refitted: every order up to the fitted one, and every discount,
    is read from the same tables.
    """
    orders = list(orders or range(1, model.order + 1))
    grid = [{"order": k, "discount": d, "dev_loss": model.loss(dev_tokens, k, d)} for k in orders for d in discounts]
    best = min(grid, key=lambda r: r["dev_loss"])
    per_order = {k: min((r for r in grid if r["order"] == k), key=lambda r: r["dev_loss"]) for k in orders}
    return {"best": best, "per_order": per_order, "uniform_loss": math.log(model.vocab_size)}
