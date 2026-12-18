"""
Phase 3, part 3: the hashed Kneser-Ney n-gram baseline.

It is checked three ways: numbers worked out by hand, a slow dictionary
version written straight from the formula, and the property that every
predicted distribution sums to one.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_ngram_sparse.py
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from research.llm_lab.models.ngram_sparse import HashedNGram, choose


def slow_probability(train: list[int], order: int, vocab: int, d: float, context: list[int], w: int) -> float:
    """Interpolated Kneser-Ney written with dictionaries, one context at a time."""
    raw, cont = [dict() for _ in range(order)], [dict() for _ in range(order)]
    for m in range(order):                                   # m = number of context tokens
        seen_with_predecessor = set()
        for i in range(m, len(train)):
            ctx = tuple(train[i - m:i])
            raw[m].setdefault(ctx, {})
            raw[m][ctx][train[i]] = raw[m][ctx].get(train[i], 0) + 1
            if i >= m + 1:
                seen_with_predecessor.add((train[i - m - 1], ctx, train[i]))
        for _, ctx, token in seen_with_predecessor:          # one count per DISTINCT predecessor
            cont[m].setdefault(ctx, {})
            cont[m][ctx][token] = cont[m][ctx].get(token, 0) + 1
    context = context[-(order - 1):] if order > 1 else []
    p = 1.0 / vocab
    for m in range(order):
        if m > len(context):
            break
        ctx = tuple(context[len(context) - m:])
        row = (raw[m] if m == order - 1 else cont[m]).get(ctx)
        if row:
            p = (max(row.get(w, 0) - d, 0.0) + d * len(row) * p) / sum(row.values())
    return p


def random_tokens(seed: int, n: int, vocab: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, vocab, size=n)
    tokens[rng.random(n) < 0.5] = 1                           # make some patterns frequent
    return tokens


def test_bigram_numbers_worked_out_by_hand():
    """
    tokens 0 1 0 1 0 2, three token types, discount 0.5.
    Fallback level (Kneser-Ney): each of 0, 1, 2 was seen after exactly one distinct token, so the three get
    (0.5 + 0.5 * 3 * 1/3) / 3 = 1/3 each.
    After 0: followed by 1 twice and 2 once (3 times, 2 types):
        P(1|0) = (1.5 + 0.5*2/3) / 3 = 0.6111   P(2|0) = (0.5 + 0.3333) / 3 = 0.2778   P(0|0) = 0.3333 / 3 = 0.1111
    After 1: followed by 0 twice (2 times, 1 type):
        P(0|1) = (1.5 + 0.5*1/3) / 2 = 0.8333   P(1|1) = P(2|1) = 0.1667 / 2 = 0.0833
    After 2: never followed by anything, so the fallback: 1/3 each.
    """
    model = HashedNGram(order=2, vocab_size=3, discount=0.5).fit(np.array([0, 1, 0, 1, 0, 2]))
    assert model.next_distribution([0]) == pytest.approx([1 / 9, 11 / 18, 5 / 18])
    assert model.next_distribution([1]) == pytest.approx([5 / 6, 1 / 12, 1 / 12])
    assert model.next_distribution([2]) == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    assert model.next_distribution([]) == pytest.approx([1 / 3, 1 / 3, 1 / 3])
    # the loss of the training text itself: positions 1..5 are 1|0, 0|1, 1|0, 0|1, 2|0
    expected = -(2 * math.log(11 / 18) + 2 * math.log(5 / 6) + math.log(5 / 18)) / 5
    assert model.loss(np.array([0, 1, 0, 1, 0, 2])) == pytest.approx(expected)


def test_unigram_model_uses_raw_counts():
    model = HashedNGram(order=1, vocab_size=4, discount=0.5).fit(np.array([0, 0, 0, 1]))
    # counts 3, 1, 0, 0 of 4; two types; mass 0.5 * 2 goes to the uniform 1/4
    assert model.next_distribution([]) == pytest.approx([(2.5 + 0.25) / 4, (0.5 + 0.25) / 4, 0.25 / 4, 0.25 / 4])


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_agrees_with_the_slow_dictionary_version(order):
    vocab, d = 7, 0.75
    train = random_tokens(order, 400, vocab)
    held_out = random_tokens(100 + order, 60, vocab)
    model = HashedNGram(order, vocab, d).fit(train)
    fast = model.log_probs(held_out)
    for i in range(1, len(held_out)):
        slow = slow_probability(train.tolist(), order, vocab, d, held_out[:i].tolist(), int(held_out[i]))
        assert math.exp(fast[i - 1]) == pytest.approx(slow, rel=1e-9), (order, i)


@pytest.mark.parametrize("order", [1, 2, 3, 5])
def test_every_distribution_sums_to_one_and_has_no_zeros(order):
    vocab = 11
    train = random_tokens(order, 500, vocab)
    model = HashedNGram(order, vocab, 0.8).fit(train)
    contexts = [[], [1], [1, 1, 1, 1, 1], [3, 9, 4, 0], [10, 10, 10, 10], train[:6].tolist(), train[100:104].tolist()]
    for context in contexts:
        p = model.next_distribution(context)
        assert p.shape == (vocab,) and p.sum() == pytest.approx(1.0, abs=1e-12) and (p > 0).all()


def test_log_probs_and_next_distribution_are_the_same_numbers():
    vocab = 9
    train, text = random_tokens(5, 300, vocab), random_tokens(6, 40, vocab)
    model = HashedNGram(3, vocab).fit(train)
    lp = model.log_probs(text)
    assert lp.shape == (len(text) - 1,)
    for i in range(1, len(text)):
        assert lp[i - 1] == pytest.approx(math.log(model.next_distribution(text[:i].tolist())[text[i]]), rel=1e-12)


def test_the_order_can_be_lowered_without_refitting():
    vocab = 8
    train, text = random_tokens(1, 600, vocab), random_tokens(2, 200, vocab)
    big = HashedNGram(4, vocab, 0.7).fit(train)
    for k in (1, 2, 3):
        small = HashedNGram(k, vocab, 0.7).fit(train)
        assert big.loss(text, order=k) == pytest.approx(small.loss(text), rel=1e-12)
    assert big.loss(text, order=4, discount=0.5) == pytest.approx(HashedNGram(4, vocab, 0.5).fit(train).loss(text))
    with pytest.raises(ValueError):
        big.loss(text, order=5)


def test_context_order_matters_and_longer_contexts_help_on_patterned_text():
    rng = np.random.default_rng(0)
    pattern = np.tile(np.array([1, 2, 3, 1, 3, 2]), 300)                      # after "1 2" comes 3, after "3 2" comes 1
    noisy = np.where(rng.random(len(pattern)) < 0.05, rng.integers(0, 5, len(pattern)), pattern)
    train, text = noisy[:1200], noisy[1200:]
    model = HashedNGram(4, 5).fit(train)
    assert not np.allclose(model.next_distribution([1, 2], order=3), model.next_distribution([2, 1], order=3))
    losses = [model.loss(text, order=k) for k in (1, 2, 3, 4)]
    assert math.log(5) > losses[0] > losses[1] > losses[2]
    assert model.next_distribution([1, 2], order=3).argmax() == 3


def test_choose_picks_order_and_discount_on_held_out_text():
    vocab = 6
    train, dev = random_tokens(3, 2000, vocab), random_tokens(4, 500, vocab)
    model = HashedNGram(4, vocab).fit(train)
    result = choose(model, dev, discounts=(0.5, 0.75, 1.0))
    grid = [model.loss(dev, k, d) for k in (1, 2, 3, 4) for d in (0.5, 0.75, 1.0)]
    assert result["best"]["dev_loss"] == pytest.approx(min(grid))
    assert set(result["per_order"]) == {1, 2, 3, 4} and result["uniform_loss"] == pytest.approx(math.log(vocab))
    assert result["best"]["dev_loss"] < result["uniform_loss"]


def test_storage_is_sparse():
    vocab = 4096
    tokens = np.random.default_rng(0).integers(0, vocab, size=20_000)
    model = HashedNGram(3, vocab).fit(tokens)
    size = model.size()
    assert size["pairs_per_level"][0] <= vocab and size["pairs_per_level"][2] <= 20_000
    assert size["megabytes"] < 5                                              # a dense V x V table alone would be 134 MB
    assert model.next_distribution([5, 6]).sum() == pytest.approx(1.0)


def test_invalid_arguments():
    with pytest.raises(ValueError):
        HashedNGram(0, 5)
    with pytest.raises(ValueError):
        HashedNGram(2, 5, discount=0.0)
    with pytest.raises(ValueError):
        HashedNGram(2, 5).fit(np.array([1]))
    with pytest.raises(ValueError):
        HashedNGram(2, 5).fit(np.zeros((2, 2), dtype=int))
