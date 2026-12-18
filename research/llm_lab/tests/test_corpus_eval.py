"""
Phase 3, part 6: bits per byte, error bars and the copy measurements.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_corpus_eval.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from research.llm_lab.data import stream
from research.llm_lab.eval import corpus_eval as ce
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.models.ngram_sparse import HashedNGram
from research.llm_lab.tokenizer.bpe import BPETokenizer, bytes_tokenizer


# ------------------------------------------------------------ window plan
@pytest.mark.parametrize("n,T,stride", [(2, 8, 4), (9, 8, 4), (10, 8, 4), (100, 8, 4), (101, 8, 3), (57, 16, 16),
                                        (1000, 64, 32), (65, 64, 1), (5, 64, 32)])
def test_every_target_is_scored_exactly_once(n, T, stride):
    starts, first, t = ce.window_plan(n, T, min(stride, min(T, n - 1)))
    assert t == min(T, n - 1)
    scored = np.zeros(n, dtype=int)
    for k, (s, f) in enumerate(zip(starts, first)):
        assert 0 <= s and s + t <= n - 1                          # the window stays inside the segment
        assert s + 1 <= f <= s + t
        scored[f:s + t + 1] += 1
        if k > 0:
            assert f - s >= t - stride                            # at least T - stride tokens of context
    assert scored[0] == 0 and (scored[1:] == 1).all()


def test_window_plan_rejects_nonsense():
    with pytest.raises(ValueError):
        ce.window_plan(1, 8, 4)
    with pytest.raises(ValueError):
        ce.window_plan(100, 8, 9)


def tiny_model(vocab=50, block=8, seed=0) -> QuantMindNanoGPT:
    torch.manual_seed(seed)
    return QuantMindNanoGPT(GPTConfig(vocab_size=vocab, block_size=block, n_embd=16, n_head=2, n_layer=1, ff_dim=32,
                                      dropout=0.0))


def test_gpt_losses_match_a_slow_window_by_window_version():
    model = tiny_model()
    segment = np.random.default_rng(0).integers(0, 50, size=77).astype(np.uint16)
    fast = ce.gpt_token_nll(model, segment, block_size=8, stride=4, batch_size=5)
    assert fast.shape == (77,) and fast[0] == 0 and (fast[1:] > 0).all()
    slow = np.zeros(77)
    starts, first, T = ce.window_plan(77, 8, 4)
    for s, f in zip(starts, first):                               # one window at a time, no batching
        x = torch.tensor(segment[s:s + T].astype(np.int64))[None]
        y = torch.tensor(segment[s + 1:s + T + 1].astype(np.int64))
        loss = F.cross_entropy(model(x)[0][0], y, reduction="none").detach().numpy()
        for t in range(T):
            if s + 1 + t >= f:
                slow[s + 1 + t] = loss[t]
    assert fast == pytest.approx(slow, abs=1e-5)
    assert ce.gpt_token_nll(model, segment, 8, 4, batch_size=64) == pytest.approx(fast, abs=1e-5)   # batch size is irrelevant
    short = ce.gpt_token_nll(model, segment[:6], block_size=8)    # shorter than the context: one window
    x = torch.tensor(segment[:5].astype(np.int64))[None]
    assert short[1:] == pytest.approx(
        F.cross_entropy(model(x)[0][0], torch.tensor(segment[1:6].astype(np.int64)), reduction="none").detach().numpy(), abs=1e-5)


def test_more_context_is_what_the_overlap_buys():
    """The first window aside, no target is predicted from fewer than T - stride tokens."""
    model = tiny_model(seed=1)
    segment = np.random.default_rng(1).integers(0, 50, size=200).astype(np.uint16)
    overlapping = ce.gpt_token_nll(model, segment, 8, stride=1)   # every target sees a full context
    blocks = ce.gpt_token_nll(model, segment, 8, stride=8)        # separate windows: little context at their start
    assert overlapping[1:9] == pytest.approx(blocks[1:9], abs=1e-5)       # the first window is the same
    assert not np.allclose(overlapping[9:], blocks[9:])


# ------------------------------------------------------------------ scores
def make_view(tmp_path, tok=None, shard_tokens=3000):
    shuffle = stream.ExternalShuffle(tmp_path / "work", seed="s", n_buckets=2)
    rng = np.random.default_rng(0)
    for i in range(120):
        words = " ".join(rng.choice(["revenue", "rose", "fell", "net", "income", "margin", "2019", "4.5%"], size=30))
        shuffle.add({"id": f"d{i}", "cik": 10 + i % 12, "year": 2019, "text": f"Company {i % 12}: {words}.\n\n"})
    stream.write_parts(shuffle.drain(), tmp_path / "chunks")
    tok = tok or bytes_tokenizer()
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", tok, shard_tokens=shard_tokens)
    return stream.TokenStream(tmp_path / "tokens"), tok


def test_uniform_model_costs_log2_v_bits_per_token(tmp_path):
    view, tok = make_view(tmp_path)
    score = ce.score_stream(view, ce.uniform_token_nll(tok.vocab_size))
    assert len(view.segments()) > 1                                # several shards are stitched correctly
    assert score.chunk_nll == pytest.approx(view.chunk_tokens * math.log(257))
    assert score.loss_per_token == pytest.approx(math.log(257))
    assert score.bits_per_byte == pytest.approx(math.log2(257) * view.chunk_tokens.sum() / view.n_bytes)
    summary = score.summary(draws=200)
    assert summary["chunks"] == 120 and summary["companies"] == 12 and summary["bytes"] == view.n_bytes
    assert summary["ci95"][0] <= summary["bits_per_byte"] <= summary["ci95"][1]


def test_bits_per_byte_makes_tokenizers_comparable(tmp_path):
    """The same know-nothing model costs far more per token with BPE, and the per-byte figures reflect V and length."""
    byte_view, _ = make_view(tmp_path / "a")
    texts = [r["text"] for r in stream.iter_chunks(tmp_path / "a" / "chunks")]
    bpe_view, bpe = make_view(tmp_path / "b", BPETokenizer.train(texts, 400))
    assert byte_view.n_bytes == bpe_view.n_bytes and bpe_view.n_tokens < byte_view.n_tokens / 2
    assert np.array_equal(byte_view.chunk_bytes, bpe_view.chunk_bytes)         # the same chunks in the same order
    a = ce.score_stream(byte_view, ce.uniform_token_nll(257))
    b = ce.score_stream(bpe_view, ce.uniform_token_nll(bpe.vocab_size))
    assert b.loss_per_token > a.loss_per_token and b.bits_per_byte < a.bits_per_byte
    assert ce.paired_difference(b, a, draws=200)["a_better"]


def test_ngram_scores_add_up(tmp_path):
    view, tok = make_view(tmp_path)
    model = HashedNGram(3, tok.vocab_size).fit(view.array())
    score = ce.score_stream(view, lambda seg: ce.ngram_token_nll(model, seg))
    total = sum(-model.log_probs(np.asarray(seg, dtype=np.int64)).sum() for seg in view.segments())
    assert score.chunk_nll.sum() == pytest.approx(total)
    assert score.bits_per_byte < ce.score_stream(view, ce.uniform_token_nll(257)).bits_per_byte / 2


def test_bootstrap_resamples_companies():
    def score(nll, cik):
        nll = np.asarray(nll, dtype=float)
        return ce.Score(nll, np.full(len(nll), 10), np.full(len(nll), 10), np.asarray(cik))
    one_company = score([5, 7, 9, 30], [1, 1, 1, 1])
    assert ce.bootstrap_interval(one_company, 300) == pytest.approx((one_company.bits_per_byte,) * 2)   # nothing to resample
    spread = score([5, 5, 5, 5, 50, 50, 50, 50], [1, 1, 1, 1, 2, 2, 2, 2])
    as_chunks = score([5, 5, 5, 5, 50, 50, 50, 50], [1, 2, 3, 4, 5, 6, 7, 8])
    width = lambda s: np.subtract(*ce.bootstrap_interval(s, 2000)[::-1])
    assert width(spread) > width(as_chunks) * 1.3                 # ignoring the grouping would look more certain
    base = score([10, 12, 30, 33, 21, 19], [1, 1, 2, 2, 3, 3])
    same = ce.paired_difference(base, base, 300)
    assert same == {"difference": 0.0, "ci95": [0.0, 0.0], "a_better": False, "b_better": False}
    better = score([9, 11, 28, 31, 20, 18], [1, 1, 2, 2, 3, 3])   # one nat better on every chunk
    paired = ce.paired_difference(better, base, 2000)
    assert paired["a_better"] and paired["difference"] < 0
    low_a, high_a = ce.bootstrap_interval(better, 2000)
    low_b, high_b = ce.bootstrap_interval(base, 2000)
    assert low_b < high_a                                          # unpaired intervals overlap; the paired test still sees it
    with pytest.raises(ValueError):
        ce.paired_difference(base, score([1, 2], [1, 2]))


# ----------------------------------------------------------------- copying
def test_window_hashes_and_copy_rate():
    rng = np.random.default_rng(0)
    train = rng.integers(0, 256, size=5000).astype(np.uint16)
    hashes = ce.window_hashes(train, 50)
    assert hashes.shape == (4951,) and hashes.dtype == np.uint64 and len(np.unique(hashes)) == 4951
    table = np.sort(hashes)
    assert ce.copy_rate(ce.window_hashes(train[1000:1400], 50), table) == 1.0          # a verbatim excerpt
    assert ce.copy_rate(ce.window_hashes(rng.integers(0, 256, size=400).astype(np.uint16), 50), table) == 0.0
    changed = train[1000:1400].copy()
    changed[200] ^= 1                                               # one byte differs: 50 of the 351 windows break
    assert ce.copy_rate(ce.window_hashes(changed, 50), table) == pytest.approx(301 / 351)
    half = np.concatenate([train[2000:2300], rng.integers(0, 256, size=300).astype(np.uint16)])
    assert ce.copy_rate(ce.window_hashes(half, 50), table) == pytest.approx(251 / 551)
    assert math.isnan(ce.copy_rate(ce.window_hashes(train[:10], 50), table))           # too short to have a window


def test_windows_across_a_chunk_border_are_dropped():
    data = np.arange(1, 201, dtype=np.uint16) % 250
    data[100] = 256                                                 # one end-of-text marker in the middle
    kept = ce.window_hashes(data, 50)
    assert len(kept) == (200 - 50 + 1) - 50                         # the 50 windows that contain it are gone
    assert len(ce.window_hashes(data, 50, boundary=None)) == 151


def test_copies_are_counted_chunk_by_chunk(tmp_path):
    view, _ = make_view(tmp_path)                                   # 120 chunks of bytes in several shards
    whole = view.array()
    seen = 1 + int(view.chunk_tokens[:30].sum())                    # the leading EOT and the first 30 chunks
    table = np.sort(ce.window_hashes(whole[:seen], 20))             # pretend those 30 chunks were the training text
    windows, hits = ce.chunk_window_hits(view, table, 20)
    assert windows.shape == hits.shape == (view.n_chunks,) and windows.dtype == np.int64
    assert (windows == view.chunk_tokens - 1 - 19).all()            # n bytes have n - 19 windows of 20 (the EOT is not text)
    assert (hits[:30] == windows[:30]).all()                        # a training chunk repeats itself completely
    assert (hits <= windows).all() and (hits[30:] < windows[30:]).any()
    assert hits.sum() / windows.sum() == pytest.approx(ce.copy_rate(ce.window_hashes(whole, 20), table))
    nothing, none = ce.chunk_window_hits(view, np.empty(0, dtype=np.uint64), 20)
    assert (nothing == windows).all() and none.sum() == 0           # no training text, no copies
    long_windows, _ = ce.chunk_window_hits(view, table, 10_000)
    assert long_windows.sum() == 0                                  # chunks shorter than the window have none


def test_a_score_can_be_restricted_to_some_chunks():
    score = ce.Score(np.array([2.0, 4.0, 6.0]), np.array([2, 2, 2]), np.array([10, 10, 20]), np.array([1, 2, 2]))
    part = score.subset(np.array([True, False, True]))
    assert part.chunk_cik.tolist() == [1, 2] and part.bits_per_byte == pytest.approx(8.0 / (math.log(2) * 30))
    whole = (part.chunk_nll.sum() + score.subset(np.array([False, True, False])).chunk_nll.sum())
    assert whole == score.chunk_nll.sum()                           # the parts add up to the whole


def test_symbols_are_the_text_bytes():
    text = "Net revenue rose 4.5% — café."
    tok = BPETokenizer.train([text] * 3, 280)
    ids = tok.encode_document(text)
    symbols = ce.to_symbols(tok, ids)
    assert symbols[-1] == 256 and bytes(symbols[:-1].astype(np.uint8)) == text.encode("utf-8")
    assert len(ce.to_symbols(tok, [])) == 0


class Counting(torch.nn.Module):
    """A stand-in model that always predicts (last token + 1) mod V."""
    def __init__(self, vocab=300, block=16):
        super().__init__()
        self.cfg = SimpleNamespace(block_size=block)
        self.vocab = vocab

    def forward(self, idx, targets=None):
        assert idx.size(1) <= self.cfg.block_size
        return F.one_hot((idx + 1) % self.vocab, self.vocab).float() * 10, None


def test_greedy_continuation_and_the_recall_probe(tmp_path):
    model = Counting()
    out = ce.greedy_continue(model, torch.tensor([[5, 6, 7], [100, 101, 299]]), 4)
    assert out.tolist() == [[8, 9, 10, 11], [0, 1, 2, 3]]
    long = ce.greedy_continue(model, torch.tensor([[1]]), 40)       # longer than the context: still works
    assert long.tolist()[0] == list(range(2, 42))

    counting_text = bytes(range(32, 122)).decode("ascii")           # each byte is the previous one plus 1
    shuffle = stream.ExternalShuffle(tmp_path / "work", seed="s", n_buckets=1)
    shuffle.add({"id": "a", "cik": 1, "year": 2019, "text": counting_text})
    shuffle.add({"id": "b", "cik": 2, "year": 2019, "text": "zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz"})
    shuffle.add({"id": "c", "cik": 3, "year": 2019, "text": "short"})
    stream.write_parts(shuffle.drain(), tmp_path / "chunks")
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", bytes_tokenizer())
    view = stream.TokenStream(tmp_path / "tokens")
    probe = ce.recall_probe(model, view, prompt_tokens=8, new_tokens=20)
    assert probe["chunks"] == 2 and probe["fully_reproduced"] == 1  # the counting text is reproduced, "zzz" is not
    assert probe["token_match"] == pytest.approx(0.5) and probe["mean_run_before_first_error"] == pytest.approx(10.0)
    assert ce.recall_probe(model, view, 8, 500) == {"chunks": 0}
