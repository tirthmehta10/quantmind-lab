"""
training/coverage.py: replaying the pretraining window sampler, and what its targets cover.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_coverage.py
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from research.llm_lab.data import stream
from research.llm_lab.tokenizer.bpe import bytes_tokenizer
from research.llm_lab.training import coverage as cv


@pytest.fixture()
def view(tmp_path):
    """A byte-token train view of 6 companies, written in shards of 3,000 tokens: several shards."""
    tok = bytes_tokenizer()
    rows = [{"id": f"{c}#{i}", "cik": c, "year": 2019, "text": f"company {c} part {i}; revenue rose. " * (4 + (i * c) % 9)}
            for c in range(100, 106) for i in range(6)]
    stream.write_parts(sorted(rows, key=lambda r: stream.order_key("t", r["id"])), tmp_path / "chunks", part_bytes=4000)
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", tok, shard_tokens=3000)
    return stream.TokenStream(tmp_path / "tokens")


def test_the_replayed_windows_are_the_windows_batch_draws(view):
    assert len(view.segments()) >= 2                                    # the shard draw is exercised too
    assert cv.verify_against_batch(view, batch_size=3, block_size=8, updates=30, data_seed=11) == 30


def test_negative_control_another_seed_is_caught(view):
    usable = cv.shard_lengths(view) - 8 - 1
    a, b = torch.Generator().manual_seed(11), torch.Generator().manual_seed(12)
    x, _ = view.batch(3, 8, a)
    shard, start = cv.replay_starts(usable, 3, b)
    rebuilt = np.stack([np.asarray(view.segments()[s][p:p + 8], dtype=np.int64) for s, p in zip(shard, start)])
    assert not np.array_equal(rebuilt, x.numpy())


def test_target_counts_by_hand():
    # T = 3. A window starting at 0 has targets 1, 2, 3; one starting at 2 has targets 3, 4, 5.
    (counts,) = cv.target_counts(np.array([10]), [(0, 0), (0, 2)], 3)
    assert counts.tolist() == [0, 1, 1, 2, 1, 1, 0, 0, 0, 0]
    a, b = cv.target_counts(np.array([6, 7]), [(1, 3), (0, 0)], 2)        # two shards counted apart
    assert a.tolist() == [0, 1, 1, 0, 0, 0] and b.tolist() == [0, 0, 0, 0, 1, 1, 0]


def test_random_windows_cover_about_one_minus_e_to_the_minus_lambda(view):
    B, T = 4, 8
    usable = int((cv.shard_lengths(view) - T - 1).sum())
    updates = round(usable / (B * T))                                   # lambda close to 1: one "pass" by count
    r = cv.coverage(view, B, T, updates, data_seed=7)
    assert r["tokens_processed"] == updates * B * T and r["windows"] == updates * B
    assert r["lambda"] == pytest.approx(1.0, abs=0.01)
    assert r["covered_share"] == pytest.approx(1 - math.exp(-r["lambda"]), abs=0.03)    # far from 100%
    assert sum(r["times_targeted"].values()) == r["targetable_positions"] == r["view_tokens"] - len(view.segments())
    assert r["covered_positions"] == r["targetable_positions"] - r["times_targeted"]["0"]
    assert r["chunks_touched"] + r["chunks_untouched"] == r["chunks"] == view.n_chunks
    assert r["chunks_fully_covered"] <= r["chunks_touched"] and r["companies_touched"] <= r["companies"] == 6


def test_byte_coverage_counts_text_and_never_end_of_text(view):
    tok = bytes_tokenizer()
    byte_lengths = np.asarray([len(b) for b in tok.token_bytes] + [0] * len(tok.special_tokens))     # 1 per byte, 0 for EOT
    r = cv.coverage(view, 2, 8, 50, data_seed=3, byte_lengths=byte_lengths)
    assert r["view_text_bytes"] == view.n_bytes                         # every byte of every chunk, no end-of-text
    assert 0 < r["covered_text_bytes"] < r["view_text_bytes"]


def test_token_types_counts_the_ids_that_occur(view):
    r = cv.token_types(view, 257)
    used = set(np.concatenate([np.asarray(s) for s in view.segments()]).tolist())
    assert r == {"vocab_size": 257, "ids_used": len(used), "ids_unused": 257 - len(used)}


def test_grouped_draws_replay_the_batch_runs_windows(view):
    four = cv.run_windows(view, 4, 8, 5, data_seed=11)
    one = cv.run_windows(view, 1, 8, 20, data_seed=11, draw_size=4)
    assert one == four                                                  # B = 1 from draws of 4: the same windows, in order
    assert cv.run_windows(view, 1, 8, 6, data_seed=11, draw_size=4) == four[:6]    # a partly used last draw
    assert cv.run_windows(view, 1, 8, 20, data_seed=11) != four        # one window per draw is another sequence
    assert cv.verify_source(view, 1, 8, 20, 11, draw_size=4) == 20     # the driver's window source reads them
    a, b = cv.coverage(view, 1, 8, 20, 11, draw_size=4), cv.coverage(view, 4, 8, 5, 11)
    assert (a["covered_positions"], a["tokens_processed"]) == (b["covered_positions"], b["tokens_processed"])
    with pytest.raises(ValueError, match="multiple"):
        cv.run_windows(view, 2, 8, 4, data_seed=11, draw_size=3)


def test_the_fingerprint_changes_with_the_order_or_any_window(view):
    w = cv.run_windows(view, 2, 8, 4, data_seed=3)
    f = cv.fingerprint(view, w, 8)
    assert f == cv.fingerprint(view, list(w), 8) and len(f) == 64
    assert cv.fingerprint(view, w[::-1], 8) != f and cv.fingerprint(view, w[:-1], 8) != f
