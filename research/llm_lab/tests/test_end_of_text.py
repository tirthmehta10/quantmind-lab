"""
eval/end_of_text.py: the end-of-text diagnostics (Phase 4C, step 5), on the CPU, with stub models whose
answers are known by construction, the byte tokenizer, a tiny token view, and the committed benchmark suite.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_end_of_text.py
"""

from __future__ import annotations

import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.llm_lab.bench import context, schema
from research.llm_lab.data import stream
from research.llm_lab.eval import end_of_text as eot
from research.llm_lab.tokenizer.bpe import bytes_tokenizer

TOK = bytes_tokenizer()
V, EOT = TOK.vocab_size, TOK.eot_id                       # 257 and 256
COUNTING = "abcdefghijklmnopqrstuvwxy"
Y = ord("y")


class StopsAfter(torch.nn.Module):
    """p(end-of-text) = 0.9 after the token `after` (end-of-text the most probable), else 0.001 (never the most probable)."""

    def __init__(self, after: int = Y, T: int = 16) -> None:
        super().__init__()
        self.after = after
        self.cfg = SimpleNamespace(block_size=T, vocab_size=V)

    def forward(self, idx, targets=None):
        logits = torch.zeros(*idx.shape, V)                                         # (b, t, V)
        high, low = math.log(0.9 * (V - 1) / 0.1), math.log(0.001 * (V - 1) / 0.999)
        logits[..., EOT] = torch.where(idx == self.after, high, low)
        return logits, None


class Always(torch.nn.Module):
    """The same next token everywhere, with probability close to 1."""

    def __init__(self, token: int, T: int = 50_000) -> None:
        super().__init__()
        self.token = token
        self.cfg = SimpleNamespace(block_size=T, vocab_size=V)

    def forward(self, idx, targets=None):
        logits = torch.full((*idx.shape, V), -30.0)
        logits[..., self.token] = 30.0
        return logits, None


@pytest.fixture()
def view(tmp_path):
    """Chunks in this stored order: counting, words, counting, 'ab', words; one shard, 121 tokens."""
    texts = [COUNTING, "the company reported revenue growth", COUNTING, "ab", "net income decreased because"]
    rows = [{"id": f"{100 + i}#0", "cik": 100 + i, "year": 2019, "text": t} for i, t in enumerate(texts)]
    stream.write_parts(rows, tmp_path / "chunks", part_bytes=4000)
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", TOK, shard_tokens=10_000)
    return stream.TokenStream(tmp_path / "tokens")


def test_training_counts_by_hand(view):
    r = eot.training_stats(view, TOK)
    assert r["end_of_text"] == 6 == r["chunks"] + r["shards"]             # one opens the shard, one closes each chunk
    first = r["token_before_end_of_text"][0]
    assert first["token"] == "y" and first["share"] == pytest.approx(2 / 5)           # two of five chunks end in 'y'
    assert first["p_next_is_end_of_text"] == pytest.approx(2 / 3)                     # 'y' also sits inside "company"
    assert first["occurrences"] == 3
    assert {row["token"] for row in r["token_before_end_of_text"]} == {"y", "h", "b", "e"}
    assert r["commonest_last_lines"][0] == {"line": COUNTING[-24:], "share": 2 / 5}  # 24 tokens back, one line
    assert r["chunk_tokens"]["max"] == 36 and r["base_rate_p_end_of_text"] == pytest.approx(5 / 120)


def test_end_of_text_is_one_id_that_no_text_can_produce():
    literal = TOK.encode(TOK.special_tokens[0])
    assert EOT not in literal and len(literal) == len(TOK.special_tokens[0].encode())


def test_temperature_by_hand():
    z = torch.tensor([math.log(3.0), 0.0])                                 # p = 3/4 and 1/4 at temperature 1
    assert eot.p_at_temperature(z, 1.0, 0) == pytest.approx(0.75)
    assert eot.p_at_temperature(z, 0.5, 0) == pytest.approx(0.9)          # odds 3 become 3^2 = 9
    assert eot.p_at_temperature(z, 2.0, 0) == pytest.approx(math.sqrt(3) / (1 + math.sqrt(3)))   # odds 3^(1/2)


def test_what_a_continuation_starts_with():
    assert eot.start_kind("", [EOT], EOT) == "empty: end-of-text first"
    assert eot.start_kind("\n\n", [10, 10, EOT], EOT) == "empty: whitespace, then end-of-text"      # a blank line, then the stop
    assert eot.start_kind("\n" * 3, [10, 10, 10], EOT) == "empty: only whitespace, no end-of-text"
    assert eot.start_kind("", [], EOT) == "empty: only whitespace, no end-of-text"
    assert eot.start_kind("Answer: 12", [65], EOT) == "an 'Answer' line"
    assert eot.start_kind("\nItem 7. Management", [10, 73], EOT) == "a 10-K heading (Item, PART)"
    assert eot.start_kind("$1,234", [36], EOT) == "a number"
    assert eot.start_kind("The company", [84], EOT) == "other text"


def oracle(view, T, after):
    """The calibration tables of StopsAfter, by plain loops over the windows laid end to end."""
    by_token, by_distance, no_eot = {}, {}, {}
    stops = dict(true_ends=0, at_ends=0, other=0, elsewhere=0)
    names = eot.bucket_names()
    bucket = lambda d: names[sum(d >= e for e in eot.EDGES)]
    for seg in view.segments():
        seg = [int(t) for t in seg]
        for s in range(0, len(seg) - T, T):
            w, last = seg[s:s + T + 1], -1
            for t in range(T):
                cur, nxt = w[t], w[t + 1]
                if cur == EOT:
                    last = t
                p = 0.9 if cur == after else 0.001
                hit = nxt == EOT
                for table, key in ((by_token, "y" if cur == after else "other"),
                                   (by_distance, bucket(t - last) if last >= 0 else None),
                                   (no_eot, bucket(t) if last < 0 else None)):
                    if key is not None:
                        cell = table.setdefault(key, [0.0, 0, 0])
                        cell[0] += p; cell[1] += hit; cell[2] += 1
                stops["true_ends" if hit else "other"] += 1
                stops["at_ends" if hit else "elsewhere"] += int(cur == after)
    return by_token, by_distance, no_eot, stops


def test_calibration_by_hand(view):
    model = StopsAfter(T=16)
    r = eot.calibration(model, view, EOT, {"y": Y}, batch=3)
    by_token, by_distance, no_eot, stops = oracle(view, 16, Y)
    assert r["windows"] == len(range(0, 121 - 16, 16)) == 7
    for got, want in ((r["by_current_token"], by_token), (r["by_distance"], by_distance), (r["by_position_no_eot"], no_eot)):
        assert set(got) == set(want)
        for k, (p, hit, n) in want.items():
            assert got[k]["positions"] == n
            assert got[k]["mean_predicted"] == pytest.approx(p / n, rel=1e-5)
            assert got[k]["observed"] == pytest.approx(hit / n)
    assert r["by_current_token"]["y"]["mean_predicted"] == pytest.approx(0.9, rel=1e-5)
    assert r["greedy"] == {"true_ends": stops["true_ends"], "greedy_stops_at_true_ends": stops["at_ends"],
                           "other_positions": stops["other"], "greedy_stops_elsewhere": stops["elsewhere"]}
    assert stops["at_ends"] == 2 and stops["elsewhere"] == 1      # both counting chunks end in 'y'; "company" is a false stop
    assert eot.calibration(model, view, EOT, {"y": Y}, n_windows=2, batch=3)["windows"] == 2


def test_the_official_variant_is_the_solvers_prompt_and_the_others_change_only_their_ends():
    scenarios, vault = schema.load_suite()
    assert eot.VARIANTS[eot.OFFICIAL] == ("", "\n\n") == ("", inspect.signature(context.audit).parameters["suffix"].default)
    with vault.sealed():
        for s in scenarios[:5]:
            official = eot.prompt_ids(s, TOK, 50_000, 128, "", "\n\n")
            assert official == context.require_fit(s, TOK, 50_000, 128)
            assert eot.prompt_ids(s, TOK, 50_000, 128, "eot", "\n\n") == [EOT] + official
            assert eot.prompt_ids(s, TOK, 50_000, 128, "tail:256", "\n\n") == official[-256:]
            assert eot.prompt_ids(s, TOK, 50_000, 128, "", "") == official[:-2]                    # "\n\n" is two bytes
            assert eot.prompt_ids(s, TOK, 50_000, 128, "", "\n\nAnswer: ") == official + TOK.encode("Answer: ")
            assert eot.prompt_ids(s, TOK, 100, 128, "", "\n\n") is None                            # blocked, never cut
    assert vault.reads() == 0


def test_first_tokens_and_variants_read_what_the_stub_says():
    scenarios, vault = schema.load_suite()
    some = scenarios[:4]
    stops = eot.first_tokens(Always(EOT), TOK, some, vault, 128)
    assert stops["read"] == 4 and stops["end_of_text_most_probable"] == 4 and stops["p_end_of_text"]["min"] > 0.99
    assert stops["rows"][0]["top"][0][0] == "<end of text>"
    table = {k: eot.VARIANTS[k] for k in (eot.OFFICIAL, "end-of-text first (a document start)")}
    v = eot.variants(Always(EOT), TOK, some, vault, 128, table)
    assert all(row["greedy_starts"] == {"empty: end-of-text first": 4} for row in v.values())
    blank = eot.variants(Always(ord("\n")), TOK, some, vault, 128, table)
    assert all(row["greedy_starts"] == {"empty: only whitespace, no end-of-text": 4} for row in blank.values())
    writes = eot.variants(Always(ord("A")), TOK, some, vault, 128, table)
    assert all(row["greedy_starts"] == {"other text": 4} for row in writes.values())          # "AAAA...": text, no stop
    assert writes[eot.OFFICIAL]["examples"][0]["greedy"] == "A" * eot.GREEDY_TOKENS
    assert writes[eot.OFFICIAL]["p_end_of_text_max"] < 1e-12
    assert vault.reads() == 0


def test_sampling_is_seeded_and_cut_after_end_of_text():
    ids = TOK.encode("revenue")
    always = eot.sample(Always(EOT), ids, 10, 1.0, 3, EOT, seed=1)
    assert always == [[EOT]] * 3
    model = StopsAfter(after=-1, T=64)                             # p(end-of-text) 0.001 everywhere: rows run to n
    a, b = (eot.sample(model, ids, 12, 1.0, 3, EOT, seed=7) for _ in range(2))
    assert a == b and all(len(row) == 12 or row[-1] == EOT for row in a)
    assert eot.sample(model, ids, 12, 1.0, 3, EOT, seed=8) != a
