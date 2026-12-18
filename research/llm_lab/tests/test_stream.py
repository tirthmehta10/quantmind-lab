"""
Phase 3, part 4: splits, chunks, the on-disk shuffle, token files, batches,
and the sealed test set.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_stream.py
"""

from __future__ import annotations

import json
import os
from collections import Counter

import numpy as np
import pytest
import torch

from research.llm_lab.data import locked, splits, stream
from research.llm_lab.tokenizer.bpe import BPETokenizer, bytes_tokenizer


# ------------------------------------------------------------------ splits
def test_company_bucket_is_fixed_and_close_to_the_fractions():
    buckets = [splits.company_bucket(cik) for cik in range(1, 20001)]
    assert buckets == [splits.company_bucket(str(cik)) for cik in range(1, 20001)]      # same answer every time
    share = {b: n / 20000 for b, n in Counter(buckets).items()}
    assert share["train"] == pytest.approx(0.70, abs=0.015)
    for b in ("dev", "val", "test"):
        assert share[b] == pytest.approx(0.10, abs=0.01)
    other = splits.SplitPolicy(salt="another-salt")
    assert sum(splits.company_bucket(c) != splits.company_bucket(c, other) for c in range(1, 2001)) > 500


def one_company_per_bucket() -> dict[str, int]:
    found: dict[str, int] = {}
    cik = 1
    while len(found) < 4:
        found.setdefault(splits.company_bucket(cik), cik)
        cik += 1
    return found


def test_assignment_table():
    c = one_company_per_bucket()
    table = {b: [splits.assign(c[b], y) for y in (2016, 2018, 2019, 2020)] for b in splits.BUCKETS}
    assert table == {
        "train": ["train", "train", "val_seen", None],
        "dev": [None, None, "dev", None],
        "val": [None, None, "val", None],
        "test": [None, None, None, "test"],
    }
    assert splits.assign(c["train"], 2015) is None and splits.assign(c["test"], 2021) is None


def test_audit_finds_leaks_and_passes_a_clean_split():
    c = one_company_per_bucket()
    clean = [(c["train"], 2016, "train"), (c["train"], 2019, "val_seen"), (c["dev"], 2019, "dev"),
             (c["val"], 2019, "val"), (c["test"], 2020, "test")]
    report = splits.audit(clean)
    assert report["problems"] == [] and report["filings"]["train"] == 1 and report["companies"]["val"] == 1
    assert any("both" in p for p in splits.audit(clean + [(c["dev"], 2017, "train")])["problems"])
    assert any("not in train" in p for p in splits.audit(clean + [(999999, 2019, "val_seen")])["problems"])
    assert any("not after" in p for p in splits.audit(clean + [(c["val"], 2018, "val")])["problems"])


def test_policy_rejects_bad_settings():
    with pytest.raises(ValueError):
        splits.SplitPolicy(fractions=(0.7, 0.1, 0.1, 0.2))
    with pytest.raises(ValueError):
        splits.SplitPolicy(train_years=(2016, 2019), select_years=(2019,))


# ------------------------------------------------------------------ chunks
TEXTS = [
    "",
    "short",
    "\n\n".join(f"Paragraph {i}. " + "word " * (i % 40 + 5) for i in range(200)),
    "one very long line without any break " * 400,
    "x" * 10000,                                                   # nothing to cut at
    "Zürich café — “quoted” 株式会社 📈 " * 300,                    # characters of 2, 3 and 4 bytes
    "line\n" * 3000,
]


@pytest.mark.parametrize("text", TEXTS)
@pytest.mark.parametrize("target", [64, 500, 4096])
def test_chunks_lose_nothing_and_respect_the_size(text, target):
    chunks = stream.chunk_text(text, target)
    assert "".join(chunks) == text
    sizes = [len(c.encode("utf-8")) for c in chunks]
    assert all(0 < s <= target for s in sizes)
    if len(sizes) > 3:
        assert np.mean(sizes[:-1]) > target * 0.5                  # filled greedily, not cut into crumbs


def test_chunks_prefer_paragraph_borders():
    text = "\n\n".join("sentence " * 30 for _ in range(50))        # paragraphs of 270 bytes
    chunks = stream.chunk_text(text, 1000)
    assert all(c.endswith("\n\n") for c in chunks[:-1])


# ----------------------------------------------------------------- shuffle
def records(n: int) -> list[dict]:
    return [{"id": f"doc{i // 7}#{i % 7}", "cik": 100 + i // 7, "year": 2016, "text": f"text {i} " * (i % 9 + 1)}
            for i in range(n)]


def test_shuffle_is_a_sort_by_key_whatever_the_buckets(tmp_path):
    rows = records(500)
    expected = [r["id"] for r in sorted(rows, key=lambda r: stream.order_key("s1", r["id"]))]
    for k, (buckets, buffer) in enumerate([(1, 10**9), (4, 2000), (16, 1), (64, 10**6)]):
        shuffle = stream.ExternalShuffle(tmp_path / f"work{k}", seed="s1", n_buckets=buckets, buffer_bytes=buffer)
        for r in rows:
            shuffle.add(r)
        out = list(shuffle.drain())
        assert [r["id"] for r in out] == expected and "key" not in out[0]
        assert out[0] == next(r for r in rows if r["id"] == expected[0])           # the record came back whole
        assert not (tmp_path / f"work{k}").exists()                                # temporary files are gone
    assert expected != [r["id"] for r in rows]                                     # it really reorders
    other = [r["id"] for r in sorted(rows, key=lambda r: stream.order_key("s2", r["id"]))]
    assert other != expected                                                       # and the seed matters
    neighbours = sum(a.split("#")[0] == b.split("#")[0] for a, b in zip(expected, expected[1:]))
    assert neighbours < 30                                                         # chunks of one document are scattered


def build_chunks(tmp_path, n=400, name="chunks"):
    shuffle = stream.ExternalShuffle(tmp_path / "work", seed="s1", n_buckets=4)
    for r in records(n):
        shuffle.add(r)
    return stream.write_parts(shuffle.drain(), tmp_path / name, part_bytes=3000)


def test_parts_index_and_nested_prefixes(tmp_path):
    index = build_chunks(tmp_path)
    everything = list(stream.iter_chunks(tmp_path / "chunks"))
    assert index["chunks"] == len(everything) == 400 and len(index["parts"]) > 3
    assert index["bytes"] == sum(len(r["text"].encode()) for r in everything)
    assert index["companies"] == len({r["cik"] for r in everything})
    small = list(stream.iter_chunks(tmp_path / "chunks", 1000))
    large = list(stream.iter_chunks(tmp_path / "chunks", 5000))
    assert large[:len(small)] == small and everything[:len(large)] == large        # each is the start of the next
    assert 900 < sum(len(r["text"].encode()) for r in small) <= 1000
    assert 4900 < sum(len(r["text"].encode()) for r in large) <= 5000
    assert len(list(stream.iter_chunks(tmp_path / "chunks", 1))) == 1              # never empty


# ------------------------------------------------------------- token files
@pytest.mark.parametrize("kind", ["bytes", "bpe"])
def test_token_files_hold_the_chunks_between_end_markers(tmp_path, kind):
    build_chunks(tmp_path)
    chunks = list(stream.iter_chunks(tmp_path / "chunks"))
    tok = bytes_tokenizer() if kind == "bytes" else BPETokenizer.train((r["text"] for r in chunks), 300)
    index = stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", tok, shard_tokens=2500)
    view = stream.TokenStream(tmp_path / "tokens")
    assert len(index["shards"]) > 2 and view.n_chunks == 400 and view.vocab_size == tok.vocab_size
    assert view.n_bytes == sum(len(r["text"].encode()) for r in chunks)
    assert view.n_tokens == index["tokens"] == int(view.chunk_tokens.sum()) + len(index["shards"])
    k = 0
    for s, segment in enumerate(view.segments()):
        assert segment[0] == tok.eot_id and segment[-1] == tok.eot_id and len(segment) <= 2500
        position = 1
        while position < len(segment):
            n = int(view.chunk_tokens[k])
            piece = segment[position:position + n]
            assert piece[-1] == tok.eot_id and tok.decode(piece[:-1].tolist()) == chunks[k]["text"]
            assert view.chunk_bytes[k] == len(chunks[k]["text"].encode()) and view.chunk_cik[k] == chunks[k]["cik"]
            assert view.chunk_shard[k] == s
            position, k = position + n, k + 1
    assert k == 400
    flat = view.array()
    assert flat.dtype == np.int64 and len(flat) == 1 + int(view.chunk_tokens.sum())
    assert (flat == tok.eot_id).sum() == 401                                       # one start marker, one per chunk


def test_a_byte_budget_gives_a_prefix_of_whole_chunks(tmp_path):
    build_chunks(tmp_path)
    tok = bytes_tokenizer()
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", tok, shard_tokens=2500)
    full = stream.TokenStream(tmp_path / "tokens")
    for budget in (1, 700, 2400, 9000, 10**9):
        view = stream.TokenStream(tmp_path / "tokens", budget_bytes=budget)
        expected = list(stream.iter_chunks(tmp_path / "chunks", budget))
        assert view.n_chunks == len(expected) and view.n_bytes == sum(len(r["text"].encode()) for r in expected)
        assert np.array_equal(view.array(), full.array()[:len(view.array())])      # the same tokens, just fewer
    limited = stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens_small", tok, budget_bytes=2400)
    assert limited["chunks"] == stream.TokenStream(tmp_path / "tokens", budget_bytes=2400).n_chunks


def test_batches_are_shifted_windows_inside_the_view(tmp_path):
    build_chunks(tmp_path)
    tok = bytes_tokenizer()
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", tok, shard_tokens=2500)
    view = stream.TokenStream(tmp_path / "tokens")
    x, y = view.batch(64, 16, torch.Generator().manual_seed(1))
    assert x.shape == y.shape == (64, 16) and x.dtype == torch.int64
    assert x.is_contiguous() and y.is_contiguous() and y.view(-1).shape == (64 * 16,)     # the model calls .view()
    assert torch.equal(x[:, 1:], y[:, :-1])                                        # y is x moved one step on
    assert int(x.max()) < tok.vocab_size
    again = view.batch(64, 16, torch.Generator().manual_seed(1))
    assert torch.equal(x, again[0]) and torch.equal(y, again[1])                   # same seed, same batch
    assert not torch.equal(x, view.batch(64, 16, torch.Generator().manual_seed(2))[0])
    haystack = [seg.tobytes() for seg in view.segments()]
    for row in torch.cat([x, y[:, -1:]], dim=1).numpy().astype(np.uint16):         # every window really is in a shard
        assert any(row.tobytes() in h for h in haystack)

    small = stream.TokenStream(tmp_path / "tokens", budget_bytes=1500)             # the view ends inside the first shard
    flat = small.array().astype(np.uint16).tobytes()
    g = torch.Generator().manual_seed(3)
    for _ in range(40):
        x, y = small.batch(32, 16, g)
        for row in torch.cat([x, y[:, -1:]], dim=1).numpy().astype(np.uint16):
            assert row.tobytes() in flat                                           # never reads past the budget
    with pytest.raises(ValueError):
        small.batch(4, 10**6, g)


def test_windows_cover_every_shard(tmp_path):
    build_chunks(tmp_path)
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", bytes_tokenizer(), shard_tokens=2500)
    view = stream.TokenStream(tmp_path / "tokens")
    g = torch.Generator().manual_seed(0)
    starts = Counter()
    segments = [seg.tobytes() for seg in view.segments()]
    for _ in range(30):
        x, _ = view.batch(64, 32, g)
        for row in x.numpy().astype(np.uint16):
            starts[next(i for i, h in enumerate(segments) if row.tobytes() in h)] += 1
    assert set(starts) == set(range(len(segments)))


# ------------------------------------------------------------ sealed sets
def test_seal_guard_and_the_only_way_in(tmp_path):
    build_chunks(tmp_path, name="test")
    directory = tmp_path / "test"
    assert not locked.is_sealed(directory) and locked.guard(directory) == directory
    lock = locked.seal(directory, note="unit test")
    assert locked.is_sealed(directory) and set(lock["files"]) == {p.name for p in directory.glob("*.json*")} - {"LOCK.json"}
    part = directory / "part_00000.jsonl"
    assert not os.access(part, os.W_OK)                                            # files are read-only now
    for reader in (lambda: locked.guard(part), lambda: list(stream.iter_chunks(directory)),
                   lambda: stream.read_index(directory), lambda: stream.TokenStream(directory),
                   lambda: stream.write_tokens(directory, tmp_path / "t", bytes_tokenizer())):
        with pytest.raises(locked.LockedError):
            reader()
    assert locked.access_log(directory) == [] and locked.verify(directory) == []
    with pytest.raises(locked.LockedError):
        locked.seal(directory, note="again")                                       # never re-sealed
    with pytest.raises(locked.LockedError):
        locked.open_locked(directory, reason="too short", who="me")
    with pytest.raises(locked.LockedError):
        locked.open_locked(directory, reason="final evaluation of the phase 4 model", who=" ")
    assert locked.access_log(directory) == []                                      # refused attempts leave no entry

    paths = locked.open_locked(directory, reason="final evaluation of the phase 4 model", who="unit test")
    assert part in paths and len(paths) == len(lock["files"])
    second = locked.open_locked(directory, reason="second look, reported as a second look", who="unit test")
    log = locked.access_log(directory)
    assert [e["previous_accesses"] for e in log] == [0, 1] and log[0]["who"] == "unit test" and second == paths
    assert json.loads((directory / "LOCK.json").read_text())["note"] == "unit test"


def test_a_changed_sealed_set_is_noticed(tmp_path):
    build_chunks(tmp_path, name="test")
    directory = tmp_path / "test"
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        locked.seal(tmp_path / "empty", note="nothing in here")
    locked.seal(directory, note="unit test")
    part = directory / "part_00000.jsonl"
    os.chmod(part, 0o644)
    part.write_text(part.read_text() + "\n", encoding="utf-8")
    (directory / "extra.txt").write_text("added", encoding="utf-8")
    (directory / "part_00001.jsonl").unlink()
    problems = locked.verify(directory)
    assert any("changed" in p for p in problems) and any("added" in p for p in problems) and any("missing" in p for p in problems)
    with pytest.raises(locked.LockedError):
        locked.open_locked(directory, reason="final evaluation of the phase 4 model", who="unit test")
    assert locked.access_log(directory) == []


def test_unsealed_directories_are_not_test_sets(tmp_path):
    (tmp_path / "plain").mkdir()
    with pytest.raises(locked.LockedError):
        locked.open_locked(tmp_path / "plain", reason="final evaluation of the phase 4 model", who="unit test")
    assert locked.sealed_root(tmp_path / "plain") is None
