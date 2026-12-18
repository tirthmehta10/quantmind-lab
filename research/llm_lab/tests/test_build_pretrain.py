"""
Phase 3, part 5: the pretraining dataset builder, on made-up filings.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_build_pretrain.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from research.llm_lab.data import build_pretrain, locked, splits, stream
from research.llm_lab.tokenizer.bpe import BPETokenizer

CFG = build_pretrain.BuildConfig(chunk_bytes=400, tokenizer_bytes=20_000, bpe_vocab=300, train_token_bytes=None,
                                 n_buckets=4, shard_tokens=20_000)


def fake_filing(cik: int, year: int) -> dict:
    body = "\n\n".join(f"Company {cik} reported revenue of ${(cik * 7 + year + i) % 900} million in {year}. "
                       f"Risk factor {i}: demand may fall." for i in range(60))
    return {"filename": f"{cik}_{year}.htm", "cik": str(cik), "year": str(year),
            "section_1": f"Item 1. Business.\n{body}", "section_7": f"Item 7. Discussion.\n{body[:1500]}"}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("pretrain")
    raw = []
    for year in (2016, 2017, 2018, 2019, 2020):
        path = root / f"{year}_validate.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for cik in range(1000, 1120):
                if (cik + year) % 3:                                   # companies come and go
                    f.write(json.dumps(fake_filing(cik, year)) + "\n")
            if year == 2017:
                f.write(json.dumps(fake_filing(1000, 2017)) + "\n")    # a duplicate (1000 files in 2017)
                f.write(json.dumps({"filename": "9_2017.htm", "cik": "9", "year": "2017", "section_1": "x"}) + "\n")
        raw.append(path)
    receipt = build_pretrain.build(raw, root / "out", cfg=CFG)
    return root, raw, receipt


def test_the_split_is_clean_and_every_filing_is_accounted_for(built):
    root, raw, receipt = built
    table = receipt["splits"]
    assert receipt["filings_read"] == sum(1 for p in raw for _ in open(p))
    assert sum(row["filings"] for row in table.values()) + sum(receipt["set_aside"].values()) == receipt["filings_read"]
    assert receipt["set_aside"]["the same filing twice"] == 1
    assert all(row["filings"] > 0 and row["chunks"] > 0 for row in table.values())
    assert table["train"]["years"] == [2016, 2017, 2018] and table["test"]["years"] == [2020]
    assert table["dev"]["years"] == table["val"]["years"] == table["val_seen"]["years"] == [2019]
    companies = {s: {r["cik"] for r in stream.iter_chunks(root / "out" / "chunks" / s)} for s in build_pretrain.OPEN_SPLITS}
    assert not companies["dev"] & companies["train"] and not companies["val"] & companies["train"]
    assert not companies["dev"] & companies["val"]
    assert companies["val_seen"] <= companies["train"]                 # seen companies only
    assert all(splits.company_bucket(c) == "dev" for c in companies["dev"])
    assert len(companies["train"]) == table["train"]["companies"]


def test_chunks_rebuild_each_filing_exactly(built):
    root, raw, _ = built
    pieces: dict[str, dict[int, str]] = {}
    for record in stream.iter_chunks(root / "out" / "chunks" / "train"):
        name, k = record["id"].split("#")
        pieces.setdefault(name, {})[int(k)] = record["text"]
        assert len(record["text"].encode()) <= CFG.chunk_bytes
    from research.llm_lab.data.sources import edgar_corpus
    originals = {f["filename"]: edgar_corpus.filing_text(f) for p in raw for f in edgar_corpus.iter_filings(p)}
    assert len(pieces) > 50
    for name, parts in pieces.items():
        assert "".join(parts[k] for k in sorted(parts)) == originals[name]


def test_the_test_split_is_sealed_and_unreadable_by_the_loaders(built):
    root, _, receipt = built
    test_dir = root / "out" / "chunks" / "test"
    assert receipt["test_set"] == {"sealed": True, "accesses": 0} and locked.verify(test_dir) == []
    with pytest.raises(locked.LockedError):
        list(stream.iter_chunks(test_dir))
    assert not (root / "out" / "tokens" / "bytes" / "test").exists()   # never tokenized
    assert not (root / "out" / "work").exists()


def test_the_tokenizer_is_learned_from_training_text_only(built):
    root, _, receipt = built
    tok = BPETokenizer.load(root / "out" / "tokenizers" / "bpe300.json")
    texts = [r["text"] for r in stream.iter_chunks(root / "out" / "chunks" / "train", CFG.tokenizer_bytes)]
    assert tok.merges == BPETokenizer.train(texts, 300).merges
    assert receipt["tokenizers"]["bpe300"]["learned_from"]["bytes"] <= CFG.tokenizer_bytes
    assert receipt["tokenizers"]["bytes"] == {"vocab_size": 257, "merges": 0, "learned_from": None}


def test_token_files_match_the_chunks_and_the_receipt(built):
    root, _, receipt = built
    for name in ("bytes", "bpe300"):
        tok = BPETokenizer.load(root / "out" / "tokenizers" / f"{name}.json")
        for split in build_pretrain.OPEN_SPLITS:
            view = stream.TokenStream(root / "out" / "tokens" / name / split)
            row = receipt["tokens"][name][split]
            assert (view.n_tokens, view.n_bytes, view.n_chunks) == (row["tokens"], row["bytes"], row["chunks"])
            assert view.n_bytes == receipt["splits"][split]["bytes"]
            first = next(stream.iter_chunks(root / "out" / "chunks" / split))
            n = int(view.chunk_tokens[0])
            assert tok.decode(view.segments()[0][1:n].tolist()) == first["text"]
    assert receipt["tokens"]["bytes"]["train"]["bytes_per_token"] == pytest.approx(1.0, abs=0.01)
    assert receipt["tokens"]["bpe300"]["train"]["bytes_per_token"] > 1.5


def digest(directory: Path) -> dict[str, str]:
    return {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(directory.rglob("*")) if p.is_file() and p.name not in ("RECEIPT.json", "LOCK.json")}


def test_a_rebuild_gives_the_same_bytes_and_leaves_the_test_set_alone(built):
    root, raw, receipt = built
    out = root / "out"
    before, lock_before = digest(out), (out / "chunks" / "test" / "LOCK.json").read_text()
    assert build_pretrain.build(raw, out, cfg=CFG) == receipt                       # finished build: nothing happens
    again = build_pretrain.build(list(reversed(raw)), out, cfg=CFG, rebuild=True)   # input order does not matter
    assert digest(out) == before
    assert (out / "chunks" / "test" / "LOCK.json").read_text() == lock_before       # not re-sealed
    assert again["splits"] == receipt["splits"] and again["set_aside"] == receipt["set_aside"]
    assert "train" in build_pretrain.report(again) and "SEALED" in build_pretrain.report(again)


def test_nested_training_prefixes(built):
    root, _, _ = built
    directory = root / "out" / "tokens" / "bytes" / "train"
    small, large = stream.TokenStream(directory, 5_000), stream.TokenStream(directory, 50_000)
    assert small.n_bytes <= 5_000 < large.n_bytes <= 50_000
    assert np.array_equal(small.array(), large.array()[:len(small.array())])
    assert len(set(small.chunk_cik.tolist())) > 5                                   # even the small one mixes companies
