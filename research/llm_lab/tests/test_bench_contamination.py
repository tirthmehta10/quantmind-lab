"""
Tests for the Phase 3.6 contamination scan (bench/contamination.py), on a small dataset tree built in a temporary folder.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_contamination.py
"""

from __future__ import annotations

import json

import pytest

from research.llm_lab.bench import contamination, schema
from research.llm_lab.data.locked import LockedError


def test_words_keep_numbers_whole():
    assert contamination.words("Net cash was $1,181.3 million (2018).") == ["net", "cash", "was", "1,181.3", "million", "2018"]


def test_answer_forms_are_the_ways_a_usd_figure_is_printed():
    assert contamination.answer_forms(1_181_300_000.0) == ["1,181", "1,181,300", "1,181,300,000", "1,181.3"]
    assert contamination.answer_forms(500_000.0) == ["500,000"]           # '0.5', '1' and '500' would match by chance


def _tree(root, train_chunks, sft_train=()):
    for split, chunks in (("train", train_chunks), ("dev", [])):
        d = root / "pretrain" / "v1" / "chunks" / split
        d.mkdir(parents=True)
        (d / "part_00000.jsonl").write_text("".join(json.dumps(c) + "\n" for c in chunks))
    for name in ("sft", "rl"):
        d = root / name / "v1"
        d.mkdir(parents=True)
        (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (sft_train if name == "sft" else ())))
        (d / "dev.jsonl").write_text("")
    return root


def test_a_bench_passage_its_company_and_its_answer_are_found(tmp_path):
    passage = next(s for s in schema.load_scenarios() if s.id == "QMB-002").passages[0]["text"]
    root = _tree(tmp_path, [{"id": "851968_2018.htm#00001", "cik": 851968, "text": "Intro. " + passage},
                            {"id": "1_2018.htm#00001", "cik": 1, "text": "Unrelated text about another company."}])
    r = contamination.scan(root)
    assert r["verbatim"] == {"QMB-002": ["pretrain train: 851968_2018.htm#00001"]}
    assert r["company_records"]["QMB-002"] == {"pretrain train": 1}
    assert r["answer_hits"]["QMB-002"] == ["pretrain train: 851968_2018.htm#00001 has 1,181.3"]
    assert r["markers"] == {}


def test_the_canary_is_found_in_a_conversation(tmp_path):
    record = {"id": "x", "company": "ZZZ", "messages": [{"role": "user", "content": "copied: " + schema.CANARY}]}
    r = contamination.scan(_tree(tmp_path, [], sft_train=[record]))
    assert r["markers"] == {f"sft train: {contamination.CANARY_GUID}": 1, "sft train: quantmind-bench": 1}
    assert r["verbatim"] == {} and r["company_records"] == {}


def test_a_figure_inside_a_longer_number_is_not_a_hit(tmp_path):
    root = _tree(tmp_path, [{"id": "851968_2018.htm#00002", "cik": 851968, "text": "Totals were 21,181.35 and 1,181.30."}])
    assert contamination.scan(root)["answer_hits"] == {}


def test_a_sealed_folder_is_refused(tmp_path):
    root = _tree(tmp_path, [])
    (root / "sft" / "v1" / "LOCK.json").write_text("{}")
    with pytest.raises(LockedError):
        contamination.scan(root)
