"""
Tests for data/audit.py (Phase 3.7): the dataset inventory reads sealed test sets through their metadata only,
counts duplicates and missing answers correctly, and derives "trained on" from the checkpoints themselves.
"""
import json
import os
import stat

import pytest
import torch

from research.llm_lab.data import audit, locked
from research.llm_lab.data.stream import write_parts
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer


def make_dataset(root, name="sft", version="v1", train=(), dev=(), test=()):
    folder = root / name / version
    folder.mkdir(parents=True)
    for file, records in (("train.jsonl", train), ("dev.jsonl", dev)):
        (folder / file).write_text("".join(json.dumps(r) + "\n" for r in records))
    (folder / "test").mkdir()
    (folder / "test" / "test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in test))
    locked.seal(folder / "test", note="test split for the audit test")
    (folder / "RECEIPT.json").write_text(json.dumps({"dataset": name, "version": version, "records": {}}))
    return folder


def sft(i, dataset="finqa", company="ABC", answer="Answer: 1"):
    return {"id": f"{dataset}:{i}", "dataset": dataset, "company": company, "year": 2010 + i % 3,
            "messages": [{"role": "user", "content": f"q{i % 2}"}, {"role": "assistant", "content": answer}]}


def test_the_audit_never_opens_a_sealed_file(tmp_path):
    folder = make_dataset(tmp_path, train=[sft(0)], dev=[sft(1)], test=[sft(2)])
    data_file = folder / "test" / "test.jsonl"
    os.chmod(data_file, 0)                                                  # any attempt to read it would fail
    try:
        meta = audit.sealed_metadata(folder / "test")
        rows = audit.dataset_rows(tmp_path)
    finally:
        os.chmod(data_file, stat.S_IRUSR)
    assert meta["files"] == 1 and meta["times_opened"] == 0 and meta["note"] == "test split for the audit test"
    assert meta["bytes"] == data_file.stat().st_size
    assert rows[0]["sealed"][0]["path"] == "sft/v1/test" and set(rows[0]["splits"]) == {"train", "dev"}


def test_scanners_refuse_a_sealed_path(tmp_path):
    folder = make_dataset(tmp_path, train=[sft(0)], test=[sft(1)])
    with pytest.raises(locked.LockedError):
        audit.scan_records(folder / "test" / "test.jsonl", "sft")


def test_records_scan_counts_duplicates_across_sources_and_treats_zero_as_an_answer(tmp_path):
    records = [sft(0), sft(2), sft(0, dataset="convfinqa"), sft(1, company=None)]     # sft(0) and sft(2) share q0 and the answer
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    got = audit.scan_records(path, "sft")
    assert got["records"] == 4 and got["duplicate_records"] == 2 and got["duplicates_across_source_datasets"] == 1
    assert got["companies"] == 1 and got["records_without_company"] == 1 and got["missing_answers"] == 0
    tasks = [{"id": "a", "dataset": "finqa", "company": "X", "year": 2010, "prompt": "p", "answer": 0.0},
             {"id": "b", "dataset": "finqa", "company": "X", "year": 2010, "prompt": "p2", "answer": ""}]
    path.write_text("".join(json.dumps(t) + "\n" for t in tasks))
    assert audit.scan_records(path, "rl")["missing_answers"] == 1                    # 0.0 is an answer, "" is not


def test_chunk_scan_separates_copies_under_another_company(tmp_path):
    chunks = [{"id": "1_2019.htm#0", "cik": 1, "year": 2019, "text": "shared co-registrant text"},
              {"id": "2_2019.htm#0", "cik": 2, "year": 2019, "text": "shared co-registrant text"},
              {"id": "1_2019.htm#1", "cik": 1, "year": 2019, "text": "boilerplate"},
              {"id": "1_2019.htm#2", "cik": 1, "year": 2019, "text": "boilerplate"},
              {"id": "3_2019.htm#0", "cik": 3, "year": 2019, "text": "   "}]
    write_parts(chunks, tmp_path / "dev")
    got = audit.scan_chunks(tmp_path / "dev")
    assert (got["chunks"], got["companies"], got["duplicate_chunks"], got["duplicates_under_another_company"], got["empty_chunks"]) == (5, 3, 2, 1, 1)


def test_trained_on_is_read_from_the_checkpoint_vocabulary(tmp_path):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("revenue rose 4%")
    vocab = CharTokenizer.train(corpus.read_text()).vocab_size
    (tmp_path / "ckpt" / "a").mkdir(parents=True)
    torch.save({"model_config": {"vocab_size": vocab, "block_size": 8}, "state_dict": {}, "step": 3}, tmp_path / "ckpt" / "a" / "best.pt")
    torch.save({"model_config": {"vocab_size": 4096, "block_size": 2048}, "state_dict": {}, "step": 9}, tmp_path / "ckpt" / "a" / "other.pt")
    rows = {r["checkpoint"]: r for r in audit.trained_models(tmp_path / "ckpt", corpus)}
    assert rows["a/best.pt"]["trained_on"] == "corpus.txt (character vocabulary matches)"
    assert rows["a/other.pt"]["trained_on"] == "unknown"


def test_the_ladder_needs_evidence_for_every_rung():
    reg = {"sources": {"finqa": {"kind": "dataset", "status": "approved", "training": "allowed", "pipelines": ["sft"]},
                       "fiqa_2018_task2": {"kind": "dataset", "status": "restricted", "training": "research_only", "allowed_purposes": ["evaluation"]},
                       "qlib": {"kind": "framework", "status": "reference", "training": "not_applicable"}}}
    rows = {r["item"]: r for r in audit.ladder(reg, [{"source": "finqa", "files": 3, "bytes": 1e6}], [{"dataset": "sft v1"}], [],
                                              {"result_files": 0, "weight_files": 0})}
    assert rows["finqa"]["rungs"] == ["proposed", "downloaded", "processed"]
    assert rows["fiqa_2018_task2"]["highest"] == "proposed" and rows["fiqa_2018_task2"]["intended_use"] == ["evaluation"]
    assert "qlib" not in rows                                                # frameworks are not data
    assert rows["finance_corpus.txt"]["evidence"]["trained"] == []           # no checkpoints given, none claimed
