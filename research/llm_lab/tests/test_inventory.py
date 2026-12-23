"""The inventory (data/inventory.py) reports what is on disk, including what has gone missing."""

from __future__ import annotations

import json

from research.llm_lab.data import inventory, locked


def test_inventory_counts_what_is_really_there(tmp_path):
    source = tmp_path / "downloads" / "made_up_source"
    source.mkdir(parents=True)
    (source / "a.csv").write_bytes(b"x" * 100)
    (source / "b.csv").write_bytes(b"y" * 50)
    rows = [{"name": "a.csv", "fetched_at": "2026-12-13T10:00:00Z"}, {"name": "b.csv", "fetched_at": "2026-12-14T10:00:00Z"},
            {"name": "a.csv", "fetched_at": "2026-12-16T10:00:00Z"},              # refreshed: still one file
            {"name": "gone.csv", "fetched_at": "2026-12-14T11:00:00Z"}]           # recorded, later deleted by hand
    (source / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    got = inventory.downloads(tmp_path / "downloads")
    assert got == [{"source": "made_up_source", "files": 2, "missing": 1, "fetches": 4, "bytes": 150,
                    "first": "2026-12-13T10:00:00Z", "last": "2026-12-16T10:00:00Z"}]

    data = tmp_path / "datasets" / "sft" / "v1"
    (data / "test").mkdir(parents=True)
    (data / "train.jsonl").write_bytes(b"t" * 400)
    (data / "test" / "test.jsonl").write_bytes(b"s" * 40)
    locked.seal(data / "test", note="made-up test split")
    (data / "RECEIPT.json").write_text(json.dumps({"built_at": "2026-12-17T06:00:00Z", "records": {"train": {"total": 12}, "test": {"total": 3}}}))
    built = inventory.datasets(tmp_path / "datasets")
    assert len(built) == 1 and built[0]["headline"] == "train 12, test 3" and built[0]["bytes"] >= 440
    assert built[0]["sealed_test_sets"] == 1 and built[0]["times_opened"] == 0 and built[0]["untouched"]
    locked.open_locked(data / "test", reason="final evaluation of the finished model", who="test suite")
    assert inventory.datasets(tmp_path / "datasets")[0]["times_opened"] == 1      # every sanctioned read shows up here
    text = inventory.report(tmp_path / "downloads", tmp_path / "datasets")
    assert "1 recorded files are gone" in text and "sealed, opened 1x" in text and "train 12, test 3" in text


def test_headlines_for_every_receipt_shape():
    assert inventory.headline({"tables": {"filings": {"rows": 1200}}}) == "filings 1,200"
    assert inventory.headline({"splits": {"train": {"chunks": 10, "bytes": 2_500_000}}}) == "train 10 chunks / 2.5 MB"
    assert inventory.headline({"tasks": {"train": {"total": 7}}}) == "train 7"
    assert inventory.headline({"factor_values": {"rows": 9}, "dates": {"count": 3}}) == "factor_values 9 rows over 3 dates"
    assert inventory.headline({}) == "no counts in the receipt"
    # the Phase 3.7 shapes: one total, a conversion, a corrections table, and lists of ids
    assert inventory.headline({"records": 100}) == "records 100"
    assert inventory.headline({"stats": {"train": {"records": 10, "valid": 9}}}) == "train 9 of 10 valid"
    assert inventory.headline({"revenue_groups": 26480, "fact_flags": {"a": 84, "b": 549}}) == "revenue_groups 26,480, fact flags 633"
    assert inventory.headline({"counts": {"pretrain_dev_ciks": 2, "qa_dev_ids": 347}}) == "pretrain_dev_ciks 2, qa_dev_ids 347"
