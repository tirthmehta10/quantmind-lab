"""
Incremental ingestion (data/ingest.py) and the pieces it rests on: the SEC's
daily index, and fresh per-company files taking precedence over the nightly
archive. No network: the SEC client and the table builder are stand-ins.
"""

from __future__ import annotations

import ast
import json
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from research.llm_lab.data import build_reference, ingest, tables
from research.llm_lab.data.sources import sec_edgar
from research.llm_lab.data.store import FetchError

D = date
INDEX = """Description:           Daily Index of EDGAR Dissemination Feed by Form Type
Date:                  Dec 15, 2026

CIK|Company Name|Form Type|Date Filed|File Name
--------------------------------------------------------------------------------
1|Alpha Corp|8-K|20261215|edgar/data/1/0000000001-26-000007.txt
1|Alpha Corp|10-Q|20261215|edgar/data/1/0000000001-26-000008.txt
2|Beta Inc|4|20261215|edgar/data/2/0000000002-26-000031.txt
3|Gamma Bank|8-K|2026-12-15|edgar/data/3/0000000003-26-000002.txt
77|Not In The Universe|10-K|20261215|edgar/data/77/0000000077-26-000001.txt
a broken line without the right number of fields
"""


def test_the_daily_index_is_read_line_by_line():
    rows = sec_edgar.parse_daily_index(INDEX)
    assert [(r["cik"], r["form"]) for r in rows] == [(1, "8-K"), (1, "10-Q"), (2, "4"), (3, "8-K"), (77, "10-K")]
    assert rows[0]["filed"] == rows[3]["filed"] == D(2026, 12, 15)                           # both ways of writing the date
    assert rows[0]["name"] == "Alpha Corp" and rows[0]["file"].endswith("0000000001-26-000007.txt")
    changed = ingest.changed_companies(rows, {1, 2, 3})
    assert changed == {1: {"8-K", "10-Q"}, 3: {"8-K"}}                                       # an insider form (4) is not news here


def test_business_days_and_the_first_cursor(tmp_path):
    assert ingest.business_days(D(2026, 12, 10), D(2026, 12, 15)) == [D(2026, 12, 11), D(2026, 12, 14), D(2026, 12, 15)]
    assert ingest.business_days(D(2026, 12, 15), D(2026, 12, 15)) == []
    (tmp_path / "RECEIPT.json").write_text(json.dumps({"sec_archive_day": "2026-12-14"}))
    assert ingest.start_cursor({}, tmp_path) == D(2026, 12, 12)                              # two days of overlap, deduplicated later
    assert ingest.start_cursor({"cursor": "2026-12-16"}, tmp_path) == D(2026, 12, 16)


def filings(recent: list[tuple], files: list[dict] | None = None, cik: int = 1) -> dict:
    cols = {"accessionNumber": [r[0] for r in recent], "form": [r[1] for r in recent], "filingDate": [r[2] for r in recent],
            "acceptanceDateTime": [r[2] + "T21:00:00.000Z" for r in recent], "reportDate": [r[2] for r in recent],
            "items": ["" for _ in recent], "primaryDocument": ["doc.htm" for _ in recent], "size": [1 for _ in recent]}
    return {"cik": str(cik), "name": "Alpha Corp", "filings": {"recent": cols, "files": files or []}}


def test_a_fresh_company_file_sits_on_top_of_the_archive(tmp_path):
    bulk = tmp_path / "submissions.zip"
    with zipfile.ZipFile(bulk, "w") as z:
        z.writestr("CIK0000000001.json", json.dumps(filings([("a-2", "10-Q", "2026-10-30"), ("a-1", "10-K", "2026-02-10")])))
        z.writestr("CIK0000000002.json", json.dumps(filings([("b-1", "10-K", "2026-03-01")], cik=2)))
    fresh = tmp_path / "CIK0000000001.json"                                 # downloaded today: one new filing, and the oldest
    fresh.write_text(json.dumps(filings([("a-3", "8-K", "2026-12-15"), ("a-2", "10-Q", "2026-10-30")])))   # one has scrolled out
    plain = sec_edgar.BulkArchive(bulk)
    layered = sec_edgar.BulkArchive(bulk, {1: fresh})
    since = D(2026, 1, 1)
    assert [r["accession"] for r in sec_edgar.full_filing_index(plain, 1, since)] == ["a-1", "a-2"]
    assert [r["accession"] for r in sec_edgar.full_filing_index(layered, 1, since)] == ["a-1", "a-2", "a-3"]    # new added, old kept
    assert layered.read(1)["filings"]["recent"]["accessionNumber"][0] == "a-3" and layered.archived(1) == plain.read(1)
    assert [r["accession"] for r in sec_edgar.full_filing_index(layered, 2, since)] == ["b-1"]
    assert layered.has(1) and layered.ciks() == {1, 2}


def test_only_files_newer_than_the_archive_may_override_it(tmp_path):
    class Store:
        def __init__(self, rows):
            self.rows = rows

        def manifest(self, source_id):
            return self.rows

        def path(self, source_id, name):
            return tmp_path / name

    (tmp_path / "submissions").mkdir()
    for cik in (1, 2):
        (tmp_path / "submissions" / f"CIK{cik:010d}.json").write_text("{}")
    rows = [{"name": "submissions/CIK0000000001.json", "fetched_at": "2026-12-13T10:00:00Z"},      # older than the archive
            {"name": "bulk/submissions.zip", "fetched_at": "2026-12-14T08:00:00Z"},
            {"name": "submissions/CIK0000000002.json", "fetched_at": "2026-12-16T07:00:00Z"},
            {"name": "submissions/CIK0000000003.json", "fetched_at": "2026-12-16T07:00:01Z"},      # in the manifest, gone from disk
            {"name": "companyfacts/CIK0000000002.json", "fetched_at": "2026-12-16T07:00:02Z"}]
    assert build_reference.fresher_than_archive(Store(rows), "submissions") == {2: tmp_path / "submissions" / "CIK0000000002.json"}


# ------------------------------------------------------------- the run itself
def write_tables(directory: Path, n_filings: int, link_cik: int = 1) -> dict:
    filing = lambda i: {"cik": 1, "accession": f"acc-{i}", "form": "8-K", "filed": "2026-12-01", "accepted_at": "2026-12-01 21:00:00",
                        "period": None, "items": None, "primary_document": None, "size": None, "source": "sec_edgar"}
    written = [tables.write("filings", [filing(i) for i in range(n_filings)], directory),
               tables.write("ticker_links", [{"ticker": "AAA", "cik": link_cik, "valid_from": "2016-01-04", "valid_to": None,
                                              "method": "current_list", "evidence": "made up", "validation": "validated",
                                              "source": "sp500_membership"}], directory),
               tables.write("security_master", [{"cik": c, "name": f"Company {c}", "sic": None, "sic_description": None,
                                                 "fiscal_year_end": None, "current_tickers": None, "gics_sector": None,
                                                 "gics_sub_industry": None, "has_xbrl_facts": True, "as_of": "2026-12-14",
                                                 "source": "sec_edgar"} for c in (1, 2, 3)], directory)]
    (Path(directory) / "RECEIPT.json").write_text(json.dumps({"sec_archive_day": "2026-12-14"}))
    return {"tables": {w["table"]: {"rows": w["rows"]} for w in written}}


class Client:
    """Stands in for SecClient: 15 December has an index, 16 December does not (a holiday, or not published yet)."""

    def __init__(self):
        self.calls = []

    def daily_index(self, day):
        if day != D(2026, 12, 15):
            raise FetchError(f"sec_edgar/master.{day}: HTTP 403 from www.sec.gov")
        return sec_edgar.parse_daily_index(INDEX)

    def submissions(self, cik, refresh=False):
        self.calls.append(("submissions", cik, refresh))

    def company_facts(self, cik, refresh=False):
        self.calls.append(("facts", cik, refresh))


def test_collect_fetches_only_the_companies_that_filed():
    client = Client()
    got = ingest.collect(client, [D(2026, 12, 14), D(2026, 12, 15), D(2026, 12, 16)], {1, 2, 3})
    assert client.calls == [("submissions", 1, True), ("facts", 1, True), ("submissions", 3, True)]   # facts only after a 10-Q
    assert got["days_read"] == ["2026-12-15"] and len(got["days_without_index"]) == 2 and got["cursor"] == "2026-12-15"
    pilot = ingest.collect(Client(), [D(2026, 12, 15)], {1, 2, 3}, max_companies=1)
    assert pilot["companies_fetched"] == 1 and not pilot["complete"] and pilot["cursor"] is None        # a pilot never moves the cursor


def test_a_good_run_is_promoted_and_a_bad_one_changes_nothing(tmp_path):
    live, state = tmp_path / "reference" / "v1", tmp_path / "ingest"
    write_tables(live, n_filings=5)
    collected = lambda days, ciks: ingest.collect(Client(), days, ciks)
    good = ingest.run(D(2026, 12, 17), collect_fn=collected, build_fn=lambda staging: write_tables(staging, 7),
                      reference=live, state_dir=state, downstream=(lambda: {"feature tables": "rebuilt"},))
    assert good["promoted"] and good["rows_added"] == {"filings": 2} and good["downstream"] == [{"feature tables": "rebuilt"}]
    assert tables.available(live)["filings"] == 7 and tables.available(live.with_name("previous"))["filings"] == 5   # one step back kept
    assert good["cursor_before"] == "2026-12-12" and good["cursor_after"] == "2026-12-15"

    shrunk = ingest.run(D(2026, 12, 18), collect_fn=collected, build_fn=lambda staging: write_tables(staging, 3),
                        reference=live, state_dir=state, downstream=(lambda: pytest.fail("no downstream step after a rejected run"),))
    assert not shrunk["promoted"] and tables.available(live)["filings"] == 7 and not live.with_name("staging").exists()
    failed = {c["check"] for c in shrunk["rejected_because"]}
    assert failed == {"filings did not shrink", "no recorded filing disappeared"}
    assert shrunk["cursor_after"] == "2026-12-15"                                           # nothing gained, nothing skipped

    moved = ingest.run(D(2026, 12, 18), collect_fn=collected, build_fn=lambda staging: write_tables(staging, 7, link_cik=2),
                       reference=live, state_dir=state)
    assert [c["check"] for c in moved["rejected_because"]] == ["no checked company link changed"]
    saved = ingest.load_state(state)
    assert saved["runs"] == 3 and saved["last_result"] == "rejected" and saved["cursor"] == "2026-12-15"
    assert len((state / "log.jsonl").read_text().splitlines()) == 3 and "FAIL no checked company link changed" in ingest.status(state)


def test_verify_refuses_dates_in_the_future(tmp_path):
    write_tables(tmp_path / "live", 2)
    write_tables(tmp_path / "staging", 2)
    early = datetime(2026, 11, 30, tzinfo=timezone.utc)                                     # before the filings were accepted
    checks = {c["check"]: c["ok"] for c in ingest.verify(tmp_path / "staging", tmp_path / "live", now=early)}
    assert checks["no filing is dated in the future"] is False and checks["filings did not shrink"] is True
    assert all(c["ok"] for c in ingest.verify(tmp_path / "staging", tmp_path / "live"))


def test_ingestion_cannot_reach_the_training_code():
    tree = ast.parse(Path(ingest.__file__).read_text(encoding="utf-8"))
    imported = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module:
            imported |= {n.module} | {f"{n.module}.{a.name}" for a in n.names}
        elif isinstance(n, ast.Import):
            imported |= {a.name for a in n.names}
    lab = {m for m in imported if m.startswith("research.llm_lab")}
    banned = ("research.llm_lab.training", "research.llm_lab.models", "research.llm_lab.tokenizer", "research.llm_lab.eval",
              "research.llm_lab.data.build_pretrain", "research.llm_lab.data.build_sft", "research.llm_lab.data.build_rl")
    assert lab and not [m for m in lab if m.startswith(banned)]
    assert "torch" not in imported and "mlx" not in imported
