"""
Phase 3, part 8: contracts, the table layer and the reference builder, on a
miniature made-up SEC archive (no network, no real companies).

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_build_reference.py
"""

from __future__ import annotations

import json
import zipfile
from datetime import date, datetime, timezone

import pytest

from research.llm_lab.data import build_reference as br
from research.llm_lab.data import contracts, tables
from research.llm_lab.data.sources import sec_edgar


# ------------------------------------------------------------- contracts
def test_contracts_are_well_formed():
    names = [c.name for c in contracts.CONTRACTS]
    assert len(names) == len(set(names))
    for c in contracts.CONTRACTS:
        columns = c.names()
        assert len(columns) == len(set(columns)) and set(c.key) <= set(columns), c.name
        assert c.known_at is None or c.known_at in columns, c.name
        assert set(c.pipelines) <= set(contracts.PIPELINES) and c.status in ("collected", "schema_only"), c.name
        assert (c.status == "schema_only") == bool(c.blocked_by), c.name       # an empty table says why it is empty
        assert all(col.type in ("BIGINT", "INTEGER", "DOUBLE", "VARCHAR", "DATE", "TIMESTAMP", "BOOLEAN") for col in c.columns)
        assert "source" in columns or c.name in ("factor_values", "forecast_targets"), c.name   # derived tables excepted
    time_free = [c.name for c in contracts.CONTRACTS if c.known_at is None]
    assert time_free == ["security_master", "kg_entities"]                      # everything else is point in time
    assert "known_at" in contracts.BY_NAME["kg_edges"].names() and "evidence" in contracts.BY_NAME["kg_edges"].names()
    assert {"published_at", "ingested_at", "licence"} <= set(contracts.BY_NAME["news_items"].names())


def test_relations_factors_and_events_cover_the_brief():
    assert {"SUPPLIES_TO", "CUSTOMER_OF", "COMPETES_WITH", "OPERATES_IN", "EXPOSED_TO", "AFFECTED_BY"} <= set(contracts.RELATIONS)
    assert not any(contracts.RELATIONS[r]["collected"] for r in ("SUPPLIES_TO", "CUSTOMER_OF", "COMPETES_WITH", "EXPOSED_TO"))
    assert all(spec["evidence"] for spec in contracts.RELATIONS.values())
    assert set(contracts.FACTORS) == {"fundamental", "technical", "momentum", "valuation", "sentiment", "macro", "earnings",
                                      "supply_chain", "volatility", "liquidity", "sector"}
    known = set(contracts.BY_NAME)
    assert all(set(reads) <= known for fam in contracts.FACTORS.values() for _, reads in fam.values())
    ready = contracts.factor_readiness({"fundamentals", "macro_series", "events"})
    assert ready["fundamental"]["gross_margin"] and ready["macro"]["cpi_yoy"] and ready["earnings"]["days_since_earnings"]
    assert not ready["momentum"]["return_1m"] and not ready["valuation"]["book_to_price"] and not ready["sentiment"]["news_sentiment_7d"]
    assert contracts.EIGHT_K_EVENTS["2.02"] == "earnings_release"
    assert "### `kg_edges`" in contracts.markdown() and "schema only" in contracts.markdown()


def test_row_checks():
    edge = {"src": "company:1", "relation": "OPERATES_IN", "dst": "sector:Energy", "known_at": "2020-01-01 00:00:00",
            "evidence": "list row", "validation": "validated", "source": "sp500_current"}
    c = contracts.BY_NAME["kg_edges"]
    assert contracts.check(c, edge) == []
    assert contracts.check(c, {**edge, "evidence": ""}) == ["evidence is required"]            # no edge without evidence
    assert contracts.check(c, {**edge, "validation": "probably"})[0].startswith("validation must be one of")
    assert contracts.check(c, {**edge, "validation": "unresolved"}) != []                       # only links may be unresolved
    assert contracts.check(c, {**edge, "weight": 1}) == ["unknown column weight"]


def test_tables_refuse_rows_that_break_the_contract(tmp_path):
    rows = [{"series": "tsy_10y", "date": "2020-01-02", "value": 1.88, "known_on": "2020-01-03", "source": "frb_h15"},
            {"series": "tsy_10y", "date": "2020-01-03", "value": 1.80, "known_on": "2020-01-06", "source": "frb_h15"}]
    assert tables.write("macro_series", rows, tmp_path) == {"table": "macro_series", "rows": 2,
                                                              "bytes": (tmp_path / "macro_series.parquet").stat().st_size}
    con = tables.connect(tmp_path)
    assert tables.query(con, "SELECT value FROM macro_series WHERE known_on <= ? ORDER BY known_on DESC LIMIT 1",
                        [date(2020, 1, 5)]) == [{"value": 1.88}]                               # an as-of read
    assert tables.available(tmp_path) == {"macro_series": 2}
    for bad in ([rows[0], rows[0]], [{**rows[0], "value": None}], [{**rows[0], "extra": 1}],
                [rows[0]] * 1 + [{**rows[1], "known_on": ""}]):
        with pytest.raises(tables.ContractError):
            tables.write("macro_series", bad, tmp_path)
    late = [dict(rows[0], date=f"2021-01-{d:02d}") for d in range(1, 29)] * 50                  # a bad row far down the file
    with pytest.raises(tables.ContractError):
        tables.write("macro_series", late, tmp_path)                                           # duplicates are found by the database


# ------------------------------------------------------- small helpers
def test_document_prefix_and_ticker_key():
    assert br.document_prefix("xlnx-20220101.htm") == "xlnx" and br.document_prefix("twtr-10q_20150930.htm") == "twtr"
    assert br.document_prefix("MSFT-10K_20190630.htm") == "msft" and br.document_prefix("a-20231031.htm") == "a"
    for name in ("d17062d10k.htm", "a201610-k9242016.htm", "form10-k.htm", "q22019-10q.htm", "", None):
        assert br.document_prefix(name) is None, name
    assert br.ticker_key("BRK.B") == "brkb" and br.ticker_key("XLNX") == "xlnx"


def test_session_uses_new_york_time_including_daylight_saving():
    utc = lambda *a: datetime(*a, tzinfo=timezone.utc)
    assert br.session_of(utc(2020, 1, 28, 21, 30)) == "after_close"     # 16:30 in winter (UTC-5)
    assert br.session_of(utc(2020, 7, 28, 20, 30)) == "after_close"     # 16:30 in summer (UTC-4)
    assert br.session_of(utc(2020, 7, 28, 19, 59)) == "market_hours"    # 15:59
    assert br.session_of(utc(2020, 1, 28, 12, 0)) == "before_open"      # 07:00
    assert br.session_of(utc(2020, 1, 28, 14, 30)) == "market_hours"    # 09:30 exactly


# ------------------------------------------------- a miniature SEC archive
def filings(prefix: str, first_year: int, last_year: int, cik: int, extra: list[dict] | None = None) -> dict:
    """Quarterly reports named after `prefix`, newest first, as the SEC's parallel lists."""
    rows = []
    for year in range(first_year, last_year + 1):
        for quarter, month in enumerate((2, 5, 8, 11), start=1):
            form = "10-K" if quarter == 1 else "10-Q"
            name = f"{prefix}-{year}{month:02d}28.htm" if prefix else f"d{year}{quarter}d10k.htm"
            rows.append({"accessionNumber": f"{cik:010d}-{year % 100:02d}-{quarter:06d}", "form": form,
                         "filingDate": f"{year}-{month:02d}-15", "acceptanceDateTime": f"{year}-{month:02d}-15T21:05:00.000Z",
                         "reportDate": f"{year}-{month - 1:02d}-28", "items": "", "primaryDocument": name, "size": 1000})
    rows += extra or []
    rows.sort(key=lambda r: r["filingDate"], reverse=True)
    return {k: [r[k] for r in rows] for k in rows[0]}


def eight_k(cik: int, n: int, day: str, time_utc: str, items: str, filed: str | None = None) -> dict:
    return {"accessionNumber": f"{cik:010d}-99-{n:06d}", "form": "8-K", "filingDate": filed or day,
            "acceptanceDateTime": f"{day}T{time_utc}.000Z", "reportDate": day, "items": items, "primaryDocument": "8k.htm", "size": 500}


def company_facts(cik: int) -> dict:
    return {"cik": cik, "entityName": f"Company {cik}", "facts": {
        "us-gaap": {"Revenues": {"units": {"USD": [
            {"start": "2016-01-01", "end": "2016-12-31", "val": 100, "fy": 2016, "fp": "FY", "form": "10-K", "filed": "2017-02-15", "accn": "a1"},
            {"start": "2016-01-01", "end": "2016-12-31", "val": 100, "fy": 2017, "fp": "FY", "form": "10-K", "filed": "2018-02-15", "accn": "a2"},
            {"start": "2016-01-01", "end": "2016-12-31", "val": 100, "fy": 2017, "fp": "FY", "form": "10-K", "filed": "2018-02-15", "accn": "a2"},
            {"start": "2017-01-01", "end": "2017-12-31", "val": 120, "fy": 2017, "fp": "FY", "form": "10-K", "filed": "2018-02-15", "accn": "a2"}]}},
                    "Assets": {"units": {"USD": [{"end": "2017-12-31", "val": 900, "fy": 2017, "fp": "FY", "form": "10-K", "filed": "2018-02-15", "accn": "a2"}]}},
                    "Goodwill": {"units": {"USD": [{"end": "2017-12-31", "val": 5, "filed": "2018-02-15", "accn": "a2"}]}}},
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [{"end": "2018-01-31", "val": 50, "filed": "2018-02-15", "accn": "a2"}]}}}}}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("reference")
    down = root / "downloads"
    # Membership: AAA all along; OLD leaves in 2018 (delisted, no ticker at the SEC); REUSE belongs to one company
    # until 2017 and to another from 2021; DUP is a prefix two companies used; GONE left no trace at all.
    snapshots = {"2015-06-01": "AAA,OLD,REUSE,DUP,GONE", "2017-03-01": "AAA,OLD,DUP,GONE", "2018-06-01": "AAA,DUP",
                 "2019-01-02": "AAA", "2021-02-01": "AAA,REUSE", "2022-01-03": "AAA,REUSE,NEW"}
    (down / "sp500_membership").mkdir(parents=True)
    (down / "sp500_membership" / "history.csv").write_text(
        "date,tickers\n" + "".join(f'{d},"{t}"\n' for d, t in snapshots.items()))
    (down / "sp500_current").mkdir()
    (down / "sp500_current" / "constituents.csv").write_text(
        "Symbol,Security,GICS Sector,GICS Sub-Industry,Headquarters Location,Date added,CIK,Founded\n"
        "AAA,Triple A,Energy,Oil & Gas,Houston,2000-01-01,11,1990\n"
        "REUSE,New Reuse,Financials,Banks,New York,2021-02-01,44,2019\n"
        "NEW,Newcomer,Health Care,Biotechnology,Boston,2022-01-03,55,2015\n")
    sec = down / "sec_edgar"
    (sec / "bulk").mkdir(parents=True)
    (sec / "company_tickers.json").write_text(json.dumps({
        "0": {"cik_str": 11, "ticker": "AAA", "title": "Triple A"}, "1": {"cik_str": 44, "ticker": "REUSE", "title": "New Reuse"},
        "2": {"cik_str": 55, "ticker": "NEW", "title": "Newcomer"}}))
    companies = {
        11: ("Triple A Corp", ["AAA"], filings("aaa", 2015, 2022, 11, [
            eight_k(11, 1, "2020-01-28", "21:05:00", "2.02,9.01"), eight_k(11, 2, "2020-07-28", "12:00:00", "2.02"),
            eight_k(11, 3, "2020-03-02", "22:45:00", "5.02", filed="2020-03-03"), eight_k(11, 4, "2020-05-05", "15:00:00", "9.01")])),
        22: ("Old Co", [], filings("old", 2015, 2018, 22)),                           # delisted: only its file names say OLD
        33: ("Reuse Original", [], filings("reuse", 2015, 2017, 33)),
        44: ("New Reuse Inc", ["REUSE"], filings("reuse", 2020, 2022, 44)),
        55: ("Newcomer Inc", ["NEW"], filings("", 2021, 2022, 55)),                   # no ticker in its file names
        66: ("Dup One", [], filings("dup", 2015, 2018, 66)), 77: ("Dup Two", [], filings("dup", 2015, 2018, 77)),
        88: ("Bystander", ["BYS"], filings("bys", 2015, 2022, 88)),
    }
    with zipfile.ZipFile(sec / "bulk" / "submissions.zip", "w") as z, zipfile.ZipFile(sec / "bulk" / "companyfacts.zip", "w") as f:
        for cik, (name, tickers, recent) in companies.items():
            doc = {"cik": str(cik), "name": name, "tickers": tickers, "sic": "1311", "sicDescription": "Crude Petroleum",
                   "fiscalYearEnd": "1231", "filings": {"recent": recent, "files": []}}
            if cik == 11:                                                              # an overflow file holds the oldest years
                cut = sum(1 for d in recent["filingDate"] if d >= "2017-01-01")
                older = {k: v[cut:] for k, v in recent.items()}
                doc["filings"] = {"recent": {k: v[:cut] for k, v in recent.items()},
                                  "files": [{"name": "CIK0000000011-submissions-001.json", "filingFrom": "2015-02-15", "filingTo": "2016-11-15"}]}
                z.writestr("CIK0000000011-submissions-001.json", json.dumps(older))
            z.writestr(f"CIK{cik:010d}.json", json.dumps(doc))
            f.writestr(f"CIK{cik:010d}.json", json.dumps(company_facts(cik)))
    (sec / "manifest.jsonl").write_text(json.dumps({"name": "bulk/submissions.zip", "fetched_at": "2022-06-30T01:00:00Z"}) + "\n")
    (down / "frb_h15").mkdir()
    (down / "bls_api").mkdir()
    out = root / "tables"
    import research.llm_lab.data.sources.macro as macro
    original = macro.load
    macro.load = lambda store: [{"series": "tsy_10y", "date": date(2020, 1, 2), "value": 1.88, "known_on": date(2020, 1, 3)},
                                {"series": "cpi_all_nsa", "date": date(2020, 1, 1), "value": 257.9, "known_on": date(2020, 2, 29)}]
    try:
        receipt = br.build(down, out, today=date(2022, 6, 30))
    finally:
        macro.load = original
    return out, receipt


def links(out) -> dict:
    con = tables.connect(out)
    return {(r["ticker"], r["valid_from"].year): r for r in tables.query(con, "SELECT * FROM ticker_links")}


def test_identity_is_decided_by_evidence(built):
    out, receipt = built
    link = links(out)
    aaa = link[("AAA", 2015)]
    assert aaa["cik"] == 11 and aaa["method"] == "current_list" and aaa["validation"] == "validated"
    assert "report files named 'aaa-...'" in aaa["evidence"] and "SEC ticker file agrees" in aaa["evidence"]
    old = link[("OLD", 2015)]                                              # delisted: found through its file names
    assert old["cik"] == 22 and old["method"] == "document_prefix" and old["validation"] == "unverified"
    assert link[("REUSE", 2015)]["cik"] == 33                              # the ticker's first owner ...
    assert link[("REUSE", 2021)]["cik"] == 44                              # ... and its second: not confused
    new = link[("NEW", 2022)]
    assert new["cik"] == 55 and new["validation"] == "validated" and "named" not in new["evidence"]     # list + SEC file
    dup = link[("DUP", 2015)]
    assert dup["cik"] is None and dup["validation"] == "conflict" and "CIK 66" in dup["evidence"] and "CIK 77" in dup["evidence"]
    gone = link[("GONE", 2015)]
    assert gone["cik"] is None and gone["validation"] == "unresolved" and gone["method"] == "none"
    assert receipt["links"]["companies"] == 5 and receipt["links"]["unresolved_tickers"] == 2
    unresolved = json.loads((out / "unresolved_tickers.json").read_text())
    assert {u["ticker"] for u in unresolved} == {"DUP", "GONE"} and all(u["why"] for u in unresolved)


def test_a_reused_ticker_is_not_linked_to_its_new_owner_in_the_past():
    periodic = {44: [(date(2020 + i // 4, 2 + 3 * (i % 4), 15), "10-Q", "reuse") for i in range(12)]}
    row = br.resolve("REUSE", date(2015, 6, 1), date(2017, 3, 1), today=date(2022, 6, 30), current={"REUSE": 44},
                     sec_tickers={"REUSE": 44}, periodic=periodic, by_prefix={"reuse": {44}})
    assert row["cik"] is None and row["validation"] == "unresolved" and "ticker reused?" in row["evidence"]


def test_a_parent_and_the_subsidiary_it_files_with_are_told_apart():
    quarters = [(date(2016 + i // 4, 2 + 3 * (i % 4), 15), "10-Q", "par") for i in range(12)]
    shared = dict(today=date(2022, 6, 30), current={}, periodic={1: quarters, 2: quarters}, by_prefix={"par": {1, 2}})
    tie = br.resolve("PAR", date(2016, 1, 4), date(2018, 12, 1), sec_tickers={}, **shared)
    assert tie["cik"] is None and tie["validation"] == "conflict"
    listed = br.resolve("PAR", date(2016, 1, 4), date(2018, 12, 1), sec_tickers={"PAR": 2}, **shared)
    assert listed["cik"] == 2 and listed["validation"] == "validated" and "SEC ticker file agrees" in listed["evidence"]
    by_proxy = br.resolve("PAR", date(2016, 1, 4), date(2018, 12, 1), sec_tickers={}, proxies=lambda cik, a, b: 3 if cik == 1 else 0, **shared)
    assert by_proxy["cik"] == 1 and by_proxy["validation"] == "unverified" and "proxy statements" in by_proxy["evidence"]
    both = br.resolve("PAR", date(2016, 1, 4), date(2018, 12, 1), sec_tickers={}, proxies=lambda cik, a, b: 3, **shared)
    assert both["cik"] is None and both["validation"] == "conflict"                 # no tie-breaker, no link


def test_membership_filings_and_events(built):
    out, receipt = built
    con = tables.connect(out)
    members = tables.query(con, 'SELECT ticker, cik, start, "end" FROM index_membership ORDER BY ticker, start')
    assert len(members) == 7 and receipt["tables"]["index_membership"]["rows"] == 7
    assert [m["cik"] for m in members if m["ticker"] == "REUSE"] == [33, 44]
    on_2016 = tables.query(con, 'SELECT ticker FROM index_membership WHERE start <= ? AND ("end" IS NULL OR "end" > ?) ORDER BY 1',
                           [date(2016, 6, 1), date(2016, 6, 1)])
    assert [r["ticker"] for r in on_2016] == ["AAA", "DUP", "GONE", "OLD", "REUSE"]       # the index as it was, losers included
    a = tables.query(con, "SELECT count(*) AS n, min(filed) AS first FROM filings WHERE cik = 11 AND form IN ('10-K', '10-Q')")[0]
    assert a == {"n": 32, "first": date(2015, 2, 15)}                                    # the overflow file was read
    assert tables.scalar(con, "SELECT count(*) FROM filings WHERE cik = 88") == 0         # not in the universe: not stored
    events = {e["event_id"].split("-99-")[1]: e for e in tables.query(con, "SELECT * FROM events")}
    assert set(events) == {"000001:2.02", "000002:2.02", "000003:5.02"}                   # item 9.01 (exhibits) is not an event
    winter, summer, late = events["000001:2.02"], events["000002:2.02"], events["000003:5.02"]
    assert winter["event_type"] == "earnings_release" and winter["session"] == "after_close"      # 21:05 UTC = 16:05 New York
    assert summer["session"] == "before_open" and late["event_type"] == "executive_or_director_change"
    assert winter["known_at"] == datetime(2020, 1, 28, 21, 5) and winter["evidence"].endswith("-99-000001")
    assert receipt["acceptance_clock_check"].get("inconsistent", 0) == 0                 # 22:45 UTC = 17:45: dated the next day


def test_fundamentals_keep_every_filed_version_once(built):
    out, receipt = built
    con = tables.connect(out)
    rows = tables.query(con, "SELECT * FROM fundamentals WHERE cik = 11 ORDER BY concept, period_end, filed")
    assert [(r["concept"], r["value"], r["filed"].year) for r in rows] == [
        ("assets", 900.0, 2018), ("revenue", 100.0, 2017), ("revenue", 100.0, 2018), ("revenue", 120.0, 2018),
        ("shares_outstanding", 50.0, 2018)]                                 # the exact repeat is dropped; Goodwill is not a chosen tag
    assert rows[0]["period_start"] is None and rows[1]["period_start"] == date(2016, 1, 1)
    as_of = lambda day: tables.query(con, """SELECT value FROM fundamentals WHERE cik = 11 AND concept = 'revenue' AND filed <= ?
                                             ORDER BY period_end DESC, filed DESC LIMIT 1""", [day])
    assert as_of(date(2017, 2, 14)) == [] and as_of(date(2018, 2, 14)) == [{"value": 100.0}] and as_of(date(2018, 2, 15)) == [{"value": 120.0}]
    assert tables.scalar(con, "SELECT count(DISTINCT cik) FROM fundamentals") == 5
    master = {r["cik"]: r for r in tables.query(con, "SELECT * FROM security_master")}
    assert master[11]["gics_sector"] == "Energy" and master[22]["gics_sector"] is None and master[22]["current_tickers"] is None
    assert master[22]["as_of"] == date(2022, 6, 30) and master[11]["sic"] == 1311
    assert tables.query(con, "SELECT series, source FROM macro_series ORDER BY 1") == [
        {"series": "cpi_all_nsa", "source": "bls_api"}, {"series": "tsy_10y", "source": "frb_h15"}]


def test_coverage_is_counted_in_member_days(built):
    out, receipt = built
    c = receipt["coverage"]
    assert c["2016"]["tickers"] == 5 and c["2016"]["linked_pct"] == pytest.approx(60.0, abs=0.1)      # AAA, OLD, REUSE of five
    assert c["2020"]["tickers"] == 1 and c["2020"]["linked_pct"] == 100.0 and c["2020"]["with_fundamentals_pct"] == 100.0
    assert c["2017"]["linked_pct"] < 60.0 or c["2017"]["tickers"] == 5
    text = br.report(receipt)
    assert "linked %" in text and "2 tickers not linked" in text and "document_prefix" in text


def test_full_filing_index_reads_overflow_files_only_when_needed(built, tmp_path):
    path = tmp_path / "s.zip"
    recent = filings("x", 2020, 2021, 5)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("CIK0000000005.json", json.dumps({"cik": "5", "filings": {"recent": recent, "files": [
            {"name": "CIK0000000005-submissions-001.json", "filingFrom": "2010-01-01", "filingTo": "2012-12-31"}]}}))
        z.writestr("CIK0000000005-submissions-001.json", "this is not JSON and must not be read")
    archive = sec_edgar.BulkArchive(path)
    assert len(sec_edgar.full_filing_index(archive, 5, date(2015, 1, 1))) == 8        # the old overflow file is skipped
    assert sec_edgar.full_filing_index(archive, 6, date(2015, 1, 1)) == [] and archive.ciks() == {5}
    with pytest.raises(json.JSONDecodeError):
        sec_edgar.full_filing_index(archive, 5, date(2011, 1, 1))                     # needed now, so it is opened
