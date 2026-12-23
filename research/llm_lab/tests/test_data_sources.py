"""
Phase 3, part 1: the source registry (licence gate), the raw store, and the
source adapters. Nothing here touches the network: downloads go through a fake
connection, and parsers run on small hand-written files.

Run from the repository root:
    .venv-research/bin/python -m pytest research/llm_lab/tests/test_data_sources.py
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
from datetime import date
from pathlib import Path

import pytest

from research.llm_lab.data import registry
from research.llm_lab.data.registry import LicenceError
from research.llm_lab.data.sources import edgar_corpus, macro, membership, qa, sec_edgar
from research.llm_lab.data.store import (ASK_ABOVE_BYTES, DEFAULT_USER_AGENT, REPO_ROOT, BudgetError, FetchError,
                                         RawStore, SameSiteRedirects, env_value, sha256_file, site_of)

LAB = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ helpers
class FakeResponse:
    def __init__(self, body: bytes, headers: dict | None = None, status: int = 200) -> None:
        self._body, self._pos, self.status = body, 0, status
        self.headers = {"Content-Length": str(len(body)), **(headers or {})}

    def read(self, n: int = -1) -> bytes:
        end = len(self._body) if n < 0 else min(len(self._body), self._pos + n)
        block, self._pos = self._body[self._pos:end], end
        return block

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeNet:
    """Stands in for urlopen: answers from a dict of url -> body (or a list of answers used in turn)."""

    def __init__(self, answers: dict) -> None:
        self.answers, self.calls = answers, []

    def __call__(self, request):
        self.calls.append(request)
        answer = self.answers[request.full_url]
        if isinstance(answer, list):
            answer = answer.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, FakeResponse) else FakeResponse(answer)


def http_error(code: int, headers: dict | None = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.org/x", code, "error", headers or {}, None)


class FakeTime:
    def __init__(self) -> None:
        self.now, self.slept = 100.0, []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


REG = {"sources": {
    "open": {"title": "Open set", "kind": "dataset", "url": "https://example.org/open", "licence": "MIT",
             "provenance": "made up", "training": "allowed", "redistribution": "attribution", "status": "approved",
             "pipelines": ["pretraining"], "evidence": "test", "decision": "use it"},
    "nc": {"title": "Research-only set", "kind": "dataset", "url": "https://example.org/nc", "licence": "CC-BY-NC-SA",
           "provenance": "made up", "training": "research_only", "redistribution": "share_alike",
           "status": "restricted", "allowed_purposes": ["sft"], "evidence": "test", "decision": "research only"},
    "banned": {"title": "Forbidden", "kind": "service", "url": "https://example.org/b", "licence": "terms",
               "provenance": "made up", "training": "prohibited", "redistribution": "prohibited",
               "status": "rejected", "evidence": "test", "decision": "terms forbid machine learning"},
    "sec_edgar": {"title": "SEC", "kind": "service", "url": "https://sec.example", "licence": "public",
                  "provenance": "made up", "training": "allowed", "redistribution": "allowed", "status": "approved",
                  "pipelines": ["quant", "lookup"], "evidence": "test", "decision": "use it"},
}}


def make_store(tmp_path, answers, **kwargs) -> tuple[RawStore, FakeNet, FakeTime]:
    net, clock = FakeNet(answers), FakeTime()
    store = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=REG, **kwargs)
    return store, net, clock


# ----------------------------------------------------------------- registry
def test_the_registry_file_is_well_formed():
    assert registry.validate() == []


def test_gate_refuses_unknown_rejected_undecided_and_reference_sources():
    for source in ("not_registered", "fred", "stooq", "alpaca", "yahoo_finance", "qlib", "fin_r1"):
        with pytest.raises(LicenceError):
            registry.require(source, "quant")


def test_fred_is_rejected_because_its_terms_forbid_machine_learning():
    entry = registry.load()["sources"]["fred"]
    assert entry["status"] == "rejected" and entry["training"] == "prohibited"
    assert "machine learning" in entry["evidence"]
    with pytest.raises(LicenceError, match="fred"):
        registry.require("fred", "evaluation")          # not even for evaluation


def test_gate_allows_an_approved_source_and_returns_its_entry():
    assert registry.require("edgar_corpus", "pretraining")["licence"] == "Apache-2.0"
    assert registry.require("frb_h15", "quant")["status"] == "approved"


def test_restricted_source_is_limited_to_its_listed_purposes():
    assert registry.require("financebench", "evaluation")["status"] == "restricted"
    with pytest.raises(LicenceError):
        registry.require("financebench", "sft")          # a benchmark must never be trained on
    assert registry.require("nc", "sft", reg=REG)["training"] == "research_only"
    with pytest.raises(LicenceError):
        registry.require("nc", "sft", reg=REG, research_only_ok=False)   # a commercial project could not use it


def test_training_and_redistribution_are_checked_separately():
    reg = json.loads(json.dumps(REG))
    reg["sources"]["open"].update(training="unclear", redistribution="prohibited")
    assert registry.require("open", "evaluation", reg=reg)
    with pytest.raises(LicenceError):
        registry.require("open", "pretraining", reg=reg)
    with pytest.raises(LicenceError):
        registry.require("open", "redistribution", reg=reg)
    assert registry.require("open", "redistribution", reg=REG)
    with pytest.raises(ValueError):
        registry.require("open", "world domination", reg=REG)


def test_a_dataset_inherits_the_most_restrictive_terms_of_its_sources():
    summary = registry.licence_summary(["open", "nc"], reg=REG)
    assert summary["training"] == "research_only" and summary["redistribution"] == "share_alike"
    assert registry.licence_summary(["open"], reg=REG)["training"] == "allowed"
    assert len(summary["attribution"]) == 2 and "MIT" in summary["attribution"][0]


def test_validate_reports_each_kind_of_mistake():
    reg = json.loads(json.dumps(REG))
    reg["sources"]["open"].update(training="unclear")                    # approved for training, yet unclear
    reg["sources"]["nc"].pop("allowed_purposes")                         # restricted without a list
    reg["sources"]["banned"].update(status="maybe")                      # unknown status
    reg["sources"]["sec_edgar"].pop("licence")                           # missing field
    problems = "\n".join(registry.validate(reg))
    for expected in ("open: approved for a training pipeline", "nc: restricted sources must list",
                     "banned: status 'maybe'", "sec_edgar: missing 'licence'"):
        assert expected in problems


def test_only_the_store_opens_connections_and_no_code_points_at_fred():
    """The licence gate lives in store.py, so no other lab module may reach the network by itself."""
    for path in LAB.rglob("*.py"):
        if "tests" in path.parts or path.name == "store.py":
            continue
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"urlopen|import requests|http\.client|import httpx|import socket", source), path
        assert "stlouisfed.org" not in source, path


# -------------------------------------------------------------------- store
def test_fetch_stores_the_file_its_hash_and_a_manifest_line(tmp_path):
    body = b"date,value\n2026-01-02,4.2\n"
    store, net, _ = make_store(tmp_path, {"https://example.org/a.csv": FakeResponse(body, {"ETag": "abc"})})
    got = store.fetch("open", "a.csv", "https://example.org/a.csv", purpose="pretraining", max_bytes=1000)
    assert got.path.read_bytes() == body and got.bytes == len(body) and not got.from_cache
    assert got.sha256 == hashlib.sha256(body).hexdigest() == sha256_file(got.path)
    assert not list((tmp_path / "raw" / "open").glob("*.part"))
    (row,) = store.manifest("open")
    assert row["url"] == "https://example.org/a.csv" and row["sha256"] == got.sha256 and row["bytes"] == len(body)
    assert row["licence"] == "MIT" and row["etag"] == "abc" and row["purpose"] == "pretraining"
    assert store.spent == len(body) and store.verify() == []


def test_a_stored_file_is_not_downloaded_again_unless_refreshed(tmp_path):
    store, net, _ = make_store(tmp_path, {"https://example.org/a": [b"one", b"two"]})
    first = store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=10)
    again = store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=10)
    assert again.from_cache and again.sha256 == first.sha256 and len(net.calls) == 1
    new = store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=10, refresh=True)
    assert new.path.read_bytes() == b"two" and len(store.manifest("open")) == 2      # history is kept
    assert store.latest("open", "a")["sha256"] == new.sha256 and store.verify() == []


def test_an_empty_answer_is_retried_and_never_replaces_a_stored_file(tmp_path):
    url = "https://example.org/a"
    store, net, clock = make_store(tmp_path, {url: [b"good", b"", b"", b"", b"", b"", b"better"]})
    first = store.fetch("open", "a", url, purpose="pretraining", max_bytes=10)
    with pytest.raises(FetchError, match="empty body 4 times"):                      # 1 try + 3 retries, all empty
        store.fetch("open", "a", url, purpose="pretraining", max_bytes=10, refresh=True)
    assert first.path.read_bytes() == b"good" and len(store.manifest("open")) == 1   # file and manifest untouched
    assert store.verify() == [] and not first.path.with_name("a.part").exists()
    assert clock.slept[-3:] == [1.0, 2.0, 4.0]                                      # it waited between tries
    new = store.fetch("open", "a", url, purpose="pretraining", max_bytes=10, refresh=True)   # one empty, then a body
    assert new.path.read_bytes() == b"better" and len(store.manifest("open")) == 2


def test_the_licence_gate_runs_before_any_connection(tmp_path):
    store, net, _ = make_store(tmp_path, {})
    for source, purpose in (("banned", "quant"), ("unknown", "quant"), ("nc", "pretraining")):
        with pytest.raises(LicenceError):
            store.fetch(source, "x", "https://example.org/x", purpose=purpose, max_bytes=10)
    assert net.calls == [] and not (tmp_path / "raw").exists()


@pytest.mark.parametrize("announce", [True, False])
def test_a_response_larger_than_declared_is_aborted_and_removed(tmp_path, announce):
    response = FakeResponse(b"x" * 5000)
    if not announce:
        response.headers.pop("Content-Length")           # the server does not say how big it is
    store, _, _ = make_store(tmp_path, {"https://example.org/big": response})
    with pytest.raises(BudgetError):
        store.fetch("open", "big", "https://example.org/big", purpose="pretraining", max_bytes=1000)
    assert store.manifest("open") == [] and list((tmp_path / "raw" / "open").iterdir()) == []


def test_the_total_budget_stops_before_connecting(tmp_path):
    store, net, _ = make_store(tmp_path, {"https://example.org/a": b"x" * 600, "https://example.org/b": b"y" * 600},
                               budget_bytes=1000)
    store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=600)
    with pytest.raises(BudgetError, match="Ask the user"):
        store.fetch("open", "b", "https://example.org/b", purpose="pretraining", max_bytes=600)
    assert len(net.calls) == 1
    assert ASK_ABOVE_BYTES == 2 * 1024**3


def test_a_download_with_the_wrong_hash_is_rejected(tmp_path):
    store, _, _ = make_store(tmp_path, {"https://example.org/a": b"tampered"})
    with pytest.raises(FetchError, match="SHA-256"):
        store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=100,
                    expect_sha256=hashlib.sha256(b"original").hexdigest())
    assert not store.path("open", "a").exists() and store.manifest("open") == []
    good = hashlib.sha256(b"tampered").hexdigest()
    got = store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=100, expect_sha256=good)
    assert store.latest("open", "a")["sha256_checked_against_publisher"] is True and got.sha256 == good


def test_pacing_is_shared_by_every_process_that_uses_the_store_directory(tmp_path):
    """Two separate store objects stand in for two worker processes: the second one waits for the first one's request."""
    clock = FakeTime()
    net = FakeNet({"https://data.sec.example/a": b"a", "https://www.sec.example/b": b"b"})
    worker_1 = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=REG, min_interval=0.5)
    worker_2 = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=REG, min_interval=0.5)
    worker_1.fetch("open", "a", "https://data.sec.example/a", purpose="pretraining", max_bytes=10)
    assert clock.slept == []
    worker_2.fetch("open", "b", "https://www.sec.example/b", purpose="pretraining", max_bytes=10)   # same site, other host
    assert clock.slept == [pytest.approx(0.5)]
    assert site_of("https://data.sec.gov/x") == site_of("https://www.sec.gov/y") == "sec.gov"
    clock.now += 10                                         # long after: no wait
    worker_1.fetch("open", "c", "https://data.sec.example/a", purpose="pretraining", max_bytes=10)
    assert len(clock.slept) == 1
    (tmp_path / "raw" / ".rate" / "sec.example").write_text(repr(clock.now + 3600))      # a clock that jumped back
    worker_2.fetch("open", "d", "https://data.sec.example/a", purpose="pretraining", max_bytes=10)
    assert clock.slept[-1] == pytest.approx(0.5)            # waits one interval, never an hour


def test_probe_reports_the_size_without_downloading(tmp_path):
    store, net, _ = make_store(tmp_path, {"https://example.org/big.zip": FakeResponse(b"", {"Content-Length": "1300000000"})})
    info = store.probe("open", "https://example.org/big.zip", purpose="pretraining")
    assert info["bytes"] == 1_300_000_000 and net.calls[0].get_method() == "HEAD"
    assert store.spent == 0 and store.manifest("open") == []
    with pytest.raises(LicenceError):
        store.probe("banned", "https://example.org/big.zip", purpose="quant")


def test_a_private_header_is_not_carried_to_another_site():
    import urllib.request
    handler = SameSiteRedirects()
    request = urllib.request.Request("https://www.sec.gov/a", headers={"User-Agent": "Some Person person@example.org"})
    with pytest.raises(urllib.error.HTTPError, match="another site"):
        handler.redirect_request(request, None, 302, "Found", {}, "https://tracker.example.com/a")
    same = handler.redirect_request(request, None, 302, "Found", {}, "https://data.sec.gov/a")
    assert same.full_url == "https://data.sec.gov/a"


def test_env_value_reads_one_key_and_prefers_the_environment(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text('# comment\nBOT_SECRET=do-not-read\nexport OTHER = plain value \nSEC_USER_AGENT="Some Person person@example.org"\nEMPTY=\n')
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.delenv("BOT_SECRET", raising=False)
    assert env_value("SEC_USER_AGENT", env) == "Some Person person@example.org"
    assert env_value("OTHER", env) == "plain value" and env_value("EMPTY", env) is None and env_value("MISSING", env) is None
    import os
    assert "BOT_SECRET" not in os.environ                   # reading one key does not load the rest of the file
    monkeypatch.setenv("SEC_USER_AGENT", "From Environment env@example.org")
    assert env_value("SEC_USER_AGENT", env) == "From Environment env@example.org"
    assert env_value("SEC_USER_AGENT", tmp_path / "no-such-file") == "From Environment env@example.org"


def test_the_env_file_is_ignored_by_git_and_no_contact_is_written_into_the_lab():
    ignore = (REPO_ROOT / ".gitignore").read_text().splitlines()
    assert ".env" in ignore
    contact = env_value("SEC_USER_AGENT")
    addresses = re.compile(r"[A-Za-z0-9._%+-]+@(?!example\.(?:org|com))[A-Za-z0-9-]+\.[A-Za-z]{2,}")
    for path in LAB.rglob("*"):
        if path.suffix not in (".py", ".json", ".md", ".txt", ".jsonl") or "artifacts" in path.parts or "downloads" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if contact:
            assert contact not in text, path
        if path.suffix == ".py":
            assert not addresses.search(text), f"{path}: an e-mail address is written into the code"


def test_requests_to_one_host_are_spaced_out(tmp_path):
    store, _, clock = make_store(tmp_path, {"https://a.org/1": b"1", "https://a.org/2": b"2", "https://b.org/1": b"3"},
                                 min_interval=0.5)
    store.fetch("open", "1", "https://a.org/1", purpose="pretraining", max_bytes=10)
    store.fetch("open", "3", "https://b.org/1", purpose="pretraining", max_bytes=10)     # another host: no wait
    assert clock.slept == []
    store.fetch("open", "2", "https://a.org/2", purpose="pretraining", max_bytes=10)     # same host: wait
    assert clock.slept == [pytest.approx(0.5)]


def test_temporary_errors_are_retried_and_refusals_are_not(tmp_path):
    store, net, clock = make_store(tmp_path, {
        "https://example.org/flaky": [http_error(503), http_error(429, {"Retry-After": "7"}), b"ok"],
        "https://example.org/refused": [http_error(403), b"never read"],
        "https://example.org/down": [http_error(500)] * 4,
    }, min_interval=0.0)
    assert store.fetch("open", "f", "https://example.org/flaky", purpose="pretraining", max_bytes=10).bytes == 2
    assert clock.slept == [1.0, 7.0]                      # 2**0 after the 503, then the server's Retry-After
    before = len(net.calls)
    with pytest.raises(FetchError, match="HTTP 403"):
        store.fetch("open", "r", "https://example.org/refused", purpose="pretraining", max_bytes=10)
    assert len(net.calls) == before + 1                   # a refusal is not retried
    with pytest.raises(FetchError, match="HTTP 500"):
        store.fetch("open", "d", "https://example.org/down", purpose="pretraining", max_bytes=10)
    assert store.requests == 3 + 1 + 4


def test_verify_notices_changed_and_missing_files(tmp_path):
    store, _, _ = make_store(tmp_path, {"https://example.org/a": b"aaaa", "https://example.org/b": b"bbbb"})
    a = store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=10)
    b = store.fetch("open", "b", "https://example.org/b", purpose="pretraining", max_bytes=10)
    a.path.write_bytes(b"aaaX")                            # same size, different content
    b.path.unlink()
    problems = store.verify()
    assert any("open/a" in p and "differs" in p for p in problems) and any("open/b" in p and "missing" in p for p in problems)


def test_a_file_name_cannot_leave_the_store(tmp_path):
    store, _, _ = make_store(tmp_path, {})
    with pytest.raises(ValueError):
        store.path("open", "../../outside.txt")
    assert store.path("open", "sub/dir/file.json").is_relative_to(tmp_path / "raw" / "open")


def test_the_client_name_is_generic_and_a_contact_never_reaches_the_manifest(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_LAB_USER_AGENT", raising=False)
    store, net, _ = make_store(tmp_path, {"https://example.org/a": b"a", "https://example.org/b": b"b"})
    store.fetch("open", "a", "https://example.org/a", purpose="pretraining", max_bytes=10)
    assert net.calls[0].get_header("User-agent") == DEFAULT_USER_AGENT
    assert "@" not in DEFAULT_USER_AGENT
    store.fetch("open", "b", "https://example.org/b", purpose="pretraining", max_bytes=10,
                headers={"User-Agent": "Some Person person@example.org"})
    assert net.calls[1].get_header("User-agent") == "Some Person person@example.org"
    assert "person@example.org" not in store.manifest_path("open").read_text()


# --------------------------------------------------------------- membership
MEMBERSHIP_CSV = '''date,tickers
2015-12-31,"AAA,BBB,CCC"
2016-06-01,"AAA,CCC,DDD"
2017-03-15,"AAA,BBB,DDD"
2017-03-20,"AAA,BBB,DDD"
'''


@pytest.fixture
def history(tmp_path) -> membership.Membership:
    p = tmp_path / "history.csv"
    p.write_text(MEMBERSHIP_CSV)
    return membership.Membership.from_csv(p)


def test_membership_answers_who_was_in_the_index_on_a_day(history):
    assert history.on(date(2016, 5, 31)) == {"AAA", "BBB", "CCC"}       # the day before a change: the old list
    assert history.on(date(2016, 6, 1)) == {"AAA", "CCC", "DDD"}        # the day of the change: the new list
    assert history.on(date(2030, 1, 1)) == {"AAA", "BBB", "DDD"}        # after the last snapshot: the newest list
    with pytest.raises(ValueError):
        history.on(date(2015, 1, 1))                                     # before the first snapshot: unknown


def test_the_survivorship_free_universe_keeps_companies_that_left(history):
    assert history.ever(date(2016, 1, 1)) == {"AAA", "BBB", "CCC", "DDD"}     # CCC left in 2017 but still counts
    assert history.ever(date(2017, 3, 16)) == {"AAA", "BBB", "DDD"}
    assert history.ever(date(2016, 1, 1), date(2016, 12, 31)) == {"AAA", "BBB", "CCC", "DDD"}


def test_changes_and_intervals(history):
    assert history.changes() == [
        {"date": date(2016, 6, 1), "added": ["DDD"], "removed": ["BBB"]},
        {"date": date(2017, 3, 15), "added": ["BBB"], "removed": ["CCC"]},
    ]                                                                    # 2017-03-20 repeats the list: no entry
    assert history.changes(start=date(2017, 1, 1)) == history.changes()[1:]
    intervals = history.intervals()
    assert intervals["AAA"] == [(date(2015, 12, 31), None)]
    assert intervals["BBB"] == [(date(2015, 12, 31), date(2016, 6, 1)), (date(2017, 3, 15), None)]   # left, came back
    assert intervals["CCC"] == [(date(2015, 12, 31), date(2017, 3, 15))]
    assert intervals["DDD"] == [(date(2016, 6, 1), None)]


def test_coverage_counts_the_companies_that_cannot_be_linked_to_filings(history, tmp_path):
    p = tmp_path / "constituents.csv"
    p.write_text("Symbol,Security,GICS Sector,GICS Sub-Industry,Headquarters Location,Date added,CIK,Founded\n"
                 'AAA,Alpha Inc.,Industrials,Machines,"Austin, Texas",1999-01-04,11,1950\n'
                 "DDD,Delta Corp,Energy,Oil,Houston,2016-06-01,44,1980\n"
                 "EEE,Echo Ltd,Energy,Oil,Houston,2026-09-22,55,2001\n")
    current = membership.read_current(p)
    assert current[0] == {"ticker": "AAA", "name": "Alpha Inc.", "sector": "Industrials", "sub_industry": "Machines",
                          "date_added": "1999-01-04", "cik": 11}
    cov = membership.coverage(history, current, date(2016, 1, 1))
    assert cov["tickers_ever_members"] == 4 and cov["tickers_linked_to_cik"] == 2 and cov["tickers_not_linked"] == 2
    assert cov["share_linked"] == 0.5
    assert cov["in_newest_snapshot_not_in_current_list"] == ["BBB"]
    assert cov["in_current_list_not_in_newest_snapshot"] == ["EEE"]


# -------------------------------------------------------------------- macro
H15_CSV = '''"Series Description","10-year","2-year"
"Unit:","Percent:_Per_Year","Percent:_Per_Year"
"Multiplier:","1","1"
"Currency:","NA","NA"
"Unique Identifier: ","H15/H15/RIFLGFCY10_N.B","H15/H15/RIFLGFCY02_N.B"
"Time Period","RIFLGFCY10_N.B","RIFLGFCY02_N.B"
2016-01-01,ND,ND
2016-01-07,2.16,0.96
2016-01-08,2.13,ND
'''

BLS_JSON = {"status": "REQUEST_SUCCEEDED", "message": [], "Results": {"series": [
    {"seriesID": "CUUR0000SA0", "data": [
        {"year": "2025", "period": "M13", "periodName": "Annual", "value": "321.0", "footnotes": [{}]},
        {"year": "2025", "period": "M12", "periodName": "December", "value": "324.1", "footnotes": [{}]},
        {"year": "2025", "period": "M11", "periodName": "November", "value": "323.0", "footnotes": [{}]},
        {"year": "2025", "period": "M10", "periodName": "October", "value": "-", "footnotes": [{}]}]},
    {"seriesID": "UNKNOWN", "data": [{"year": "2025", "period": "M12", "value": "1", "footnotes": [{}]}]},
]}}


def test_h15_rows_skip_missing_days_and_are_usable_two_weekdays_later(tmp_path):
    p = tmp_path / "h15.csv"
    p.write_text(H15_CSV)
    rows = macro.parse_h15(p)
    assert rows == [
        {"series": "tsy_10y", "date": date(2016, 1, 7), "value": 2.16, "known_on": date(2016, 1, 11)},   # Thursday -> Monday
        {"series": "tsy_2y", "date": date(2016, 1, 7), "value": 0.96, "known_on": date(2016, 1, 11)},
        {"series": "tsy_10y", "date": date(2016, 1, 8), "value": 2.13, "known_on": date(2016, 1, 12)},   # Friday -> Tuesday
    ]


def test_bls_rows_skip_annual_averages_and_blanks(tmp_path):
    p = tmp_path / "bls.json"
    p.write_text(json.dumps(BLS_JSON))
    rows = macro.parse_bls(p)
    assert rows == [
        {"series": "cpi_all_nsa", "date": date(2025, 12, 1), "value": 324.1, "known_on": date(2026, 1, 31)},
        {"series": "cpi_all_nsa", "date": date(2025, 11, 1), "value": 323.0, "known_on": date(2025, 12, 31)},
    ]
    p.write_text(json.dumps({"status": "REQUEST_NOT_PROCESSED", "message": ["daily threshold reached"]}))
    with pytest.raises(ValueError, match="REQUEST_NOT_PROCESSED"):
        macro.parse_bls(p)


def test_publication_date_helpers():
    assert macro.next_weekday(date(2026, 12, 10)) == date(2026, 12, 11)          # Thursday -> Friday
    assert macro.next_weekday(date(2026, 12, 11)) == date(2026, 12, 14)          # Friday -> Monday
    assert macro.next_weekday(date(2026, 12, 12)) == date(2026, 12, 14)          # Saturday -> Monday
    assert macro.yield_usable_from(date(2026, 12, 9)) == date(2026, 12, 11)      # Wednesday -> Friday
    assert macro.yield_usable_from(date(2026, 12, 10)) == date(2026, 12, 14)     # Thursday -> Monday
    assert macro.yield_usable_from(date(2026, 12, 11)) == date(2026, 12, 15)     # Friday -> Tuesday
    assert macro.end_of_following_month(date(2026, 10, 1)) == date(2026, 11, 30)
    assert macro.end_of_following_month(date(2026, 11, 1)) == date(2026, 12, 31)
    assert macro.end_of_following_month(date(2026, 12, 1)) == date(2027, 1, 31)
    assert macro.end_of_following_month(date(2024, 1, 1)) == date(2024, 2, 29)   # leap year


def test_a_value_cannot_be_used_before_it_was_published():
    rows = [
        {"series": "cpi", "date": date(2026, 9, 1), "value": 1.0, "known_on": date(2026, 10, 31)},
        {"series": "cpi", "date": date(2026, 10, 1), "value": 2.0, "known_on": date(2026, 11, 30)},
    ]
    pit = macro.PointInTime(rows)
    assert pit.as_of("cpi", date(2026, 10, 30)) is None                  # September's value is not out yet
    assert pit.as_of("cpi", date(2026, 11, 29))["value"] == 1.0          # October's value is still unknown ...
    assert pit.as_of("cpi", date(2026, 11, 30))["value"] == 2.0          # ... until its publication day
    assert pit.series() == ["cpi"]


def test_macro_load_keeps_the_newest_download_of_each_value(tmp_path):
    revised = H15_CSV.replace("2016-01-07,2.16,0.96", "2016-01-07,2.20,0.96")
    reg = json.loads(json.dumps(registry.load()))
    net = FakeNet({macro.H15_URL: [H15_CSV.encode(), revised.encode()], macro.BLS_URL: json.dumps(BLS_JSON).encode()})
    clock = FakeTime()
    store = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=reg)
    macro.fetch_h15(store, "h15_a.csv")
    macro.fetch_bls(store, 2025, 2025)
    assert json.loads(net.calls[1].data) == {"seriesid": list(macro.BLS_SERIES), "startyear": "2025", "endyear": "2025"}
    first = {(r["series"], r["date"]): r["value"] for r in macro.load(store)}
    assert first[("tsy_10y", date(2016, 1, 7))] == 2.16 and len(first) == 5
    macro.fetch_h15(store, "h15_b.csv")
    second = {(r["series"], r["date"]): r["value"] for r in macro.load(store)}
    assert second[("tsy_10y", date(2016, 1, 7))] == 2.20 and len(second) == 5      # replaced, not duplicated


def test_bls_requests_are_cut_into_ten_year_pieces(tmp_path):
    reg = json.loads(json.dumps(registry.load()))
    net = FakeNet({macro.BLS_URL: [json.dumps(BLS_JSON).encode()] * 2})
    clock = FakeTime()
    store = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=reg)
    got = macro.fetch_bls(store, 2016, 2026)
    assert [g.name for g in got] == ["bls_2016_2025.json", "bls_2026_2026.json"]
    assert [json.loads(c.data)["endyear"] for c in net.calls] == ["2025", "2026"]


# ------------------------------------------------------------- edgar corpus
def test_filing_text_joins_the_items_in_order_and_only_touches_whitespace(tmp_path):
    row = {"filename": "7_2019.htm", "cik": "7", "year": "2019",
           "section_1": "Item 1. Business.\r\nWe  make widgets.   \n\n\n\nRevenue rose 4.5% to $1,234 million.",
           "section_1A": "", "section_7": "Item 7. Management's Discussion.\n\tSales grew.", "section_15": None}
    p = tmp_path / "x.jsonl"
    p.write_text(json.dumps(row) + "\n\n" + json.dumps({**row, "cik": "8"}) + "\n")
    filings = list(edgar_corpus.iter_filings(p))
    assert [f["cik"] for f in filings] == ["7", "8"]
    text = edgar_corpus.filing_text(filings[0])
    assert text == ("Item 1. Business.\nWe make widgets.\n\nRevenue rose 4.5% to $1,234 million.\n\n"
                    "Item 7. Management's Discussion.\nSales grew.")
    original_words = (row["section_1"] + " " + row["section_7"]).split()
    assert text.split() == original_words                                 # no word added, removed or changed
    assert edgar_corpus.section_sizes(row)["7"] == len(row["section_7"]) and edgar_corpus.section_sizes(row)["2"] == 0


def test_the_pilot_download_plan_stays_under_the_ask_first_line():
    validate = sum(size for (year, part), (size, _) in edgar_corpus.FILES.items() if part == "validate")
    assert validate == 912_319_786
    qa_limit = sum(limit for _, limit in qa.FINQA_FILES.values()) + qa.CONVFINQA_ZIP[1] \
        + sum(limit for _, limit in qa.TATQA_FILES.values())
    assert validate + qa_limit + 30_000_000 < ASK_ABOVE_BYTES
    train = sum(size for (year, part), (size, _) in edgar_corpus.FILES.items() if part == "train")
    assert train > ASK_ABOVE_BYTES                                         # the full files need the user's agreement
    assert all(len(sha) == 64 for _, sha in edgar_corpus.FILES.values())


def test_edgar_corpus_download_is_pinned_and_hash_checked(tmp_path):
    reg = json.loads(json.dumps(registry.load()))
    url = f"{edgar_corpus.BASE}/2019/validate.jsonl"
    assert edgar_corpus.REVISION in url and "/main/" not in url
    net, clock = FakeNet({url: b"not the published file"}), FakeTime()
    store = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=reg)
    with pytest.raises(FetchError, match="SHA-256"):
        edgar_corpus.fetch(store, 2019, "validate")


# ---------------------------------------------------------------------- sec
SUBMISSIONS = {"cik": "0000000042", "name": "Example Corp", "filings": {"recent": {
    "accessionNumber": ["0000000042-26-000009", "0000000042-26-000003", "0000000042-25-000050", "0000000042-25-000041"],
    "form": ["8-K", "10-K", "8-K", "10-Q"],
    "filingDate": ["2026-04-23", "2026-02-10", "2025-12-01", "2025-10-30"],
    "reportDate": ["2026-04-23", "2025-12-31", "", "2025-09-30"],
    "items": ["2.02,9.01", "", "5.02", ""],
    "primaryDocument": ["ex99.htm", "k.htm", "o.htm", "q.htm"]}}}

FACTS = {"cik": 42, "entityName": "Example Corp", "facts": {"us-gaap": {
    "Revenues": {"units": {"USD": [
        {"start": "2024-01-01", "end": "2024-12-31", "val": 1000, "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2025-02-12", "accn": "a"},
        {"start": "2025-01-01", "end": "2025-03-31", "val": 260, "fy": 2025, "fp": "Q1", "form": "10-Q", "filed": "2025-04-28", "accn": "b"},
        {"start": "2025-01-01", "end": "2025-12-31", "val": 1100, "fy": 2025, "fp": "FY", "form": "10-K", "filed": "2026-02-10", "accn": "c"},
        {"start": "2024-01-01", "end": "2024-12-31", "val": 990, "fy": 2025, "fp": "FY", "form": "10-K", "filed": "2026-02-10", "accn": "c"},
        {"end": "2025-12-31", "val": 5, "form": "10-K"}]}},
    "Assets": {"units": {"USD": [
        {"end": "2024-12-31", "val": 5000, "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2025-02-12", "accn": "a"}]}},
    "NotRequested": {"units": {"USD": [{"end": "2024-12-31", "val": 1, "filed": "2025-02-12"}]}},
}}}


def test_sec_parsers_build_a_dated_filing_index_and_find_earnings_releases():
    assert sec_edgar.parse_tickers({"0": {"cik_str": 320193, "ticker": "aapl", "title": "Apple Inc."}}) == {"AAPL": 320193}
    index = sec_edgar.filing_index(SUBMISSIONS)
    assert [r["filed"] for r in index] == sorted(r["filed"] for r in index)           # oldest first
    assert index[-1] == {"cik": 42, "accession": "0000000042-26-000009", "form": "8-K", "filed": date(2026, 4, 23),
                         "period": "2026-04-23", "items": ["2.02", "9.01"], "document": "ex99.htm",
                         "accepted": "", "size": None}                                # absent in this small example
    assert [r["accession"] for r in sec_edgar.earnings_releases(index)] == ["0000000042-26-000009"]   # not the 5.02 one


def test_fundamentals_are_point_in_time():
    rows = sec_edgar.fundamentals(FACTS)
    assert {r["tag"] for r in rows} == {"Revenues", "Assets"} and len(rows) == 5       # the row without 'filed' is dropped
    k = sec_edgar.known
    assert k(rows, "Revenues", date(2025, 2, 11), annual=True) is None                 # 2024 results not filed yet
    assert k(rows, "Revenues", date(2025, 2, 12), annual=True)["value"] == 1000        # filed that day
    assert k(rows, "Revenues", date(2025, 6, 1), annual=False)["value"] == 260         # the newest quarter
    assert k(rows, "Revenues", date(2026, 2, 9), annual=True)["value"] == 1000         # restatement not out yet
    newest = k(rows, "Revenues", date(2026, 3, 1), annual=True)
    assert (newest["end"], newest["value"]) == ("2025-12-31", 1100)
    restated = [r for r in rows if r["end"] == "2024-12-31" and r["tag"] == "Revenues"]
    assert [r["value"] for r in restated] == [1000, 990]                               # both versions are kept
    assert k(rows, "Assets", date(2025, 3, 1))["value"] == 5000                        # a balance has no start date
    assert k(rows, "Assets", date(2025, 3, 1), annual=True) is None


def sec_store(tmp_path, n_companies=60):
    answers = {sec_edgar.TICKERS_URL: json.dumps({"0": {"cik_str": 42, "ticker": "EXM", "title": "Example"}}).encode()}
    for cik in range(1, n_companies + 1):
        answers[sec_edgar.SUBMISSIONS_URL.format(cik=cik)] = json.dumps({**SUBMISSIONS, "cik": str(cik)}).encode()
    net, clock = FakeNet(answers), FakeTime()
    reg = json.loads(json.dumps(registry.load()))
    return RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=reg), net, clock


def test_without_a_declared_contact_the_sec_client_refuses_to_start(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(sec_edgar, "env_value", lambda key: None)           # no .env either
    store, net, _ = sec_store(tmp_path)
    with pytest.raises(sec_edgar.IdentityRequired, match="SEC_USER_AGENT"):
        sec_edgar.SecClient(store)
    assert net.calls == [] and store.manifest("sec_edgar") == []           # nothing was sent
    assert not hasattr(sec_edgar, "GENERIC_AGENT")                          # there is no fallback identity


def test_with_a_declared_contact_requests_are_paced_cached_and_it_stays_out_of_the_manifest(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Some Person person@example.org")
    store, net, clock = sec_store(tmp_path)
    client = sec_edgar.SecClient(store)
    assert client.company_tickers() == {"EXM": 42}
    for cik in range(1, 6):
        assert client.submissions(cik)["cik"] == str(cik)
    assert len(net.calls) == 6 and all(c.get_header("User-agent") == "Some Person person@example.org" for c in net.calls)
    # www.sec.gov and data.sec.gov are one site: 5 waits of 0.5 s between 6 requests = at most 2 a second
    assert clock.slept == [pytest.approx(0.5)] * 5
    assert client.submissions(1)["cik"] == "1" and len(net.calls) == 6     # stored answers are not fetched again
    assert "person@example.org" not in store.manifest_path("sec_edgar").read_text()
    assert sec_edgar.SecClient(store, user_agent="Other other@example.org").user_agent == "Other other@example.org"


def test_archive_files_come_from_the_filing_folder_and_are_stored_by_company_and_accession(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Some Person person@example.org")
    url = sec_edgar.archive_url(1234, "0000950170-23-002852", "FilingSummary.xml")
    assert url == "https://www.sec.gov/Archives/edgar/data/1234/000095017023002852/FilingSummary.xml"
    reg = json.loads(json.dumps(registry.load()))
    net, clock = FakeNet({url: b"<FilingSummary/>"}), FakeTime()
    store = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=reg)
    client = sec_edgar.SecClient(store)
    got = client.archive_file(1234, "0000950170-23-002852", "FilingSummary.xml")
    assert got.path.read_bytes() == b"<FilingSummary/>"
    assert got.path.as_posix().endswith("sec_edgar/archives/1234/000095017023002852/FilingSummary.xml")
    client.archive_file(1234, "0000950170-23-002852", "FilingSummary.xml")
    assert len(net.calls) == 1                                                # a stored file is not fetched again
    assert "person@example.org" not in store.manifest_path("sec_edgar").read_text()


def test_a_sec_refusal_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setenv("SEC_USER_AGENT", "Some Person person@example.org")
    reg = json.loads(json.dumps(registry.load()))
    net, clock = FakeNet({sec_edgar.FACTS_URL.format(cik=320193): [http_error(403), b"{}"]}), FakeTime()
    store = RawStore(tmp_path / "raw", opener=net, sleep=clock.sleep, clock=clock.clock, reg=reg)
    with pytest.raises(FetchError, match="HTTP 403"):
        sec_edgar.SecClient(store).company_facts(320193)
    assert len(net.calls) == 1


def test_bulk_archive_reads_one_company_without_unpacking(tmp_path):
    import zipfile
    path = tmp_path / "companyfacts.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("CIK0000000042.json", json.dumps(FACTS))
        z.writestr("CIK0000000007.json", json.dumps({"cik": 7, "facts": {}}))
    archive = sec_edgar.BulkArchive(path)
    assert len(archive) == 2 and archive.has(42) and not archive.has(43)
    assert archive.read(43) is None
    assert len(sec_edgar.fundamentals(archive.read(42))) == 5
    archive.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["companyfacts.zip"]          # nothing was extracted


# ----------------------------------------------------------------------- qa
def test_qa_downloads_are_pinned_to_commits():
    for url, _ in list(qa.FINQA_FILES.values()) + [qa.CONVFINQA_ZIP] + list(qa.TATQA_FILES.values()):
        assert re.search(r"/[0-9a-f]{40}/", url), url                      # a commit hash, never a moving branch
    assert set(qa.FINQA_FILES) == set(qa.TATQA_FILES) == {"train", "dev", "test"}


def test_every_entry_has_one_decision_and_the_audit_document_states_it():
    import re
    from research.llm_lab.data import registry
    reg = registry.load()
    decided = {sid: registry.decision(e) for sid, e in reg["sources"].items()}
    assert set(decided.values()) <= set(registry.DECISIONS)
    assert decided["tatqa"] == "ALREADY_AVAILABLE" and reg["sources"]["tatqa"]["training"] == "research_only"
    assert decided["fred"] == "REJECTED" and decided["kl3m_edgar"] == "DEFERRED" and decided["qlib"] == "NOT_A_DATA_SOURCE"
    doc = (Path(registry.__file__).parents[1] / "docs" / "data" / "LICENSING_AUDIT.md").read_text(encoding="utf-8")
    rows = {m[0]: m[1:] for m in re.findall(r"^\| `([a-z0-9_]+)` \| ([A-Z_]+) \| ([a-z_]+) \| ([a-z_]+) \|", doc, re.M)}
    assert set(rows) == set(reg["sources"]), set(rows) ^ set(reg["sources"])
    for sid, e in reg["sources"].items():
        assert rows[sid] == (decided[sid], e["training"], e["redistribution"]), sid
