"""Tests for data/build_instruct_pilot.py: eligibility, templates, and the independent raw-file verifier (Phase 3.7, part 5)."""

import copy
import json
import zipfile
from datetime import date, datetime
from pathlib import Path

import pytest

from research.llm_lab.data import build_instruct_pilot as p
from research.llm_lab.data import build_sft, instruct, splits

CIK, ACC, ACC_PREV, ACC_AMEND = 123, "0000000123-19-000001", "0000000123-18-000001", "0000000123-19-000009"
CUR, PRIOR = ("2018-01-01", "2018-12-31"), ("2017-01-01", "2017-12-31")
FIGURES = [  # (concept, tag, period, value)
    ("operating_income", "OperatingIncomeLoss", CUR, 60e6), ("operating_income", "OperatingIncomeLoss", PRIOR, 64.6e6),
    ("net_income", "NetIncomeLoss", CUR, -45e6), ("net_income", "NetIncomeLoss", PRIOR, 20e6), ("operating_cash_flow", "NetCashProvidedByUsedInOperatingActivities", CUR, 80e6),
    ("capital_expenditure", "PaymentsToAcquirePropertyPlantAndEquipment", CUR, 200e6),
    ("current_assets", "AssetsCurrent", (None, "2018-12-31"), 300e6), ("current_liabilities", "LiabilitiesCurrent", (None, "2018-12-31"), 400e6),
    ("long_term_debt", "LongTermDebt", (None, "2018-12-31"), 900e6), ("long_term_debt", "LongTermDebtNoncurrent", (None, "2018-12-31"), 850e6),
    ("equity", "StockholdersEquity", (None, "2018-12-31"), 500e6)]
REVENUE = {CUR: 400e6, PRIOR: 380e6}


def d(text):
    return date.fromisoformat(text) if text else None


def filing() -> p.Filing:
    facts = [(c, t, "USD", d(s), d(e), v, 2018) for c, t, (s, e), v in FIGURES]
    revenue = {(d(s), d(e)): {"tags": {"Revenues": v}, "corrected": v, "corrected_how": "rules_agree"} for (s, e), v in REVENUE.items()}
    row = {"cik": CIK, "accession": ACC, "name": "Testco Inc", "sic": 3711, "current_tickers": "TSTC",
           "accepted_at": datetime(2019, 2, 20, 21, 5, 0), "period": date(2018, 12, 31)}
    return p.Filing(row, facts, revenue)


@pytest.fixture
def sec(tmp_path: Path) -> p.SecFiles:
    """A tiny companyfacts.zip and submissions.zip holding exactly the test company's filing."""
    rows = {}
    for _, tag, (start, end), value in FIGURES + [("revenue", "Revenues", k, v) for k, v in REVENUE.items()]:
        fact = {"end": end, "val": value, "accn": ACC, "form": "10-K"} | ({"start": start} if start else {})
        rows.setdefault(tag, {"units": {"USD": []}})["units"]["USD"].append(fact)
    with zipfile.ZipFile(tmp_path / "companyfacts.zip", "w") as z:
        z.writestr(f"CIK{CIK:010d}.json", json.dumps({"cik": CIK, "facts": {"us-gaap": rows}}))
    recent = {"accessionNumber": [ACC, ACC_PREV], "acceptanceDateTime": ["2019-02-20T21:05:00.000Z", "2018-02-21T21:00:00.000Z"],
              "form": ["10-K", "10-K"]}
    with zipfile.ZipFile(tmp_path / "submissions.zip", "w") as z:
        z.writestr(f"CIK{CIK:010d}.json", json.dumps({"filings": {"recent": recent, "files": [{"name": f"CIK{CIK:010d}-submissions-001.json"}]}}))
        z.writestr(f"CIK{CIK:010d}-submissions-001.json", json.dumps({"accessionNumber": [ACC_AMEND], "acceptanceDateTime": ["2019-02-22T10:00:00.000Z"],
                                                                      "form": ["10-K/A"]}))
    return p.SecFiles(tmp_path)


def finished(rec, sec):
    problems = p.verify(rec, sec)
    rec["validation"]["status"] = "verified"
    return problems, instruct.validate(rec)


def test_eligibility_keeps_only_training_companies_and_tickers():
    train = next(c for c in range(1, 5000) if splits.company_bucket(c) == "train")
    held = next(c for c in range(1, 5000) if splits.company_bucket(c) != "train")
    qa = {}
    for t in (f"T{a}{b}" for a in "ABCDEFGHIJ" for b in "ABCDEFGHIJ"):
        qa.setdefault(build_sft.bucket({"company": t, "official_split": "train", "document": ""}), t)
    assert p.eligible(train, qa["sft_train"], set())
    assert not p.eligible(train, qa["sft_train"], {train})                    # a bench company
    assert not p.eligible(held, qa["sft_train"], set())                       # not a pretraining train company
    assert not p.eligible(train, f"{qa['sft_train']},{qa['test']}", set())     # one ticker in the QA test bucket is enough
    assert not p.eligible(train, "", set())


def test_pick_finds_the_current_and_prior_year_by_tag_preference():
    f = filing()
    assert p.Filing.pick(f, "revenue")["value"] == 400e6 and f.pick("revenue", prior=True)["value"] == 380e6
    assert f.pick("long_term_debt")["tag"] == "LongTermDebtNoncurrent"         # preferred over LongTermDebt
    assert f.pick("operating_income", prior=True)["value"] == 64.6e6 and f.pick("research_and_development") is None
    f.revenue[(d(CUR[0]), d(CUR[1]))]["corrected_how"] = "conflict"
    assert f.pick("revenue") is None                                           # a conflict is never used as a figure


def test_exact_money_display_and_the_verifier_formatting_agree():
    for v in (1_288_474_000, -120e6, 714e6, 6_794_342_000, 519_939_000, 10_000_500):
        assert p.money(v) == p.show(v, "money")
    assert p.money(1_288_474_000) == "$1,288.474 million" and p.money(714e6) == "$714 million"


@pytest.mark.parametrize("make", [p.revenue_growth, lambda f: p.margin(f, "operating_income"), p.cash_flow, lambda f: p.debt(f, "leverage"),
                                  lambda f: p.debt(f, "liquidity"), p.compare_years, p.interpretation, p.risk, p.multi_turn, p.explanation,
                                  p.forecast, p.advice])
def test_every_template_builds_a_record_both_checks_accept(make, sec):
    rec = make(filing())
    assert rec is not None
    problems, invalid = finished(rec, sec)
    assert problems == [] and invalid == []


def test_templates_compute_what_they_claim(sec):
    growth = p.revenue_growth(filing())
    assert abs(growth["expected"]["answer"] - 20 / 380) < 1e-12 and growth["answer_text"].endswith("Answer: 5.26%")
    flags = p.risk(filing())
    assert flags["expected"]["answer"] == "negative free cash flow; current ratio below 1.0; net loss"
    assert p.debt(filing(), "leverage")["expected"]["answer"] == 850 / 500
    assert p.missing(filing(), "gross") is not None and p.missing(filing(), "capex") is None    # capex is present


def test_the_verifier_rejects_what_the_raw_files_contradict(sec):
    rec = p.revenue_growth(filing())
    bad = copy.deepcopy(rec)
    bad["evidence"][0]["value"] = 410e6
    assert any("companyfacts has" in x for x in p.verify(bad, sec))
    bad = copy.deepcopy(rec)
    bad["evidence"][0]["known_at"] = "2019-02-20T21:05:01Z"
    assert any("submissions has" in x for x in p.verify(bad, sec))
    late = copy.deepcopy(rec)
    late["as_of"] = "2019-02-23T00:00:00Z"                                     # the 10-K/A (Feb 22) was public by then
    assert any("amendment" in x for x in p.verify(late, sec))
    printed = copy.deepcopy(rec)
    printed["answer_text"] = printed["answer_text"].replace("5.26%", "5.30%")
    assert any("does not print" in x for x in p.verify(printed, sec))


def test_a_missing_figure_must_really_be_missing(sec):
    rec = p.missing(filing(), "gross")
    assert p.verify(rec, sec) == []
    rec["validation"]["recompute"][0]["tags"] = ["OperatingIncomeLoss"]
    assert any("not missing" in x for x in p.verify(rec, sec))


def test_a_report_that_was_not_yet_filed_is_an_abstention(sec):
    earlier = filing()
    later = copy.copy(earlier)
    later.accession, later.period, later.accepted = "0000000123-20-000001", date(2019, 12, 31), datetime(2020, 2, 20, 21, 0)
    rec = p.not_yet_filed(earlier, later)
    assert rec["expected"]["abstain"] and rec["as_of"] == "2019-03-22T21:05:00Z"
    assert p.not_yet_filed(earlier, earlier) is None                           # the same year is not "the next report"


PILOT = p.OUT / "pilot.jsonl"


@pytest.mark.skipif(not PILOT.exists(), reason="pilot not built")
def test_the_built_pilot_matches_its_plan():
    records = [json.loads(line) for line in PILOT.open(encoding="utf-8")]
    assert len(records) == 100 and sum(r["synthetic"] for r in records) == 6
    assert {t: sum(r["task"] == t for r in records) for t in p.MIX} == p.MIX
    assert all(instruct.validate(r) == [] for r in records)
    assert all(r["validation"]["status"] == ("synthetic" if r["synthetic"] else "verified") for r in records)
    ciks = [e["entity"]["cik"] for r in records if not r["synthetic"] for e in r["evidence"]]
    assert not set(ciks) & p.bench_ciks()
