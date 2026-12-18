"""
Pipeline 3: the point-in-time factor table (data/build_quant.py), built from a
made-up miniature of the reference tables. Company 1 reports normally and later
restates a year; company 2 leaves the index; one ticker has no company link;
company 4 is in the index and reports nothing usable.
"""

from __future__ import annotations

from datetime import date

import pytest

from research.llm_lab.data import build_quant, contracts, tables

D = date
DATES = [D(2021, 3, 31), D(2021, 5, 31), D(2021, 8, 31)]
TAGS = {"revenue": "Revenues", "net_income": "NetIncomeLoss", "operating_income": "OperatingIncomeLoss",
        "cost_of_revenue": "CostOfRevenue", "operating_cash_flow": "NetCashProvidedByUsedInOperatingActivities",
        "assets": "Assets", "equity": "StockholdersEquity"}


def fact(cik, concept, start, end, value, filed, accession, tag=None):
    return {"cik": cik, "concept": concept, "tag": tag or TAGS[concept], "unit": "USD", "period_start": start, "period_end": end,
            "value": value, "filing_fiscal_year": None, "filing_fiscal_period": None, "form": "10-K", "filed": filed,
            "accession": accession, "source": "sec_edgar"}


def facts(restated: bool = True) -> list[dict]:
    y18, y19, y20 = ("2018-01-01", "2018-12-31"), ("2019-01-01", "2019-12-31"), ("2020-01-01", "2020-12-31")
    rows = [
        fact(1, "revenue", *y18, 140, "2019-02-10", "a-2018"),
        fact(1, "revenue", "2019-01-01", "2019-03-31", 30, "2019-05-05", "q1-2019"),
        fact(1, "revenue", *y19, 160, "2020-02-10", "a-2019"),
        fact(1, "revenue", "2020-01-01", "2020-03-31", 40, "2020-05-05", "q1-2020"),
        fact(1, "revenue", *y20, 200, "2021-02-10", "a-2020"),
        fact(1, "revenue", *y20, 190, "2021-02-10", "a-2020", tag="RevenueFromContractWithCustomerExcludingAssessedTax"),
        fact(1, "revenue", "2021-01-01", "2021-03-31", 60, "2021-05-05", "q1-2021"),
        fact(1, "net_income", *y19, 15, "2020-02-10", "a-2019"),
        fact(1, "net_income", "2020-01-01", "2020-03-31", 4, "2020-05-05", "q1-2020"),
        fact(1, "net_income", *y20, 20, "2021-02-10", "a-2020"),
        fact(1, "net_income", "2021-01-01", "2021-03-31", 8, "2021-05-05", "q1-2021"),
        fact(1, "operating_income", *y20, 30, "2021-02-10", "a-2020"),
        fact(1, "cost_of_revenue", *y20, 120, "2021-02-10", "a-2020"),
        fact(1, "operating_cash_flow", *y20, 26, "2021-02-10", "a-2020"),
        fact(1, "assets", None, "2020-12-31", 400, "2021-02-10", "a-2020"),
        fact(1, "assets", None, "2021-03-31", 420, "2021-05-05", "q1-2021"),
        fact(1, "equity", None, "2020-12-31", 100, "2021-02-10", "a-2020"),
        fact(1, "equity", None, "2021-03-31", 105, "2021-05-05", "q1-2021"),
        fact(2, "assets", None, "2020-12-31", 1000, "2021-02-20", "b-2020"),
        fact(2, "equity", None, "2020-12-31", 250, "2021-02-20", "b-2020"),
    ]
    if restated:                                                     # in August 2021 the company corrects its 2020 revenue
        rows.append(fact(1, "revenue", *y20, 210, "2021-08-10", "a-2020-amended"))
    return rows


def write_reference(directory, restated: bool = True):
    member = lambda ticker, cik, end=None: {"index_id": "sp500", "ticker": ticker, "cik": cik, "start": "2019-01-02", "end": end,
                                            "source": "sp500_membership"}
    tables.write("index_membership", [member("AAA", 1), member("BBB", 2, "2021-06-01"), member("CCC", None), member("DDD", 4)], directory)
    tables.write("fundamentals", facts(restated), directory)
    event = lambda n, kind, known: {"event_id": f"1:e{n}:x", "cik": 1, "event_type": kind, "occurred_on": None, "known_at": known,
                                    "session": "after_close", "evidence": f"e{n}", "validation": "validated", "source": "sec_edgar"}
    tables.write("events", [event(1, "earnings_release", "2021-02-09 21:05:00"), event(2, "other_event", "2021-03-01 14:00:00"),
                            event(3, "earnings_release", "2021-05-04 20:05:00")], directory)
    point = lambda series, about, value, known: {"series": series, "date": about, "value": value, "known_on": known, "source": "frb_h15"}
    tables.write("macro_series", [
        point("tsy_10y", "2021-03-30", 1.73, "2021-03-31"), point("tsy_10y", "2021-03-31", 1.74, "2021-04-01"),
        point("tsy_2y", "2021-03-30", 0.15, "2021-03-31"), point("tsy_2y", "2021-03-31", 0.16, "2021-04-01"),
        point("cpi_all_nsa", "2020-02-01", 258.678, "2020-03-31"), point("cpi_all_nsa", "2021-02-01", 263.014, "2021-03-31"),
        point("cpi_all_nsa", "2021-03-01", 264.877, "2021-04-30"),
        point("unemployment_rate", "2020-11-01", 6.7, "2020-12-31"), point("unemployment_rate", "2021-02-01", 6.2, "2021-03-31"),
    ], directory)
    return directory


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    reference = write_reference(tmp_path_factory.mktemp("reference"))
    out = tmp_path_factory.mktemp("quant")
    receipt = build_quant.build(reference, out, today=D(2021, 9, 15), dates=DATES)
    con = build_quant.connect(reference, out)
    rows = {(str(r["date"]), r["cik"], r["factor"]): r for r in tables.query(con, "SELECT * FROM factor_values")}
    return {"reference": reference, "out": out, "receipt": receipt, "rows": rows, "con": con}


def value(built, day, cik, factor):
    return built["rows"][(day, cik, factor)]["value"]


def test_month_ends_are_weekdays():
    got = build_quant.month_ends(D(2021, 1, 1), D(2021, 5, 31))
    assert got == [D(2021, 1, 29), D(2021, 2, 26), D(2021, 3, 31), D(2021, 4, 30), D(2021, 5, 31)]     # 31 Jan and 28 Feb were weekends
    assert build_quant.month_ends(D(2021, 1, 30), D(2021, 2, 25)) == []


def test_factors_use_only_what_was_public_before_the_date(built):
    march = {f: value(built, "2021-03-31", 1, f) for f in ("revenue_growth_yoy", "gross_margin", "operating_margin",
                                                           "return_on_equity", "leverage", "accruals")}
    assert march == pytest.approx({"revenue_growth_yoy": 200 / 160 - 1, "gross_margin": 0.4, "operating_margin": 0.15,
                                   "return_on_equity": 0.2, "leverage": 0.75, "accruals": (20 - 26) / 400})
    assert value(built, "2021-05-31", 1, "revenue_growth_yoy") == pytest.approx((200 + 60 - 40) / (160 + 40 - 30) - 1)
    assert value(built, "2021-05-31", 1, "return_on_equity") == pytest.approx((20 + 8 - 4) / 105)
    assert value(built, "2021-05-31", 1, "leverage") == pytest.approx(1 - 105 / 420)
    assert value(built, "2021-08-31", 1, "revenue_growth_yoy") == pytest.approx((210 + 60 - 40) / 170 - 1)   # after the correction
    known = built["rows"][("2021-03-31", 1, "revenue_growth_yoy")]["known_at"]
    assert str(known) == "2021-02-10 00:00:00"


def test_mismatched_periods_give_no_value(built):
    # In May the newest revenue covers the twelve months to March, but operating income, cost and cash flow
    # are only known for the calendar year: dividing one by the other would mix two different years.
    for factor in ("operating_margin", "gross_margin", "accruals"):
        assert ("2021-05-31", 1, factor) not in built["rows"]


def test_the_larger_revenue_tag_in_one_filing_is_the_total(built):
    assert value(built, "2021-03-31", 1, "revenue_growth_yoy") == pytest.approx(0.25)        # 200, not the 190 sub-total


def test_a_later_restatement_never_changes_an_earlier_date(built, tmp_path):
    reference = write_reference(tmp_path / "reference", restated=False)                      # the world without the correction
    build_quant.build(reference, tmp_path / "quant", today=D(2021, 9, 15), dates=DATES)
    con = build_quant.connect(reference, tmp_path / "quant")
    before = {(str(r["date"]), r["cik"], r["factor"]): r["value"] for r in tables.query(con, "SELECT * FROM factor_values")}
    con.close()
    after = {k: r["value"] for k, r in built["rows"].items()}
    early = lambda rows: {k: v for k, v in rows.items() if k[0] < "2021-08-10"}
    assert early(before) == early(after) and len(early(after)) > 10
    assert before[("2021-08-31", 1, "revenue_growth_yoy")] != after[("2021-08-31", 1, "revenue_growth_yoy")]


def test_the_universe_is_the_index_of_that_day(built):
    assert value(built, "2021-03-31", 2, "leverage") == pytest.approx(0.75)
    assert value(built, "2021-05-31", 2, "leverage") == pytest.approx(0.75)                  # still a member, figures still fresh
    assert not any(k[1] == 2 and k[0] == "2021-08-31" for k in built["rows"])                # left the index on 1 June
    universe = built["receipt"]["universe"]
    assert universe["company_dates"] == 3 + 3 + 2 and universe["unlinked_ticker_dates"] == 3  # CCC is counted, never guessed
    panel = tables.query(built["con"], build_quant.panel_sql())
    assert len(panel) == 8 == universe["panel_rows"]
    silent = [r for r in panel if r["cik"] == 4]
    assert len(silent) == 3 and all(r["leverage"] is None and r["yield_curve_10y_2y"] is not None for r in silent)
    assert universe["panel_rows_with_no_company_factor"] == 3                                # in the panel, with nothing filled in


def test_earnings_timing_and_macro(built):
    assert value(built, "2021-03-31", 1, "days_since_earnings") == 50                        # released 9 February, after the close
    assert value(built, "2021-05-31", 1, "days_since_earnings") == 27
    assert value(built, "2021-03-31", 0, "yield_curve_10y_2y") == pytest.approx(1.73 - 0.15)  # 31 March's yields are not out yet
    assert value(built, "2021-03-31", 0, "cpi_yoy") == pytest.approx(263.014 / 258.678 - 1)
    assert value(built, "2021-03-31", 0, "unemployment_change_3m") == pytest.approx(-0.5)
    assert ("2021-05-31", 0, "cpi_yoy") not in built["rows"]                                 # March 2020 is not in the table: no guess


def test_the_receipt_reports_what_exists(built):
    receipt = built["receipt"]
    assert receipt["rows_known_after_their_date"] == 0
    assert receipt["factor_values"]["rows"] == len(built["rows"]) and receipt["labels"].startswith("none")
    assert receipt["factors"]["leverage"]["rows"] == 5 and receipt["factors"]["leverage"]["coverage_pct"] == 62.5
    assert receipt["coverage_pct_by_year"]["yield_curve_10y_2y"] == {"2021": 100.0}
    assert set(receipt["definitions"]) == set(build_quant.COMPANY_FACTORS + build_quant.MARKET_FACTORS)
    assert receipt["not_computed"]["return_1m"] == "inputs not collected"
    assert receipt["not_computed"]["earnings_surprise"] == "inputs collected, not computed in v1"
    assert "coverage % by year" in build_quant.report(receipt)
    assert contracts.BY_NAME["factor_values"].status == "collected"
