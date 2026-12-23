"""
Tests for data/quality.py (Phase 3.7): the revenue rules, the statement reader that judges them, the
versioned corrections, and the filing-date rule. Everything runs on tiny hand-made data in tmp_path:
no network, and the frozen reference dataset is never read.
"""
import hashlib
import json
from datetime import date, datetime, timezone

import duckdb
import pytest

from research.llm_lab.data import quality as q

EXCL = q.EXCLUDING_TAX
INCL = q.INCLUDING_TAX


# ---------------------------------------------------------------- the two rules
def test_largest_rule_takes_the_biggest_tag_and_total_first_prefers_revenues():
    values = {"Revenues": 100.0, EXCL: 120.0}
    assert q.resolve(values, "v1_largest") == (120.0, "largest")
    assert q.resolve(values, "v2_total_first") == (100.0, "revenues")


def test_total_first_falls_back_to_other_tags_and_refuses_to_guess():
    assert q.resolve({"Revenues": 0.0, "SalesRevenueNet": 50.0}, "v2_total_first") == (50.0, "single")
    assert q.resolve({EXCL: 10.0, "SalesRevenueNet": 10.0}, "v2_total_first") == (10.0, "agreed")
    assert q.resolve({EXCL: 10.0, "SalesRevenueNet": 12.0}, "v2_total_first") == (None, "conflict")
    assert q.resolve({"Revenues": -5.0}, "v2_total_first") == (None, "none")
    assert q.resolve({}, "v1_largest") == (None, "none")
    with pytest.raises(ValueError, match="unknown revenue rule"):
        q.resolve({"Revenues": 1.0}, "v9")


def test_kind_names_why_the_rules_might_disagree():
    assert q.kind_of({"Revenues": 100.0, EXCL: 120.0}) == "revenues_smaller_than_another_tag"
    assert q.kind_of({"Revenues": 0.0, EXCL: 120.0}) == "revenues_zero"
    assert q.kind_of({EXCL: 10.0, INCL: 12.0}) == "no_revenues_tags_disagree"
    assert q.kind_of({"Revenues": 100.0}) == "rules_agree"


def test_only_groups_where_the_rules_differ_are_disputed():
    groups = [{"values": {"Revenues": 100.0, EXCL: 120.0}}, {"values": {"Revenues": 100.0}}, {"values": {EXCL: 1.0, INCL: 2.0}}]
    assert [g["kind"] for g in q.disputed(groups)] == ["revenues_smaller_than_another_tag", "no_revenues_tags_disagree"]


# ---------------------------------------------------------------- reading a rendered statement
def report(rows, header="Consolidated Statements of Income - USD ($)<br>$ in Millions", old=False):
    """A minimal R page: rows are (tag, label, [cells])."""
    out = [f'<table class="report"><tr><th class="tl"><div><strong>{header}</strong></div></th><th class="th">12 Months Ended</th></tr>']
    for tag, label, cells in rows:
        tds = "".join(
            f'<td class="nump"><a title="us-gaap_{tag}">{c}</a><span style="display:none;">us-gaap_{tag}</span><span></span></td>' if old
            else f'<td class="nump">{c}<span></span></td>' for c in cells)
        out.append(f"<tr class=\"re\"><td class=\"pl\"><a class=\"a\" onclick=\"top.Show.showAR( this, 'defref_us-gaap_{tag}', window );\">"
                   f"{label}</a></td>{tds}</tr>")
    return "<html><body>" + "".join(out) + "</table></body></html>"


def test_dollar_scale_comes_from_the_header_and_ignores_the_share_multiplier():
    assert q.dollar_scale("Consolidated Statements of Income - USD ($) shares in Millions, $ in Millions") == 1e6
    assert q.dollar_scale("CONSOLIDATED STATEMENTS OF OPERATIONS - USD ($) shares in Thousands") == 1.0   # dollars in full
    assert q.dollar_scale("Consolidated Statements of Operations (USD $) In Millions, except Per Share data") == 1e6
    assert q.dollar_scale("STATEMENTS - USD ($) shares in Thousands, $ in Thousands") == 1e3
    assert q.dollar_scale("") == 1.0


def test_number_cells_handle_brackets_footnotes_and_the_old_hidden_tag_span():
    assert q._number('<a title="x">$ 7,380</a><span style="display:none;white-space:normal;">us-gaap_SalesRevenueNet</span>') == 7380
    assert q._number("$ (1,234)") == -1234
    assert q._number("1,811<sup>[2]</sup>") == 1811
    assert q._number("[1]") is None
    assert q._number("&#160;") is None


def test_parse_statement_reads_tags_labels_and_scaled_numbers_in_both_page_formats():
    for old in (False, True):
        page = report([("Revenues", "Total revenues", ["$ 1,000", "$ 900"]), ("CostOfRevenue", "Cost of revenue", ["(400)", "(350)"])], old=old)
        st = q.parse_statement(page)
        assert st["scale"] == 1e6
        assert [(r["tag"], r["label"]) for r in st["rows"]] == [("Revenues", "Total revenues"), ("CostOfRevenue", "Cost of revenue")]
        assert st["rows"][0]["numbers"] == [1e9, 9e8] and st["rows"][1]["numbers"] == [-4e8, -3.5e8]


def statement(rows):
    return q.parse_statement(report(rows))


def test_the_labelled_total_is_confirmed_only_when_it_shows_the_filings_figure():
    st = statement([(EXCL, "Gross revenues", ["120"]), ("PromotionalAllowance", "Less: allowances", ["(20)"]),
                    ("Revenues", "Total revenues", ["100"])])
    found = q.presented_total(st, {"Revenues": 100e6, EXCL: 120e6})
    assert (found["status"], found["tag"], found["value"], found["basis"]) == ("confirmed", "Revenues", 100e6, "labelled_total")
    assert q.presented_total(st, {"Revenues": 101e6, EXCL: 125e6})["status"] == "value_not_shown"


def test_segment_rows_that_repeat_the_tag_do_not_count_as_totals():
    st = statement([("Revenues", "Total operating revenues", ["300"]), ("Revenues", "Total operating revenues", ["200"]),
                    ("Revenues", "Total operating revenues", ["100"])])        # consolidated, then two segments
    found = q.presented_total(st, {"Revenues": 300e6, EXCL: 320e6})
    assert (found["status"], found["value"]) == ("confirmed", 300e6)


def test_two_consolidated_totals_with_different_tags_are_a_conflict_not_a_guess():
    st = statement([(EXCL, "Total revenues from contracts with customers", ["3,580"]),
                    ("Revenues", "Total revenues and other income", ["2,930"])])
    assert q.presented_total(st, {"Revenues": 2930e6, EXCL: 3580e6})["status"] == "two_totals"


def test_excise_tax_convention_picks_the_net_line_by_value_even_when_tags_are_swapped():
    usual = statement([(INCL, "Sales", ["4,276"]), ("ExciseAndSalesTaxes", "Excise taxes", ["(952)"]), (EXCL, "Net sales", ["3,324"])])
    found = q.presented_total(usual, {INCL: 4276e6, EXCL: 3324e6})
    assert (found["status"], found["label"], found["value"]) == ("convention", "Net sales", 3324e6)
    swapped = statement([(EXCL, "Sales", ["11,724"]), ("ExciseAndSalesTaxes", "Excise taxes", ["(2,070)"]), (INCL, "Net sales", ["9,654"])])
    found = q.presented_total(swapped, {EXCL: 11724e6, INCL: 9654e6})                 # the Molson Coors tagging
    assert (found["status"], found["label"], found["tag"], found["value"]) == ("convention", "Net sales", INCL, 9654e6)


def test_two_revenue_lines_without_a_total_label_stay_unclear():
    st = statement([(INCL, "Revenue", ["9,671"]), ("InterestAndOtherIncome", "Interest and other", ["76"]),
                    ("Revenues", "Revenues", ["9,304"])])                          # a sum that includes other income
    assert q.presented_total(st, {INCL: 9671e6, "Revenues": 9304e6})["status"] == "unclear"
    assert q.presented_total(statement([("CostOfRevenue", "Cost", ["1"])]), {"Revenues": 1.0})["status"] == "no_revenue_line"


def test_the_corrected_figure_is_the_statement_line_or_nothing():
    assert q.resolve_with_statement({}, {"status": "confirmed", "value": 5.0}) == (5.0, "presented_total")
    assert q.resolve_with_statement({}, {"status": "convention", "value": 4.0}) == (4.0, "net_of_assessed_tax")
    for status in ("unclear", "two_totals", "value_not_shown", "statement_not_read"):
        assert q.resolve_with_statement({}, {"status": status}) == (None, "conflict")
    assert q.resolve_with_statement({}, None) == (None, "conflict")


def summary_xml(reports):
    blocks = "".join(f"<Report><HtmlFileName>{f}</HtmlFileName><LongName>{ln}</LongName><ShortName>{sn}</ShortName>{cat}</Report>"
                     for f, ln, sn, cat in reports)
    return f"<FilingSummary><MyReports>{blocks}</MyReports></FilingSummary>"


def test_income_statement_files_reads_both_summary_formats_and_puts_plain_statements_first():
    modern = summary_xml([("R2.htm", "1001 - Statement - Balance Sheets", "Balance Sheets", "<MenuCategory>Statements</MenuCategory>"),
                          ("R4.htm", "1003 - Statement - Statements of Comprehensive Income", "Statements of Comprehensive Income",
                           "<MenuCategory>Statements</MenuCategory>"),
                          ("R3.htm", "1002 - Statement - Statements of Income", "Statements of Income", "<MenuCategory>Statements</MenuCategory>"),
                          ("R5.htm", "1004 - Statement - Statements of Income (Parenthetical)", "Statements of Income (Parenthetical)",
                           "<MenuCategory>Statements</MenuCategory>"),
                          ("R9.htm", "2001 - Disclosure - Income Taxes", "Income Taxes", "<MenuCategory>Notes</MenuCategory>")])
    assert q.income_statement_files(modern) == ["R3.htm", "R4.htm"]
    old = summary_xml([("R2.htm", "1001 - Statement - CONSOLIDATED STATEMENTS OF EARNINGS", "CONSOLIDATED STATEMENTS OF EARNINGS", ""),
                       ("R3.htm", "1002 - Statement - CONSOLIDATED STATEMENTS OF OTHER COMPREHENSIVE INCOME", "OTHER COMPREHENSIVE INCOME", "")])
    assert q.income_statement_files(old) == ["R2.htm"]


# ---------------------------------------------------------------- the filing-date rule
def test_edgar_dates_late_and_weekend_acceptances_to_the_next_business_day():
    utc = timezone.utc
    assert q.predicted_filing_date(datetime(2025, 3, 3, 21, 0), utc) == date(2025, 3, 3)    # 16:00 New York, a Monday
    assert q.predicted_filing_date(datetime(2025, 3, 3, 22, 45), utc) == date(2025, 3, 4)   # 17:45 New York: next day
    assert q.predicted_filing_date(datetime(2025, 3, 7, 23, 0), utc) == date(2025, 3, 10)   # Friday 18:00 -> Monday
    assert q.predicted_filing_date(datetime(2025, 3, 3, 21, 0), q.NEW_YORK) == date(2025, 3, 4)   # read as New York: 21:00


# ---------------------------------------------------------------- the versioned corrections
FIELDS = "cik, concept, tag, unit, period_start, period_end, value, filing_fiscal_year, filing_fiscal_period, form, filed, accession, source"


def fact(cik, tag, value, accession, concept="revenue", unit="USD", start="2024-01-01", end="2024-12-31", form="10-K", filed="2025-02-20"):
    return (cik, concept, tag, unit, start, end, value, 2024, "FY", form, filed, accession, "test")


def write_reference(directory, facts):
    directory.mkdir(parents=True)
    con = duckdb.connect()
    con.execute(f"""CREATE TABLE fundamentals (cik BIGINT, concept VARCHAR, tag VARCHAR, unit VARCHAR, period_start DATE, period_end DATE,
                    value DOUBLE, filing_fiscal_year INTEGER, filing_fiscal_period VARCHAR, form VARCHAR, filed DATE, accession VARCHAR,
                    source VARCHAR)""")
    con.executemany(f"INSERT INTO fundamentals ({FIELDS}) VALUES ({', '.join('?' * 13)})", facts)
    con.execute(f"COPY fundamentals TO '{(directory / 'fundamentals.parquet').as_posix()}' (FORMAT PARQUET)")


def store_statement(downloads, cik, accession, page):
    folder = downloads / "sec_edgar" / "archives" / str(cik) / accession.replace("-", "")
    folder.mkdir(parents=True)
    (folder / "FilingSummary.xml").write_text(summary_xml([("R2.htm", "1002 - Statement - Statements of Income", "Statements of Income",
                                                             "<MenuCategory>Statements</MenuCategory>")]))
    (folder / "R2.htm").write_text(page)


def test_corrections_use_the_statement_for_disputed_groups_and_leave_the_reference_untouched(tmp_path):
    ref, out, downloads = tmp_path / "reference", tmp_path / "corrections", tmp_path / "downloads"
    write_reference(ref, [
        fact(1, "Revenues", 100e6, "0000000001-25-000001"), fact(1, EXCL, 120e6, "0000000001-25-000001"),   # disputed, statement says 100
        fact(2, "Revenues", 500e6, "0000000002-25-000001"),                                                   # one tag: rules agree
        fact(3, EXCL, 11724e6, "0000000003-25-000001"), fact(3, INCL, 9654e6, "0000000003-25-000001"),        # swapped excise tags
        fact(4, "Revenues", 10e6, "0000000004-25-000001"), fact(4, EXCL, 12e6, "0000000004-25-000001"),       # disputed, no statement
        fact(5, "Revenues", 7e6, "0000000005-25-000001", end="2027-07-17", concept="revenue", filed="2025-02-20"),   # flagged date
        fact(6, "EarningsPerShareDiluted", 1.5, "0000000006-25-000001", concept="eps_diluted", unit="pure"),          # flagged unit
    ])
    store_statement(downloads, 1, "0000000001-25-000001",
                    report([(EXCL, "Gross revenues", ["120"]), ("PromotionalAllowance", "Less: allowances", ["(20)"]), ("Revenues", "Total revenues", ["100"])]))
    store_statement(downloads, 3, "0000000003-25-000001",
                    report([(EXCL, "Sales", ["11,724"]), ("ExciseAndSalesTaxes", "Excise taxes", ["(2,070)"]), (INCL, "Net sales", ["9,654"])]))
    before = hashlib.sha256((ref / "fundamentals.parquet").read_bytes()).hexdigest()

    receipt = q.build_corrections(ref, out, downloads)

    assert hashlib.sha256((ref / "fundamentals.parquet").read_bytes()).hexdigest() == before        # frozen input unchanged
    rows = {r["cik"]: r for r in map(json.loads, (out / "revenue_resolution.jsonl").read_text().splitlines())}
    assert (rows[1]["v1_largest"], rows[1]["corrected"], rows[1]["corrected_how"]) == (120e6, 100e6, "presented_total")
    assert (rows[2]["corrected"], rows[2]["corrected_how"]) == (500e6, "rules_agree")
    assert (rows[3]["v1_largest"], rows[3]["corrected"], rows[3]["corrected_how"]) == (11724e6, 9654e6, "net_of_assessed_tax")
    assert (rows[4]["corrected"], rows[4]["corrected_how"]) == (None, "conflict")                  # no evidence, no figure
    assert 5 not in rows                                                                            # not an annual period
    assert receipt["corrected_outcomes"] == {"presented_total": 1, "rules_agree": 1, "net_of_assessed_tax": 1, "conflict": 1}
    assert receipt["evidence"]["disputed_groups"] == 3 and receipt["evidence"]["filings_with_a_statement"] == 2
    flags = duckdb.connect().execute(f"SELECT cik, flag FROM read_parquet('{(out / 'fact_flags.parquet').as_posix()}') ORDER BY 1").fetchall()
    assert flags == [(5, "period_end_after_filed"), (6, "unexpected_unit")]
    assert json.loads((out / "RECEIPT.json").read_text())["reads"] == "reference v1 (unchanged)"
