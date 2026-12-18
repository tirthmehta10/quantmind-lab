"""
The knowledge graph (graph/kg.py), built from a made-up miniature of the
reference tables: five companies, six tickers (one without a company link, two
for the same company), a member that left the index, and three 8-K events.
"""

from __future__ import annotations

from datetime import date

import pytest

from research.llm_lab.data import contracts, tables
from research.llm_lab.graph import kg

D = date


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    ref = tmp_path_factory.mktemp("reference")
    company = lambda cik, name, sic, text, sector, industry: {
        "cik": cik, "name": name, "sic": sic, "sic_description": text, "fiscal_year_end": "1231", "current_tickers": None,
        "gics_sector": sector, "gics_sub_industry": industry, "has_xbrl_facts": True, "as_of": "2026-12-11", "source": "sec_edgar"}
    tables.write("security_master", [
        company(1, "Alpha Corp", 3571, "Electronic Computers", "Information Technology", "Technology Hardware"),
        company(2, "Beta Inc", 3571, "Electronic Computers", "Information Technology", "Technology Hardware"),
        company(3, "Gamma Bank", 6021, "National Commercial Banks", "Financials", "Diversified Banks"),
        company(4, "Delta Old Co", 3571, "Electronic Computers", None, None),                    # left the index: no GICS label
        company(5, "Epsilon Ltd", 3559, "Special Industry Machinery", "Industrials", "Technology Hardware"),   # disagrees on the sector
    ], ref)
    member = lambda ticker, cik, start, end=None: {"index_id": "sp500", "ticker": ticker, "cik": cik, "start": start, "end": end,
                                                   "source": "sp500_membership"}
    tables.write("index_membership", [member("AAA", 1, "2016-01-04"), member("AAB", 1, "2016-01-04"), member("BBB", 2, "2018-03-19"),
                                      member("GGG", 3, "2016-01-04"), member("DDD", 4, "2016-01-04", "2019-06-03"),
                                      member("EEE", 5, "2016-01-04"), member("XXX", None, "2016-01-04", "2017-01-03")], ref)
    link = lambda ticker, cik, start, end, method, evidence, state: {
        "ticker": ticker, "cik": cik, "valid_from": start, "valid_to": end, "method": method, "evidence": evidence,
        "validation": state, "source": "sp500_membership"}
    tables.write("ticker_links", [
        link("AAA", 1, "2016-01-04", None, "current_list", "the current list names this company; SEC ticker file agrees", "validated"),
        link("AAB", 1, "2016-01-04", None, "document_prefix", "9 report files named 'aab-...'", "unverified"),
        link("BBB", 2, "2018-03-19", None, "current_list", "the current list names this company; SEC ticker file agrees", "validated"),
        link("GGG", 3, "2016-01-04", None, "current_list", "the current list names this company; SEC ticker file agrees", "validated"),
        link("DDD", 4, "2016-01-04", "2019-06-03", "document_prefix", "12 report files named 'ddd-...'", "unverified"),
        link("EEE", 5, "2016-01-04", None, "current_list", "the current list names this company; SEC ticker file agrees", "validated"),
        link("XXX", None, "2016-01-04", "2017-01-03", "none", "no filer found with this ticker in the interval", "unresolved"),
    ], ref)
    event = lambda n, cik, kind, day, known: {"event_id": f"{cik}:acc-{n}:x", "cik": cik, "event_type": kind, "occurred_on": day,
                                              "known_at": known, "session": "after_close", "evidence": f"acc-{n}",
                                              "validation": "validated", "source": "sec_edgar"}
    tables.write("events", [event(1, 1, "impairment", "2020-03-10", "2020-03-12 21:10:00"),
                            event(2, 1, "earnings_release", "2020-01-28", "2020-01-28 21:30:00"),
                            event(3, 1, "earnings_release", "2020-01-28", "2020-01-28 21:45:00"),      # an amended release, same day
                            event(4, 4, "restructuring", "2018-05-01", "2018-05-02 12:00:00")], ref)
    tables.write("macro_series", [{"series": "tsy_10y", "date": "2020-01-02", "value": 1.88, "known_on": "2020-01-03", "source": "frb_h15"}], ref)
    out = tmp_path_factory.mktemp("graph")
    return {"receipt": kg.build(ref, out), "out": out}


def test_what_gets_built(built):
    r = built["receipt"]
    assert r["entities_by_type"] == {"company": 5, "economic_indicator": 1, "event": len(set(contracts.EIGHT_K_EVENTS.values())),
                                     "index": 1, "industry": 5, "sector": 3, "security": 7}
    assert {k: v["edges"] for k, v in r["edges_by_relation"].items()} == {
        "AFFECTED_BY": 3, "ISSUED_BY": 6, "MEMBER_OF": 5, "OPERATES_IN": 5 + 4 + 4, "PART_OF": 3}
    assert r["edges_with_unknown_endpoint"] == 0 and r["edges_without_evidence"] == 0
    assert r["entities_without_any_edge"]["security"] == 1                                  # XXX: a known ticker, an unknown company
    assert r["entities_without_any_edge"]["economic_indicator"] == 1                        # no measured exposure yet
    assert set(r["relations_defined_but_not_built"]) == {"SUPPLIES_TO", "CUSTOMER_OF", "COMPETES_WITH", "EXPOSED_TO"}
    assert r["entity_types_with_no_rows"] == ["product"]
    assert "defined, not built" in kg.report(r)


def test_edges_carry_evidence_time_and_checking(built):
    g = kg.load(built["out"])
    membership = kg.neighbours(g, "company:1", "MEMBER_OF")
    assert len(membership) == 1 and "AAA, AAB" in membership[0]["evidence"]                  # two share classes, one edge
    assert membership[0]["validation"] == "unverified"                                       # as weak as its weakest link
    assert kg.neighbours(g, "company:2", "MEMBER_OF")[0]["validation"] == "validated"
    earnings = [e for e in kg.neighbours(g, "company:1", "AFFECTED_BY") if e["node"] == "event:earnings_release"]
    assert len(earnings) == 1 and earnings[0]["evidence"] == "8-K acc-2 (+1 more that day)"
    assert str(earnings[0]["known_at"]) == "2020-01-28 21:30:00"                             # the first moment it was public
    issuer = kg.neighbours(g, "security:DDD", "ISSUED_BY")[0]
    assert issuer["node"] == "company:4" and issuer["evidence"].startswith("document_prefix: 12 report files")
    with pytest.raises(KeyError):
        kg.neighbours(g, "company:999")


def test_the_graph_of_a_past_day(built):
    members = lambda g: {e["node"] for e in kg.neighbours(g, kg.INDEX, "MEMBER_OF", direction="in")}
    assert members(kg.load(built["out"], as_of=D(2017, 6, 30))) == {"company:1", "company:3", "company:4", "company:5"}
    assert members(kg.load(built["out"], as_of=D(2020, 1, 2))) == {"company:1", "company:2", "company:3", "company:5"}   # 4 left, 2 joined
    happened = lambda day: {e["node"] for e in kg.neighbours(kg.load(built["out"], as_of=day), "company:1", "AFFECTED_BY")}
    assert "event:impairment" not in happened(D(2020, 3, 11))                                # it happened on the 10th, unannounced
    assert "event:impairment" in happened(D(2020, 3, 12))                                    # the 8-K is public


def test_todays_labels_are_not_silently_used_for_the_past(built):
    past = kg.load(built["out"], as_of=D(2019, 1, 31))
    assert kg.neighbours(past, "company:1", "OPERATES_IN") == []                             # nobody recorded the 2019 label
    assumed = kg.load(built["out"], as_of=D(2019, 1, 31), assume_static=True)
    labels = kg.neighbours(assumed, "company:1", "OPERATES_IN")
    assert {e["node"] for e in labels} == {"industry:sic:3571", "industry:Technology Hardware", "sector:Information Technology"}
    assert all(e["assumed"] for e in labels)                                                 # visible in every result
    assert "[assumed unchanged]" in "\n".join(kg.describe(assumed, "company:1"))
    today = kg.load(built["out"], as_of=D(2026, 12, 31))
    assert len(kg.neighbours(today, "company:1", "OPERATES_IN")) == 3 and not kg.neighbours(today, "company:1", "OPERATES_IN")[0]["assumed"]


def test_walking_the_graph(built):
    g = kg.load(built["out"])
    assert kg.peers(g, "company:1") == {"sector:Information Technology": ["company:2"],
                                        "industry:Technology Hardware": ["company:2", "company:5"],
                                        "industry:sic:3571": ["company:2", "company:4"]}
    hops = kg.path(g, "security:AAA", "company:2")
    assert [(h["from"], h["relation"], h["to"]) for h in hops][0] == ("security:AAA", "ISSUED_BY", "company:1")
    assert len(hops) == 3 and all(h["evidence"] for h in hops) and hops[-1]["from"] == "company:2"
    assert kg.path(g, "company:1", "economic_indicator:tsy_10y") is None                     # nothing joins them yet
    assert kg.path(g, "security:AAA", "company:2", max_hops=2) is None
    sentences = kg.describe(g, "security:AAA")
    assert sentences == ["AAA ISSUED_BY Alpha Corp from 2016-01-04. Evidence: current_list: the current list names this company; "
                         "SEC ticker file agrees (validated)"]


def test_conflicting_statements_stay_out_unless_asked_for(built):
    g = kg.load(built["out"])
    assert kg.neighbours(g, "industry:Technology Hardware", "PART_OF") == []                 # two sectors claimed: neither is used
    assert [e["node"] for e in kg.neighbours(g, "industry:Diversified Banks", "PART_OF")] == ["sector:Financials"]
    everything = kg.load(built["out"], checked=("validated", "unverified", "conflict"))
    assert {e["node"] for e in kg.neighbours(everything, "industry:Technology Hardware", "PART_OF")} == {
        "sector:Information Technology", "sector:Industrials"}
    only = kg.load(built["out"], relations=("MEMBER_OF",))
    assert {d["relation"] for _, _, d in only.edges(data=True)} == {"MEMBER_OF"}
