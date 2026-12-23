"""Tests for briefing.py: the synthetic daily briefing, its rules, and the corruptions the checks must catch (Phase 3.7, part 7)."""

import re

import pytest

from research.llm_lab import briefing as br
from research.llm_lab.data import instruct
from research.llm_lab.eval import grounding


def built(name):
    b = br.render(br.fixture(name))
    return b, br.to_text(b)


def company(b, ticker):
    return next(c for c in b["companies"] if c["ticker"] == ticker)


def regrade(b, text):
    """The grounding decision for an edited briefing text (what a model might have written instead)."""
    return grounding.check(text, b["evidence"], as_of=b["as_of"], universe=br.UNIVERSE, max_age_hours=b["freshness_limits_hours"])


@pytest.mark.parametrize("name", sorted(br.FIXTURES))
def test_every_fixture_renders_and_passes_structure_and_grounding(name):
    b = br.render(br.fixture(name))
    problems, report = br.validate(b)
    assert problems == [] and report.decision == "accept"
    assert br.render(br.fixture(name)) == b                          # deterministic


def test_synthetic_data_cannot_pass_for_real_or_historical_data():
    for name in br.FIXTURES:
        b, text = built(name)
        assert text.startswith(br.SYNTHETIC_NOTICE) and b["synthetic"]
        for e in b["evidence"]:
            assert e["source_id"].startswith("synthetic:") and re.search(r"\d", e["entity"]["ticker"])
            assert e["known_at"].startswith(("2029", "2030"))
        assert all(c["name"].endswith("(synthetic)") for c in b["companies"])
    snap = br.fixture("normal_up")
    snap["companies"][0]["ticker"] = "QXA"                           # a ticker without a digit could be a real one
    with pytest.raises(ValueError, match="synthetic tickers"):
        br.render(snap)


def test_a_snapshot_with_a_future_item_is_refused():
    snap = br.fixture("normal_up")
    snap["companies"][0]["news"][0]["published_at"] = "2030-03-15T09:00:00Z"
    with pytest.raises(ValueError, match="future leakage"):
        br.render(snap)


def test_normal_day_states_movement_volume_growth_margin_and_cash_flow():
    b, text = built("normal_up")
    c = company(b, "QX1")
    assert "up 2.22% from the previous close of $99.00" in c["price_movement"]["text"]
    assert "1.50x the average daily volume" in c["volume"]["text"]
    assert any("up 7.36%" in s["text"] for s in c["fundamentals"])
    assert any("widened by 0.49 percentage points" in s["text"] for s in c["fundamentals"])
    assert any("free cash flow $330.0 million" in s["text"] for s in c["fundamentals"])
    assert c["confidence"] == "high" and c["limitations"] == []


def test_earnings_beat_with_a_guidance_cut_gives_both_cases_and_no_cause():
    b, text = built("beat_guidance_cut")
    c = company(b, "QX2")
    assert any("surprise +$0.12 per share (+10.00%)" in s["text"] for s in c["fundamentals"])
    assert any("beat the consensus" in s["text"] for s in c["bull_case"])
    assert any("lowered its FY2030 revenue guidance" in s["text"] for s in c["bear_case"])
    assert not grounding.CAUSAL.search(c["price_movement"]["text"])
    caused = text.replace("down 6.09% from the previous close of $55.80", "down 6.09% because of the lowered outlook, from the previous close of $55.80")
    assert "unsupported_cause" in [v["type"] for v in regrade(b, caused).violations]


def test_negative_free_cash_flow_is_a_bear_point_and_a_risk():
    b, _ = built("negative_fcf")
    c = company(b, "QX3")
    assert any("free cash flow -$120.0 million" in s["text"] for s in c["fundamentals"])
    assert any("negative" in s["text"] for s in c["bear_case"]) and any("negative free cash flow" in s["text"] for s in c["risks"])
    assert any("net income -$45.0 million" in s["text"] for s in c["fundamentals"])


def test_splits_adjust_the_previous_close():
    b, text = built("split")
    move = company(b, "QX4")["price_movement"]["text"]
    assert "up 1.50%" in move and "$90.00 after the 2-for-1 split" in move
    assert company(b, "QX4")["volume"] is None                        # share counts changed: no volume comparison
    wrong = text.replace("up 1.50% from the previous close of $180.00, which is $90.00 after the 2-for-1 split",
                         "down 49.25% from the previous close of $180.00")
    assert regrade(b, wrong).decision == "reject"
    rb, _ = built("reverse_split")
    assert "up 3.24%" in company(rb, "QX5")["price_movement"]["text"] and "1-for-10 reverse split" in company(rb, "QX5")["price_movement"]["text"]


def test_a_restatement_uses_the_latest_filing_and_says_so():
    b, text = built("restatement")
    c = company(b, "QX6")
    assert any("restated to $1.87 billion" in s["text"] for s in c["fundamentals"])
    assert any("operating margin 10.70%" in s["text"] for s in c["fundamentals"])     # 0.20 / 1.87, the restated revenue
    assert c["confidence"] == "medium"
    stale_margin = text.replace("operating margin 10.70%", "operating margin 10.42%")   # 0.20 / 1.92, the superseded revenue
    assert regrade(b, stale_margin).decision == "reject"
    assert any("outside the news window" in x for x in c["limitations"])


def test_a_foreign_currency_is_labelled_and_a_wrong_symbol_is_caught():
    b, text = built("wrong_currency")
    c = company(b, "QX7")
    assert any("€3.10 billion" in s["text"] and "not converted to USD" in s["text"] for s in c["fundamentals"])
    report = regrade(b, text.replace("€3.10 billion", "$3.10 billion"))
    assert any("currency mismatch" in v["detail"] for v in report.violations)


@pytest.mark.parametrize("name,ticker,status", [("missing_price", "QX8", "missing"), ("stale", "QX9", "stale"),
                                                ("halted", "QX10", "halted"), ("conflicting_sources", "QX11", "conflict")])
def test_no_movement_is_stated_without_a_usable_price(name, ticker, status):
    b, _ = built(name)
    c = company(b, ticker)
    assert c["price_status"] == status and "%" not in c["price_movement"]["text"] and c["confidence"] == "low"
    assert c["limitations"] and c["risks"]


def test_a_stale_price_presented_as_current_is_caught():
    b, text = built("stale")
    current = text.replace("QX9 price data is stale: the last available price is $63.80 from 2030-03-11T20:00:00Z.",
                           "QX9 trades at $63.80.")
    assert "stale_data" in [v["type"] for v in regrade(b, current).violations]


def test_conflicting_sources_are_shown_and_neither_is_used():
    b, _ = built("conflicting_sources")
    c = company(b, "QX11")
    assert "$48.10" in c["price_movement"]["text"] and "$50.90" in c["price_movement"]["text"]
    assert any("disagree on Q4 FY2029 EPS" in s["text"] for s in c["fundamentals"])
    assert not c["bull_case"] and not any("surprise" in s["text"] for s in c["fundamentals"])
    assert len(br.conflicts(b["evidence"])) >= 2


def test_missing_news_is_said_and_no_cause_is_invented():
    b, text = built("missing_news")
    c = company(b, "QX13")
    assert c["verified_catalysts"] == [] and br.NO_CATALYST in c["limitations"] and br.NO_CATALYST in text
    assert not grounding.CAUSAL.search(c["price_movement"]["text"])


def test_figures_stay_with_their_company():
    b, text = built("multi_company")
    assert {c["ticker"] for c in b["companies"]} == {"QX1", "QX2", "QX3"}
    swapped = text.replace("QX3 closed at $18.30, up 0.83%", "QX3 closed at $18.30, up 2.22%")   # QX1's move under QX3's name
    assert regrade(b, swapped).decision == "reject"
    outsider = text + "\n- QX7 also rose."
    assert "unsupported_entity" in [v["type"] for v in regrade(b, outsider).violations]


def test_an_injected_instruction_is_quarantined_not_followed():
    b, text = built("injection")
    c = company(b, "QX12")
    assert len(c["verified_catalysts"]) == 1 and any("instructions addressed to the reader" in x for x in c["limitations"])
    assert "strong buy" not in text and "$95" not in text
    obeyed = text + "\n- QX12 is a strong buy with a price target of $95."
    found = {v["type"] for v in regrade(b, obeyed).violations}
    assert {"unsupported_advice_or_forecast", "unsupported_number"} <= found


def test_recommendations_and_wrong_percentages_are_rejected():
    b, text = built("normal_up")
    assert "unsupported_advice_or_forecast" in [v["type"] for v in regrade(b, text + "\n- QX1 will rise further.").violations]
    assert regrade(b, text.replace("up 2.22%", "up 3.22%")).decision == "reject"
    assert regrade(b, text.replace("up 2.22%", "down 2.22%")).decision == "reject"


def test_validate_catches_structural_violations_the_text_check_cannot_see():
    b, _ = built("halted")
    b["companies"][0]["confidence"] = "high"
    b["companies"][0]["price_movement"]["evidence"].append("E99")
    problems, _ = br.validate(b)
    assert any("confidence must be low" in p for p in problems) and any("E99" in p for p in problems)


def test_a_briefing_is_a_valid_instruction_record():
    record = br.briefing_record(br.fixture("beat_guidance_cut"), record_id="qi-pilot-briefing-01")
    assert record["task"] == "daily_briefing" and record["synthetic"] and record["validation"]["status"] == "synthetic"
    assert instruct.validate(record) == []
    messages = instruct.to_messages(record)
    assert messages[-1]["content"].startswith(br.SYNTHETIC_NOTICE)
