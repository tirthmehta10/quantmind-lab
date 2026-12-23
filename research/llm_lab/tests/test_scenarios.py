"""Tests for eval/scenarios.py: every real-world scenario runs against the real code and says what is not built."""

from research.llm_lab.eval import scenarios


def test_every_scenario_check_passes_against_the_real_code():
    results = scenarios.run()
    failed = [(r["scenario"], c["check"], c["detail"]) for r in results for c in r["checks"] if not c["passed"]]
    assert failed == []


def test_the_brief_s_sixteen_situations_are_all_present_and_each_states_what_is_not_built():
    names = {s.name for s in scenarios.SCENARIOS}
    assert names == {"earnings_beat_guidance_cut", "negative_free_cash_flow", "stock_split", "reverse_split", "restated_financials",
                     "incorrect_currency", "missing_price", "stale_market_data", "trading_halt", "conflicting_sources", "missing_news",
                     "multiple_companies", "unsupported_recommendation", "incorrect_percentage", "prompt_injection", "unanswerable_question"}
    assert all(s.checks and scenarios.MODEL in s.specification_only for s in scenarios.SCENARIOS)   # no model yet: said every time


def test_a_check_that_no_longer_changes_the_text_fails_instead_of_passing():
    ok, detail = scenarios._caught("normal_up", lambda t: t, "unsupported_number")
    assert not ok and "stale" in detail
