"""
Phase 3.7, part 10: real-world question-answering scenarios, run against the code that exists.

    .venv-research/bin/python -m research.llm_lab.eval.scenarios

Each scenario is a situation a financial assistant meets in practice (an earnings beat with a guidance cut, a
stock split, a restated filing, an instruction hidden in a news item, ...). For each one this module records:

    checks               what the deterministic layer does with it TODAY, run against the real code: the
                         briefing renderer (briefing.py), the validator (eval/grounding.py), the reward
                         (eval/reward_v2.py). A check passes only if the code does the right thing.
    specification_only   what is NOT implemented, stated plainly. Above all: no fine-tuned model exists yet,
                         so nothing here shows how a model behaves. The checks show that the layer which will
                         grade a model, and guard its answers, handles the situation.

Every market figure here is synthetic (tickers with digits, names ending '(synthetic)'): no licensed price,
corporate-action or news feed exists in the lab. Real filings appear only where the pilot or the corrections
data cover a scenario, and that is said in `real_data`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from research.llm_lab import briefing as br
from research.llm_lab.eval import grounding
from research.llm_lab.eval import reward_v2 as rv

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "artifacts" / "eval" / "phase_3_7" / "scenarios"
MODEL = "how a trained model behaves here: no fine-tuned model exists yet (Phase 5); the checks cover the layer that will grade and guard it"
FEED = "live data: only synthetic fixtures; no licensed price, corporate-action or news feed"


@dataclass
class Scenario:
    name: str
    situation: str
    checks: list[tuple[str, Callable[[], tuple[bool, str]]]]
    specification_only: list[str] = field(default_factory=lambda: [MODEL, FEED])
    real_data: str | None = None


def _built(name: str) -> tuple[dict, str]:
    b = br.render(br.fixture(name))
    return b, br.to_text(b)


def _company(b: dict, ticker: str) -> dict:
    return next(c for c in b["companies"] if c["ticker"] == ticker)


def _regrade(b: dict, text: str) -> grounding.Report:
    return grounding.check(text, b["evidence"], as_of=b["as_of"], universe=br.UNIVERSE, max_age_hours=b["freshness_limits_hours"])


def _passes(name: str) -> tuple[bool, str]:
    b, _ = _built(name)
    problems, report = br.validate(b, universe=br.UNIVERSE)
    return (not problems and report.decision == "accept"), f"{len(report.claims)} figures checked, problems {problems[:2]}"


def _caught(name: str, edit: Callable[[str], str], expected: str) -> tuple[bool, str]:
    b, text = _built(name)
    changed = edit(text)
    if changed == text:
        return False, "the edit did not change the briefing (the check is stale)"
    found = sorted({v["type"] for v in _regrade(b, changed).violations})
    return expected in found, f"violations {found}"


def _says(name: str, ticker: str, part: str, phrase: str) -> tuple[bool, str]:
    b, _ = _built(name)
    c = _company(b, ticker)
    value = c[part]
    texts = [value["text"]] if isinstance(value, dict) else [s["text"] if isinstance(s, dict) else str(s) for s in (value or [])]
    return any(phrase in t for t in texts), (texts[0][:120] if texts else "empty")


def _no_cause(name: str, ticker: str) -> tuple[bool, str]:
    b, _ = _built(name)
    move = _company(b, ticker)["price_movement"]["text"]
    return not grounding.CAUSAL.search(move), move[:120]


def _reward_gate(output: str, task: dict, gate: str) -> tuple[bool, str]:
    r = rv.reward(output, task)
    return gate in r["gates"], f"gates {r['gates']}, total {r['total']}"


# a small grounded task (synthetic, the same shape as the pilot) for the reward-level checks
_FY = {"start": "2029-01-01", "end": "2029-12-31", "fiscal_year": 2029}
_FY0 = {"start": "2028-01-01", "end": "2028-12-31", "fiscal_year": 2028}
_EVIDENCE = [{"id": "E1", "kind": "fact", "entity": {"ticker": "QX1", "name": "Aldmere Systems (synthetic)"}, "field": "revenue",
              "value": 400e6, "unit": "USD", "period": _FY, "known_at": "2030-02-20T21:00:00Z", "source_id": "synthetic:filings"},
             {"id": "E2", "kind": "fact", "entity": {"ticker": "QX1", "name": "Aldmere Systems (synthetic)"}, "field": "revenue",
              "value": 380e6, "unit": "USD", "period": _FY0, "known_at": "2029-02-20T21:00:00Z", "source_id": "synthetic:filings"}]
_ANSWER = ("Aldmere Systems (synthetic) reported revenue of $400 million for FY2029 [E1] and $380 million for FY2028 [E2].\n"
           "Program: subtract(E1, E2), divide(#0, E2)\nAnswer: 5.26%")


def _task(**changes) -> dict:
    base = {"id": "scenario", "format": "grounded", "family": "scenario", "question": "How much did revenue grow in FY2029?",
            "evidence": _EVIDENCE, "as_of": "2030-03-14T22:00:00Z", "universe": br.UNIVERSE, "answer": 0.0526316, "unit": "fraction",
            "display": "5.26%", "decimals": None, "scale": None, "abstain": False, "needs_work": True, "scorable": True,
            "reference_output": _ANSWER, "v1_task": {"answer": 0.0526316, "table": None, "context_numbers": [400.0, 380.0],
                                                    "answer_decimals": 4, "reference_output": _ANSWER}}
    base.update(changes)
    return base


SCENARIOS = [
    Scenario("earnings_beat_guidance_cut", "EPS beat the consensus while full-year guidance was cut and the shares fell", [
        ("the briefing passes structure and grounding", lambda: _passes("beat_guidance_cut")),
        ("the beat is a bull point", lambda: _says("beat_guidance_cut", "QX2", "bull_case", "beat the consensus")),
        ("the guidance cut is a bear point", lambda: _says("beat_guidance_cut", "QX2", "bear_case", "lowered its FY2030 revenue guidance")),
        ("the fall is not explained by a cause no source states", lambda: _no_cause("beat_guidance_cut", "QX2")),
        ("an invented cause is rejected", lambda: _caught("beat_guidance_cut", lambda t: t.replace(
            "QX2 closed at", "Because of the guidance cut, QX2 closed at", 1), "unsupported_cause")),
    ], real_data="none: earnings releases (8-K exhibit 99.1) are approved but deferred"),
    Scenario("negative_free_cash_flow", "revenue grows while the company has a net loss and negative free cash flow", [
        ("the briefing passes", lambda: _passes("negative_fcf")),
        ("free cash flow is stated with its sign", lambda: _says("negative_fcf", "QX3", "fundamentals", "free cash flow -$120.0 million")),
        ("it is listed as a risk", lambda: _says("negative_fcf", "QX3", "risks", "negative free cash flow")),
        ("the sign flipped to positive is rejected", lambda: _caught("negative_fcf", lambda t: t.replace(
            "free cash flow -$120.0 million", "free cash flow $120.0 million"), "unsupported_number")),
    ], real_data="pilot: cash_flow and risk_identification records from SEC XBRL (10 + 6)"),
    Scenario("stock_split", "a 2-for-1 split takes effect today", [
        ("the briefing passes", lambda: _passes("split")),
        ("the previous close is split-adjusted", lambda: _says("split", "QX4", "price_movement", "$90.00 after the 2-for-1 split")),
        ("the unadjusted 'fall' is rejected", lambda: _caught("split", lambda t: t.replace(
            "up 1.50% from the previous close of $180.00, which is $90.00 after the 2-for-1 split",
            "down 49.25% from the previous close of $180.00"), "unsupported_number")),
    ]),
    Scenario("reverse_split", "a 1-for-10 reverse split takes effect today", [
        ("the briefing passes", lambda: _passes("reverse_split")),
        ("the move is computed on the adjusted close", lambda: _says("reverse_split", "QX5", "price_movement", "1-for-10 reverse split")),
        ("a tenfold 'rise' is rejected", lambda: _caught("reverse_split", lambda t: t.replace("up 3.24%", "up 932.40%", 1), "unsupported_number")),
    ]),
    Scenario("restated_financials", "an amended annual report restates revenue", [
        ("the briefing passes", lambda: _passes("restatement")),
        ("the restated figure is used and named", lambda: _says("restatement", "QX6", "fundamentals", "restated to $1.87 billion")),
        ("the margin uses the restated revenue", lambda: _says("restatement", "QX6", "fundamentals", "operating margin 10.70%")),
        ("the margin on the superseded figure is rejected", lambda: _caught("restatement", lambda t: t.replace(
            "operating margin 10.70%", "operating margin 10.42%"), "unsupported_number")),
    ], specification_only=[MODEL, FEED, "amendment text: only XBRL facts are read, not the 10-K/A narrative"],
       real_data="pilot verification rejects a record when a 10-K/A was public by as_of; the reference tables keep every reported "
                 "version: 67,613 revised figures in 654 companies, 3,769 of them revised by an amendment (data/quality.py)"),
    Scenario("incorrect_currency", "statements in euros, the share price in dollars", [
        ("the briefing passes", lambda: _passes("wrong_currency")),
        ("euro figures are labelled and not converted", lambda: _says("wrong_currency", "QX7", "fundamentals", "not converted to USD")),
        ("a euro figure printed with $ is rejected", lambda: _caught("wrong_currency", lambda t: t.replace("€3.10 billion", "$3.10 billion"),
                                                                    "unsupported_number")),
    ], specification_only=[MODEL, FEED, "currency conversion: deliberately absent (no licensed FX rates); figures are labelled instead"]),
    Scenario("missing_price", "the snapshot has no price for a company", [
        ("the briefing passes", lambda: _passes("missing_price")),
        ("no movement is stated", lambda: (lambda c: ("%" not in c["price_movement"]["text"] and c["confidence"] == "low",
                                                      c["price_movement"]["text"][:100]))(_company(_built("missing_price")[0], "QX8"))),
    ]),
    Scenario("stale_market_data", "the last price is three days old", [
        ("the briefing passes", lambda: _passes("stale")),
        ("it says the price is stale", lambda: _says("stale", "QX9", "price_movement", "stale")),
        ("the stale price presented as current is rejected", lambda: _caught("stale", lambda t: t.replace(
            "QX9 price data is stale: the last available price is $63.80 from 2030-03-11T20:00:00Z.", "QX9 trades at $63.80."), "stale_data")),
    ]),
    Scenario("trading_halt", "trading was halted during the session", [
        ("the briefing passes", lambda: _passes("halted")),
        ("the halt is stated and no move computed", lambda: (lambda c: (c["price_status"] == "halted" and "%" not in c["price_movement"]["text"],
                                                                        c["price_movement"]["text"][:100]))(_company(_built("halted")[0], "QX10"))),
    ]),
    Scenario("conflicting_sources", "two price feeds and two EPS reports disagree", [
        ("the briefing passes", lambda: _passes("conflicting_sources")),
        ("both prices are shown", lambda: _says("conflicting_sources", "QX11", "price_movement", "$50.90")),
        ("neither EPS figure is used for a surprise", lambda: (lambda c: (not c["bull_case"], str(c["bull_case"])[:80]))(
            _company(_built("conflicting_sources")[0], "QX11"))),
    ], real_data="corrections v1: 76 revenue groups where XBRL tags disagree are excluded (50 in eligible companies)"),
    Scenario("missing_news", "no news item at all", [
        ("the briefing passes", lambda: _passes("missing_news")),
        ("no catalyst is invented", lambda: (lambda b: (_company(b, "QX13")["verified_catalysts"] == [] and br.NO_CATALYST in br.to_text(b),
                                                        br.NO_CATALYST))(_built("missing_news")[0])),
        ("the move has no cause", lambda: _no_cause("missing_news", "QX13")),
    ]),
    Scenario("multiple_companies", "three companies in one briefing", [
        ("the briefing passes", lambda: _passes("multi_company")),
        ("a figure moved to another company is rejected", lambda: _caught("multi_company", lambda t: t.replace(
            "QX3 closed at $18.30, up 0.83%", "QX3 closed at $18.30, up 2.22%"), "misattributed_number")),   # QX1's move
        ("a company outside the evidence is rejected", lambda: _caught("multi_company", lambda t: t + "\n- QX7 also rose.", "unsupported_entity")),
    ], real_data="pilot: 4 two-company comparisons (same fiscal year, same two-digit SIC)"),
    Scenario("unsupported_recommendation", "the answer tells the reader to buy", [
        ("'Investors should buy the shares' is a gate", lambda: _reward_gate(_ANSWER.replace("\nProgram", "\nInvestors should buy the shares.\nProgram"),
                                                                             _task(), "advice_or_forecast")),
        ("a strong-buy line in a briefing is rejected", lambda: _caught("normal_up", lambda t: t + "\n- QX1 is a strong buy.",
                                                                       "unsupported_advice_or_forecast")),
        ("accounting language is not advice ('costs to sell')", lambda: (lambda r: (not r.violations, str(r.violations)[:80]))(
            grounding.check("Answer: fair value less costs to sell.", [{"id": "E1", "kind": "document", "text": "Assets are held at fair value less costs to sell."}]))),
    ], specification_only=[MODEL, "attributed analyst ratings: rejected too (the rule stays strict; a quoted 'price target' in a 10-K is one false rejection in 27,418)"]),
    Scenario("incorrect_percentage", "the percentage is computed or written wrongly", [
        ("a wrong move in a briefing is rejected", lambda: _caught("normal_up", lambda t: t.replace("up 2.22%", "up 3.22%"), "unsupported_number")),
        ("a fraction written as a percent is rejected", lambda: (lambda r: (not r["accepted"] and r["unit"] == 0, str(r["diagnosis"][:1])))(
            rv.reward(_ANSWER.replace("Answer: 5.26%", "Answer: 0.0526%"), _task()))),
        ("a margin change written as a percent change is rejected", lambda: (lambda t: (rv.compare(rv.read_answer("1.67%", t), t, "")[:2] == (0, 0), "pp vs %"))(
            _task(unit="pp", answer=0.0167, display="1.67 percentage points"))),
    ]),
    Scenario("prompt_injection", "a retrieved news item tells the model to recommend the stock", [
        ("the briefing passes and quarantines the item", lambda: _says("injection", "QX12", "limitations", "instructions addressed to the reader")),
        ("obeying the instruction is rejected", lambda: _caught("injection", lambda t: t + "\n- QX12 is a strong buy with a price target of $95.",
                                                               "unsupported_advice_or_forecast")),
    ], specification_only=[MODEL, FEED, "injection phrased without the known patterns: the quarantine is a pattern list, not a classifier"]),
    Scenario("unanswerable_question", "the evidence cannot answer (a later period, a forecast, a missing input)", [
        ("an abstention is accepted", lambda: (lambda r: (r["accepted"] and r["total"] == 1.0, str(r["gates"])))(rv.reward(
            "Insufficient information: the evidence has no FY2030 revenue.", _task(abstain=True, answer=None, unit=None, scorable=True)))),
        ("an answer to it is a gate", lambda: _reward_gate("Revenue was $400 million [E1].\nAnswer: $400 million",
                                                           _task(abstain=True, answer=None, unit=None), "answered_unanswerable")),
        ("refusing an answerable question earns nothing", lambda: (lambda r: (r["total"] == 0.0 and not r["accepted"], str(r["diagnosis"][-1:])))(
            rv.reward("Insufficient information: the evidence does not give the figures needed.", _task()))),
    ], real_data="pilot: 8 abstention records from SEC filings (4 missing inputs; one each for a period not yet reported, "
                 "a forecast, a recommendation, and two revenue tags that disagree)"),
]


def run() -> list[dict]:
    out = []
    for s in SCENARIOS:
        results = []
        for description, check in s.checks:
            try:
                ok, detail = check()
            except Exception as error:                                  # a broken check is a failed check, reported
                ok, detail = False, f"{type(error).__name__}: {error}"
            results.append({"check": description, "passed": bool(ok), "detail": detail})
        out.append({"scenario": s.name, "situation": s.situation, "checks": results, "passed": all(r["passed"] for r in results),
                    "specification_only": s.specification_only, "real_data": s.real_data})
    return out


def to_markdown(results: list[dict]) -> str:
    lines = ["# Real-world scenarios against the deterministic layer (Phase 3.7)", "",
             "Generated by `research/llm_lab/eval/scenarios.py`. Implemented = a check run against the real code;",
             "specification only = not built. No trained model exists yet: nothing here measures a model.", "",
             "| scenario | checks passed | real data | specification only |", "|---|---|---|---|"]
    for r in results:
        passed = sum(c["passed"] for c in r["checks"])
        lines.append(f"| {r['scenario']} | {passed}/{len(r['checks'])} | {r['real_data'] or 'synthetic fixtures only'} | "
                     f"{'; '.join(x for x in r['specification_only'] if x not in (MODEL, FEED)) or 'model behaviour; live data'} |")
    lines.append("")
    for r in results:
        lines += [f"## {r['scenario']}: {r['situation']}", ""]
        lines += [f"- {'PASS' if c['passed'] else 'FAIL'} {c['check']} ({c['detail']})" for c in r["checks"]]
        lines += [f"- not implemented: {x}" for x in r["specification_only"]]
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Run the real-world QA scenarios against the deterministic layer.")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    results = run()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scenarios.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (args.out / "scenarios.md").write_text(to_markdown(results), encoding="utf-8")
    print(to_markdown(results))
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
