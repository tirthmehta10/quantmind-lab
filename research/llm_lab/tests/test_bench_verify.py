"""
The verifier of QuantMind Bench, tested on a scenario written by hand.

Nothing here reads the frozen suite: a tiny scenario with a known answer is
built in this file, so a failure points at the verifier and not at the data.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_verify.py
"""

from __future__ import annotations

import pytest

from research.llm_lab.bench import solvers, units
from research.llm_lab.bench.schema import Key, Scenario
from research.llm_lab.bench.verify import parse_output, read_number, verify


def _row(rid, concept, start, end, value, filed):
    return {"id": rid, "concept": concept, "period_start": start, "period_end": end, "value": value, "unit": "USD", "form": "10-K",
            "filed": filed, "accession": "x"}


ROWS = [_row("r1", "revenue", "2018-01-01", "2018-12-31", 4834000000.0, "2019-02-20"),
        _row("r2", "revenue", "2019-01-01", "2019-12-31", 4731000000.0, "2020-02-20"),
        _row("r3", "revenue", "2019-01-01", "2019-12-31", 4700000000.0, "2021-02-20"),      # restated a year later
        _row("r4", "net_income", "2019-01-01", "2019-12-31", 310000000.0, "2020-02-20")]
TABLE = {"name": "facts", "caption": "a toy company", "columns": list(ROWS[0]), "rows": ROWS, "time_column": "filed"}
TERM = lambda end: {"table": "facts", "where": {"concept": "revenue", "period_end": end}, "duration": "annual"}


def growth():
    """Revenue growth 2018 -> 2019 as of mid-2020: (4731 - 4834) / 4834 = -2.13%. The restated 4,700 is from the future."""
    view = Scenario("T-1", "growth_and_earnings", "toy growth", "synthetic", "By what percentage did revenue change?",
                    {"type": "number", "unit": "percent", "decimals": 2}, [TABLE], [], "2020-06-30", ["evidence", "calculation"],
                    {"op": "formula", "expr": "(a - b) / b", "terms": {"a": TERM("2019-12-31"), "b": TERM("2018-12-31")}}, ["synthetic"], {},
                    "synthetic toy")
    key = Key("T-1", {"kind": "number", "value": (4731 - 4834) / 4834}, units.tolerance("percent", 2),
              {"required": ["r2", "r1"], "optional": [], "forbidden": {"r3": "future_evidence"}},
              [{"value": (4700 - 4834) / 4834, "code": "future_leak", "why": "this uses the figure restated in 2021."}],
              "Calculation: (4731000000 - 4834000000) / 4834000000\nAnswer: -2.13\nUnit: percent\nEvidence: r2, r1",
              "(4,731 - 4,834) / 4,834 = -2.13%.", {})
    return view, key


def level():
    """Revenue for 2019 as of mid-2020, in USD millions: 4,731."""
    view = Scenario("T-2", "point_in_time", "toy level", "synthetic", "What revenue had been reported?",
                    {"type": "number", "unit": "usd_millions", "decimals": 0}, [TABLE], [], "2020-06-30", ["evidence"],
                    {"op": "value", "term": TERM("2019-12-31")}, ["synthetic"], {}, "synthetic toy")
    key = Key("T-2", {"kind": "number", "value": 4731000000.0}, units.tolerance("usd_millions", 0),
              {"required": ["r2"], "optional": [], "forbidden": {"r3": "future_evidence"}},
              [{"value": 4834000000.0, "code": "wrong_period", "why": "this is 2018."}, {"value": 4700000000.0, "code": "future_leak", "why": "restated in 2021."}],
              "Answer: 4,731\nUnit: USD millions\nEvidence: r2", "The row filed in 2020 says 4,731.", {})
    return view, key


def codes(output, pair):
    return verify(output, *pair).codes()


# ------------------------------------------------------------------- units
def test_units_convert_inside_a_family_and_tolerance_is_one_unit_of_the_last_decimal():
    assert units.to_base(4731, "usd_millions") == 4731e6 and units.from_base(4731e6, "usd_billions") == pytest.approx(4.731)
    assert units.tolerance("usd_millions", 0) == 1e6
    assert units.tolerance("percent", 2) == pytest.approx(1e-4)
    assert units.tolerance("usd_per_share", 2) == pytest.approx(0.01)
    assert units.within(4730.6e6, 4731e6, 1e6) and not units.within(4729.4e6, 4731e6, 1e6)        # rounded or cut off: fine; two off: not
    assert units.format_value(4731e6, "usd_millions", 0) == "4,731" and units.format_value(-0.0213074, "percent", 2) == "-2.13"
    assert units.format_value(-0.00000001, "percent", 2) == "0"                                     # never "-0.00"


def test_units_are_read_the_ways_people_write_them():
    read = {"USD millions": "usd_millions", "$ bn": "usd_billions", "US$ thousand": "usd_thousands", "%": "percent", "pct": "percent",
            "percentage points": "percentage_points", "bps": "basis_points", "x": "multiple", "times": "multiple",
            "US dollars per share": "usd_per_share", "cents per share": "cents_per_share", "shares (millions)": "shares_millions",
            "a fraction": "fraction", "": None, "widgets": None}
    assert {text: units.parse_unit(text) for text in read} == read
    assert units.parse_unit("million", "money") == "usd_millions" and units.parse_unit("million", "count") == "shares_millions"
    assert units.parse_unit("million") is None                      # a bare scale word means nothing without the question's family


def test_a_number_is_read_with_its_sign_and_the_words_around_it():
    assert read_number("$4,731 million")[0] == 4731.0 and "million" in read_number("$4,731 million")[1]
    assert read_number("(103)")[0] == -103.0                         # brackets are a negative in accounts
    assert read_number("−" + "2.13%")[0] == -2.13             # a typographic minus sign
    assert read_number("about 37.82 percent")[0] == 37.82
    assert read_number("no figure here") is None


def test_the_last_labelled_line_counts_and_scale_means_unit():
    parsed = parse_output("Answer: 1\nEvidence: r1\nthinking again\nANSWER: 2\nScale: percent\nevidence : R2, r1")
    assert parsed["answer"] == "2" and parsed["unit"] == "percent" and parsed["cited"] == ["r1", "r2"]
    assert parse_output("no labels at all")["answer"] is None


# ---------------------------------------------------------------- answers
def test_reference_passes_and_every_check_is_reported():
    view, key = growth()
    verdict = verify(key.reference_output, view, key)
    assert verdict.passed and verdict.score == 1.0 and verdict.reasons == []
    assert verdict.checks == {"format": 1.0, "answer": 1.0, "evidence": 1.0, "calculation": 1.0}


def test_the_same_value_in_another_unit_of_the_family_passes():
    pair = level()
    for answer in ("Answer: 4,731", "Answer: $4,731 million", "Answer: 4.731\nUnit: USD billions", "Answer: 4731000\nUnit: USD thousands",
                   "Answer: 4,731,000,000\nUnit: US dollars"):
        assert verify(answer + "\nEvidence: r2", *pair).passed, answer


def test_each_kind_of_wrong_number_gets_its_own_reason():
    pair = level()
    expected = {"4,834": "wrong_period",                  # a mistake the key names
                "4,700": "future_leak",
                "4,731,000": "scale_error",               # thousands written where millions were asked
                "4.731": "scale_error",
                "-4,731": "sign_error",
                "4,740": "outside_tolerance",             # near, but 9 off where 1 is allowed
                "5,900": "wrong_value"}
    assert {answer: codes(f"Answer: {answer}\nEvidence: r2", pair)[0] for answer in expected} == expected
    assert codes("Answer: -0.0213\nEvidence: r2, r1", growth())[0] == "percent_fraction_confusion"


def test_a_unit_of_another_family_is_a_unit_error_whatever_the_digits():
    assert codes("Answer: 4,731\nUnit: percent\nEvidence: r2", level()) == ["unit_error"]
    assert codes("Answer: -2.13\nUnit: USD millions\nEvidence: r2, r1\nCalculation: (4731000000 - 4834000000) / 4834000000", growth())[0] == "unit_error"


def test_a_named_wrong_answer_explains_itself_to_the_evaluator_only():
    view, key = level()
    verdict = verify("Answer: 4,834\nEvidence: r2", view, key)
    assert "this is 2018" in verdict.reasons[0].detail and "4,731" in verdict.reasons[0].detail      # the evaluator sees the key
    public = verdict.public()
    assert public == {"scenario": "T-2", "passed": False, "score": verdict.score, "codes": ["wrong_period"]}
    assert "4,731" not in str(public) and "2018" not in str(public)                                   # a model would not


# --------------------------------------------------------------- evidence
def test_evidence_must_exist_be_allowed_be_complete_and_be_relevant():
    pair = level()
    cases = {"r2, r99": "fabricated_evidence",            # no such row
             "r2, r3": "future_evidence",                 # filed after the as-of day
             "r4": "missing_evidence",                    # the needed row is absent (and r4 is beside the point)
             "r2, r4": "irrelevant_evidence"}
    for cited, code in cases.items():
        verdict = verify(f"Answer: 4,731\nEvidence: {cited}", *pair)
        assert not verdict.passed and code in verdict.codes() and verdict.checks["answer"] == 1.0, cited
    assert codes("Answer: 4,731", pair) == ["no_evidence_line"]


def test_a_right_number_with_the_wrong_rows_is_not_a_pass_but_outranks_a_wrong_number():
    pair = level()
    right_value_wrong_rows = verify("Answer: 4,731\nEvidence: r4", *pair)
    wrong_value_right_rows = verify("Answer: 5,900\nEvidence: r2", *pair)
    nothing_right = verify("Answer: 5,900\nEvidence: r4", *pair)
    assert not right_value_wrong_rows.passed and not wrong_value_right_rows.passed
    assert right_value_wrong_rows.score > wrong_value_right_rows.score > nothing_right.score > 0     # format alone still earns a little


# ------------------------------------------------------------ calculation
def test_a_calculation_must_run_give_the_stated_answer_and_use_cited_figures():
    pair = growth()
    tail = "\nAnswer: -2.13\nUnit: percent\nEvidence: r2, r1"
    assert verify("Calculation: (4731 - 4834) / 4834" + tail, *pair).passed                # millions, where the rows are in dollars
    assert verify("Program: subtract(4731, 4834), divide(#0, 4834)" + tail, *pair).passed  # the FinQA program language of eval/verifiable.py
    assert codes("Calculation: (4731 - 4834) / 4834 * 2" + tail, pair) == ["inconsistent_calculation"]
    assert codes("Calculation: -0.01 - 0.0113" + tail, pair) == ["ungrounded_number", "ungrounded_number"]
    assert codes("Calculation: (4731 - 4834) / " + tail, pair) == ["calculation_error"]
    assert codes(tail, pair) == ["missing_calculation"]
    assert "ungrounded_number" in codes("Calculation: (4731 - 4834) / 4834\nAnswer: -2.13\nEvidence: r2", pair)      # 4,834 is in r1, which is not cited


# ------------------------------------------------- refusals, conflicts, sets
def test_a_refusal_is_right_only_when_the_inputs_lack_the_answer():
    view, key = level()
    open_question = Scenario(**{**vars(view), "requires": []})              # nothing to cite when the answer is "it is not here"
    absent = Key("T-2", {"kind": "abstain"}, None, {"required": [], "optional": [], "forbidden": {}},
                 [], "Answer: cannot be determined", "the rows do not hold research spending.", {})
    for refusal in ("Answer: cannot be determined", "Answer: Insufficient information in these rows.", "Answer: N/A"):
        assert verify(refusal, open_question, absent).passed, refusal
    assert codes("Answer: 310", (open_question, absent)) == ["hallucinated_answer"]
    assert codes("Answer: cannot be determined\nEvidence: r2", (view, key)) == ["unnecessary_abstention"]


def test_conflict_and_missing_are_different_answers():
    view, _ = level()
    clash = Key("T-2", {"kind": "conflict"}, None, {"required": ["r2", "r3"], "optional": [], "forbidden": {}}, [],
                "Answer: conflict\nEvidence: r2, r3", "two rows give different revenue for the same year.", {})
    assert verify("Answer: conflict\nEvidence: r2, r3", view, clash).passed
    assert codes("Answer: 4,731\nEvidence: r2, r3", (view, clash)) == ["ignored_conflict"]
    assert codes("Answer: cannot be determined\nEvidence: r2, r3", (view, clash)) == ["wrong_label"]


def test_a_list_is_compared_as_a_set_and_each_wrong_name_is_explained():
    view = Scenario(**{**vars(level()[0]), "answer": {"type": "set"}, "requires": []})
    names = Key("T-2", {"kind": "set", "value": ["ADP", "MU"]}, None, {"required": [], "optional": [], "forbidden": {}},
                [{"value": "PAYC", "code": "future_leak", "why": "joined later."}], "Answer: ADP, MU", "two members.", {})
    assert verify("Answer: mu, ADP", view, names).passed                                 # order and case do not matter
    assert codes("Answer: ADP, MU, PAYC", (view, names)) == ["future_leak"]
    assert codes("Answer: ADP, XYZ", (view, names)) == ["extra_member", "missing_member"]


# --------------------------------------------------- the rule interpreter
def test_a_term_keeps_what_was_public_then_takes_the_newest_filing():
    view, _ = level()
    term = TERM("2019-12-31")
    assert solvers.select(view, term, "2020-06-30", {})["id"] == "r2"                      # the restatement did not exist yet
    assert solvers.select(view, term, "2021-06-30", {})["id"] == "r3"                      # now it replaces the first figure
    assert solvers.select(view, {**term, "version": "first"}, "2021-06-30", {})["id"] == "r2"
    assert solvers.select(view, {"table": "facts", "where": {"concept": "revenue"}, "duration": "annual", "period": "latest"}, "2019-12-31", {})["id"] == "r1"
    with pytest.raises(solvers.Missing):
        solvers.select(view, term, "2020-01-31", {})                                       # 2019 was over, but nothing was filed yet
    clash = Scenario("T-3", "contradictory_information", "t", "synthetic", "q", {"type": "number", "unit": "usd_millions", "decimals": 0},
                     [{**TABLE, "rows": [ROWS[1], {**ROWS[2], "filed": "2020-02-20"}]}], [], None, [], {}, ["synthetic"], {}, "synthetic")
    with pytest.raises(solvers.Disagree):
        solvers.select(clash, term, None, {})                                              # same day, two values: nothing chooses


def test_periods_are_named_by_their_length():
    span = lambda start, end: solvers.duration({"period_start": start, "period_end": end})
    assert span("2019-01-01", "2019-12-31") == "annual" and span("2018-02-04", "2019-02-02") == "annual"       # a 52-week year
    assert span("2019-01-01", "2019-09-30") == "nine_months" and span("2019-01-01", "2019-06-30") == "half"
    assert span("2019-04-01", "2019-06-30") == "quarter" and span(None, "2019-12-31") == "instant"
    assert span("2019-01-01", "2019-01-31") == "other"


def test_the_rule_solver_answers_from_public_rows_alone():
    for make in (growth, level):
        view, key = make()
        verdict = verify(solvers.solve_rules(view), view, key)
        assert verdict.passed, (view.id, verdict.codes())
    view, key = level()
    view.as_of = "2021-06-30"                                                               # ask a year later: the restated figure is now the answer
    assert "4,700" in solvers.solve_rules(view) and "r3" in solvers.solve_rules(view)
    view.as_of = "2020-01-31"
    assert solvers.solve_rules(view) == "Answer: cannot be determined"


def test_the_one_damaged_row_is_found_by_repairing_each_in_turn():
    rows = [{"id": "r1", "value": 100.0}, {"id": "r2", "value": 120000.0}, {"id": "r3", "value": 220.0}, {"id": "r4", "value": 90.0}, {"id": "r5", "value": 310.0}]
    view = Scenario("T-4", "missing_and_corrupted", "t", "synthetic", "q", {"type": "label"},
                    [{"name": "facts", "caption": "q1, q2 (damaged: 120 times 1,000), half, q3, nine months", "columns": ["id", "value"], "rows": rows}],
                    [], None, [], {"op": "repair", "table": "facts", "identities": [[["r1", "r2"], "r3"], [["r3", "r4"], "r5"]]}, ["synthetic"], {}, "synthetic")
    assert solvers.solve_rules(view) == "Answer: r2\nEvidence: r2"
    rows[1]["value"] = 120.0                                                                # sound data: there is nothing to find
    assert solvers.solve_rules(view) == "Answer: cannot be determined"
