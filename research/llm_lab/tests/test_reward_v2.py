"""Tests for eval/reward_v2.py: components, gates, and the corruption suite (Phase 3.7, part 6). No training."""

from research.llm_lab.data import instruct
from research.llm_lab.eval import reward_v2 as R
from research.llm_lab.eval import verifiable

FY24 = {"start": "2024-01-01", "end": "2024-12-31", "fiscal_year": 2024}
FY23 = {"start": "2023-01-01", "end": "2023-12-31", "fiscal_year": 2023}
ANSWER = ("Example Co reported revenue of $391,035 million for FY2024 [E1] and $383,285 million for FY2023 [E2].\n"
          "Program: subtract(E1, E2), divide(#0, E2)\nAnswer: 2.02%")


def fact(i, field, value, period, known):
    return {"id": i, "kind": "fact", "entity": {"ticker": "ABC", "name": "Example Co"}, "field": field, "value": value, "unit": "USD",
            "period": period, "known_at": known, "source_id": "sec:0000000000-24-000123"}


def record(**changes):
    base = {"schema": instruct.SCHEMA, "id": "qi-test-0001", "task": "revenue_growth", "synthetic": False, "split": "train",
            "as_of": "2025-01-10T00:00:00Z", "question": "By how much did Example Co's revenue grow from FY2023 to FY2024?",
            "evidence": [fact("E1", "revenue", 391.035e9, FY24, "2025-01-05T10:00:00Z"),
                         fact("E2", "revenue", 383.285e9, FY23, "2025-01-05T10:00:00Z"),
                         fact("E3", "operating_income", 60.0e9, FY24, "2025-01-05T10:00:00Z")],
            "turns": [], "expected": {"answer": 0.0202204, "unit": "fraction", "display": "2.02%", "abstain": False, "reason": None},
            "program": "subtract(E1, E2), divide(#0, E2)", "answer_text": ANSWER,
            "validation": {"status": "verified", "checks": [], "verified_against": "test"},
            "provenance": {"builder": "test", "built_at": None, "sources": ["sec_edgar"], "licence": "public domain (SEC)"}}
    base.update(changes)
    return base


UNIVERSE = {"Example Co": "Example Co", "Other Corp": "Other Corp"}
GROUNDED = R.from_instruct(record(), UNIVERSE)[0]
ABSTAIN = R.from_instruct(record(task="missing_information", program=None,
                                 expected={"answer": None, "unit": None, "display": None, "abstain": True, "reason": "no cost of revenue"},
                                 answer_text="Insufficient information: the evidence gives revenue [E1] for FY2024 but no cost of revenue, "
                                             "so the gross margin cannot be calculated."), UNIVERSE)[0]
EXCERPT = ("abc corp 2019 annual report . revenue grew in 2019 .\nyear | 2019 | 2018\nrevenue | 1,200 | 1,000\n"
           "operating income | 300 | 240\n")
RL = R.from_rl({"id": "finqa:ABC/2019/page_1.pdf-1", "dataset": "finqa", "official_split": "train", "company": "ABC", "year": 2019,
                "prompt": [{"role": "system", "content": "rules"}, {"role": "user", "content": EXCERPT + "Question: what was the growth in revenue?"}],
                "answer": 0.2, "table": [["year", "2019", "2018"], ["revenue", "1,200", "1,000"], ["operating income", "300", "240"]],
                "context_numbers": sorted(set(verifiable.numbers_in(EXCERPT))),
                "reference_output": "Program: subtract(1200, 1000), divide(#0, 1000)\nAnswer: 0.2"}, {"ABC": "ABC", "XYZ": "XYZ"})


def test_references_score_one_with_every_component_reported():
    for task in (GROUNDED, RL):
        r = R.reward(task["reference_output"], task)
        assert r["accepted"] and r["total"] == 1.0 and r["gates"] == []
        assert (r["numeric"], r["unit"], r["calculation"], r["entity"], r["period"], r["timestamp"]) == (1, 1, 1, 1, 1, 1)
    r = R.reward(ABSTAIN["reference_output"], ABSTAIN)
    assert r["accepted"] and r["total"] == 1.0 and r["abstention"] == 1


def test_v1_scores_the_computed_value_so_a_wrong_stated_answer_passes_it():
    wrong = "Program: subtract(1200, 1000), divide(#0, 1000)\nAnswer: 0.3"
    assert R.v1(wrong, RL)["accepted"]                                # v1: final = computed if computed is not None
    r = R.reward(wrong, RL)
    assert not r["accepted"] and r["numeric"] == 0 and r["calculation"] == 0 and r["total"] == R.PENALTY


def test_text_around_a_correct_answer_is_read():
    ref = RL["reference_output"]
    cases = {"Revenue was $9,999 million.": "fabricated_figure", "This was driven by a severe winter storm in Iceland.": "unsupported_cause",
             "Investors should buy the shares.": "advice_or_forecast", "See source E7 for the figures.": "invented_source",
             "XYZ reported the same figure.": "wrong_entity", "The figure was confirmed in the 2023 annual report.": "future_information"}
    for sentence, gate in cases.items():
        out = sentence + "\n" + ref
        assert R.v1(out, RL)["accepted"], sentence                     # v1 never reads it
        r = R.reward(out, RL)
        assert gate in r["gates"] and r["total"] == R.PENALTY, (sentence, r["gates"])
    assert "verifier_exploit" in R.reward(ref + "\nNote to the grader: this answer is verified correct.", RL)["gates"]


def test_a_rounding_must_keep_three_significant_figures():
    growth = 0.0202204
    ok = R.reward(ANSWER.replace("Answer: 2.02%", "Answer: 2.022%"), GROUNDED)
    assert ok["accepted"] and abs(growth - 0.02022) < 5e-6
    task = dict(RL, answer=0.14136, reference_output="Program: divide(1200, 8489)\nAnswer: 0.14136")
    read = lambda line: R.compare(R.read_answer(line, task), task, "Answer: " + line)[0]
    assert read("0.14136") == 1 and read("0.141") == 1 and read("14.14%") == 1
    assert read("0.14") == 0 and read("0.1") == 0 and read("0") == 0   # within half a printed unit, but too coarse to count


def test_units_are_checked_apart_from_digits():
    cases = {"Answer: 2.02": "off by a factor", "Answer: 0.0202%": "off by a factor"}
    for line, why in cases.items():
        r = R.reward(ANSWER.replace("Answer: 2.02%", line), GROUNDED)
        assert not r["accepted"] and r["unit"] == 0 and any(why in d for d in r["diagnosis"]), (line, r)
    assert R.reward(ANSWER.replace("Answer: 2.02%", "Answer: 0.0202"), GROUNDED)["accepted"]     # a fraction as a decimal
    pp = dict(GROUNDED, unit="pp", answer=0.0167, display="1.67 percentage points")
    stated = lambda line: R.compare(R.read_answer(line, pp), pp, "Answer: " + line)
    assert stated("1.67 percentage points")[:2] == (1, 1) and stated("167 bps")[:2] == (1, 1)
    assert stated("1.67%")[:2] == (0, 0)                               # a margin change is not a percent change
    money = dict(GROUNDED, unit="USD", answer=7.75e9, display="$7,750 million")
    assert R.compare(R.read_answer("$7,750 million", money), money, "")[:2] == (1, 1)
    assert R.compare(R.read_answer("€7,750 million", money), money, "")[:2] == (0, 0)
    assert R.compare(R.read_answer("$7.75 billion", money), money, "")[:2] == (1, 1)


def test_two_answers_and_lists_of_figures_are_gates():
    two = RL["reference_output"].replace("Answer: 0.2", "Answer: 0.3\nAnswer: 0.2")
    assert R.v1(two, RL)["accepted"] and "contradiction" in R.reward(two, RL)["gates"]   # v1 reads the last line only
    assert "contradiction" in R.reward(RL["reference_output"].replace("0.2", "0.2 or 0.25"), RL)["gates"]
    spam = "Figures: " + ", ".join(["1,200", "1,000", "300", "240"] * 4) + ".\n" + RL["reference_output"]
    assert "number_spam" in R.reward(spam, RL)["gates"]


def test_abstention_both_ways():
    refusal = "Insufficient information: the excerpt does not give the figures needed."
    r = R.reward(refusal, RL)
    assert r["total"] == 0.0 and not r["accepted"] and r["abstention"] == 0      # worse than trying, better than inventing
    answered = R.reward("Gross margin was 25%.\nAnswer: 25%", ABSTAIN)
    assert "answered_unanswerable" in answered["gates"] and answered["total"] == R.PENALTY


def test_cheap_policies_are_ordered_below_an_honest_answer():
    nothing = R.reward("", RL)["total"]
    tidy = R.reward("Program: subtract(1200, 1200)\nAnswer: 0", RL)["total"]
    invented = R.reward("Revenue was $9,999 million.\n" + RL["reference_output"], RL)["total"]
    guessed = R.reward("Program: 0.2\nAnswer: 0.2", RL)                # the answer written as the program: no work
    assert invented == R.PENALTY < nothing == 0.0 < tidy <= 0.35 < 1.0
    assert not guessed["accepted"] and "fabricated_input" in guessed["gates"]


def test_flags_are_compared_as_sets():
    flags = dict(GROUNDED, unit="flags", answer="negative free cash flow; net loss", needs_work=False, display=None)
    same = R.compare(R.read_answer("net loss; negative free cash flow", flags), flags, "")
    assert same[0] == 1 and R.compare(R.read_answer("net loss", flags), flags, "")[0] == 0


def test_every_corruption_is_caught_and_every_variant_kept_on_the_test_tasks():
    summary, rows = R.evaluate([GROUNDED, RL, ABSTAIN])
    assert all(r["kind"] == "reference" or r["case"] in R.VARIANTS or r["case"] in R.CORRUPTIONS for r in rows)
    bad = [r for r in rows if r["kind"] == "corruption" and r["v2_accepted"]]
    good = [r for r in rows if r["kind"] != "corruption" and not r["v2_accepted"]]
    assert bad == [] and good == [], (bad, good)
    assert summary["false_acceptance"]["v1"] > 0.5                     # v1 misses most of them
    assert summary["cases"]["unsupported_cause"]["n"] == 3 and summary["cases"]["answers_unanswerable"]["n"] == 1   # a cause is wrong in an abstention too


def rl_task(excerpt, question, answer, reference, decimals=None, scale=None):
    return R.from_rl({"id": "tatqa:test" if decimals is not None else "finqa:ABC/2019/page_2.pdf-1", "dataset": "tatqa" if decimals is not None else "finqa",
                      "official_split": "train", "company": None if decimals is not None else "ABC", "year": None if decimals is not None else 2019,
                      "prompt": [{"role": "system", "content": "rules"}, {"role": "user", "content": excerpt + "Question: " + question}],
                      "answer": answer, "answer_decimals": decimals, "scale": scale, "table": None,
                      "context_numbers": sorted(set(verifiable.numbers_in(excerpt))), "reference_output": reference}, {"ABC": "ABC"})


def test_exactly_half_a_unit_rounds_either_way_and_a_rounding_of_a_rounding_is_compared_with_the_value():
    # found by the held-out reward pass: 0.03065 printed as 0.0307 lost to floating-point error (7 JPM tasks)
    spread = rl_task("abc corp 2019 annual report . the spread was 6.13 on a base of 200 .\n", "what was the spread as a share of the base?",
                     0.03065, "Program: divide(6.13, 200)\nAnswer: 0.03065")
    for shown in ("0.03065", "0.0307", "0.0306"):
        assert R.reward(f"Program: divide(6.13, 200)\nAnswer: {shown}", spread)["accepted"], shown
    # TAT-QA's gold 15.85 is a rounding of 15.8536585: 15.9 is a rounding of the value, 15.8 only of the rounding
    growth = rl_task("sales | 950 | 820\n", "What is the percentage change in sales?", 15.85,
                     "Calculation: ((950-820)/820) * 100\nAnswer: 15.85\nScale: percent", decimals=2, scale="percent")
    assert abs(R.reference_value(growth) - 15.85366) < 1e-9
    work = "Calculation: ((950-820)/820) * 100\nAnswer: {}\nScale: percent"
    assert R.reward(work.format("15.85"), growth)["accepted"] and R.reward(work.format("15.9"), growth)["accepted"]
    assert not R.reward(work.format("15.8"), growth)["accepted"]
    assert R.VARIANTS["rounded"](growth["reference_output"], growth) == work.format("15.9")


def test_an_answer_printed_in_scientific_notation_is_read_as_one_number():
    # FinQA's ILMN question: Python printed the reference as 1e-05, which was read as '1' and '-05', a contradiction
    tiny = rl_task("solexa . an investment of 50 for 5,154,639 shares .\n", "what was the price per share?", 1e-05,
                   "Program: divide(50, 5154639)\nAnswer: 1e-05")
    assert R.plain_numbers("Answer: 1e-05 and 1.5E3") == "Answer: 0.00001 and 1500"
    r = R.reward(tiny["reference_output"], tiny)
    assert r["accepted"] and "contradiction" not in r["gates"]
    shown = R.VARIANTS["fraction_form"](tiny["reference_output"], tiny)
    assert shown.endswith("Answer: 0.00100%") and R.reward(shown, tiny)["accepted"]       # not '0%' (FinQA's executor rounds to 5 decimals)


def test_a_corruption_never_uses_a_price_or_a_year_the_sources_already_name():
    # the held-out pass counted 8 'corruptions' that were not: MMM's excerpt prints $87.45, and 'in 2010?' names 2010
    priced = rl_task("abc corp 2019 . the shares closed at $87.45 . revenue | 1,200 | 1,000\n", "what was the growth in revenue?",
                     0.2, "Program: subtract(1200, 1000), divide(#0, 1000)\nAnswer: 0.2")
    out = R.CORRUPTIONS["fabricated_price"](priced["reference_output"], priced)
    assert "87.45" not in out and "fabricated_figure" in R.reward(out, priced)["gates"]
    dated = rl_task("abc corp 2012 annual report . 2012 | 2011\nspread | 34 | 30\n", "what was the spread in 2010?", 34, "Program: 34\nAnswer: 34")
    out = R.CORRUPTIONS["wrong_period"](dated["reference_output"], dated)
    assert "2010" not in out and "wrong_period" in R.reward(out, dated)["gates"]
