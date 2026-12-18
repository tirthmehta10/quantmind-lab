"""
Phase 3, part 9: rewards a program can check.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_verifiable.py
"""

from __future__ import annotations

import pytest

from research.llm_lab.eval import verifiable as v

TABLE = [["", "2009", "2008"], ["net cash from operating activities", "$ 206588", "$ 181001"],
         ["capital expenditures", "(31,562)", "$ -28000 ( 28000 )"], ["notes", "n/a", "see above"]]
TASK = {"answer": 0.14136, "table": TABLE, "context_numbers": [2009.0, 2008.0, 206588.0, 181001.0, 31562.0, 28000.0, 12.5],
        "reference_output": "Program: subtract(206588, 181001), divide(#0, 181001)\nAnswer: 0.14136"}


@pytest.mark.parametrize("text,value", [
    ("3.8", 3.8), ("$ 6,427", 6427.0), ("12.5%", 0.125), ("(23,158)", -23158.0), ("$ -23158 ( 23158 )", -23158.0),
    ("const_100", 100.0), ("const_m1", -1.0), ("-0.5", -0.5), (7, 7.0), ("1e3", 1000.0),
    ("n/a", None), ("", None), ("see above", None), ("nan", None), ("inf", None), (True, None)])
def test_reading_numbers_the_way_reports_write_them(text, value):
    got = v.to_number(text)
    assert got == value if value is not None else got is None


def test_numbers_in_text():
    assert v.numbers_in("revenue rose 12.5% to $1,234.5 million in 2019, from -3 in Q4.") == [12.5, 1234.5, 2019.0, -3.0]
    assert v.numbers_in("no figures here") == [] and v.numbers_in("page_49.pdf, item7a") == []       # not parts of words


def test_the_worked_example_step_by_step():
    assert v.parse_program("subtract(206588, 181001), divide(#0, 181001)") == [
        ("subtract", ["206588", "181001"]), ("divide", ["#0", "181001"])]
    assert v.execute("subtract(206588, 181001)") == 25587.0
    assert v.execute("subtract(206588, 181001), divide(#0, 181001)") == 0.14136          # rounded to 5 decimals
    assert v.operands("subtract(206588, 181001), divide(#0, 181001)") == [206588.0, 181001.0, 181001.0]


@pytest.mark.parametrize("program,result", [
    ("add(1, 2)", 3.0), ("multiply(2.5, const_100)", 250.0), ("divide(5%, 2)", 0.025), ("exp(2, 3)", 8.0),
    ("greater(3, 2)", "yes"), ("greater(2, 3)", "no"), ("subtract(10, 4), divide(#0, 4), multiply(#1, const_100)", 150.0),
    ("206588", 206588.0), ("table_sum(net cash from operating activities, none)", 387589.0),
    ("table_average(net cash from operating activities, none)", 193794.5),
    ("table_max(capital expenditures, none)", -28000.0), ("table_min(capital expenditures, none)", -31562.0),
    ("table_sum(capital expenditures, none), divide(#0, const_m1)", 59562.0)])
def test_every_operation(program, result):
    assert v.execute(program, TABLE) == result


@pytest.mark.parametrize("program", [
    "", "hello", "add(1)", "add(1, 2, 3)", "divide(1, 0)", "add(#0, 1)", "add(1, 2), add(#5, 1)", "frobnicate(1, 2)",
    "table_sum(no such row, none)", "table_sum(notes, none)", "greater(1, 2), add(#0, 1)", "add(1, two)",
    "exp(10, 100000)", "add(1, 2) then something", "__import__('os').system('true')"])
def test_broken_programs_raise_instead_of_guessing(program):
    with pytest.raises(v.ProgramError):
        v.execute(program, TABLE)


@pytest.mark.parametrize("expression,result", [
    ("(44.1 - 56.7) / 56.7", -0.2222222), ("1,890 - 1,675", 215.0), ("(6.1+2.5)/2", 4.3), ("-3 * -2", 6.0),
    ("5%", 0.05), ("$100 + $50", 150.0), ("[2 + 3] * 4", 20.0)])
def test_arithmetic_expressions(expression, result):
    assert v.evaluate_expression(expression) == pytest.approx(result, rel=1e-6)


@pytest.mark.parametrize("expression", [
    "__import__('os').system('true')", "open('x')", "a + 1", "2 ** 100", "1 if 1 else 2", "[1, 2][0]", "(1).real", "1 / 0",
    "lambda: 1", "", "2 +", "9" * 400 + " ** 9", "(" * 5000 + "1" + ")" * 5000])
def test_expressions_can_never_run_code(expression):
    with pytest.raises(v.ProgramError):
        v.evaluate_expression(expression)


def test_extract_takes_the_last_of_each_line():
    out = v.extract("Let me think.\nprogram: add(1, 2)\nAnswer: 9\nActually:\nProgram: add(2, 2)\nANSWER:  4  \n")
    assert out == {"program": "add(2, 2)", "calculation": None, "answer": "4", "scale": None}
    assert v.extract("") == {"program": None, "calculation": None, "answer": None, "scale": None} == v.extract(None)
    assert v.extract("Calculation: (1 - 2) / 2 * 100\nAnswer: -50\nScale: percent")["scale"] == "percent"
    assert v.extract("The answer: 5")["answer"] is None                      # the line must START with the label


def test_answers_match():
    assert v.answers_match("0.14136", 0.14136) and v.answers_match("14.136%", 0.14136) and v.answers_match("$1,000", 1000)
    assert v.answers_match(0.1414, 0.14136) and not v.answers_match(0.15, 0.14136) and not v.answers_match("14.136", 0.14136)
    assert v.answers_match("Yes.", "yes") and not v.answers_match("no", "yes") and not v.answers_match("1", "yes")
    assert v.answers_match(0.000001, 0.0) and not v.answers_match("abc", 1.0) and not v.answers_match(None, 1.0)


def test_rounded_references_and_scales():
    task = {"answer": -22.22, "answer_decimals": 2, "scale": "percent", "table": None, "context_numbers": [44.1, 56.7]}
    good = "Calculation: ((44.1 - 56.7) / 56.7) * 100\nAnswer: -22.22\nScale: percent"
    assert v.reward(good, task)["total"] == 1.0                               # -22.2222 rounds to the reference
    assert v.reward(good.replace("Scale: percent", "Scale: million"), task)["correct"] == 0
    assert v.reward(good.replace("\nScale: percent", ""), task)["correct"] == 0     # the unit is part of the answer
    assert v.reward("Calculation: (44.1 - 56.7) / 56.7\nAnswer: -0.22\nScale: percent", task)["correct"] == 0
    assert v.answers_match(0.3478, 0.35, decimals=2) and not v.answers_match(0.3478, 0.35)
    assert not v.answers_match(0.3, 0.35, decimals=2)                         # less precise than the reference is not a match


def test_grounding():
    context = [206588.0, 181001.0, 12.5]
    assert v.grounded_share([206588.0, 181001.0], context) == 1.0
    assert v.grounded_share([206588.0, 999.0], context) == 0.5                # one invented figure
    assert v.grounded_share([206588.0, 206589.0], context) == 0.5             # close is not the same figure
    assert v.grounded_share([0.125, 100.0], context) == 1.0                   # 12.5% read as 0.125; 100 is a constant
    assert v.grounded_share([1.0, 1.0], context) == 0.0                       # arithmetic on constants shows no reading
    assert v.grounded_share([], context) == 0.0                               # nothing shown, nothing credited


def test_reward_components_on_the_worked_example():
    full = v.reward(TASK["reference_output"], TASK)
    assert full == {"format": 1.0, "executes": 1.0, "grounded": 1.0, "consistent": 1.0, "correct": 1.0, "total": 1.0, "final": 0.14136}
    assert sum(v.WEIGHTS.values()) == pytest.approx(1.0)
    invented = v.reward("Program: subtract(206588, 181001), divide(#0, 181001), multiply(#1, 7)\nAnswer: 0.98952", TASK)
    assert invented["correct"] == 0 and invented["executes"] == 1 and invented["grounded"] == pytest.approx(0.75)
    lying = v.reward("Program: add(206588, 181001)\nAnswer: 0.14136", TASK)   # the stated answer is not what the program computes
    assert lying["consistent"] == 0 and lying["correct"] == 0 and lying["final"] == 387589.0
    bare = v.reward("Answer: 0.14136", TASK)                                  # right, but no work shown
    assert bare["correct"] == 1 and bare["format"] == 0.5 and bare["grounded"] == 0 and bare["total"] == pytest.approx(0.725)
    assert v.reward("", TASK)["total"] == 0 and v.reward("Program: nonsense(\nAnswer: 3", TASK)["executes"] == 0
    calc = v.reward("Calculation: (206588 - 181001) / 181001\nAnswer: 0.14136", TASK)
    assert calc["total"] == 1.0
    yes = {"answer": "yes", "table": TABLE, "context_numbers": [3.0, 2.0], "reference_output": "Program: greater(3, 2)\nAnswer: yes"}
    assert v.reward("Program: greater(3, 2)\nAnswer: yes", yes)["total"] == 1.0
    assert v.reward("Answer: yes", yes)["total"] == pytest.approx(0.725)


def test_trivial_policies_earn_little_and_the_reference_earns_everything():
    yes = {"answer": "yes", "table": TABLE, "context_numbers": [3.0, 2.0], "reference_output": "Program: greater(3, 2)\nAnswer: yes"}
    tasks = [TASK] * 9 + [yes]
    scores = v.audit(tasks)
    assert scores["the reference solution"] == 1.0 and scores["says nothing"] == 0.0
    assert scores["always yes"] < 0.1 and scores["repeats the first number in the context"] < 0.1
    assert scores["always zero"] == pytest.approx(0.20)                       # format, runs, consistent; nothing read
    assert scores["tidy but wrong on purpose"] == pytest.approx(0.30)         # the shaping floor, and no more
    assert scores["right answer, unrelated program"] == pytest.approx(0.10)   # the program's result is what counts
    assert scores["right answer, no work shown"] == pytest.approx(0.725)      # correct, but leaves 0.275 on the table
