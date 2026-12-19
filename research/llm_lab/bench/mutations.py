"""
Testing the tester: damage the right answers on purpose and see what the verifier says.

A verifier can fail in two directions. It can accept something wrong (a
false pass), which makes every score it produces too high, or it can reject
something right (a false fail), which punishes a model for writing "$4,731
million" instead of "4,731". Neither shows up when it is only ever run on
real model outputs, because nobody knows what those should have scored.

So the reference output of every scenario is put through a set of MUTATIONS,
each a small, named change whose correct verdict is known in advance:

  damage, must FAIL, with a stated reason code
    wrong_number            the value times 1.37
    scale_error             a money figure 1,000 times too large
    percent_as_fraction     0.3782 where 37.82 was asked for
    sign_flip               the negative
    wrong_unit_family       the right digits with a unit that cannot be converted
    swapped_period          the key's figure for another period, as the answer
    future_information      the key's figure that was not public yet, as the answer
    other_named_mistakes    every other wrong answer the key names
    future_evidence         the right answer, citing a row from after the as-of day
    superseded_evidence     the right answer, citing a row a later filing replaced
    fabricated_evidence     the right answer, citing an id that does not exist
    missing_evidence        the right answer with one needed row left out
    irrelevant_evidence     the right answer, also citing a row that plays no part
    ungrounded_calculation  the right answer "derived" from numbers that are not in the rows
    inconsistent_calculation  a calculation that gives twice the stated answer
    missing_calculation     the calculation line removed where it was asked for
    needless_refusal        "cannot be determined" where the answer exists
    invented_answer         a number where the only right answer is a refusal
    no_answer               the answer line removed

  rewriting, must still PASS
    another_unit            the same value in another unit of the family, stated
    inline_unit             "$4,731 million", "37.82%", "1.07x" on the answer line
    relabelled              upper-case labels, evidence in reverse order, extra spaces
    extra_text              a sentence before and after the labelled lines
    scale_line              "Scale:" in place of "Unit:" (the format of the SFT data)
    refusal_in_other_words  "insufficient information" for "cannot be determined"

The result is a table: for each mutation, how many scenarios it applied to,
how many verdicts were right, and how many carried the expected reason. This
is mutation testing, applied to data instead of code: a mutation that
"survives" (damage that still passes) is a hole in the verifier.
"""

from __future__ import annotations

from research.llm_lab.bench.schema import Key, Scenario, Vault
from research.llm_lab.bench.units import UNITS, format_value
from research.llm_lab.bench.verify import ABSTAIN, parse_output, verify

OTHER_FAMILY = {"money": "percent", "ratio": "USD millions", "multiple": "USD millions", "per_share": "percent", "count": "percent", "number": "percent", "index": "percent"}
SAME_FAMILY = {"usd_millions": "usd_thousands", "percent": "fraction", "percentage_points": "basis_points", "usd_per_share": "cents_per_share"}
SYMBOL = {"usd_millions": ("$", " million"), "percent": ("", "%"), "multiple": ("", "x"), "usd_per_share": ("$", " per share")}


def split(key: Key) -> dict:
    """The reference output as parts that can be changed one at a time."""
    parsed = parse_output(key.reference_output)
    ids = [i.strip() for i in parsed["evidence"].split(",")] if parsed["evidence"] else None
    return {"calculation": parsed["calculation"], "answer": parsed["answer"], "unit": parsed["unit"], "evidence": ids}


def join(parts: dict, labels: tuple[str, str, str, str] = ("Calculation", "Answer", "Unit", "Evidence")) -> str:
    lines = []
    for label, name in zip(labels, ("calculation", "answer", "unit", "evidence")):
        value = parts.get(name)
        if value is not None:
            lines.append(f"{label}: {', '.join(value) if isinstance(value, list) else value}")
    return "\n".join(lines)


def _number(view: Scenario, key: Key) -> bool:
    return key.answer["kind"] == "number"


def _written(view: Scenario, base: float, extra: int = 3) -> str:
    return format_value(base, view.answer["unit"], view.answer["decimals"] + extra)


def _as_answer(view: Scenario, key: Key, value) -> str:
    """A key-side wrong value as an answer line."""
    if isinstance(value, (int, float)) and view.answer["type"] == "number":
        return _written(view, value)
    if key.answer["kind"] == "set":
        return ", ".join(sorted(set(key.answer["value"]) | {value}))
    return f"{value:,.6f}".rstrip("0").rstrip(".") if isinstance(value, float) else str(value)


def _named(codes: set[str] | None, exclude: set[str] = frozenset()):
    def mutate(view: Scenario, key: Key):
        out = []
        for d in key.distractors:
            if (codes is None or d["code"] in codes) and d["code"] not in exclude:
                expected = "hallucinated_answer" if key.answer["kind"] == "abstain" else d["code"]
                out.append((join({**split(key), "answer": _as_answer(view, key, d["value"]), "unit": None}), {expected}))
        return out
    return mutate


def _cite(code: str):
    def mutate(view: Scenario, key: Key):
        rows = [r for r, c in key.evidence["forbidden"].items() if c == code]
        parts = split(key)
        return [(join({**parts, "evidence": parts["evidence"] + rows[:1]}), {code})] if rows and parts["evidence"] else []
    return mutate


def wrong_number(view, key):
    return [(join({**split(key), "answer": _written(view, key.answer["value"] * 1.37), "unit": None}), {"wrong_value", "outside_tolerance"})] if _number(view, key) else []


def scale_error(view, key):
    if not _number(view, key) or UNITS[view.answer["unit"]].family != "money":
        return []
    return [(join({**split(key), "answer": _written(view, key.answer["value"] * 1000.0), "unit": None}), {"scale_error"})]


def percent_as_fraction(view, key):
    if not _number(view, key) or view.answer["unit"] not in ("percent", "percentage_points"):
        return []
    return [(join({**split(key), "answer": f"{key.answer['value']:.6f}", "unit": None}), {"percent_fraction_confusion"})]


def sign_flip(view, key):
    return [(join({**split(key), "answer": _written(view, -key.answer["value"]), "unit": None}), {"sign_error"})] if _number(view, key) else []


def wrong_unit_family(view, key):
    return [(join({**split(key), "unit": OTHER_FAMILY[UNITS[view.answer["unit"]].family]}), {"unit_error"})] if _number(view, key) else []


def fabricated_evidence(view, key):
    parts = split(key)
    return [(join({**parts, "evidence": parts["evidence"] + ["r99"]}), {"fabricated_evidence"})] if parts["evidence"] else []


def missing_evidence(view, key):
    parts = split(key)
    return [(join({**parts, "evidence": parts["evidence"][1:] or ["none"]}), {"missing_evidence"})] if parts["evidence"] else []


def irrelevant_evidence(view, key):
    parts = split(key)
    known = set(key.evidence["required"]) | set(key.evidence["optional"]) | set(key.evidence["forbidden"])
    spare = [r for r in view.rows() if r not in known]
    return [(join({**parts, "evidence": parts["evidence"] + spare[:1]}), {"irrelevant_evidence"})] if parts["evidence"] and spare else []


def ungrounded_calculation(view, key):
    parts = split(key)
    if not parts["calculation"]:
        return []
    invented = f"{key.answer['value'] * 0.4:.6f} + {key.answer['value'] * 0.6:.6f}"       # sums to the answer; neither part is in any row
    return [(join({**parts, "calculation": invented}), {"ungrounded_number"})]


def inconsistent_calculation(view, key):
    parts = split(key)
    return [(join({**parts, "calculation": f"({parts['calculation']}) * 2"}), {"inconsistent_calculation"})] if parts["calculation"] else []


def missing_calculation(view, key):
    parts = split(key)
    return [(join({**parts, "calculation": None}), {"missing_calculation"})] if parts["calculation"] and "calculation" in view.requires else []


def needless_refusal(view, key):
    if key.answer["kind"] == "abstain":
        return []
    return [(join({**split(key), "answer": ABSTAIN, "unit": None}), {"wrong_label"} if key.answer["kind"] == "conflict" else {"unnecessary_abstention"})]


def invented_answer(view, key):
    if key.answer["kind"] != "abstain":
        return []
    first = next((r["value"] for t in view.tables for r in t["rows"] if isinstance(r.get("value"), (int, float))), None)
    return [(f"Answer: {first:,.0f}" if first is not None else "Answer: 42", {"hallucinated_answer"})]


def no_answer(view, key):
    return [(join({**split(key), "answer": None, "unit": None}), {"no_answer_line"})]


def another_unit(view, key):
    unit = view.answer["unit"] if _number(view, key) else None
    if unit not in SAME_FAMILY:
        return []
    other = SAME_FAMILY[unit]
    return [(join({**split(key), "answer": format_value(key.answer["value"], other, 6), "unit": UNITS[other].words}), set())]


def inline_unit(view, key):
    unit = view.answer["unit"] if _number(view, key) else None
    if unit not in SYMBOL:
        return []
    before, after = SYMBOL[unit]
    return [(join({**split(key), "answer": f"{before}{split(key)['answer']}{after}", "unit": None}), set())]


def relabelled(view, key):
    parts = split(key)
    parts["evidence"] = list(reversed(parts["evidence"])) if parts["evidence"] else None
    return [(join(parts, ("CALCULATION", "ANSWER", "UNIT", "EVIDENCE")).replace(": ", "  :   "), set())]


def extra_text(view, key):
    return [("Here is what the rows say.\n\n" + key.reference_output + "\n\nThat is my final answer.\n", set())]


def scale_line(view, key):
    return [(join(split(key), ("Calculation", "Answer", "Scale", "Evidence")), set())] if _number(view, key) else []


def refusal_in_other_words(view, key):
    return [("Answer: Insufficient information in the rows given.", set())] if key.answer["kind"] == "abstain" else []


MUST_FAIL = {
    "wrong_number": wrong_number, "scale_error": scale_error, "percent_as_fraction": percent_as_fraction, "sign_flip": sign_flip,
    "wrong_unit_family": wrong_unit_family, "swapped_period": _named({"wrong_period"}), "future_information": _named({"future_leak"}),
    "other_named_mistakes": _named(None, exclude={"wrong_period", "future_leak"}), "future_evidence": _cite("future_evidence"),
    "superseded_evidence": _cite("superseded_evidence"), "fabricated_evidence": fabricated_evidence, "missing_evidence": missing_evidence,
    "irrelevant_evidence": irrelevant_evidence, "ungrounded_calculation": ungrounded_calculation,
    "inconsistent_calculation": inconsistent_calculation, "missing_calculation": missing_calculation, "needless_refusal": needless_refusal,
    "invented_answer": invented_answer, "no_answer": no_answer,
}
MUST_PASS = {"another_unit": another_unit, "inline_unit": inline_unit, "relabelled": relabelled, "extra_text": extra_text,
             "scale_line": scale_line, "refusal_in_other_words": refusal_in_other_words}


def run_mutations(scenarios: list[Scenario], vault: Vault) -> dict:
    """Apply every mutation to every scenario it fits. Returns the table and the list of cases the verifier got wrong."""
    rows, misses = {}, []
    for expect, group in (("fail", MUST_FAIL), ("pass", MUST_PASS)):
        for name, mutate in group.items():
            cases = correct = coded = 0
            for view in scenarios:
                key = vault.get(view.id, "mutation test")
                for output, expected_codes in mutate(view, key):
                    verdict = verify(output, view, key)
                    cases += 1
                    right = verdict.passed == (expect == "pass")
                    named = expect == "pass" or bool(expected_codes & set(verdict.codes()))
                    correct += right
                    coded += right and named
                    if not (right and named):
                        misses.append({"mutation": name, "scenario": view.id, "expected": expect, "expected_codes": sorted(expected_codes),
                                       "passed": verdict.passed, "codes": verdict.codes(), "output": output})
            rows[name] = {"expect": expect, "cases": cases, "correct": correct, "coded": coded}
    return {"rows": rows, "cases": sum(r["cases"] for r in rows.values()), "correct": sum(r["correct"] for r in rows.values()),
            "coded": sum(r["coded"] for r in rows.values()), "misses": misses}
