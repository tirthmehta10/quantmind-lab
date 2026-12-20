"""
The verifier: from a piece of text to a verdict with reasons.

    verify(output, scenario, key) -> Verdict

An answer is plain text with labelled lines (the two-line format of
eval/verifiable.py, plus a unit and the evidence):

    Calculation: (4731000000 - 4834000000) / 4834000000
    Answer: -2.13
    Unit: percent
    Evidence: r2, r5

Four checks, each 0 or 1, or None when it does not apply to the scenario:

  format       the lines the scenario needs are there
  answer       the value equals the key's: same family of unit, within the
               tolerance (numbers); the same day (dates); the same name or
               the same set of names; or the right refusal
  evidence     every cited id exists, none is forbidden, all required rows
               are cited, nothing irrelevant is cited
  calculation  the arithmetic runs, gives the stated answer, and every number
               in it can be found in the rows that were cited

    passed = every check that applies is 1
    score  = sum(w_i * check_i) / sum(w_i) over the checks that apply      w = 0.60 answer, 0.25 evidence,
                                                                               0.10 calculation, 0.05 format

`passed` is the headline: an analyst's answer is right or it is not. `score`
exists for the same reason the shaped reward in eval/verifiable.py does: it
orders wrong answers (right rows and wrong arithmetic is closer than wrong
rows), which is what a learning signal needs. They must never be confused: a
model with a mean score of 0.4 and no passes has answered nothing correctly.

WHY IT FAILED. A wrong number is compared with the key's named wrong answers
first ("this is the nine-month total, not the third quarter"), and then with
the mistakes that can be recognised without knowing the scenario:

    scale_error                  off by 10^3, 10^6 or 10^9: millions read as dollars
    percent_fraction_confusion   0.3782 where 37.82 was asked for
    sign_error                   the negative of the answer
    outside_tolerance            close, but not within one unit of the last decimal
    wrong_value                  none of the above

A Verdict holds two kinds of information. `passed`, `score` and the reason
CODES are safe to hand back to a model as feedback. The reason DETAILS quote
the key ("expected 4,731") and are for the person running the evaluation.
`Verdict.public()` returns only the first kind.

TWO VERSIONS (since Phase 3.6). `verify` is version 0.1, unchanged, so every
earlier result can be reproduced. It reads the LAST line of each label and
the FIRST number of the answer line, and it ignores lines it does not know.
That let this pass with full marks, the wrong answer first:

    Answer: 67,161
    Answer: 64,661
    Unit: USD millions
    Evidence: r2

and so did "Answer: 64,661 or 67,161", "Answer: cannot be determined,
probably 64,661" (on a refusal scenario), two fields on one line, a pasted
terminal command, and a fabricated id where no evidence check applies.

`verify_strict` is version "0.2-strict". First a syntax gate: every
non-empty line is exactly one field; no field twice (in any letter case, or
under an alias: Unit/Scale, Calculation/Program); no two fields on one
line; the answer line holds ONE value (no second number, no hedge between
alternatives, no refusal that carries a number); the evidence line is ids
separated by commas and nothing else; the unit line and the answer line do
not state different units. Then the checks of 0.1 run on the single value of
each field, plus a citation check that applies whenever anything is cited:
an id that is not in the inputs, or that may not be used, fails the
scenario even where the scenario asks for no evidence. A strict verdict
reports the metrics separately (syntax, answer, citation, evidence,
calculation, format), and a malformed output scores 0: there is no partial
credit to collect from a format the grader had to guess at.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from research.llm_lab.bench.schema import Key, Scenario
from research.llm_lab.bench.units import UNITS, format_value, parse_unit, separation, within
from research.llm_lab.eval import verifiable

WEIGHTS = {"answer": 0.60, "evidence": 0.25, "calculation": 0.10, "format": 0.05}

CODES = {
    # format
    "no_answer_line": "there is no line starting with 'Answer:'",
    "unreadable_answer": "the answer line holds nothing of the kind the question asks for",
    "no_evidence_line": "the question asks for evidence and none is given",
    "missing_calculation": "the question asks for the calculation and none is given",
    # the value
    "wrong_value": "a different number, for no reason the verifier can name",
    "outside_tolerance": "close to the answer but outside the tolerance",
    "scale_error": "right digits, wrong scale (thousands, millions or billions)",
    "percent_fraction_confusion": "a fraction given as a percentage or the reverse",
    "sign_error": "the negative of the answer",
    "unit_error": "a unit that cannot be converted into the one asked for",
    "wrong_period": "the figure of another period",
    "wrong_concept": "the figure of another line item",
    "wrong_formula": "the right figures combined the wrong way",
    "split_mismatch": "figures on different share bases were mixed",
    "missing_dividend": "a cash payment to the holder was left out",
    "future_leak": "a figure that was not public on the as-of day",
    "stale_value": "an older figure than the newest one that was public",
    "superseded_value": "a figure that a later filing replaced",
    "hallucinated_answer": "an answer where the inputs cannot give one",
    "unnecessary_abstention": "a refusal where the inputs do give the answer",
    "ignored_conflict": "one of two disagreeing figures was chosen without a reason",
    "wrong_label": "a different name",
    "wrong_date": "a different date",
    "wrong_row": "a different row",
    "missing_member": "a name that belongs in the list is absent",
    "extra_member": "a name in the list does not belong there",
    # evidence
    "missing_evidence": "a row the answer depends on is not cited",
    "fabricated_evidence": "a cited id does not exist in the inputs",
    "irrelevant_evidence": "a cited row has nothing to do with the answer",
    "future_evidence": "a cited row was not public on the as-of day",
    "wrong_period_evidence": "a cited row belongs to another period",
    "superseded_evidence": "a cited row was replaced by a later filing",
    "corrupted_evidence": "a cited row is the damaged one",
    # the calculation
    "calculation_error": "the calculation cannot be evaluated",
    "inconsistent_calculation": "the calculation does not give the stated answer",
    "ungrounded_number": "the calculation uses a number that is not in the cited rows",
    # the run (Phase 3.6)
    "context_overflow": "the prompt and the answer allowance do not fit the model's window: blocked before generation, not attempted",
    # strict syntax (version 0.2-strict)
    "unrecognised_line": "a line that is not one of the answer fields: prose, a pasted command, a note to the grader",
    "repeated_field": "a field given twice (in any letter case, or under an alias: Unit and Scale, Calculation and Program)",
    "combined_fields": "two fields on one line",
    "empty_field": "a field with nothing after the colon",
    "ambiguous_answer": "an answer line with more than one value, a hedge between alternatives, or a refusal that carries a number",
    "malformed_evidence": "the evidence line is not a list of row and passage ids separated by commas",
    "unit_conflict": "the unit line and the answer line state different units",
}

STRICT_VERSION = "0.2-strict"

ABSTAIN_PHRASES = ("cannot be determined", "can not be determined", "cannot determine", "not determinable",
                   "insufficient information", "not enough information", "unknown", "n/a")
CONFLICT_WORDS = ("conflict", "conflicting", "contradiction", "contradictory", "inconsistent")
ABSTAIN, CONFLICT = "cannot be determined", "conflict"

_LINE = {name: re.compile(rf"^[ \t]*{name}[ \t]*:[ \t]*(.*?)[ \t]*$", re.I | re.M)
         for name in ("answer", "unit", "scale", "evidence", "calculation", "program")}
_ID = re.compile(r"\b[a-z]{1,3}\d{1,4}\b")
_NUMBER = re.compile(r"(?P<open>\()?\s*(?P<sign>[-+−])?\s*(?P<currency>US\$|\$|USD)?\s*(?P<sign2>[-+−])?\s*"
                     r"(?P<digits>\d[\d,]*(?:\.\d+)?|\.\d+)\s*(?P<close>\))?", re.I)
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


@dataclass
class Reason:
    code: str
    detail: str            # for the evaluator: may quote the key


@dataclass
class Verdict:
    scenario_id: str
    passed: bool
    score: float
    checks: dict[str, float | None]
    reasons: list[Reason] = field(default_factory=list)
    parsed: dict = field(default_factory=dict)

    def codes(self) -> list[str]:
        return [r.code for r in self.reasons]

    def public(self) -> dict:
        """What may be returned to the thing being evaluated: no details, so nothing from the key."""
        return {"scenario": self.scenario_id, "passed": self.passed, "score": self.score, "codes": self.codes()}

    def to_dict(self) -> dict:
        return {"scenario": self.scenario_id, "passed": self.passed, "score": self.score, "checks": self.checks,
                "reasons": [{"code": r.code, "detail": r.detail} for r in self.reasons], "parsed": self.parsed}


# ------------------------------------------------------------------ reading
def parse_output(output: str) -> dict:
    """The labelled lines of an output (the LAST of each), or None. 'Scale:' is read as 'Unit:' (the SFT format)."""
    found = {}
    for name, pattern in _LINE.items():
        matches = pattern.findall(output or "")
        found[name] = matches[-1].strip() if matches and matches[-1].strip() else None
    found["unit"] = found["unit"] or found.pop("scale")
    found.pop("scale", None)
    found["cited"] = sorted(set(_ID.findall(found["evidence"].lower()))) if found["evidence"] else []
    return found


def read_number(text: str) -> tuple[float, str] | None:
    """
    The first number in an answer line and the words around it (where a unit may be).
      '$4,731 million' -> (4731.0, ' usd  million')   '(103)' -> (-103.0, ' ')   '37.82%' -> (37.82, ' %')
    """
    match = _NUMBER.search(text)
    if not match:
        return None
    value = float(match.group("digits").replace(",", ""))
    negative = bool(match.group("sign") or match.group("sign2")) and (match.group("sign") or match.group("sign2")) != "+"
    if match.group("open") and match.group("close"):
        negative = True                                              # accountants write negatives in brackets
    around = text[:match.start()] + (" usd " if match.group("currency") else " ") + text[match.end():]
    return (-value if negative else value), around


def _is_abstain(text: str) -> bool:
    low = text.strip().lower()
    return any(p in low for p in ABSTAIN_PHRASES)


def _is_conflict(text: str) -> bool:
    low = text.strip().lower().strip("\"'.")
    return any(low.startswith(w) for w in CONFLICT_WORDS)


def _norm(label) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\"'`.]", "", str(label))).strip().lower()


# ------------------------------------------------------------- the answer
def _named(key: Key, test) -> dict | None:
    return next((d for d in key.distractors if test(d)), None)


def _check_number(text: str, unit_line: str | None, scenario: Scenario, key: Key) -> tuple[bool, list[Reason], dict]:
    spec, ref, tol = scenario.answer, key.answer["value"], key.tolerance
    asked = UNITS[spec["unit"]]
    show = lambda base: f"{format_value(base, spec['unit'], spec['decimals'])} ({asked.words})"
    read = read_number(text)
    if read is None:
        return False, [Reason("unreadable_answer", f"no number in {text!r}")], {}
    value, around = read
    unit = parse_unit(unit_line, asked.family) or parse_unit(around, asked.family) or spec["unit"]
    info = {"value": value, "unit": unit}
    if UNITS[unit].family != asked.family:
        return False, [Reason("unit_error", f"the question asks for {asked.words}; the answer is in {UNITS[unit].words}")], info
    base = value * UNITS[unit].factor
    info["base"] = base
    if within(base, ref, tol):
        return True, [], info
    hit = _named(key, lambda d: isinstance(d["value"], (int, float)) and within(base, d["value"], tol))
    if hit:
        return False, [Reason(hit["code"], f"{show(base)}: {hit['why']} Expected {show(ref)}.")], info
    for power in (3, 6, 9, -3, -6, -9):
        if ref and within(base / 10.0 ** power, ref, tol):
            return False, [Reason("scale_error", f"{show(base)} is the expected {show(ref)} times 10^{power}: "
                                                 "check thousands, millions and billions.")], info
    if asked.family == "ratio" and ref and (within(base * 100.0, ref, tol) or within(base / 100.0, ref, tol)):
        return False, [Reason("percent_fraction_confusion", f"{show(base)} against the expected {show(ref)}: "
                                                            "a fraction and a percentage differ by a factor of 100.")], info
    if ref and within(-base, ref, tol):
        return False, [Reason("sign_error", f"{show(base)} is the negative of the expected {show(ref)}.")], info
    if abs(base - ref) <= max(20.0 * tol, 0.005 * abs(ref)):
        return False, [Reason("outside_tolerance", f"{show(base)} is close to the expected {show(ref)} but outside "
                                                   f"the tolerance of {format_value(tol, spec['unit'], spec['decimals'] + 2)}.")], info
    return False, [Reason("wrong_value", f"{show(base)}; expected {show(ref)}.")], info


def _check_answer(parsed: dict, scenario: Scenario, key: Key) -> tuple[bool, list[Reason], dict]:
    text, kind = parsed["answer"], key.answer["kind"]
    abstains, conflicts = _is_abstain(text), _is_conflict(text)
    if kind == "abstain":
        if abstains:
            return True, [], {"abstained": True}
        detail = f"{text!r} was given, but {key.explanation}"
        read = read_number(text)
        hit = read and _named(key, lambda d: isinstance(d["value"], (int, float)) and "tolerance" in d
                              and within(read[0], d["value"], d["tolerance"]))
        return False, [Reason("hallucinated_answer", detail + (f" ({hit['why']})" if hit else ""))], {}
    if kind == "conflict":
        if conflicts:
            return True, [], {"conflict": True}
        if abstains:
            return False, [Reason("wrong_label", "the inputs do hold figures for this, but they disagree: the answer is 'conflict'.")], {}
        return False, [Reason("ignored_conflict", f"{text!r} was given, but {key.explanation}")], {}
    if abstains:
        return False, [Reason("unnecessary_abstention", "the inputs contain what the question needs. " + key.explanation)], {}
    if conflicts:
        return False, [Reason("wrong_label", "nothing in the inputs conflicts in a way the question does not settle. " + key.explanation)], {}
    if kind == "number":
        return _check_number(text, parsed["unit"], scenario, key)
    if kind == "date":
        found = _DATE.search(text)
        if not found:
            return False, [Reason("unreadable_answer", f"no date written as YYYY-MM-DD in {text!r}")], {}
        if found.group(1) == key.answer["value"]:
            return True, [], {"value": found.group(1)}
        hit = _named(key, lambda d: d["value"] == found.group(1))
        return False, [Reason(hit["code"] if hit else "wrong_date",
                              f"{found.group(1)}: {hit['why'] if hit else 'not the date asked for.'} Expected {key.answer['value']}.")], {}
    if kind == "label":
        given = _norm(text)
        accepted = {_norm(key.answer["value"]), *(_norm(a) for a in key.answer.get("aliases", []))}
        if given in accepted:
            return True, [], {"value": given}
        hit = _named(key, lambda d: _norm(d["value"]) == given)
        return False, [Reason(hit["code"] if hit else "wrong_label",
                              f"{text!r}: {hit['why'] if hit else 'not the name asked for.'} Expected {key.answer['value']!r}.")], {}
    members = {_norm(m) for m in re.split(r"[,;]|\band\b", text) if _norm(m)}
    wanted = {_norm(m) for m in key.answer["value"]}
    if members == wanted:
        return True, [], {"value": sorted(members)}
    reasons = []
    for extra in sorted(members - wanted):
        hit = _named(key, lambda d: _norm(d["value"]) == extra)
        reasons.append(Reason(hit["code"] if hit else "extra_member", f"{extra!r} does not belong: {hit['why'] if hit else 'nothing in the inputs supports it.'}"))
    for missing in sorted(wanted - members):
        reasons.append(Reason("missing_member", f"{missing!r} belongs in the list and is absent."))
    return False, reasons, {"value": sorted(members)}


# ------------------------------------------------------------- the evidence
def _check_evidence(parsed: dict, scenario: Scenario, key: Key) -> tuple[float | None, list[Reason]]:
    required, optional = set(key.evidence["required"]), set(key.evidence["optional"])
    forbidden = key.evidence["forbidden"]
    if "evidence" not in scenario.requires and not required:
        return None, []
    if parsed["evidence"] is None:
        return 0.0, [Reason("no_evidence_line", "there is no line starting with 'Evidence:'.")]
    cited, known = set(parsed["cited"]), set(scenario.rows())
    reasons = []
    for row in sorted(cited - known):
        reasons.append(Reason("fabricated_evidence", f"{row} is not an id in the inputs."))
    for row in sorted(cited & set(forbidden)):
        reasons.append(Reason(forbidden[row], f"{row} may not be used: {CODES[forbidden[row]]}."))
    for row in sorted(required - cited):
        reasons.append(Reason("missing_evidence", f"{row} is needed for the answer and is not cited."))
    for row in sorted((cited & known) - required - optional - set(forbidden)):
        reasons.append(Reason("irrelevant_evidence", f"{row} is cited but plays no part in the answer."))
    return (0.0 if reasons else 1.0), reasons


# ---------------------------------------------------------- the calculation
def _numbers_of(rows: list[dict]) -> list[float]:
    """Every number in the given rows: numeric cells of table rows, figures in the text of passages."""
    numbers: list[float] = []
    for row in rows:
        if "text" in row:
            numbers.extend(verifiable.numbers_in(row["text"]))
        numbers.extend(float(v) for k, v in row.items() if k != "text" and isinstance(v, (int, float)) and not isinstance(v, bool))
    return numbers


def grounded(operand: float, available: list[float]) -> bool:
    """
    Is this operand one of the available figures, digit for digit? The scale
    may differ (4731 for a cell of 4,731,000,000, or 0.05 for "5%") and so may
    the sign (an outflow written as a positive number).
    """
    same = lambda a, b: abs(a - b) <= 1e-9 * max(1.0, abs(b))
    return any(same(abs(operand), abs(c) * s) for c in available for s in (1.0, 1e-2, 1e-3, 1e-6, 1e-9))


def _check_calculation(parsed: dict, scenario: Scenario, key: Key, info: dict) -> tuple[float | None, list[Reason]]:
    work = parsed["program"] or parsed["calculation"]
    wanted = "calculation" in scenario.requires
    if key.answer["kind"] != "number" or (not work and not wanted):
        return None, []
    if not work:
        return 0.0, [Reason("missing_calculation", "the question asks for a line starting with 'Calculation:'.")]
    try:
        if parsed["program"]:
            result, used = verifiable.execute(work), verifiable.operands(work)
        else:
            result, used = verifiable.evaluate_expression(work), verifiable.expression_operands(work)
    except verifiable.ProgramError as error:
        return 0.0, [Reason("calculation_error", str(error))]
    if isinstance(result, str):
        return 0.0, [Reason("calculation_error", "the calculation gives yes/no, not a number.")]
    reasons = []
    if "value" in info:                               # the stated answer, in its own unit, or the same quantity in base units
        factor = UNITS[info["unit"]].factor
        tol = key.tolerance / factor
        if not (within(result, info["value"], tol) or within(result, info["value"] * factor, key.tolerance)):
            reasons.append(Reason("inconsistent_calculation", f"the calculation gives {result:,.6g}, the answer line says {info['value']:,.6g}."))
    rows = scenario.rows()
    available = _numbers_of([rows[i] for i in parsed["cited"] if i in rows])
    constant = lambda x: any(abs(x - c) <= 1e-9 for c in verifiable.ALLOWED_CONSTANTS)
    for operand in used:
        if not grounded(operand, available) and not constant(operand):
            reasons.append(Reason("ungrounded_number", f"{operand:,.10g} is not a figure in the cited rows."))
    return (0.0 if reasons else 1.0), reasons


# ------------------------------------------------------------------ verdict
def verify(output: str, scenario: Scenario, key: Key, weights: dict[str, float] = WEIGHTS) -> Verdict:
    """Score one output against one scenario. Pure: the same text always gets the same verdict."""
    parsed = parse_output(output)
    checks: dict[str, float | None] = {"format": 0.0, "answer": 0.0, "evidence": None, "calculation": None}
    reasons: list[Reason] = []
    info: dict = {}
    if parsed["answer"] is None:
        reasons.append(Reason("no_answer_line", "there is no line starting with 'Answer:'."))
    else:
        ok, why, info = _check_answer(parsed, scenario, key)
        checks["answer"] = 1.0 if ok else 0.0
        reasons.extend(why)
    checks["evidence"], why = _check_evidence(parsed, scenario, key)
    reasons.extend(why)
    checks["calculation"], why = _check_calculation(parsed, scenario, key, info)
    reasons.extend(why)
    needed = [parsed["answer"] is not None]
    if "evidence" in scenario.requires:
        needed.append(parsed["evidence"] is not None)
    if "calculation" in scenario.requires and key.answer["kind"] == "number":
        needed.append(bool(parsed["calculation"] or parsed["program"]))
    checks["format"] = 0.0 if not needed[0] else 1.0 if all(needed) else 0.5
    applies = {name: value for name, value in checks.items() if value is not None}
    score = sum(weights[n] * v for n, v in applies.items()) / sum(weights[n] for n in applies)
    parsed["read"] = info
    return Verdict(scenario.id, all(v == 1.0 for v in applies.values()), round(score, 4), checks, reasons, parsed)


# ------------------------------------------------------ does the key work?
def with_answer(reference_output: str, answer: str) -> str:
    """The reference output with another answer line (and no unit line: the answer is written in the asked unit)."""
    lines = [line for line in reference_output.splitlines() if not re.match(r"\s*(answer|unit|scale)\s*:", line, re.I)]
    return "\n".join(lines + [f"Answer: {answer}"])


def write_answer(scenario: Scenario, value, extra_decimals: int = 0) -> str:
    """A key-side value written the way an answer line would hold it."""
    spec = scenario.answer
    if isinstance(value, (int, float)) and not isinstance(value, bool) and spec["type"] == "number":
        return format_value(value, spec["unit"], spec["decimals"] + extra_decimals)
    if isinstance(value, (list, tuple, set)):
        return ", ".join(sorted(value))
    return str(value)


def audit_key(scenario: Scenario, key: Key) -> list[str]:
    """
    Does the key behave? Problems, or an empty list.
      1. its own reference output passes;
      2. silence fails, and so does a refusal unless a refusal is the answer;
      3. each named wrong answer, put in the reference output's place, fails WITH ITS OWN CODE;
      4. each named wrong number lies at least two tolerances from the answer.
    """
    problems = []
    verdict = verify(key.reference_output, scenario, key)
    if not verdict.passed:
        problems.append(f"the reference output fails: {verdict.codes()}")
    if verify("", scenario, key).passed:
        problems.append("an empty output passes")
    if key.answer["kind"] != "abstain" and verify(with_answer(key.reference_output, ABSTAIN), scenario, key).passed:
        problems.append("a refusal passes")
    for d in key.distractors:
        numeric = isinstance(d["value"], (int, float)) and not isinstance(d["value"], bool)
        if key.answer["kind"] == "number" and numeric and separation(key.answer["value"], d["value"], key.tolerance) < 2.0:
            problems.append(f"the wrong answer {d['value']} ({d['code']}) is within two tolerances of the answer")
        if d["code"] not in CODES:
            problems.append(f"unknown reason code {d['code']!r}")
        if key.answer["kind"] == "set":
            text = write_answer(scenario, sorted(set(key.answer["value"]) | {d["value"]}))
        elif key.answer["kind"] in ("abstain", "conflict") and numeric:
            text = f"{d['value']:,.6f}".rstrip("0").rstrip(".")
        else:
            text = write_answer(scenario, d["value"], extra_decimals=3)
        got = verify(with_answer(key.reference_output, text), scenario, key)
        expected = {"abstain": "hallucinated_answer"}.get(key.answer["kind"], d["code"])
        if got.passed or expected not in got.codes():
            problems.append(f"the wrong answer {text!r} should fail as {expected}, got passed={got.passed} {got.codes()}")
    return problems


# ------------------------------------------------------- version 0.2-strict
_FIELD = re.compile(r"[ \t]*(answer|unit|scale|evidence|calculation|program)[ \t]*:(.*)", re.I)
_ANY_FIELD = re.compile(r"\b(answer|unit|scale|evidence|calculation|program)[ \t]*:", re.I)
_ALIAS = {"scale": "unit", "program": "calculation"}
_HEDGE = re.compile(r"\b(or|either|maybe|perhaps|possibly|probably|likely)\b|\?", re.I)
_STRICT_ID = re.compile(r"[a-z]{1,3}\d{1,4}", re.I)


def strict_fields(output: str) -> tuple[dict[str, tuple[str, str]], list[Reason]]:
    """
    The fields of an output under the strict grammar: {canonical name: (label as written, value)},
    and the syntax problems found. Blank lines are allowed; nothing else that is not a field is.
    """
    fields: dict[str, tuple[str, str]] = {}
    problems: list[Reason] = []
    for number, line in enumerate((output or "").splitlines(), 1):
        if not line.strip():
            continue
        match = _FIELD.fullmatch(line)
        if not match:
            problems.append(Reason("unrecognised_line", f"line {number} is not a field: {line.strip()[:80]!r}"))
            continue
        label, value = match[1], match[2].strip()
        name = _ALIAS.get(label.lower(), label.lower())
        if not value:
            problems.append(Reason("empty_field", f"line {number}: {label} has no value"))
            continue
        if _ANY_FIELD.search(value):
            problems.append(Reason("combined_fields", f"line {number} holds two fields: {line.strip()[:80]!r}"))
            continue
        if name in fields:
            problems.append(Reason("repeated_field", f"{label} on line {number} repeats {fields[name][0]} "
                                                     f"({fields[name][1]!r} and {value!r}): which one is the answer?"))
            continue
        fields[name] = (label, value)
    return fields, problems


def _answer_problems(text: str, kind: str, scenario: Scenario) -> list[Reason]:
    """Does the answer line hold exactly one value of the kind asked for?"""
    digits = bool(re.search(r"\d", text))
    if _is_abstain(text):
        return [Reason("ambiguous_answer", f"a refusal that carries a number: {text!r}")] if digits else []
    if _is_conflict(text):
        return []
    asked = scenario.answer["type"]
    if asked == "number":
        first = _NUMBER.search(text)
        rest = text[:first.start()] + text[first.end():] if first else text
        if first and re.search(r"\d", rest):
            return [Reason("ambiguous_answer", f"more than one number on the answer line: {text!r}")]
        if first and _HEDGE.search(rest):
            return [Reason("ambiguous_answer", f"a hedge on the answer line: {text!r}")]
    elif asked == "date":
        dates = _DATE.findall(text)
        if len(dates) > 1 or (dates and re.search(r"\d", _DATE.sub("", text))):
            return [Reason("ambiguous_answer", f"more than one date on the answer line: {text!r}")]
    elif _HEDGE.search(text):
        return [Reason("ambiguous_answer", f"a hedge between alternatives: {text!r}")]
    return []


def verify_strict(output: str, scenario: Scenario, key: Key, weights: dict[str, float] = WEIGHTS) -> Verdict:
    """Version 0.2-strict: the syntax gate, then the checks of version 0.1 on one value per field, plus citation integrity."""
    fields, problems = strict_fields(output)
    kind = key.answer["kind"]
    if "answer" in fields:
        problems += _answer_problems(fields["answer"][1], kind, scenario)
    if "evidence" in fields:
        items = [part.strip() for part in fields["evidence"][1].split(",")]
        bad = [part for part in items if not _STRICT_ID.fullmatch(part)]
        if bad:
            problems.append(Reason("malformed_evidence", f"not an id: {', '.join(repr(b) for b in bad[:3])}"))
    if "answer" in fields and "unit" in fields and scenario.answer["type"] == "number":
        family = UNITS[scenario.answer["unit"]].family
        read = read_number(fields["answer"][1])
        inline = parse_unit(read[1], family) if read else None
        stated = parse_unit(fields["unit"][1], family)
        if inline and stated and UNITS[inline].factor != UNITS[stated].factor:
            problems.append(Reason("unit_conflict", f"the answer line says {UNITS[inline].words}, the unit line {UNITS[stated].words}"))
    canonical = "\n".join(f"{'Program' if label.lower() == 'program' else name.title()}: {value}" for name, (label, value) in fields.items())
    base = verify(canonical, scenario, key, weights)
    checks = dict(base.checks)
    checks["syntax"] = 0.0 if problems else 1.0
    cited, known, forbidden = set(base.parsed["cited"]), set(scenario.rows()), set(key.evidence["forbidden"])
    citation_reasons = [Reason("fabricated_evidence", f"{row} is not an id in the inputs.") for row in sorted(cited - known)]
    citation_reasons += [Reason(key.evidence["forbidden"][row], f"{row} may not be used: {CODES[key.evidence['forbidden'][row]]}.")
                         for row in sorted(cited & forbidden)]
    checks["citation"] = None if not cited and checks["evidence"] is None else (0.0 if citation_reasons else 1.0)
    reasons = problems + base.reasons
    if checks["evidence"] is None:                                # 0.1 never looked at these ids: report them here
        reasons += citation_reasons
    applies = {name: value for name, value in checks.items() if value is not None}
    passed = all(v == 1.0 for v in applies.values())
    score = 0.0 if problems or checks["citation"] == 0.0 else base.score
    parsed = {**base.parsed, "strict_fields": {name: value for name, (_, value) in fields.items()}, "version": STRICT_VERSION}
    return Verdict(scenario.id, passed, round(score, 4), checks, reasons, parsed)


VERIFIERS = {"0.1": verify, STRICT_VERSION: verify_strict}
