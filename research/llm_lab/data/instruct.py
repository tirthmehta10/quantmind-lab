"""
Phase 3.7, part 5: the financial instruction format, quantmind-instruct/1.

An instruction record is a question, the evidence a model may use to answer it, and an answer that a program
can check. Earlier sets (FinQA, ConvFinQA, TAT-QA) give a report excerpt and a reference answer; this format
adds what a grounded financial assistant needs and those sets lack:

    evidence      a list of items, each with an id, the company, the field, the value WITH its unit and period,
                  the moment it became public (known_at, UTC) and where it came from (source_id). Not a page of
                  text to search: every figure the answer may use is stated once, with its provenance.
    as_of         the moment the question is asked. No evidence item may be published after it: future
                  leakage is a validation error, not a style issue.
    expected      the answer (number, text or None), its unit, how it is displayed, and whether the right
                  answer is to abstain ("insufficient information"), with the reason.
    program       the calculation in the FinQA program language over evidence ids:
                  "subtract(E1, E2), divide(#0, E2)" is growth from E2 to E1. Re-executed by validate().
    validation    who checked the record, against what, and the result. The pilot is checked against the raw
                  SEC files by a separate code path (build_instruct_pilot.verify).
    provenance    builder, build time, sources and their licences.
    synthetic     True for made-up data (the briefing fixtures). Synthetic tickers contain a digit (QX1), which
                  no US listed share class has, and every synthetic source_id starts with "synthetic:".

Record (the keys validate() requires):

    {"schema": "quantmind-instruct/1", "id": "qi-pilot-0001", "task": "revenue_growth", "synthetic": false,
     "split": "train", "as_of": "2024-11-08T00:00:00Z", "question": "...", "evidence": [...],
     "turns": [] | [{"question": ..., "expected": {...}, "program": ...}, ...],
     "expected": {"answer": 0.0202, "unit": "fraction", "display": "2.0%", "abstain": false, "reason": null},
     "program": "subtract(E1, E2), divide(#0, E2)", "answer_text": "...",
     "validation": {"status": "verified", "checks": [...], "verified_against": "..."},
     "provenance": {"builder": "...", "built_at": "...", "sources": [...], "licence": "..."}}

to_messages() renders a record as a chat for supervised fine-tuning; from_sft() converts a Phase 3 SFT
record into this format, keeping its program, so the 24,312 existing examples are reused, not rewritten.
"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone

from research.llm_lab.eval import grounding, verifiable

SCHEMA = "quantmind-instruct/1"
TASKS = {
    "calculation": "a figure computed from two or more evidence values",
    "revenue_growth": "growth of revenue between two fiscal years",
    "margin": "a profit margin (gross, operating, net)",
    "cash_flow": "operating cash flow, capital expenditure, free cash flow",
    "debt": "leverage and liquidity ratios",
    "earnings_interpretation": "what reported results show, without causes the evidence does not state",
    "statement_comparison": "the same measure for two companies or two years",
    "risk_identification": "rule-based risk flags with the values that trigger them",
    "multi_turn": "a conversation whose later turns depend on earlier answers",
    "explanation": "why a ratio changed, in terms of its parts",
    "missing_information": "a needed input is absent: say which, and do not guess",
    "abstention": "the question cannot be answered from evidence (a forecast, a later period, advice)",
    "daily_briefing": "a market briefing from a snapshot (synthetic fixtures only in this phase)",
}
UNITS = ("USD", "EUR", "GBP", "USD/share", "shares", "fraction", "percent", "ratio", "pp", "text", "flags", "briefing", None)
# fraction: 0.0202 shown as 2.02%; ratio: 1.23 shown as 1.23 (debt to equity); pp: 0.0321 shown as 3.21 percentage points
SYSTEM = ("You are a careful financial analyst. Use only the evidence items given, each marked [E<n>]. "
          "Cite the items you use. Show any calculation on a line starting with 'Program:' over evidence ids. "
          "Finish with a line starting with 'Answer:'. If the evidence does not answer the question, say "
          "'Insufficient information' and name what is missing. Do not give buy or sell advice or forecasts.")
REQUIRED = ("schema", "id", "task", "synthetic", "split", "as_of", "question", "evidence", "expected", "answer_text",
            "validation", "provenance")


def _time(text: str) -> datetime:
    t = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _exact(x: float, least: int, most: int) -> str:
    """x with `most` decimals, trailing zeros dropped down to `least`: _exact(6794.342, 0, 3) -> '6,794.342'."""
    text = f"{x:,.{most}f}"
    if "." in text:
        whole, frac = text.split(".")
        frac = frac.rstrip("0").ljust(least, "0")
        text = f"{whole}.{frac}" if frac else whole
    return text


def human(value: float, unit: str | None) -> str:
    """
    How the prompt prints an evidence value: 391035000000 USD -> '$391,035 million', 6794342000 -> '$6,794.342 million',
    0.0202 fraction -> '2.02%'. Exact to the dollar in millions, because an answer may only print a figure as precisely
    as the prompt shows it: a prompt that says '$6,794 million' under an answer that says '$6,794.342 million' trains a
    model to write digits it was never given (validate() checks this).
    """
    if unit in ("USD", "EUR", "GBP"):
        sign = {"USD": "$", "EUR": "€", "GBP": "£"}[unit]
        return f"{'-' if value < 0 else ''}{sign}{_exact(abs(value) / 1e6, 0, 6)} million"
    if unit == "fraction":
        return f"{_exact(value * 100, 2, 6)}%"
    if unit == "percent":
        return f"{_exact(value, 2, 6)}%"
    if unit == "USD/share":
        return f"{'-' if value < 0 else ''}${_exact(abs(value), 2, 6)} per share"
    if unit == "shares":
        return f"{_exact(value, 0, 3)} shares"
    return str(value)


def evidence_line(e: dict) -> str:
    ent = e.get("entity") or {}
    p = e.get("period") or {}
    when = (f"FY{p['fiscal_year']} " if p.get("fiscal_year") else "") + (f"({p['start']} to {p['end']})" if p.get("start") else f"(at {p['end']})" if p.get("end") else "")
    value = human(e["value"], e.get("unit")) if isinstance(e.get("value"), (int, float)) and not isinstance(e.get("value"), bool) else (e.get("text") or "")
    return (f"[{e['id']}] {ent.get('name', '')} ({ent.get('ticker') or 'no ticker'}) | {e.get('field', e.get('kind'))} | {when.strip()} | "
            f"{value} | public {e.get('known_at')} | {e.get('source_id')}")


def to_messages(record: dict) -> list[dict]:
    """A record as a chat: system rules, the evidence and question, the checked answer; later turns follow."""
    block = "\n".join(evidence_line(e) for e in record["evidence"])
    user = f"As of {record['as_of']}.\nEvidence:\n{block}\n\nQuestion: {record['question']}"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}, {"role": "assistant", "content": record["answer_text"]}]
    for turn in record.get("turns") or []:
        messages += [{"role": "user", "content": f"Question: {turn['question']}"}, {"role": "assistant", "content": turn["answer_text"]}]
    return messages


def execute(program: str, evidence: list[dict]) -> float | str:
    """Run a program over evidence ids: each E<n> is replaced by that item's value, then verifiable.execute runs it."""
    values = {e["id"]: e["value"] for e in evidence if isinstance(e.get("value"), (int, float)) and not isinstance(e.get("value"), bool)}
    missing = [i for i in re.findall(r"\bE\d+\b", program) if i not in values]
    if missing:
        raise verifiable.ProgramError(f"the program uses {missing}, which are not numeric evidence items")
    return verifiable.execute(re.sub(r"\bE\d+\b", lambda m: repr(float(values[m.group(0)])), program))


def _agrees(computed, expected) -> bool:
    if isinstance(expected, str) or isinstance(computed, str):
        return str(computed).strip().lower() == str(expected).strip().lower()
    # the program language rounds every result to 5 decimals (FinQA's convention): 0.019467 runs as 0.01947, so the
    # absolute tolerance must cover that rounding, or small growth rates fail and a selection quietly favours big ones
    return verifiable.close(float(computed), float(expected), rel=1e-4, abs_tol=1e-5)


def validate(record: dict, *, ground: bool = True) -> list[str]:
    """Problems with a record; an empty list means valid. ground=True also runs the grounding check on the answer."""
    problems = [f"missing {k}" for k in REQUIRED if k not in record]
    if problems:
        return problems
    if record["schema"] != SCHEMA:
        problems.append(f"schema {record['schema']!r} is not {SCHEMA}")
    if record["task"] not in TASKS:
        problems.append(f"unknown task {record['task']!r}")
    as_of = _time(record["as_of"])
    ids = [e.get("id") for e in record["evidence"]]
    if len(ids) != len(set(ids)) or not all(re.fullmatch(r"E\d+", str(i)) for i in ids):
        problems.append("evidence ids must be unique and look like E1, E2, ...")
    for e in record["evidence"]:
        for k in ("kind", "entity", "known_at", "source_id"):
            if k not in e:
                problems.append(f"{e.get('id')}: missing {k}")
        if "known_at" in e and _time(e["known_at"]) > as_of:
            problems.append(f"{e.get('id')}: published {e['known_at']}, after as_of {record['as_of']} (future leakage)")
        if record["synthetic"] != str(e.get("source_id", "")).startswith("synthetic:"):
            problems.append(f"{e.get('id')}: synthetic records use synthetic: sources, real records never do")
        ticker = (e.get("entity") or {}).get("ticker") or ""
        if record["synthetic"] and ticker and not re.search(r"\d", ticker):
            problems.append(f"{e.get('id')}: a synthetic ticker must contain a digit so it cannot be a real one")
    exp = record["expected"]
    if exp.get("unit") not in UNITS:
        problems.append(f"unknown unit {exp.get('unit')!r}")
    if exp.get("abstain"):
        if exp.get("answer") is not None or not exp.get("reason"):
            problems.append("an abstention has no answer and states its reason")
    elif exp.get("answer") is None:
        problems.append("a non-abstaining record needs an expected answer")
    if record.get("program"):
        try:
            got = execute(record["program"], record["evidence"])
            if not exp.get("abstain") and not _agrees(got, exp["answer"]):
                problems.append(f"program gives {got}, expected {exp['answer']}")
        except verifiable.ProgramError as error:
            problems.append(f"program does not run: {error}")
    for k, turn in enumerate(record.get("turns") or []):
        if "question" not in turn or "expected" not in turn or "answer_text" not in turn:
            problems.append(f"turn {k + 1}: needs question, expected and answer_text")
        elif turn.get("program"):
            try:
                if not _agrees(execute(turn["program"], record["evidence"]), turn["expected"]["answer"]):
                    problems.append(f"turn {k + 1}: program disagrees with the expected answer")
            except verifiable.ProgramError as error:
                problems.append(f"turn {k + 1}: program does not run: {error}")
    if record["validation"].get("status") not in ("verified", "converted", "failed", "synthetic"):
        problems.append(f"validation status {record['validation'].get('status')!r}")
    if ground:
        # each evidence line on its own: one quarantined (instruction-like) item must not hide the others
        printed = [v for e in record["evidence"]
                   for _, v, _, _ in grounding.text_figures([{"id": e["id"], "kind": "document", "text": evidence_line(e)}])]
        asked = [(record["answer_text"], record["question"])] + [(t.get("answer_text", ""), t.get("question")) for t in record.get("turns") or []]
        for text, question in asked:
            report = grounding.check(text, record["evidence"], as_of=record["as_of"], question=question)
            if report.violations:
                problems.append("the reference answer fails grounding: " + "; ".join(f"{v['type']} {v['text']!r}" for v in report.violations[:3]))
            if exp.get("abstain") and text is record["answer_text"] and not report.abstained:
                problems.append("an abstention's answer must say so ('Insufficient information ...')")
            # what the model is shown: a figure copied from an evidence item must be printed in the prompt at least as
            # precisely, or fine-tuning teaches the model to write digits it was never given
            for c in report.claims:
                if c["supported_by"] in ids and not any(abs(c["value"] - v) <= c["tolerance"] for v in printed):
                    problems.append(f"{c['text']!r} copies {c['supported_by']} more precisely than the prompt prints it")
    return problems


# ---------------------------------------------------------------- reuse: Phase 3 SFT records in this format
def from_sft(record: dict, split: str = "train", built_at: str | None = None) -> dict:
    """
    An SFT v1 record (FinQA, ConvFinQA or TAT-QA) as quantmind-instruct/1. The report excerpt becomes one
    'document' evidence item (no per-figure provenance exists for these sets), the program is kept and
    re-executed against the excerpt's table by verifiable.execute, and the record is marked 'converted'.
    """
    user = next(m["content"] for m in record["messages"] if m["role"] == "user")
    answer = "\n".join(m["content"] for m in record["messages"] if m["role"] == "assistant")
    excerpt, _, question = user.rpartition("Question:")
    found = verifiable.extract(answer)
    year = record.get("year")
    # FinQA and ConvFinQA name the report year; annual reports appear within about three months of year end.
    # TAT-QA records carry no date: as_of is then the conversion time, and that is stated in the checks.
    now = built_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    known = f"{int(year) + 1}-03-31T00:00:00Z" if year else now
    stated = found.get("answer")
    number = verifiable.to_number(stated) if stated else None
    checks = [] if year else ["publication date not recorded by the source: as_of is the conversion time"]
    if found.get("program"):
        try:
            got = verifiable.execute(found["program"])
            checks.append(f"program re-executed: {got}")
            reproduced = number is not None and not isinstance(got, str) and verifiable.close(got, number)
            checks.append("program reproduces the answer" if reproduced else "program does not reproduce the stated answer")
        except verifiable.ProgramError as error:
            checks.append(f"program needs the table or fails: {error}")
    source = {"finqa": "finqa", "convfinqa": "convfinqa", "tatqa": "tatqa"}[record["dataset"]]
    return {"schema": SCHEMA, "id": f"qi-{record['id']}", "task": "calculation" if found.get("program") or found.get("calculation") else "explanation",
            "synthetic": False, "split": split, "as_of": known, "question": question.strip(),
            "evidence": [{"id": "E1", "kind": "document", "entity": {"ticker": record.get("company"), "name": record.get("company")},
                          "field": "report excerpt", "text": excerpt.strip(), "known_at": known, "source_id": f"{source}:{record['id']}"}],
            "turns": [], "expected": {"answer": number if number is not None else stated, "unit": None, "display": stated, "abstain": False,
                                      "reason": None},
            "program": None, "answer_text": answer,
            "validation": {"status": "converted", "checks": checks, "verified_against": f"{source} reference answer (SFT v1)"},
            "provenance": {"builder": "data/instruct.py from_sft", "built_at": built_at, "sources": [source],
                           "licence": "see data/sources.json entry " + source},
            "original": {"id": record["id"], "dataset": record["dataset"], "official_split": record.get("official_split")}}
