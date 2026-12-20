"""
A local, research-only hybrid demo: "What was the latest annual revenue of <company> as of <moment>?" (Phase 3.6)

Seven stages, each printed with WHO did the work, so a reader can never mistake
what Python computed for something a model learned:

  1 interpret     rules    pull a ticker and a moment out of the question
  2 retrieve      data     every revenue fact the company filed on a 10-K
                           (reference dataset v1, built from SEC companyfacts),
                           with the exact moment the SEC accepted each filing
  3 point in time rules    keep only facts public at the moment asked about;
                           an exact acceptance time is compared to the second,
                           a date-only stamp counts as public only after its day
  4 calculate     rules    latest annual period -> newest filing of it -> one
                           value. Two revenue tags that disagree inside that
                           filing are reported as a CONFLICT, never resolved by
                           picking the larger one
  5 validate      rules    form, period length, unit, sign; stale (period ended
                           more than 15 months before the moment) and
                           incomplete inputs are reported, not hidden
  6 generate      rules    a sentence from a template, labelled source: rules
                  neural   the lab's GPT checkpoints, behind the strict context
                           check: the prompt must fit the window or the stage is
                           BLOCKED. It is never replaced by the rules sentence
  7 verify        rules    re-check the answer against the data with separate
                           queries: the number, the filing, the moment, and that
                           no later annual figure was already public

The result has three rows that are never merged: rules, neural, hybrid (rules
retrieval + neural generation + rules verification). Today both checkpoints
have a 64-token window and the prompt is several hundred tokens, so the neural
and hybrid rows say BLOCKED and give no answer. That is the honest state.

    .venv-research/bin/python -m research.llm_lab.hybrid                       # interactive
    .venv-research/bin/python -m research.llm_lab.hybrid --ask "PEP 2020-02-13 12:00"
    .venv-research/bin/python -m research.llm_lab.hybrid --demo                # the cutoff changes the answer

Times are UTC. Research only: not investment advice, not connected to the bot.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from research.llm_lab.bench.schema import after

LAB = Path(__file__).resolve().parent
REFERENCE = LAB / "artifacts" / "datasets" / "reference" / "v1"
STALE_AFTER = timedelta(days=456)           # 15 months: a newer annual report is overdue
ANNUAL = (350, 380)                         # days in a fiscal year, 52/53-week years included
NEURAL_RESERVE = 160                        # characters the model may write: the bench's strict policy (solvers.model_solver new_chars)
DEMO = ("PEP 2020-02-03", "PEP 2020-02-13 11:00", "PEP 2020-02-13 12:00", "AVB 2025-03-01", "PEP 2031-01-01", "ZZZZ 2020-01-01")


@dataclass
class Stage:
    number: int
    name: str
    source: str                             # rules | data | neural
    status: str                             # ok | conflict | stale | missing | blocked | failed
    detail: str
    data: dict = field(default_factory=dict)


@dataclass
class Result:
    question: str
    stages: list[Stage]
    rules: str | None                       # the rules answer, or None
    neural: str | None                      # always None while the models cannot read the prompt
    hybrid: str | None
    status: str

    def table(self) -> list[tuple[str, str, str]]:
        neural = next((s for s in self.stages if s.source == "neural"), None)
        why = f"{neural.status.upper()}: {neural.detail}" if neural else "not run"
        hybrid = neural.status if neural else "not run"
        return [("rules", self.status, self.rules or "-"), ("neural", neural.status if neural else "not run", self.neural or why),
                ("hybrid", hybrid, self.hybrid or ("no answer: its generation stage is neural and did not run; nothing was substituted"
                                                   if neural else "not run: the pipeline stopped before generation"))]


# --------------------------------------------------------------------------- #
#  Data access (DuckDB over the reference parquet files; nothing downloaded)
# --------------------------------------------------------------------------- #
class Reference:
    def __init__(self, root: Path = REFERENCE) -> None:
        import duckdb
        self.root, self.con = root, duckdb.connect()

    def _q(self, sql: str, params: list) -> list[tuple]:
        return self.con.execute(sql.format(r=self.root), params).fetchall()

    def company(self, ticker: str, moment: str) -> tuple[int, str] | None:
        day = moment[:10]
        rows = self._q("""SELECT l.cik, m.name FROM read_parquet('{r}/ticker_links.parquet') l
                          LEFT JOIN read_parquet('{r}/security_master.parquet') m USING (cik)
                          WHERE l.ticker = ? AND l.valid_from <= CAST(? AS DATE) AND (l.valid_to IS NULL OR l.valid_to > CAST(? AS DATE))
                          ORDER BY l.valid_from DESC""", [ticker, day, day])
        return (int(rows[0][0]), rows[0][1] or ticker) if rows else None

    def revenue_facts(self, cik: int) -> list[dict]:
        rows = self._q("""SELECT f.tag, f.value, f.unit, f.period_start, f.period_end, f.form, f.filed, f.accession, g.accepted_at
                          FROM read_parquet('{r}/fundamentals.parquet') f
                          LEFT JOIN read_parquet('{r}/filings.parquet') g ON g.accession = f.accession
                          WHERE f.cik = ? AND f.concept = 'revenue' AND f.form IN ('10-K', '10-K/A')""", [cik])
        names = ("tag", "value", "unit", "period_start", "period_end", "form", "filed", "accession", "accepted_at")
        facts = []
        for i, row in enumerate(sorted(rows, key=lambda r: (str(r[4]), str(r[8] or r[6]), r[0])), 1):
            fact = dict(zip(names, row))
            fact["id"] = f"r{i}"
            fact["known_at"] = fact["accepted_at"].strftime("%Y-%m-%d %H:%M:%S") if fact["accepted_at"] else str(fact["filed"])
            facts.append(fact)
        return facts

    def filing(self, accession: str) -> dict | None:
        rows = self._q("SELECT form, filed, accepted_at FROM read_parquet('{r}/filings.parquet') WHERE accession = ?", [accession])
        return dict(zip(("form", "filed", "accepted_at"), rows[0])) if rows else None


# --------------------------------------------------------------------------- #
#  The stages
# --------------------------------------------------------------------------- #
MOMENT = re.compile(r"(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2}))?)?")
TICKER = re.compile(r"\b([A-Z]{1,5}(?:\.[A-Z])?)\b")


def interpret(question: str) -> Stage:
    moment = MOMENT.search(question)
    words = [w for w in TICKER.findall(question.replace(moment.group(0), " ") if moment else question)
             if w not in {"UTC", "AS", "OF", "ON", "THE", "OF", "A", "I"}]
    if not moment or not words:
        return Stage(1, "interpret", "rules", "failed", "say a ticker and a date, for example: PEP 2020-02-13 12:00")
    day, hh, mm, ss = moment.groups()
    as_of = day if hh is None else f"{day} {hh}:{mm}:{ss or '00'}"
    return Stage(1, "interpret", "rules", "ok", f"ticker {words[0]}, moment {as_of} UTC, metric: latest annual revenue",
                 {"ticker": words[0], "as_of": as_of})


def _days(fact: dict) -> int:
    return (fact["period_end"] - fact["period_start"]).days if fact["period_start"] else 0


def known(facts: list[dict], as_of: str) -> list[dict]:
    """Facts public at `as_of`: exact acceptance times to the second, date-only stamps only after their day (schema.after)."""
    return [f for f in facts if not after(f["known_at"], as_of)]


def calculate(public: list[dict]) -> tuple[str, dict]:
    annual = [f for f in public if ANNUAL[0] <= _days(f) <= ANNUAL[1] and f["unit"] == "USD"]
    if not annual:
        return "missing", {}
    period = max(f["period_end"] for f in annual)
    same = [f for f in annual if f["period_end"] == period]
    newest = max(f["known_at"] for f in same)
    filing = [f for f in same if f["known_at"] == newest]
    values = sorted({f["value"] for f in filing})
    if len(values) == 1:
        return "ok", {"fact": filing[0], "period_end": period, "candidates": filing}
    return "conflict", {"period_end": period, "candidates": sorted(filing, key=lambda f: -f["value"])}


def validate(status: str, found: dict, as_of: str) -> tuple[str, list[str]]:
    notes = []
    if status != "ok":
        return status, notes
    fact = found["fact"]
    if fact["form"] not in ("10-K", "10-K/A"):
        notes.append(f"form {fact['form']} is not an annual report")
    if not ANNUAL[0] <= _days(fact) <= ANNUAL[1]:
        notes.append(f"period of {_days(fact)} days is not a fiscal year")
    if fact["value"] <= 0:
        notes.append("revenue is not positive")
    if fact["accepted_at"] is None:
        notes.append("no acceptance time: the filing date was used, conservatively (public only after that day)")
    moment = datetime.fromisoformat(as_of if len(as_of) > 10 else as_of + " 23:59:59")
    if moment - datetime.combine(fact["period_end"], datetime.min.time()) > STALE_AFTER:
        notes.append(f"stale: the latest annual period known ended {fact['period_end']}, more than 15 months before {as_of}")
        return "stale", notes
    return ("failed" if any("not" in n for n in notes) else "ok"), notes


def sentence(name: str, ticker: str, as_of: str, fact: dict) -> str:
    stamp = f"accepted {fact['known_at']} UTC" if fact["accepted_at"] else f"filed {fact['filed']}"
    return (f"As of {as_of} UTC, the latest annual revenue {name} ({ticker}) had reported was USD {fact['value'] / 1e6:,.1f} million "
            f"for the fiscal year ended {fact['period_end']} (form {fact['form']}, accession {fact['accession']}, tag {fact['tag']}, {stamp}).")


def neural_stage(name: str, ticker: str, as_of: str, public: list[dict]) -> Stage:
    """The lab's best GPT checkpoint, behind the strict context check. Never replaced by the rules answer."""
    from research.llm_lab.bench import context, solvers
    from research.llm_lab.bench.schema import Scenario
    paths = solvers.checkpoint_paths()
    gpts = [n for n in paths if n.startswith("nano_gpt")]
    if not gpts:
        return Stage(6, "generate", "neural", "blocked", "no GPT checkpoint on this machine")
    weights, tokenizer_path = paths[sorted(gpts)[0]]
    model, tokenizer, window = solvers.load_model(weights, tokenizer_path)
    view = Scenario(id="hybrid", category="point_in_time", title="latest annual revenue", data="real",
                    question=f"On {as_of} UTC, what was the most recent full-year revenue that {name} ({ticker}) had reported? "
                             "Give it in USD millions with 1 decimal.",
                    answer={"type": "number", "unit": "usd_millions", "decimals": 1}, as_of=as_of, sources=["sec_edgar"],
                    tables=[{"name": "facts", "caption": f"revenue facts of {name} public at {as_of}", "time_column": "known_at",
                             "columns": ["id", "tag", "period_start", "period_end", "value", "form", "known_at"],
                             "rows": [{"id": f["id"], "tag": f["tag"], "period_start": str(f["period_start"]), "period_end": str(f["period_end"]),
                                       "value": f["value"], "form": f["form"], "known_at": f["known_at"]} for f in public[-12:]]}])
    audit, window_ids = context.audit(view, tokenizer, window, reserve=NEURAL_RESERVE)
    if window_ids is None:
        return Stage(6, "generate", "neural", "blocked",
                     f"context_overflow: the prompt is {audit.tokens:,} tokens and {sorted(gpts)[0]} reads {window}; it was not called",
                     {"checkpoint": sorted(gpts)[0], "tokens": audit.tokens, "window": window})
    return Stage(6, "generate", "neural", "failed", "the prompt fits, but no generation path is wired in for answers yet")


def verify_answer(answer: str, fact: dict, as_of: str, ref: Reference, all_facts: list[dict]) -> list[str]:
    """Problems found by re-checking the answer against the data with separate queries. Empty = verified."""
    problems = []
    shown = re.search(r"USD ([\d,]+\.\d) million", answer)
    if not shown or abs(float(shown.group(1).replace(",", "")) - round(fact["value"] / 1e6, 1)) > 1e-9:
        problems.append("the number in the answer is not the cited fact's value")
    filing = ref.filing(fact["accession"])
    if filing is None:
        problems.append(f"accession {fact['accession']} is not in the filings table")
    else:
        stamp = filing["accepted_at"].strftime("%Y-%m-%d %H:%M:%S") if filing["accepted_at"] else str(filing["filed"])
        if after(stamp, as_of):
            problems.append(f"the cited filing became public at {stamp}, after {as_of}")
    later = [f for f in all_facts if not after(f["known_at"], as_of) and ANNUAL[0] <= _days(f) <= ANNUAL[1] and f["period_end"] > fact["period_end"]]
    if later:
        problems.append(f"a later annual period ({later[0]['period_end']}) was already public")
    return problems


def ask(question: str, ref: Reference | None = None, neural: bool = True) -> Result:
    ref = ref or Reference()
    stages = [interpret(question)]
    if stages[0].status != "ok":
        return Result(question, stages, None, None, None, "failed")
    ticker, as_of = stages[0].data["ticker"], stages[0].data["as_of"]
    found = ref.company(ticker, as_of)
    if found is None:
        stages.append(Stage(2, "retrieve", "data", "missing", f"no company with ticker {ticker} on {as_of[:10]} in the reference data"))
        return Result(question, stages, None, None, None, "missing")
    cik, name = found
    facts = ref.revenue_facts(cik)
    stages.append(Stage(2, "retrieve", "data", "ok" if facts else "missing",
                        f"{name} (CIK {cik}): {len(facts)} revenue facts on 10-K filings, all dates", {"cik": cik, "facts": len(facts)}))
    public = known(facts, as_of)
    stages.append(Stage(3, "point in time", "rules", "ok" if public else "missing",
                        f"{len(public)} of {len(facts)} were public at {as_of} UTC; {len(facts) - len(public)} later ones set aside"))
    status, result = calculate(public)
    if status == "ok":
        f = result["fact"]
        detail = f"fiscal year ended {f['period_end']}: {f['tag']} = {f['value']:,.0f} USD, from {f['accession']} ({f['known_at']})"
    elif status == "conflict":
        detail = (f"fiscal year ended {result['period_end']}: the newest filing gives different revenue under different tags: "
                  + "; ".join(f"{c['tag']} {c['value']:,.0f}" for c in result["candidates"])
                  + ". Not resolved: the larger figure is not always the total (see docs/evaluation/FINANCIAL_DATA_QUALITY.md)")
    else:
        detail = "no annual revenue figure was public at that moment"
    stages.append(Stage(4, "calculate", "rules", status, detail))
    status, notes = validate(status, result, as_of)
    stages.append(Stage(5, "validate", "rules", status, "; ".join(notes) or ("checks passed: form, period length, unit, sign, freshness"
                                                                             if status == "ok" else f"nothing to validate ({status})")))
    rules_answer = None
    if status in ("ok", "stale"):
        rules_answer = sentence(name, ticker, as_of, result["fact"]) + (" WARNING: stale." if status == "stale" else "")
        stages.append(Stage(6, "generate", "rules", "ok", rules_answer))
    elif status == "conflict":
        rules_answer = "conflict: " + stages[3].detail
        stages.append(Stage(6, "generate", "rules", "conflict", rules_answer))
    if neural:
        stages.append(neural_stage(name, ticker, as_of, public))
    if status in ("ok", "stale"):
        problems = verify_answer(rules_answer, result["fact"], as_of, ref, facts)
        stages.append(Stage(7, "verify", "rules", "ok" if not problems else "failed",
                            "the rules answer re-checked against the data: " + ("verified" if not problems else "; ".join(problems))))
        if problems:
            status = "failed"
    else:
        stages.append(Stage(7, "verify", "rules", status, f"no single figure to verify ({status})"))
    return Result(question, stages, rules_answer, None, None, status)


def show(result: Result) -> str:
    lines = [f"Q: {result.question}"]
    for s in result.stages:
        lines.append(f"  {s.number} {s.name:13} [{s.source:6}] {s.status.upper():9} {s.detail}")
    lines.append("  Answers, kept apart:")
    for who, status, text in result.table():
        lines.append(f"    {who:7} {status:9} {text}")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ask", help='a ticker and a moment, e.g. "PEP 2020-02-13 12:00"')
    parser.add_argument("--demo", action="store_true", help="run the built-in examples (the cutoff changes the answer)")
    parser.add_argument("--no-neural", action="store_true", help="skip loading a checkpoint")
    args = parser.parse_args(argv)
    ref = Reference()
    if args.ask or args.demo:
        for q in ([args.ask] if args.ask else DEMO):
            print(show(ask(q, ref, neural=not args.no_neural)), end="\n\n")
        return 0
    print("QuantMind hybrid demo (research only). Ask: <TICKER> <YYYY-MM-DD[ HH:MM[:SS]]> in UTC, 'demo', or 'quit'.")
    while True:
        try:
            q = input("hybrid> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if q in ("quit", "exit", "q"):
            return 0
        for question in (DEMO if q == "demo" else [q] if q else []):
            print(show(ask(question, ref, neural=not args.no_neural)), end="\n\n")


if __name__ == "__main__":
    raise SystemExit(main())
