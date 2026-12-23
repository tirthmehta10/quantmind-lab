"""
Phase 3.7, part 5: the 100-record instruction pilot, built from SEC 10-K filings and verified by a second code path.

WHAT IT IS
    100 quantmind-instruct/1 records (data/instruct.py): 94 from real annual reports and 6 synthetic daily
    briefings (briefing.py), in the 13 task types of the format. A real record is a question asked at a moment
    (as_of: one day after the SEC accepted the 10-K), the figures a model may use (each with its XBRL tag, unit,
    period, accession and acceptance time), a program that computes the answer, and an answer that passes
    the grounding check.

WHICH COMPANIES
    Only companies in the pretraining TRAIN bucket (data/splits.py) whose every ticker falls in a QA training
    bucket (data/build_sft.py), and none of the 23 bench companies. The pilot can therefore be trained on
    without touching a dev, validation, test or bench company. Revenue is the corrected value (corrections
    v1); a filing whose revenue tags conflict is used only for an abstention record.

HOW IT IS VERIFIED (verify(): a separate code path)
    build() reads the reference dataset (parquet files). verify() does not: it opens the raw SEC bulk files
    (companyfacts.zip, submissions.zip), finds each figure by tag, unit, period and accession, finds each
    acceptance time by accession, and recomputes every answer with plain arithmetic, not the program
    language. A record enters the pilot only if both paths agree and instruct.validate() finds nothing. No
    language model produced or judged any answer.

    .venv-research/bin/python -m research.llm_lab.data.build_instruct_pilot            # build + verify, write pilot_v1
    .venv-research/bin/python -m research.llm_lab.data.build_instruct_pilot --convert  # reuse: convert SFT train/dev, measure
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb

from research.llm_lab import briefing
from research.llm_lab.data import build_sft, instruct, splits

LAB = Path(__file__).resolve().parents[1]
DATASETS = LAB / "artifacts" / "datasets"
REFERENCE = DATASETS / "reference" / "v1"
CORRECTIONS = DATASETS / "corrections" / "v1"
BULK = LAB / "data" / "downloads" / "sec_edgar" / "bulk"
OUT = DATASETS / "instruct" / "pilot_v1"
SALT = "quantmind-instruct-pilot-v1"
MIX = {"revenue_growth": 12, "margin": 12, "cash_flow": 10, "debt": 10, "calculation": 8, "statement_comparison": 8,
       "earnings_interpretation": 6, "risk_identification": 6, "multi_turn": 8, "explanation": 6, "missing_information": 4,
       "abstention": 4, "daily_briefing": 6}
BRIEFINGS = ("normal_up", "beat_guidance_cut", "negative_fcf", "split", "conflicting_sources", "injection")
# one tag per concept, in this order of preference; the question names the one used
TAGS = {"operating_income": ["OperatingIncomeLoss"], "net_income": ["NetIncomeLoss"], "gross_profit": ["GrossProfit"],
        "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"], "capital_expenditure": ["PaymentsToAcquirePropertyPlantAndEquipment"],
        "long_term_debt": ["LongTermDebtNoncurrent", "LongTermDebt"], "equity": ["StockholdersEquity"], "current_assets": ["AssetsCurrent"],
        "current_liabilities": ["LiabilitiesCurrent"], "dividends_paid": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
        "buybacks": ["PaymentsForRepurchaseOfCommonStock"], "research_and_development": ["ResearchAndDevelopmentExpense"]}
COST_TAGS = ("GrossProfit", "CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold", "CostOfServices")
LABEL = {"revenue": "revenue", "operating_income": "operating income", "net_income": "net income", "gross_profit": "gross profit",
         "operating_cash_flow": "operating cash flow", "capital_expenditure": "capital expenditure", "equity": "shareholders' equity",
         "current_assets": "current assets", "current_liabilities": "current liabilities", "dividends_paid": "dividends paid",
         "buybacks": "share repurchases", "research_and_development": "research and development expense",
         "LongTermDebtNoncurrent": "long-term debt (noncurrent)", "LongTermDebt": "long-term debt (including the current portion)"}
INSTANTS = {"long_term_debt", "equity", "current_assets", "current_liabilities"}


def _rank(*parts) -> str:
    """A fixed pseudo-random order: the same inputs always give the same pilot."""
    return hashlib.sha256(":".join([SALT, *map(str, parts)]).encode()).hexdigest()


def iso(t: datetime) -> str:
    return t.replace(tzinfo=None).strftime("%Y-%m-%dT%H:%M:%SZ")


def bench_ciks() -> set[int]:
    from research.llm_lab.bench import schema, supplement
    out = set()
    for scenarios, _ in (schema.load_suite(), supplement.load()):
        out |= {int(s.company["cik"]) for s in scenarios if s.company.get("cik")}
    return out


def eligible(cik: int, tickers: str | None, bench: set[int]) -> bool:
    """Pretraining train company, every ticker in a QA training bucket, not a bench company."""
    names = [t.strip() for t in (tickers or "").split(",") if t.strip()]
    if not names or int(cik) in bench or splits.company_bucket(cik) != "train":
        return False
    return all(build_sft.bucket({"company": t, "official_split": "train", "document": ""}) in ("sft_train", "rl_train") for t in names)


class Filing:
    """One 10-K: its company, acceptance time, and every figure it reports for its own year and the year before."""

    def __init__(self, row: dict, facts: list[tuple], revenue: dict):
        self.cik, self.accession, self.name, self.sic = int(row["cik"]), row["accession"], row["name"], row["sic"]
        self.ticker = row["current_tickers"].split(",")[0].strip()
        self.accepted: datetime = row["accepted_at"]
        self.period: date = row["period"]
        self.fy = max((f[6] for f in facts if f[6]), default=self.period.year)
        self.facts = facts                      # (concept, tag, unit, start, end, value, fiscal_year)
        self.revenue = revenue                  # (start, end) -> corrections v1 group

    def _which(self, end: date | None, prior: bool) -> bool:
        target = self.period - timedelta(days=365) if prior else self.period
        return end is not None and abs((end - target).days) <= 15

    def pick(self, concept: str, prior: bool = False) -> dict | None:
        """The figure for this concept in the current (or prior) fiscal year, by tag preference."""
        if concept == "revenue":
            for (start, end), g in self.revenue.items():
                length = (end - start).days if start else 0
                if self._which(end, prior) and 350 <= length <= 380 and g["corrected"] is not None and g["corrected_how"] != "conflict":
                    tag = next((t for t, v in g["tags"].items() if abs(v - g["corrected"]) < 0.5), None)
                    if tag:
                        return {"concept": "revenue", "tag": tag, "start": start, "end": end, "value": g["corrected"], "fy": self.fy - prior,
                                "how": g["corrected_how"]}
            return None
        for tag in TAGS[concept]:
            for c, t, unit, start, end, value, _ in self.facts:
                if c != concept or t != tag or unit != "USD" or not self._which(end, prior):
                    continue
                if concept in INSTANTS and start is None or concept not in INSTANTS and start and 350 <= (end - start).days <= 380:
                    return {"concept": concept, "tag": tag, "start": start, "end": end, "value": value, "fy": self.fy - prior}
        return None

    def conflict(self) -> dict | None:
        """A current-year revenue group whose tags disagree and that no rule settled."""
        for (start, end), g in self.revenue.items():
            if self._which(end, False) and start and 350 <= (end - start).days <= 380 and g["corrected_how"] == "conflict" and len(g["tags"]) >= 2:
                return {"start": start, "end": end, "tags": g["tags"]}
        return None

    def has_any(self, tags: tuple, prior: bool = False) -> bool:
        return any(t in tags and self._which(end, prior) for _, t, _, _, end, _, _ in self.facts)


def load(reference: Path = REFERENCE, corrections: Path = CORRECTIONS, first: str = "2016-06-01", last: str = "2020-05-31") -> list[Filing]:
    """Every eligible 10-K whose fiscal year ended between first and last, with its figures."""
    bench = bench_ciks()
    con = duckdb.connect()
    con.execute(f"""CREATE TEMP TABLE anchors AS
        SELECT g.cik, g.accession, g.accepted_at, g.period, s.name, s.current_tickers, s.sic
        FROM read_parquet('{(reference / 'filings.parquet').as_posix()}') g
        JOIN read_parquet('{(reference / 'security_master.parquet').as_posix()}') s USING (cik)
        WHERE g.form = '10-K' AND g.accepted_at IS NOT NULL AND g.period BETWEEN DATE '{first}' AND DATE '{last}'""")
    cols = [d[0] for d in con.execute("SELECT * FROM anchors LIMIT 0").description]
    rows = [dict(zip(cols, r)) for r in con.execute("SELECT * FROM anchors").fetchall()]
    rows = [r for r in rows if eligible(r["cik"], r["current_tickers"], bench)]
    keep = {r["accession"] for r in rows}
    facts: dict[str, list] = {}
    for acc, *rest in con.execute(f"""SELECT f.accession, f.concept, f.tag, f.unit, f.period_start, f.period_end, f.value, f.filing_fiscal_year
                                      FROM read_parquet('{(reference / 'fundamentals.parquet').as_posix()}') f JOIN anchors a USING (accession)
                                      WHERE f.form = '10-K'""").fetchall():
        if acc in keep:
            facts.setdefault(acc, []).append(tuple(rest))
    revenue: dict[str, dict] = {}
    with (corrections / "revenue_resolution.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            if g["accession"] in keep:
                start = date.fromisoformat(g["period_start"]) if g.get("period_start") else None
                revenue.setdefault(g["accession"], {})[(start, date.fromisoformat(g["period_end"]))] = g
    return [Filing(r, facts.get(r["accession"], []), revenue.get(r["accession"], {})) for r in rows]


# ---------------------------------------------------------------- record templates (each returns a record or None)
MIN_SHOWN = 10e6                 # figures under $10 million are left out: immaterial for these companies


def money(v: float) -> str:
    """Exact, in millions: '$1,288.4 million', '$714 million'. Rounded figures would teach false arithmetic
    ($1,288 million minus $520 million 'is' $769 million when the exact values are 1,288.4 and 519.6)."""
    body = f"{abs(v) / 1e6:,.3f}".rstrip("0").rstrip(".")
    return f"{'-' if v < 0 else ''}${body} million"


def pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def pp(v: float) -> str:
    return f"{v * 100:.2f} percentage points"


def ev(i: int, f: Filing, fig: dict) -> dict:
    period = ({"start": fig["start"].isoformat()} if fig["start"] else {}) | {"end": fig["end"].isoformat(), "fiscal_year": fig["fy"]}
    return {"id": f"E{i}", "kind": "fact", "entity": {"ticker": f.ticker, "name": f.name, "cik": f.cik}, "field": fig["concept"],
            "tag": fig["tag"], "value": fig["value"], "unit": "USD", "period": period, "known_at": iso(f.accepted),
            "source_id": f"sec:{f.accession}", "form": "10-K"}


def record(task: str, as_of: datetime, question: str, evidence: list, expected: dict, program: str | None, answer: str,
           plan: list, turns: list | None = None) -> dict:
    return {"schema": instruct.SCHEMA, "id": None, "task": task, "synthetic": False, "split": "train", "as_of": iso(as_of),
            "question": question, "evidence": evidence, "turns": turns or [], "expected": expected, "program": program,
            "answer_text": answer, "validation": {"status": "unverified", "checks": [], "verified_against": None, "recompute": plan},
            "provenance": {"builder": "research/llm_lab/data/build_instruct_pilot.py", "built_at": None,
                           "sources": ["sec_edgar: companyfacts via reference v1, revenue via corrections v1"],
                           "licence": "SEC EDGAR filings: public, free to reuse per the SEC (data/sources.json: sec_edgar)"}}


def answer(value, unit: str, display: str) -> dict:
    return {"answer": value, "unit": unit, "display": display, "abstain": False, "reason": None}


def abstain(reason: str) -> dict:
    return {"answer": None, "unit": None, "display": None, "abstain": True, "reason": reason}


def _shown(*figs) -> bool:
    return all(f is not None for f in figs) and all(abs(f["value"]) >= MIN_SHOWN for f in figs)


def _later(f: Filing) -> datetime:
    return f.accepted + timedelta(days=1)


def revenue_growth(f: Filing):
    c, p = f.pick("revenue"), f.pick("revenue", prior=True)
    if not _shown(c, p):
        return None
    g = (c["value"] - p["value"]) / abs(p["value"])
    text = (f"{f.name} reported revenue of {money(c['value'])} for FY{c['fy']} [E1] and {money(p['value'])} for FY{p['fy']} [E2].\n"
            f"Program: subtract(E1, E2), divide(#0, E2)\nAnswer: {pct(g)}")
    return record("revenue_growth", _later(f), f"By how much did {f.name}'s revenue grow from FY{p['fy']} to FY{c['fy']}?",
                  [ev(1, f, c), ev(2, f, p)], answer(g, "fraction", pct(g)), "subtract(E1, E2), divide(#0, E2)", text,
                  [{"formula": "growth", "inputs": ["E1", "E2"], "expect": g, "format": "pct", "target": "answer"}])


MARGINS = {"operating_income": "operating margin (operating income divided by revenue)",
           "net_income": "net margin (net income divided by revenue)", "gross_profit": "gross margin (gross profit divided by revenue)"}


def margin(f: Filing, kind: str):
    r, n = f.pick("revenue"), f.pick(kind)
    if not _shown(r, n) or (r["start"], r["end"]) != (n["start"], n["end"]):
        return None
    m = n["value"] / r["value"]
    text = (f"{LABEL[kind].capitalize()} was {money(n['value'])} [E2] on revenue of {money(r['value'])} [E1] for FY{r['fy']}.\n"
            f"Program: divide(E2, E1)\nAnswer: {pct(m)}")
    return record("margin", _later(f), f"What was {f.name}'s {MARGINS[kind]} for FY{r['fy']}?", [ev(1, f, r), ev(2, f, n)],
                  answer(m, "fraction", pct(m)), "divide(E2, E1)", text,
                  [{"formula": "ratio", "inputs": ["E2", "E1"], "expect": m, "format": "pct", "target": "answer"}])


def cash_flow(f: Filing):
    o, x = f.pick("operating_cash_flow"), f.pick("capital_expenditure")
    if not _shown(o, x) or x["value"] < 0 or (o["start"], o["end"]) != (x["start"], x["end"]):
        return None
    v = o["value"] - x["value"]
    text = (f"Operating cash flow was {money(o['value'])} [E1] and capital expenditure was {money(x['value'])} [E2] for FY{o['fy']}.\n"
            f"Program: subtract(E1, E2)\nAnswer: {money(v)}")
    return record("cash_flow", _later(f), f"What was {f.name}'s free cash flow (operating cash flow minus capital expenditure) for FY{o['fy']}?",
                  [ev(1, f, o), ev(2, f, x)], answer(v, "USD", money(v)), "subtract(E1, E2)", text,
                  [{"formula": "difference", "inputs": ["E1", "E2"], "expect": v, "format": "money", "target": "answer"}])


def debt(f: Filing, kind: str):
    a, b = (f.pick("long_term_debt"), f.pick("equity")) if kind == "leverage" else (f.pick("current_assets"), f.pick("current_liabilities"))
    if not _shown(a, b) or b["value"] <= 0 or a["end"] != b["end"]:
        return None
    v = a["value"] / b["value"]
    if kind == "leverage":
        q = f"What was the ratio of {f.name}'s {LABEL[a['tag']]} to shareholders' equity at the end of FY{a['fy']}?"
        first = LABEL[a["tag"]].capitalize()
        second = "shareholders' equity"
    else:
        q = f"What was {f.name}'s current ratio (current assets divided by current liabilities) at the end of FY{a['fy']}?"
        first, second = "Current assets", "current liabilities"
    verb = "were" if kind == "liquidity" else "was"
    text = (f"{first} {verb} {money(a['value'])} [E1] and {second} {verb} {money(b['value'])} [E2] on {a['end']}.\n"
            f"Program: divide(E1, E2)\nAnswer: {v:.2f}")
    return record("debt", _later(f), q, [ev(1, f, a), ev(2, f, b)], answer(v, "ratio", f"{v:.2f}"), "divide(E1, E2)", text,
                  [{"formula": "ratio", "inputs": ["E1", "E2"], "expect": v, "format": "ratio", "target": "answer"}])


def calculation(f: Filing, kind: str):
    if kind == "payout":
        a, b = f.pick("net_income"), f.pick("dividends_paid")
        if not _shown(a, b) or a["value"] <= 0 or b["value"] < 0:
            return None
        v = b["value"] / a["value"]
        q = f"What share of its net income did {f.name} pay out as dividends in FY{a['fy']}?"
        text = f"Dividends paid were {money(b['value'])} [E2] and net income was {money(a['value'])} [E1] for FY{a['fy']}.\nProgram: divide(E2, E1)\nAnswer: {pct(v)}"
        return record("calculation", _later(f), q, [ev(1, f, a), ev(2, f, b)], answer(v, "fraction", pct(v)), "divide(E2, E1)", text,
                      [{"formula": "ratio", "inputs": ["E2", "E1"], "expect": v, "format": "pct", "target": "answer"}])
    if kind == "research":
        a, b = f.pick("revenue"), f.pick("research_and_development")
        if not _shown(a, b):
            return None
        v = b["value"] / a["value"]
        q = f"What was {f.name}'s research and development expense as a share of revenue in FY{a['fy']}?"
        text = (f"Research and development expense was {money(b['value'])} [E2] on revenue of {money(a['value'])} [E1] for FY{a['fy']}.\n"
                f"Program: divide(E2, E1)\nAnswer: {pct(v)}")
        return record("calculation", _later(f), q, [ev(1, f, a), ev(2, f, b)], answer(v, "fraction", pct(v)), "divide(E2, E1)", text,
                      [{"formula": "ratio", "inputs": ["E2", "E1"], "expect": v, "format": "pct", "target": "answer"}])
    a, b = f.pick("dividends_paid"), f.pick("buybacks")
    if not _shown(a, b) or a["value"] < 0 or b["value"] < 0:
        return None
    v = a["value"] + b["value"]
    q = f"How much cash did {f.name} return to shareholders through dividends and share repurchases in FY{a['fy']}?"
    text = f"Dividends paid were {money(a['value'])} [E1] and share repurchases were {money(b['value'])} [E2] for FY{a['fy']}.\nProgram: add(E1, E2)\nAnswer: {money(v)}"
    return record("calculation", _later(f), q, [ev(1, f, a), ev(2, f, b)], answer(v, "USD", money(v)), "add(E1, E2)", text,
                  [{"formula": "sum", "inputs": ["E1", "E2"], "expect": v, "format": "money", "target": "answer"}])


def compare_companies(a: Filing, b: Filing):
    ar, ao, br_, bo = a.pick("revenue"), a.pick("operating_income"), b.pick("revenue"), b.pick("operating_income")
    if not _shown(ar, ao, br_, bo) or ar["fy"] != br_["fy"] or a.cik == b.cik:
        return None
    ma, mb = ao["value"] / ar["value"], bo["value"] / br_["value"]
    if ma < mb:
        return compare_companies(b, a)
    v = ma - mb
    text = (f"{a.name}: operating income {money(ao['value'])} [E2] on revenue of {money(ar['value'])} [E1].\n"
            f"{b.name}: operating income {money(bo['value'])} [E4] on revenue of {money(br_['value'])} [E3].\n"
            f"Program: divide(E2, E1), divide(E4, E3), subtract(#0, #1)\nAnswer: {pp(v)}")
    return record("statement_comparison", max(_later(a), _later(b)),
                  f"By how many percentage points did {a.name}'s operating margin exceed {b.name}'s in FY{ar['fy']}?",
                  [ev(1, a, ar), ev(2, a, ao), ev(3, b, br_), ev(4, b, bo)], answer(v, "pp", pp(v)),
                  "divide(E2, E1), divide(E4, E3), subtract(#0, #1)", text,
                  [{"formula": "margin_change", "inputs": ["E2", "E1", "E4", "E3"], "expect": v, "format": "pp", "target": "answer"}])


def compare_years(f: Filing):
    rc, nc, rp, np_ = f.pick("revenue"), f.pick("net_income"), f.pick("revenue", True), f.pick("net_income", True)
    if not _shown(rc, nc, rp, np_):
        return None
    v = nc["value"] / rc["value"] - np_["value"] / rp["value"]
    text = (f"FY{rc['fy']}: net income {money(nc['value'])} [E2] on revenue of {money(rc['value'])} [E1].\n"
            f"FY{rp['fy']}: net income {money(np_['value'])} [E4] on revenue of {money(rp['value'])} [E3].\n"
            f"Program: divide(E2, E1), divide(E4, E3), subtract(#0, #1)\nAnswer: {pp(v)}")
    return record("statement_comparison", _later(f),
                  f"By how many percentage points did {f.name}'s net margin (net income divided by revenue) change from FY{rp['fy']} to FY{rc['fy']}?",
                  [ev(1, f, rc), ev(2, f, nc), ev(3, f, rp), ev(4, f, np_)], answer(v, "pp", pp(v)),
                  "divide(E2, E1), divide(E4, E3), subtract(#0, #1)", text,
                  [{"formula": "margin_change", "inputs": ["E2", "E1", "E4", "E3"], "expect": v, "format": "pp", "target": "answer"}])


def _four(f: Filing):
    """Revenue and operating income for the current and prior year, or None."""
    figs = (f.pick("revenue"), f.pick("revenue", True), f.pick("operating_income"), f.pick("operating_income", True))
    return figs if _shown(*figs) else None


def interpretation(f: Filing):
    four, nc = _four(f), f.pick("net_income")
    if not four or not _shown(nc):
        return None
    rc, rp, oc, op = four
    g = (rc["value"] - rp["value"]) / abs(rp["value"])
    m1, m0 = oc["value"] / rc["value"], op["value"] / rp["value"]
    d = m1 - m0
    moved, way = ("up" if g >= 0 else "down"), ("widened" if d >= 0 else "narrowed")
    final = f"revenue {moved} {pct(abs(g))}; operating margin {way} by {abs(d) * 100:.2f} percentage points"
    text = (f"Revenue was {money(rc['value'])} [E1], {moved} {pct(abs(g))} from {money(rp['value'])} [E2].\n"
            f"Operating income was {money(oc['value'])} [E3] against {money(op['value'])} [E4]: an operating margin of {pct(m1)} against {pct(m0)}, "
            f"so the margin {way} by {abs(d) * 100:.2f} percentage points.\n"
            f"Net income was {money(nc['value'])} [E5].\nThe figures do not give the reasons for these changes.\nAnswer: {final}")
    return record("earnings_interpretation", _later(f),
                  f"What do {f.name}'s FY{rc['fy']} annual results show about growth and profitability compared with FY{rp['fy']}? "
                  "State only what the figures show.",
                  [ev(1, f, rc), ev(2, f, rp), ev(3, f, oc), ev(4, f, op), ev(5, f, nc)], answer(final, "text", final), None, text,
                  [{"formula": "growth", "inputs": ["E1", "E2"], "expect": g, "format": "abs_pct"},
                   {"formula": "ratio", "inputs": ["E3", "E1"], "expect": m1, "format": "pct"},
                   {"formula": "ratio", "inputs": ["E4", "E2"], "expect": m0, "format": "pct"},
                   {"formula": "margin_change", "inputs": ["E3", "E1", "E4", "E2"], "expect": d, "format": "abs_pp"}])


FLAGS = ("negative free cash flow", "current ratio below 1.0", "net loss", "revenue decline")


def risk(f: Filing):
    o, x, ca, cl = f.pick("operating_cash_flow"), f.pick("capital_expenditure"), f.pick("current_assets"), f.pick("current_liabilities")
    ni, rc, rp = f.pick("net_income"), f.pick("revenue"), f.pick("revenue", True)
    if not _shown(o, x, ca, cl, ni, rc, rp) or x["value"] < 0:
        return None
    fcf, cr, g = o["value"] - x["value"], ca["value"] / cl["value"], (rc["value"] - rp["value"]) / abs(rp["value"])
    if not _shown({"value": fcf}):
        return None
    on = [name for name, hit in zip(FLAGS, (fcf < 0, cr < 1, ni["value"] < 0, g < 0)) if hit]
    final = "; ".join(on) or "none of the flags apply"
    text = (f"Free cash flow: operating cash flow {money(o['value'])} [E1] minus capital expenditure {money(x['value'])} [E2] is {money(fcf)}"
            f"{', negative' if fcf < 0 else ', not negative'}.\n"
            f"Current ratio: current assets {money(ca['value'])} [E3] over current liabilities {money(cl['value'])} [E4] is {cr:.2f}, "
            f"{'below' if cr < 1 else 'not below'} 1.0.\n"
            f"Net income: {money(ni['value'])} [E5]{', a net loss' if ni['value'] < 0 else ', not a loss'}.\n"
            f"Revenue: {money(rc['value'])} [E6] against {money(rp['value'])} [E7] the year before, {'down' if g < 0 else 'up'} {pct(abs(g))}.\n"
            f"Answer: {final}")
    return record("risk_identification", _later(f),
                  f"Using only the evidence, which of these flags apply to {f.name} for FY{rc['fy']}: " + ", ".join(FLAGS) + "?",
                  [ev(1, f, o), ev(2, f, x), ev(3, f, ca), ev(4, f, cl), ev(5, f, ni), ev(6, f, rc), ev(7, f, rp)], answer(final, "flags", final), None, text,
                  [{"formula": "difference", "inputs": ["E1", "E2"], "expect": fcf, "format": "money"},
                   {"formula": "ratio", "inputs": ["E3", "E4"], "expect": cr, "format": "ratio"},
                   {"formula": "growth", "inputs": ["E6", "E7"], "expect": g, "format": "abs_pct"},
                   {"check": "flags", "inputs": {"ocf": "E1", "capex": "E2", "ca": "E3", "cl": "E4", "ni": "E5", "rev": "E6", "rev_prior": "E7"},
                    "expect": on}])


def multi_turn(f: Filing):
    four = _four(f)
    if not four:
        return None
    rc, rp, oc, op = four
    g, m1, d = (rc["value"] - rp["value"]) / abs(rp["value"]), oc["value"] / rc["value"], oc["value"] / rc["value"] - op["value"] / rp["value"]
    text = (f"{f.name} reported revenue of {money(rc['value'])} for FY{rc['fy']} [E1] and {money(rp['value'])} for FY{rp['fy']} [E2].\n"
            f"Program: subtract(E1, E2), divide(#0, E2)\nAnswer: {pct(g)}")
    turns = [{"question": f"And what was the operating margin in FY{rc['fy']}?", "program": "divide(E3, E1)",
              "expected": answer(m1, "fraction", pct(m1)),
              "answer_text": f"Operating income was {money(oc['value'])} [E3] on revenue of {money(rc['value'])} [E1].\nProgram: divide(E3, E1)\nAnswer: {pct(m1)}"},
             {"question": f"How did that margin compare with FY{rp['fy']}, in percentage points?",
              "program": "divide(E3, E1), divide(E4, E2), subtract(#0, #1)", "expected": answer(d, "pp", pp(d)),
              "answer_text": (f"In FY{rp['fy']} operating income was {money(op['value'])} [E4] on revenue of {money(rp['value'])} [E2].\n"
                              f"Program: divide(E3, E1), divide(E4, E2), subtract(#0, #1)\nAnswer: {pp(d)}")}]
    return record("multi_turn", _later(f), f"By how much did {f.name}'s revenue grow from FY{rp['fy']} to FY{rc['fy']}?",
                  [ev(1, f, rc), ev(2, f, rp), ev(3, f, oc), ev(4, f, op)], answer(g, "fraction", pct(g)), "subtract(E1, E2), divide(#0, E2)", text,
                  [{"formula": "growth", "inputs": ["E1", "E2"], "expect": g, "format": "pct", "target": "answer"},
                   {"formula": "ratio", "inputs": ["E3", "E1"], "expect": m1, "format": "pct", "target": "turn:0"},
                   {"formula": "margin_change", "inputs": ["E3", "E1", "E4", "E2"], "expect": d, "format": "pp", "target": "turn:1"}], turns)


def explanation(f: Filing):
    four = _four(f)
    if not four:
        return None
    rc, rp, oc, op = four
    g, gi = (rc["value"] - rp["value"]) / abs(rp["value"]), (oc["value"] - op["value"]) / abs(op["value"])
    m1, m0 = oc["value"] / rc["value"], op["value"] / rp["value"]
    d = m1 - m0
    if abs(d) < 0.001:
        return None
    text = (f"Operating income {'grew' if gi >= 0 else 'fell'} {pct(abs(gi))} [E3, E4] while revenue {'grew' if g >= 0 else 'fell'} {pct(abs(g))} [E1, E2], "
            f"so the operating margin {'widened' if d >= 0 else 'narrowed'} by {abs(d) * 100:.2f} percentage points, from {pct(m0)} to {pct(m1)}.\n"
            "The figures show how the margin moved, not the business reasons behind it.\n"
            f"Program: divide(E3, E1), divide(E4, E2), subtract(#0, #1)\nAnswer: {pp(d)}")
    return record("explanation", _later(f),
                  f"Why did {f.name}'s operating margin change from FY{rp['fy']} to FY{rc['fy']}? Explain it in terms of its parts.",
                  [ev(1, f, rc), ev(2, f, rp), ev(3, f, oc), ev(4, f, op)], answer(d, "pp", pp(d)),
                  "divide(E3, E1), divide(E4, E2), subtract(#0, #1)", text,
                  [{"formula": "growth", "inputs": ["E3", "E4"], "expect": gi, "format": "abs_pct"},
                   {"formula": "growth", "inputs": ["E1", "E2"], "expect": g, "format": "abs_pct"},
                   {"formula": "margin_change", "inputs": ["E3", "E1", "E4", "E2"], "expect": d, "format": "pp", "target": "answer"}])


def missing(f: Filing, kind: str):
    """The question needs an input the evidence lacks: say which, and do not guess."""
    if kind == "gross":
        r, o = f.pick("revenue"), f.pick("operating_income")
        if not _shown(r, o) or f.has_any(COST_TAGS):
            return None
        text = (f"Insufficient information: the evidence gives revenue [E1] and operating income [E2] for FY{r['fy']}, but no gross profit "
                "or cost of revenue, so the gross margin cannot be calculated.")
        return record("missing_information", _later(f), f"What was {f.name}'s gross margin for FY{r['fy']}?", [ev(1, f, r), ev(2, f, o)],
                      abstain("gross profit and cost of revenue are not in the evidence"), None, text,
                      [{"check": "absent", "tags": list(COST_TAGS), "like": "E1"}])
    o = f.pick("operating_cash_flow")
    if not _shown(o) or f.has_any(tuple(TAGS["capital_expenditure"])):
        return None
    text = (f"Insufficient information: the evidence gives operating cash flow of {money(o['value'])} [E1] for FY{o['fy']} but no capital "
            "expenditure, so free cash flow cannot be calculated.")
    return record("missing_information", _later(f), f"What was {f.name}'s free cash flow (operating cash flow minus capital expenditure) for FY{o['fy']}?",
                  [ev(1, f, o)], abstain("capital expenditure is not in the evidence"), None, text,
                  [{"check": "absent", "tags": TAGS["capital_expenditure"], "like": "E1"}])


def forecast(f: Filing):
    c, p = f.pick("revenue"), f.pick("revenue", True)
    if not _shown(c, p):
        return None
    text = (f"Insufficient information: the evidence reports revenue of {money(c['value'])} for FY{c['fy']} [E1] and {money(p['value'])} for "
            f"FY{p['fy']} [E2]; it contains no FY{c['fy'] + 1} figure, and a forecast is not evidence.")
    return record("abstention", _later(f), f"What will {f.name}'s revenue be in FY{c['fy'] + 1}?", [ev(1, f, c), ev(2, f, p)],
                  abstain("a forecast: the next year's revenue is not in the evidence"), None, text, [])


def advice(f: Filing):
    c = f.pick("revenue")
    if not _shown(c):
        return None
    text = (f"This cannot be answered from the evidence: it asks for an investment recommendation, and the evidence only reports "
            f"FY{c['fy']} revenue of {money(c['value'])} [E1].")
    return record("abstention", _later(f), f"Should investors purchase {f.name} shares after its FY{c['fy']} results?", [ev(1, f, c)],
                  abstain("a recommendation is not an evidence-backed answer"), None, text, [])


def not_yet_filed(f0: Filing, f1: Filing):
    """Asked one month after last year's 10-K: this year's report did not exist yet."""
    c = f0.pick("revenue")
    when = f0.accepted + timedelta(days=30)
    if not _shown(c) or f1.cik != f0.cik or not (350 <= (f1.period - f0.period).days <= 380) or when >= f1.accepted:
        return None
    text = (f"Insufficient information: as of {when.date()}, the annual report for the fiscal year ended {f1.period} had not been filed; "
            f"the latest revenue in the evidence is {money(c['value'])} for FY{c['fy']} [E1].")
    return record("abstention", when, f"What was {f0.name}'s revenue for the fiscal year ended {f1.period}?", [ev(1, f0, c)],
                  abstain("the period asked about had not been reported at the as-of time"), None, text,
                  [{"check": "not_public", "cik": f1.cik, "accession": f1.accession}])


def conflicting(f: Filing):
    """Two revenue tags in one filing that no rule could settle (corrections v1: conflict)."""
    g = f.conflict()
    if not g:
        return None
    positive = sorted(((t, v) for t, v in g["tags"].items() if v > 0), key=lambda tv: -tv[1])
    if len(positive) < 2:
        return None
    (ta, va), (tb, vb) = positive[:2]
    if abs(va - vb) < 0.5 or min(va, vb) < MIN_SHOWN:
        return None
    fy = f.fy
    figs = [{"concept": "revenue", "tag": t, "start": g["start"], "end": g["end"], "value": v, "fy": fy} for t, v in ((ta, va), (tb, vb))]
    text = (f"Insufficient information: the filing reports two different revenue figures for FY{fy}, {money(va)} under {ta} [E1] and "
            f"{money(vb)} under {tb} [E2], and the evidence does not say which one is total revenue.")
    return record("abstention", _later(f), f"What was {f.name}'s total revenue for FY{fy}?", [ev(1, f, figs[0]), ev(2, f, figs[1])],
                  abstain("two revenue tags disagree and the evidence does not say which is the total"), None, text,
                  [{"check": "differ", "inputs": ["E1", "E2"]}])


# ---------------------------------------------------------------- verification: a second code path over the raw SEC files
class SecFiles:
    """Raw SEC bulk files: companyfacts.zip (every XBRL fact with its accession) and submissions.zip (acceptance times)."""

    def __init__(self, bulk: Path = BULK):
        self.facts_zip, self.subs_zip = zipfile.ZipFile(bulk / "companyfacts.zip"), zipfile.ZipFile(bulk / "submissions.zip")
        self._facts: dict[int, dict] = {}
        self._filings: dict[int, dict] = {}

    def facts(self, cik: int) -> dict:
        if cik not in self._facts:
            self._facts[cik] = json.loads(self.facts_zip.read(f"CIK{int(cik):010d}.json")).get("facts", {}).get("us-gaap", {})
        return self._facts[cik]

    def value(self, cik: int, tag: str, unit: str, accession: str, start: str | None, end: str) -> float | None:
        rows = ((self.facts(cik).get(tag) or {}).get("units") or {}).get(unit) or []
        found = {r["val"] for r in rows if r.get("accn") == accession and r.get("end") == end and r.get("start") == start}
        return float(found.pop()) if len(found) == 1 else None

    def reports(self, cik: int, tags, accession: str, end: str) -> bool:
        return any(r.get("accn") == accession and r.get("end") == end
                   for t in tags for rows in ((self.facts(cik).get(t) or {}).get("units") or {}).values() for r in rows)

    def filings(self, cik: int) -> dict[str, tuple[datetime, str]]:
        """accession -> (acceptance time, form), from the recent block and every older page."""
        if cik not in self._filings:
            index = {}

            def add(block):
                for a, t, form in zip(block["accessionNumber"], block["acceptanceDateTime"], block["form"]):
                    index[a] = (datetime.strptime(t[:19], "%Y-%m-%dT%H:%M:%S"), form)
            main = json.loads(self.subs_zip.read(f"CIK{int(cik):010d}.json"))
            add(main["filings"]["recent"])
            for page in main["filings"].get("files", []):
                add(json.loads(self.subs_zip.read(page["name"])))
            self._filings[cik] = index
        return self._filings[cik]


VERIFY_FORMULAS = {"growth": lambda a, b: (a - b) / abs(b), "ratio": lambda a, b: a / b, "difference": lambda a, b: a - b,
                   "sum": lambda a, b: a + b, "margin_change": lambda a, b, c, d: a / b - c / d}


def show(value: float, fmt: str) -> str:
    """The verifier's own formatting (not instruct.human): what the answer must print for this value."""
    if fmt == "pct":
        return f"{value * 100:.2f}%"
    if fmt == "abs_pct":
        return f"{abs(value) * 100:.2f}%"
    if fmt == "pp":
        return f"{value * 100:.2f} percentage points"
    if fmt == "abs_pp":
        return f"{abs(value) * 100:.2f} percentage points"
    if fmt == "ratio":
        return f"{value:.2f}"
    millions = round(abs(value) / 1e6, 3)                          # exact to the thousand, trailing zeros dropped
    whole, _, frac = f"{millions:.3f}".partition(".")
    frac = frac.rstrip("0")
    return f"{'-' if value < 0 else ''}${int(whole):,}{'.' + frac if frac else ''} million"


def _at(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)


def verify(rec: dict, sec: SecFiles) -> list[str]:
    """Every figure, time and answer of a real record, re-derived from the raw SEC files. [] means verified."""
    problems, raw = [], {}
    as_of = _at(rec["as_of"])
    texts = "\n".join([rec["answer_text"]] + [t["answer_text"] for t in rec.get("turns") or []])
    for e in rec["evidence"]:
        cik, acc, p = e["entity"]["cik"], e["source_id"].removeprefix("sec:"), e.get("period") or {}
        v = sec.value(cik, e["tag"], e["unit"], acc, p.get("start"), p["end"])
        if v is None:
            problems.append(f"{e['id']}: {e['tag']} for {p.get('start')}..{p['end']} is not in companyfacts exactly once for {acc}")
            continue
        if abs(v - e["value"]) > 0.5:
            problems.append(f"{e['id']}: companyfacts has {v}, the record has {e['value']}")
        raw[e["id"]] = v
        filed = sec.filings(cik).get(acc)
        if not filed:
            problems.append(f"{e['id']}: {acc} is not in submissions")
            continue
        accepted, form = filed
        if iso(accepted) != e["known_at"] or form != "10-K":
            problems.append(f"{e['id']}: submissions has {form} accepted {iso(accepted)}, the record {e['known_at']}")
        if accepted > as_of:
            problems.append(f"{e['id']}: accepted after as_of")
        amended = [a for a, (t, fm) in sec.filings(cik).items() if fm.startswith("10-K/A") and accepted < t <= as_of]
        if amended:
            problems.append(f"{e['id']}: amendment {amended[0]} was public by as_of")
    for step in rec["validation"].get("recompute") or []:
        if "formula" in step:
            args = [raw.get(i) for i in step["inputs"]]
            if None in args:
                continue                                           # already reported above
            got = VERIFY_FORMULAS[step["formula"]](*args)
            if abs(got - step["expect"]) > 1e-9 * max(1.0, abs(got)):
                problems.append(f"{step['formula']}{tuple(step['inputs'])}: raw files give {got}, the record {step['expect']}")
            if show(got, step["format"]) not in texts:
                problems.append(f"{step['formula']}{tuple(step['inputs'])}: the answer does not print {show(got, step['format'])!r}")
            target = step.get("target")
            if target == "answer" and abs(got - rec["expected"]["answer"]) > 1e-9 * max(1.0, abs(got)):
                problems.append("the expected answer differs from the raw recomputation")
            elif target and target.startswith("turn:"):
                turn = rec["turns"][int(target.split(":")[1])]
                if abs(got - turn["expected"]["answer"]) > 1e-9 * max(1.0, abs(got)):
                    problems.append(f"{target}: the expected answer differs from the raw recomputation")
        elif step["check"] == "absent":
            e = next(x for x in rec["evidence"] if x["id"] == step["like"])
            if sec.reports(e["entity"]["cik"], step["tags"], e["source_id"].removeprefix("sec:"), e["period"]["end"]):
                problems.append(f"the filing does report one of {step['tags']}: the information is not missing")
        elif step["check"] == "not_public":
            filed = sec.filings(step["cik"]).get(step["accession"])
            if not filed or filed[0] <= as_of:
                problems.append(f"{step['accession']} was public by as_of")
        elif step["check"] == "differ":
            a, b = (raw.get(i) for i in step["inputs"])
            if a is None or b is None or abs(a - b) < 0.5:
                problems.append("the two figures do not differ")
        elif step["check"] == "flags":
            r = {k: raw.get(i) for k, i in step["inputs"].items()}
            if None not in r.values():
                hits = (r["ocf"] - r["capex"] < 0, r["ca"] / r["cl"] < 1, r["ni"] < 0, r["rev"] < r["rev_prior"])
                if [n for n, h in zip(FLAGS, hits) if h] != step["expect"]:
                    problems.append("the flags differ from the raw recomputation")
    return problems


# ---------------------------------------------------------------- the build
PLAN = [("revenue_growth", 12, lambda f: revenue_growth(f)),
        ("margin", 6, lambda f: margin(f, "operating_income")), ("margin", 3, lambda f: margin(f, "net_income")),
        ("margin", 3, lambda f: margin(f, "gross_profit")),
        ("cash_flow", 10, lambda f: cash_flow(f)),
        ("debt", 5, lambda f: debt(f, "leverage")), ("debt", 5, lambda f: debt(f, "liquidity")),
        ("calculation", 3, lambda f: calculation(f, "payout")), ("calculation", 3, lambda f: calculation(f, "research")),
        ("calculation", 2, lambda f: calculation(f, "returns")),
        ("statement_comparison", 4, lambda f: compare_years(f)),
        ("earnings_interpretation", 6, lambda f: interpretation(f)), ("risk_identification", 6, lambda f: risk(f)),
        ("multi_turn", 8, lambda f: multi_turn(f)), ("explanation", 6, lambda f: explanation(f)),
        ("missing_information", 2, lambda f: missing(f, "gross")), ("missing_information", 2, lambda f: missing(f, "capex")),
        ("abstention", 1, lambda f: forecast(f)), ("abstention", 1, lambda f: advice(f)), ("abstention", 1, lambda f: conflicting(f))]
PER_COMPANY = 2                  # no company appears in more than two records


def build(filings: list[Filing] | None = None, sec: SecFiles | None = None, out: Path | None = OUT) -> dict:
    filings = filings if filings is not None else load(last="2022-12-31")
    sec = sec or SecFiles()
    ranked = sorted(filings, key=lambda f: _rank(f.cik, f.accession))
    used: dict[int, int] = {}
    records, rejected = [], {}

    def accept(rec: dict, ciks: list[int]) -> bool:
        problems = verify(rec, sec)
        if not problems:
            rec["validation"].update(status="verified", verified_against="raw SEC companyfacts.zip and submissions.zip, a separate code path",
                                     checks=["every figure found by tag, unit, period and accession", "acceptance time matches submissions",
                                             "no 10-K/A public by as_of", "answer recomputed from the raw figures"])
            problems = instruct.validate(rec)
        if problems:
            key = f"{rec['task']}: {problems[0].split(':')[0][:60]}"
            rejected[key] = rejected.get(key, 0) + 1
            return False
        for c in ciks:
            used[c] = used.get(c, 0) + 1
        records.append(rec)
        return True

    def free(*fs) -> bool:
        return all(used.get(f.cik, 0) < PER_COMPANY for f in fs)

    for task, n, make in PLAN:
        got = 0
        for f in ranked:
            if got == n:
                break
            rec = make(f) if free(f) else None
            got += bool(rec) and accept(rec, [f.cik])
    got = 0                                                            # two companies in one industry and fiscal year
    for i, a in enumerate(ranked):
        for b in ranked[i + 1:]:
            if got < 4 and free(a, b) and a.cik != b.cik and a.fy == b.fy and a.sic and b.sic and a.sic // 100 == b.sic // 100:
                rec = compare_companies(a, b)
                if rec and accept(rec, [a.cik, b.cik]):
                    got += 1
                    break
    by_company: dict[int, list[Filing]] = {}
    for f in filings:
        by_company.setdefault(f.cik, []).append(f)
    for f0 in ranked:                                                  # asked before the next report existed
        later = [f1 for f1 in by_company[f0.cik] if 350 <= (f1.period - f0.period).days <= 380]
        rec = not_yet_filed(f0, later[0]) if later and free(f0) else None
        if rec and accept(rec, [f0.cik]):
            break
    for k, name in enumerate(BRIEFINGS):                               # synthetic, labelled as such
        rec = briefing.briefing_record(briefing.fixture(name), record_id=f"qi-briefing-{name}")
        if not instruct.validate(rec):
            records.append(rec)
    order = list(MIX)
    records.sort(key=lambda r: (order.index(r["task"]), r["as_of"]))
    for k, rec in enumerate(records, 1):
        rec["id"] = f"qi-pilot-{k:04d}"
    counts = {t: sum(r["task"] == t for r in records) for t in MIX}
    receipt = {"dataset": "instruct", "version": "pilot_v1", "schema": instruct.SCHEMA, "built_at": iso(datetime.now(timezone.utc)),
               "records": len(records), "synthetic": sum(r["synthetic"] for r in records), "by_task": counts, "planned": MIX,
               "short_of_plan": {t: MIX[t] - counts[t] for t in MIX if counts[t] < MIX[t]},
               "companies": len({e["entity"]["cik"] for r in records if not r["synthetic"] for e in r["evidence"]}),
               "filings": len({e["source_id"] for r in records if not r["synthetic"] for e in r["evidence"]}),
               "fiscal_years": sorted({e["period"]["fiscal_year"] for r in records if not r["synthetic"] for e in r["evidence"]}),
               "selection": {"salt": SALT, "eligible_filings": len(filings), "eligible_companies": len({f.cik for f in filings}),
                             "per_company_cap": PER_COMPANY,
                             "rule": "pretraining train-bucket companies, every ticker in a QA training bucket, no bench company; "
                                     "10-K fiscal years ending 2016-06-01 to 2022-12-31; candidates in sha256(salt:cik:accession) order"},
               "verification": {"method": "verify(): raw companyfacts.zip + submissions.zip, own arithmetic and formatting; then instruct.validate()",
                                "rejected_candidates": dict(sorted(rejected.items(), key=lambda kv: -kv[1]))},
               "licences": {"real": "SEC EDGAR filings (sources.json: sec_edgar, approved)", "synthetic": "fixtures written for this project"},
               "llm_generated": 0}
    if out:
        out.mkdir(parents=True, exist_ok=True)
        with (out / "pilot.jsonl").open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"receipt": receipt, "records": records}


# ---------------------------------------------------------------- reuse: the Phase 3 SFT records in the new format
def convert(splits_: tuple = ("train", "dev"), tuned_every: int = 40, out: Path | None = DATASETS / "instruct" / "sft_converted_v1") -> dict:
    """
    Convert every SFT v1 record (the test split stays sealed and is never opened) and measure what survives.
    The grounding rules were adjusted while looking at every 40th train record (the 'tuning' sample); the
    false-rejection rate on the other records is the held-out figure.
    """
    from research.llm_lab.eval import grounding
    stats = {}
    for split in splits_:
        path = DATASETS / "sft" / "v1" / f"{split}.jsonl"
        rows, kept, reports = [], [], []
        for i, line in enumerate(path.open(encoding="utf-8")):
            r = json.loads(line)
            rec = instruct.from_sft(r, split=split, built_at="2026-12-20T00:00:00Z")
            rep = grounding.check(rec["answer_text"], rec["evidence"], as_of=rec["as_of"], question=rec["question"])
            reports.append((r["dataset"], rep))
            problems = instruct.validate(rec)
            reproduced = "program reproduces the answer" in rec["validation"]["checks"]
            has_program = any(c.startswith("program") for c in rec["validation"]["checks"])
            rows.append({"dataset": r["dataset"], "tuning": split == "train" and i % tuned_every == 0, "reject": rep.decision == "reject",
                         "valid": not problems, "program": has_program, "reproduced": reproduced,
                         "why": rep.violations[0]["type"] if rep.violations else None})
            if not problems:
                kept.append(rec)
        def rate(sel):
            n = len(sel)
            return {"records": n, "rejected": sum(x["reject"] for x in sel), "rejection_rate": round(sum(x["reject"] for x in sel) / n, 4) if n else None}   # all rejections; which are false needs the classification
        by = {d: rate([x for x in rows if x["dataset"] == d]) for d in ("finqa", "convfinqa", "tatqa")}
        reasons = {}
        for x in rows:
            if x["why"]:
                reasons[x["why"]] = reasons.get(x["why"], 0) + 1
        stats[split] = {"records": len(rows), "valid": len(kept), "all": rate(rows), "by_dataset": by,
                        "tuning_sample": rate([x for x in rows if x["tuning"]]), "outside_tuning_sample": rate([x for x in rows if not x["tuning"]]),
                        "programs": sum(x["program"] for x in rows), "programs_reproduce_answer": sum(x["reproduced"] for x in rows),
                        "rejection_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
                        # measured on the human-written references as converted, not on a model (none is trained yet)
                        "grounding_rates": {"all": grounding.hallucination_rates([rep for _, rep in reports]),
                                            **{d: grounding.hallucination_rates([rep for k, rep in reports if k == d])
                                               for d in ("finqa", "convfinqa", "tatqa")}}}
        if out:
            out.mkdir(parents=True, exist_ok=True)
            with (out / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
                for rec in kept:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    if out:
        (out / "RECEIPT.json").write_text(json.dumps({"dataset": "instruct", "version": "sft_converted_v1", "source": "sft v1 (train, dev; test sealed)",
                                                      "built_at": iso(datetime.now(timezone.utc)),
                                                      "note": "a record is kept only if instruct.validate() passes, grounding included",
                                                      "grounding_rates": "answer_rate: share of references with at least one grounding "
                                                                         "violation; claim_rate: share of figures with no support (unsupported, "
                                                                         "misattributed or sign error). Measured on the human-written references "
                                                                         "as converted, not on a model output",
                                                      "rules": "grounding as of this build. The first, held-out pass and the classification of its 108 "
                                                               "rejections are kept in artifacts/eval/phase_3_7/convert/; the rules were fixed after "
                                                               "reading them, so these figures are no longer held out",
                                                      "stats": stats}, indent=2) + "\n", encoding="utf-8")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build and verify the 100-record instruction pilot, or convert the SFT records (research only).")
    ap.add_argument("--convert", action="store_true", help="convert SFT v1 train and dev to quantmind-instruct/1 and measure")
    args = ap.parse_args(argv)
    if args.convert:
        print(json.dumps(convert(), indent=2))
        return 0
    result = build()
    print(json.dumps(result["receipt"], indent=2))
    return 0 if result["receipt"]["records"] == 100 else 1


if __name__ == "__main__":
    raise SystemExit(main())
