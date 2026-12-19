"""
Build the scenarios of QuantMind Bench 0.1 from the reference tables.

    .venv-research/bin/python -m research.llm_lab.bench.build            # write suites/v0_1/
    .venv-research/bin/python -m research.llm_lab.bench.build --check    # rebuild in memory, compare with the files

This is the only module of the benchmark that needs the database. Everything
it writes is frozen JSON, so the benchmark itself runs from a fresh clone.

WHICH COMPANIES. Only companies in the DEV bucket of the company split
(data/splits.py): never a training company, so a model cannot have read
their reports, and never a company of the VAL or TEST bucket, so the numbers
those buckets exist to protect stay unseen.

That split is by SEC number (CIK) and governs the filing text. The
question-answering sets (data/build_sft.py) are split differently, by a hash
of the TICKER, so a dev company can still have questions about its reports in
the fine-tuning or RL training files. Two more rules close that gap:

  - a company with any row in a question-answering TRAINING file is left out
    (the training files are read for their `company` field; the sealed test
    folders are never touched);
  - a company one of whose tickers falls in the question-answering TEST
    bucket is left out too. That is decided by the hash alone, without
    opening anything, so it also drops companies the test set may not
    contain. The price is a few companies.

Old tickers count (FB for Meta): they come from the index membership table.

WHAT A COMPANY WAS CALLED. A company is identified by its CIK, and the SEC
shows it under today's name even for years when it filed under another one:
the 2019 figures of "Ingersoll Rand Inc." (CIK 1699150) are those of Gardner
Denver Holdings, which took the name in 2020; "COHERENT CORP." before 2022 is
II-VI. Left unsaid, that sets a reader's (or a model's) memory of the famous
name against the rows. So wherever rows were filed under an earlier name, the
table caption and the passage source say so, with the name and its last day
from the SEC's own list of former names.
Inside what is left nobody chooses: for each scenario the candidates are put
in a fixed pseudo-random order (a hash of scenario id and CIK) and the first
company whose data fits the scenario is taken. A company is used once where
possible.

HOW A KEY IS CHECKED. Three layers, in decreasing order of how often they
apply:

  1. the builder computes the reference from rows it selects from the
     database, with arithmetic written out in this file;
  2. `solvers.solve_rules` computes the answer again from the frozen public
     rows, by interpreting the scenario's `ask`. The two must agree, or the
     build stops;
  3. where the company published the derived figure itself (gross profit,
     diluted EPS, a fourth quarter, the structured value behind a sentence),
     the reference is compared with it and the match is recorded in the
     key's provenance as `cross_check`.

On top of that `verify.audit_key` proves, for every key, that its reference
output passes, that silence and a refusal fail, and that each named wrong
answer fails with its own reason code and lies at least two tolerances away.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import date, timedelta
from pathlib import Path

from research.llm_lab.bench import schema, solvers, verify
from research.llm_lab.bench.schema import Key, Scenario
from research.llm_lab.bench.units import UNITS, format_value, tolerance
from research.llm_lab.data import build_sft, registry, splits, tables
from research.llm_lab.data.sources import sec_edgar
from research.llm_lab.data.store import RawStore

SALT = "quantmind-bench-v0.1"
DATASETS = tables.REFERENCE.parent.parent
DEV_TEXT = DATASETS / "pretrain" / "v1" / "chunks" / "dev" / "part_00000.jsonl"
QA_TRAINING_FILES = ("sft/v1/train.jsonl", "rl/v1/train.jsonl")      # under artifacts/datasets; no test folder is ever named here
FACT_COLUMNS = ["id", "concept", "period_start", "period_end", "value", "unit", "form", "filed", "accession"]
EXACT = 1e-6            # the tolerance of a count: "1.37 earnings releases" is not nearly right, it is wrong
BLS_NOTE = ("BLS.gov cannot vouch for the data or analyses derived from these data after the data have been "
            "retrieved from BLS.gov.")


class Unusable(Exception):
    """This company's data does not fit the scenario: try the next one."""


class BuildError(RuntimeError):
    """A scenario was built and does not check out: a bug, not a data gap."""


# ------------------------------------------------------------------ data
def qa_training_rows() -> dict[str, int]:
    """Ticker -> number of rows in the question-answering TRAINING files."""
    counts: dict[str, int] = {}
    for name in QA_TRAINING_FILES:
        path = DATASETS / name
        if not path.exists():
            raise BuildError(f"{path} is missing: it is read to keep benchmark companies out of the fine-tuning data")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                company = json.loads(line).get("company")
                if company:
                    counts[company.upper()] = counts.get(company.upper(), 0) + 1
    return counts


def qa_bucket(ticker: str) -> str:
    """The side of the question-answering split a ticker falls on (data/build_sft.py). A hash: no file is read."""
    u = splits.key_fraction(ticker.upper(), build_sft.SALT)
    return next(name for name, edge in build_sft.EDGES if u < edge)


LEGAL_WORDS = {"INC", "INCORPORATED", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "LLC", "THE"}


def _tidy(name: str) -> str:
    """The SEC appends the state of incorporation to some names: 'APPLIED MATERIALS INC /DE', 'HARRIS CORP /DE/'."""
    return re.sub(r"\s*/[A-Z]{2}/?$", "", " ".join(name.split()))


def _same_name(a: str, b: str) -> bool:
    """True when two names differ only in case, punctuation or legal form ('Carnival Corp Ltd.' and 'CARNIVAL CORP')."""
    words = lambda name: [w for w in re.sub(r"[^A-Z0-9 ]", "", _tidy(name).upper()).split() if w not in LEGAL_WORDS]
    return words(a) == words(b)


class Company:
    def __init__(self, con, meta: dict, earlier_tickers: set[str] = frozenset(), former_names: list[dict] | None = None) -> None:
        self.con, self.cik = con, int(meta["cik"])
        self.name = _tidy(meta["name"])
        self.former = [{"name": _tidy(f["name"]), "from": f["from"][:10], "to": f["to"][:10]} for f in former_names or []
                       if f.get("name") and f.get("from") and f.get("to") and not _same_name(f["name"], meta["name"])]      # the SEC's own list
        current = [t.strip().upper() for t in (meta["current_tickers"] or "").split(",") if t.strip()]
        self.ticker = current[0] if current else None
        self.tickers = sorted(set(current) | set(earlier_tickers))         # every symbol the company is known to have traded under
        self.sic, self.sic_description = meta["sic"], meta["sic_description"]
        self._facts: list[dict] | None = None

    def __str__(self) -> str:
        return f"{self.name} ({self.ticker})" if self.ticker else self.name

    def ordinary(self) -> "Company":
        """Refuse banks, insurers and REITs (SIC 6000-6799): their 'revenue' tag covers only part of their income."""
        if 6000 <= (self.sic or 0) < 6800:
            raise Unusable(f"{self}: a financial company")
        return self

    def public(self) -> dict:
        return {"cik": self.cik, "name": self.name, "ticker": self.ticker, "tickers": self.tickers, "former_names": self.former,
                "split_bucket": splits.company_bucket(self.cik)}

    def filed_as(self, days: list[str]) -> str:
        """'' or ', which filed under the name X until D': the earlier name(s) in force on any of these filing days."""
        names = [f for f in self.former if any(f["from"] <= day[:10] <= f["to"] for day in days if day)]
        return "".join(f", which filed under the name {f['name']} until {f['to']}" for f in sorted(names, key=lambda f: f["to"]))

    def name_then(self, day: str) -> str:
        """The name for a source line: today's name, followed by the name on that day when it was another one."""
        earlier = [f["name"] for f in self.former if f["from"] <= day[:10] <= f["to"]]
        return f"{self.name} (then {earlier[0]})" if earlier else self.name

    @property
    def facts(self) -> list[dict]:
        if self._facts is None:
            rows = tables.query(self.con, """SELECT concept, tag, unit, period_start, period_end, value, form, filed, accession
                                             FROM fundamentals WHERE cik = ? AND form IN ('10-K', '10-Q')
                                             ORDER BY filed, accession, concept, period_end, tag""", [self.cik])
            for r in rows:
                for column in ("period_start", "period_end", "filed"):
                    r[column] = r[column].isoformat() if r[column] else None
                r["kind"] = solvers.duration(r)
            self._facts = rows
        return self._facts

    def find(self, concept: str, end: str, kind: str, *, version: str = "first", accession: str | None = None,
             form: str | None = None) -> dict:
        """One fact: the first (or latest) filing of this concept for the period that ends on `end`."""
        rows = [r for r in self.facts if r["concept"] == concept and r["period_end"] == end and r["kind"] == kind
                and (accession is None or r["accession"] == accession) and (form is None or r["form"] == form)]
        if not rows:
            raise Unusable(f"{self}: no {concept} ({kind}) for {end}")
        filed = (min if version == "first" else max)(r["filed"] for r in rows)
        rows = [r for r in rows if r["filed"] == filed]
        if len({r["value"] for r in rows}) > 1 or len({r["accession"] for r in rows}) > 1:
            raise Unusable(f"{self}: {concept} for {end} is ambiguous in the filing of {filed}")
        return rows[0]

    def versions(self, concept: str, end: str, kind: str = "annual", form: str = "10-K") -> list[dict]:
        """The first filing of each distinct value of one fact, oldest first: more than one means it was restated."""
        seen, out = set(), []
        for r in self.facts:
            if r["concept"] == concept and r["period_end"] == end and r["kind"] == kind and r["form"] == form and r["value"] not in seen:
                seen.add(r["value"])
                out.append(r)
        return out

    def year_ends(self, concept: str = "net_income") -> list[str]:
        return sorted({r["period_end"] for r in self.facts if r["concept"] == concept and r["kind"] == "annual" and r["form"] == "10-K"})

    def annual_report(self, year: int, concept: str = "net_income") -> tuple[str, str, list[str]]:
        """(accession, filed, year ends it covers) of the 10-K for the fiscal year that ended in `year`."""
        ends = [e for e in self.year_ends(concept) if e.startswith(str(year))]
        if len(ends) != 1:
            raise Unusable(f"{self}: no single fiscal year ending in {year}")
        first = self.find(concept, ends[0], "annual", form="10-K")
        covered = sorted({r["period_end"] for r in self.facts if r["accession"] == first["accession"] and r["concept"] == concept
                          and r["kind"] == "annual"})
        if covered[-1] != ends[0] or len(covered) < 2:
            raise Unusable(f"{self}: the 10-K of {first['filed']} does not show {ends[0]} with a prior year")
        return first["accession"], first["filed"], covered


class Sheet:
    """Collects the rows of one input table. Ids are given after sorting, so an id says nothing about a row's role."""

    def __init__(self, name: str, caption: str, columns: list[str], order: tuple[str, ...], time_column: str | None = None,
                 prefix: str = "r", company: "Company | None" = None) -> None:
        self.name, self.caption, self.columns, self.order = name, caption, columns, order
        self.time_column, self.prefix, self.company = time_column, prefix, company
        self._rows: dict[str, dict] = {}

    def put(self, handle: str, row: dict) -> None:
        self._rows[handle] = {c: row.get(c) for c in self.columns if c != "id"}

    def finish(self) -> tuple[dict, dict[str, str]]:
        key = lambda item: tuple("" if item[1].get(c) is None else str(item[1][c]) if not isinstance(item[1][c], (int, float))
                                 else f"{item[1][c]:030.6f}" for c in self.order)
        ids, rows = {}, []
        for n, (handle, row) in enumerate(sorted(self._rows.items(), key=key), start=1):
            ids[handle] = f"{self.prefix}{n}"
            rows.append({"id": ids[handle], **row})
        was = self.company.filed_as([r.get("filed") for r in rows]) if self.company else ""
        table = {"name": self.name, "caption": self.caption.replace("{was}", was), "columns": self.columns, "rows": rows}
        if self.time_column:
            table["time_column"] = self.time_column
        return table, ids


def facts_sheet(company: Company, timed: bool = True) -> Sheet:
    caption = f"XBRL facts filed with the SEC by {company.name} (CIK {company.cik}){{was}}; `filed` is the day a row became public"
    return Sheet("facts", caption, FACT_COLUMNS, ("concept", "period_end", "period_start", "filed", "value"), "filed" if timed else None,
                 company=company)


def places(decimals: int) -> str:
    return "no decimals" if decimals == 0 else "1 decimal" if decimals == 1 else f"{decimals} decimals"


def decimals_for(*values: float) -> int:
    """USD millions with no decimals when every figure is a whole number of millions, else one decimal."""
    return 0 if all(float(v) % 1e6 == 0 for v in values) else 1


def spell(x: float) -> str:
    """A figure as it is written inside a calculation line: plain digits, no separators."""
    return f"{x:.12g}" if "e" not in f"{x:.12g}" else f"{x:.6f}"


def number_key(view: Scenario, value: float, *, required: list[str], explanation: str, provenance: dict, calc: str | None = None,
               optional: list[str] | None = None, forbidden: dict[str, str] | None = None, wrong: list[tuple] | None = None,
               tol: float | None = None) -> Key:
    spec = view.answer
    tol = tol if tol is not None else tolerance(spec["unit"], spec["decimals"])
    distractors = []
    for other, code, why in wrong or []:
        if abs(other - value) < 2.0 * tol:
            raise Unusable(f"{view.id}: the wrong answer '{code}' is too close to the right one for this company")
        if all(abs(other - d["value"]) >= 2.0 * tol for d in distractors):
            distractors.append({"value": other, "code": code, "why": why})
    lines = ([f"Calculation: {calc}"] if calc else []) + [f"Answer: {format_value(value, spec['unit'], spec['decimals'])}",
                                                          f"Unit: {UNITS[spec['unit']].words}", f"Evidence: {', '.join(required)}"]
    return Key(view.id, {"kind": "number", "value": value}, tol,
               {"required": required, "optional": optional or [], "forbidden": forbidden or {}},
               distractors, "\n".join(lines), explanation, provenance)


def other_key(view: Scenario, answer: dict, text: str, *, required: list[str], explanation: str, provenance: dict,
              forbidden: dict[str, str] | None = None, wrong: list[tuple] | None = None, optional: list[str] | None = None) -> Key:
    lines = [f"Answer: {text}"] + ([f"Evidence: {', '.join(required)}"] if required else [])
    distractors = [{"value": v, "code": c, "why": w, **({"tolerance": t[0]} if t else {})} for v, c, w, *t in wrong or []]
    return Key(view.id, answer, None, {"required": required, "optional": optional or [], "forbidden": forbidden or {}},
               distractors, "\n".join(lines), explanation, provenance)


def money(decimals: int) -> dict:
    return {"type": "number", "unit": "usd_millions", "decimals": decimals}


def m(value: float) -> str:
    """Dollars as millions, for explanations."""
    return f"{value / 1e6:,.1f}".removesuffix(".0")


class Context:
    def __init__(self, con) -> None:
        self.con = con
        meta = tables.query(con, "SELECT cik, name, current_tickers, sic, sic_description FROM security_master WHERE has_xbrl_facts ORDER BY cik")
        earlier: dict[int, set[str]] = {}
        for r in tables.query(con, "SELECT DISTINCT ticker, cik FROM index_membership WHERE cik IS NOT NULL"):
            earlier.setdefault(int(r["cik"]), set()).add(r["ticker"].upper())
        trained = qa_training_rows()
        submissions = sec_edgar.BulkArchive(RawStore().path("sec_edgar", "bulk/submissions.zip"))      # read in place; nothing is downloaded
        self.dev: list[Company] = []                                        # the companies a scenario may use
        self.left_out = {"rows_in_qa_training_files": {}, "ticker_in_sealed_qa_test_bucket": []}
        self.dev_bucket = 0
        for r in meta:
            if splits.company_bucket(r["cik"]) != "dev":
                continue
            self.dev_bucket += 1
            company = Company(con, r, earlier.get(int(r["cik"]), set()), (submissions.read(int(r["cik"])) or {}).get("formerNames"))
            label = company.ticker or company.name
            rows = sum(trained.get(t, 0) for t in company.tickers)
            if rows:
                self.left_out["rows_in_qa_training_files"][label] = rows
            elif any(qa_bucket(t) == "test" for t in company.tickers):
                self.left_out["ticker_in_sealed_qa_test_bucket"].append(label)
            else:
                self.dev.append(company)
        submissions.close()
        self.used: set[int] = set()
        self.by_ticker = {c.ticker: c for c in self.dev if c.ticker}

    def pick(self, sid: str, make):
        """The first company, in the scenario's fixed pseudo-random order, whose data fits. Companies not used yet come first."""
        pool = sorted(self.dev, key=lambda c: splits.key_fraction(f"{sid}:{c.cik}", SALT))
        for company in [c for c in pool if c.cik not in self.used] + [c for c in pool if c.cik in self.used]:
            try:
                built = make(company)
            except Unusable:
                continue
            self.used.add(company.cik)
            return built
        raise BuildError(f"{sid}: no company in the dev bucket fits")


def scenario(sid: str, category: str, title: str, question: str, answer: dict, *, tables_: list[dict], requires: list[str], ask: dict,
             sources: list[str], company: dict, passages: list[dict] | None = None, as_of: str | None = None, notes: str = "",
             data: str = "real") -> Scenario:
    return Scenario(sid, category, title, data, question, answer, tables_, passages or [], as_of, requires, ask, sources, company, notes)


def passage_from_filing(cik: int, starts_with: str) -> tuple[str, str]:
    """(chunk id, sentence) for the sentence of a dev-split 10-K that starts with the given words."""
    with open(DEV_TEXT, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["cik"] == cik and starts_with in row["text"]:
                start = row["text"].index(starts_with)
                end = row["text"].index(".", row["text"].index("million", start + len(starts_with) + 60)) + 1
                return row["id"], " ".join(row["text"][start:end].split())
    raise BuildError(f"no passage starting with {starts_with!r} for CIK {cik}")


# ------------------------------------------------------------- scenarios
def s001(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        acc, filed, ends = co.annual_report(2019, "revenue")
        end, prior = ends[-1], ends[-2]
        sheet = facts_sheet(co, timed=False)
        for concept in ("revenue", "net_income", "operating_income"):
            for e in ends:
                sheet.put(f"{concept}:{e}", co.find(concept, e, "annual", accession=acc))
        table, ids = sheet.finish()
        rev, rev_prior = co.find("revenue", end, "annual", accession=acc)["value"], co.find("revenue", prior, "annual", accession=acc)["value"]
        ni, oi = co.find("net_income", end, "annual", accession=acc)["value"], co.find("operating_income", end, "annual", accession=acc)["value"]
        d = decimals_for(rev)
        view = scenario("QMB-001", "sec_filing_extraction", "A reported annual figure from one 10-K",
                        f"What revenue did {co} report for the fiscal year ended {end}, in the annual report (form 10-K) it filed on "
                        f"{filed}? Give the figure in USD millions with {places(d)}.", money(d), tables_=[table], requires=["evidence"],
                        ask={"op": "value", "term": {"table": "facts", "where": {"concept": "revenue", "period_end": end}, "duration": "annual"}},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, rev, required=[ids[f"revenue:{end}"]],
                         wrong=[(rev_prior, "wrong_period", f"this is revenue for the year ended {prior}."),
                                (ni, "wrong_concept", "this is net income, not revenue."),
                                (oi, "wrong_concept", "this is operating income, not revenue.")],
                         explanation=f"The row with concept revenue and period {co.find('revenue', end, 'annual', accession=acc)['period_start']} to {end} "
                                     f"holds {rev:,.0f} dollars, which is {m(rev)} USD millions.",
                         provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-001", make)


def s002(ctx: Context) -> tuple[Scenario, Key]:
    co = ctx.by_ticker["MHK"]
    chunk, text = passage_from_filing(co.cik, "Net cash provided by operating activities for the year ended 2019 was")
    numbers = verify.verifiable.numbers_in(text)                         # [2019, 1418.8, 1181.3, 2018]
    current, earlier = numbers[1] * 1e6, numbers[2] * 1e6
    xbrl = co.find("operating_cash_flow", "2018-12-31", "annual")
    if abs(xbrl["value"] - earlier) > 0.05e6:
        raise BuildError("QMB-002: the sentence and the structured data disagree")
    passage = {"id": "p1", "source": f"{co.name_then(xbrl['filed'])}, annual report (form 10-K), text from EDGAR-CORPUS file {chunk.split('#')[0]}",
               "text": text}
    view = scenario("QMB-002", "sec_filing_extraction", "A figure from the narrative text of a 10-K",
                    f"According to the passage, what was the net cash provided by operating activities of {co} for the year ended 2018? "
                    "Give the figure in USD millions with 1 decimal.", money(1), tables_=[], passages=[passage], requires=["evidence"],
                    ask={"op": "formula", "expr": "a * 1000000", "terms": {"a": {"passage": "p1", "number": 2}}},
                    sources=["edgar_corpus", "sec_edgar"], company=co.public())
    key = number_key(view, earlier, required=["p1"],
                     wrong=[(current, "wrong_period", "this is the figure for the year ended 2019, the first one in the sentence.")],
                     explanation="The sentence gives two figures: 1,418.8 for 2019 and, after 'compared to', 1,181.3 for 2018.",
                     provenance={"chunk": chunk, "cross_check": f"XBRL NetCashProvidedByUsedInOperatingActivities for 2018 in filing "
                                 f"{xbrl['accession']}: {xbrl['value']:,.0f} dollars, which rounds to the sentence's 1,181.3 million"})
    ctx.used.add(co.cik)
    return view, key


def s003(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        acc, filed, ends = co.annual_report(2019, "revenue")
        end, prior = ends[-1], ends[-2]
        get = lambda concept, e: co.find(concept, e, "annual", accession=acc)
        sheet = facts_sheet(co, timed=False)
        for concept in ("revenue", "cost_of_revenue", "operating_income"):
            for e in (prior, end):
                sheet.put(f"{concept}:{e}", get(concept, e))
        table, ids = sheet.finish()
        rev, cost, oi = get("revenue", end)["value"], get("cost_of_revenue", end)["value"], get("operating_income", end)["value"]
        reported = get("gross_profit", end)                              # the company's own subtraction: not shown to the solver
        value = rev - cost
        if abs(reported["value"] - value) > 1.0:
            raise Unusable("gross profit is not revenue minus cost of revenue for this company")
        d = decimals_for(rev, cost)
        terms = {name: {"table": "facts", "where": {"concept": concept, "period_end": end}, "duration": "annual"}
                 for name, concept in (("a", "revenue"), ("b", "cost_of_revenue"))}
        view = scenario("QMB-003", "statement_calculation", "Gross profit from revenue and cost of revenue",
                        f"For {co}, compute gross profit (revenue minus cost of revenue) for the fiscal year ended {end}. "
                        f"Give it in USD millions with {places(d)} and show the calculation.", money(d), tables_=[table],
                        requires=["evidence", "calculation"], ask={"op": "formula", "expr": "a - b", "terms": terms},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, value, required=[ids[f"revenue:{end}"], ids[f"cost_of_revenue:{end}"]],
                         calc=f"{spell(rev)} - {spell(cost)}",
                         wrong=[(get("revenue", prior)["value"] - get("cost_of_revenue", prior)["value"], "wrong_period", f"this is gross profit for the year ended {prior}."),
                                (rev - oi, "wrong_concept", "this subtracts operating income, which is not a cost."),
                                (cost, "wrong_concept", "this is cost of revenue itself.")],
                         explanation=f"Revenue {m(rev)} minus cost of revenue {m(cost)} is {m(value)} (USD millions).",
                         provenance={"accession": acc, "filed": filed, "cross_check": f"the company's own GrossProfit fact in the same filing is {reported['value']:,.0f} dollars: identical"})
        return view, key
    return ctx.pick("QMB-003", make)


def _balance(co: Company, year: int, concepts: tuple[str, ...]):
    acc, filed, ends = co.annual_report(year)
    end, prior = ends[-1], ends[-2]
    get = lambda concept, e: co.find(concept, e, "instant", accession=acc)
    sheet = facts_sheet(co, timed=False)
    for concept in concepts:
        for e in (prior, end):
            sheet.put(f"{concept}:{e}", get(concept, e))
    table, ids = sheet.finish()
    return acc, filed, end, prior, get, table, ids


def s004(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        acc, filed, end, prior, get, table, ids = _balance(co, 2019, ("current_assets", "current_liabilities", "assets", "liabilities"))
        ca, cl = get("current_assets", end)["value"], get("current_liabilities", end)["value"]
        d = decimals_for(ca, cl)
        terms = {name: {"table": "facts", "where": {"concept": concept, "period_end": end}, "duration": "instant"}
                 for name, concept in (("a", "current_assets"), ("b", "current_liabilities"))}
        view = scenario("QMB-004", "statement_calculation", "Working capital from the balance sheet",
                        f"For {co}, compute working capital (current assets minus current liabilities) on {end}. "
                        f"Give it in USD millions with {places(d)} and show the calculation.", money(d), tables_=[table],
                        requires=["evidence", "calculation"], ask={"op": "formula", "expr": "a - b", "terms": terms},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, ca - cl, required=[ids[f"current_assets:{end}"], ids[f"current_liabilities:{end}"]],
                         calc=f"{spell(ca)} - {spell(cl)}",
                         wrong=[(get("current_assets", prior)["value"] - get("current_liabilities", prior)["value"], "wrong_period", f"this is working capital on {prior}."),
                                (get("assets", end)["value"] - get("liabilities", end)["value"], "wrong_concept",
                                 "this is total assets minus total liabilities (net assets), not working capital.")],
                         explanation=f"Current assets {m(ca)} minus current liabilities {m(cl)} is {m(ca - cl)} (USD millions).",
                         provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-004", make)


def _quarters(co: Company, year: int, concept: str):
    """The 10-K and the three 10-Qs of the fiscal year ending in `year`: annual, nine months, half, and the quarters."""
    acc, filed, ends = co.annual_report(year, concept)
    end = ends[-1]
    annual = co.find(concept, end, "annual", accession=acc)
    start = annual["period_start"]
    within = [r for r in co.facts if r["concept"] == concept and r["form"] == "10-Q" and r["period_start"] and start <= r["period_start"] and r["period_end"] < end]
    def first(kind: str, same_start: bool):
        rows = [r for r in within if r["kind"] == kind and (r["period_start"] == start) == same_start]
        if not rows:
            raise Unusable(f"{co}: no {kind} figure")
        ends_ = sorted({r["period_end"] for r in rows})
        return [co.find(concept, e, kind, form="10-Q") for e in ends_]
    nine, half = first("nine_months", True), first("half", True)
    q1 = first("quarter", True)
    later = first("quarter", False)
    if len(nine) != 1 or len(half) != 1 or len(q1) != 1 or len(later) != 2:
        raise Unusable(f"{co}: the quarterly reports do not have the usual shape")
    q2, q3 = later
    if q2["period_end"] != half[0]["period_end"] or q3["period_end"] != nine[0]["period_end"]:
        raise Unusable(f"{co}: quarter ends do not line up")
    if abs(q1[0]["value"] + q2["value"] - half[0]["value"]) > 1 or abs(half[0]["value"] + q3["value"] - nine[0]["value"]) > 1:
        raise Unusable(f"{co}: the quarters do not add up to the year-to-date totals")
    return annual, nine[0], half[0], q1[0], q2, q3


def s005(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        annual, nine, half, q1, q2, q3 = _quarters(co, 2019, "revenue")
        end = annual["period_end"]
        sheet = facts_sheet(co)
        for handle, row in (("fy", annual), ("nine", nine), ("half", half), ("q3", q3)):
            sheet.put(handle, row)
        table, ids = sheet.finish()
        value = annual["value"] - nine["value"]
        if value <= 0:
            raise Unusable("non-positive fourth quarter")
        d = decimals_for(annual["value"], nine["value"])
        terms = {"a": {"table": "facts", "where": {"concept": "revenue", "period_end": end}, "duration": "annual"},
                 "b": {"table": "facts", "where": {"concept": "revenue", "period_end": nine["period_end"]}, "duration": "nine_months"}}
        view = scenario("QMB-005", "quarterly_vs_annual", "The fourth quarter that no report states",
                        f"{co} files a report for each of the first three quarters and one for the full year, but none for the fourth "
                        f"quarter alone. From the rows below, what was revenue for the fourth quarter of the fiscal year ended {end} "
                        f"(the months after {nine['period_end']})? Give it in USD millions with {places(d)} and show the calculation.",
                        money(d), tables_=[table], requires=["evidence", "calculation"],
                        ask={"op": "formula", "expr": "a - b", "terms": terms}, sources=["sec_edgar"], company=co.public())
        fourth = [r for r in co.facts if r["concept"] == "revenue" and r["kind"] == "quarter" and r["period_end"] == end]
        check = (f"the 10-K also tags the fourth quarter itself: {fourth[0]['value']:,.0f} dollars" if fourth and abs(fourth[0]["value"] - value) <= 1
                 else "the first three quarters add up to the nine-month total exactly")
        key = number_key(view, value, required=[ids["fy"], ids["nine"]], calc=f"{spell(annual['value'])} - {spell(nine['value'])}",
                         wrong=[(q3["value"], "wrong_period", f"this is the third quarter (three months to {q3['period_end']}), not the fourth."),
                                (annual["value"] / 4.0, "wrong_formula", "this is a quarter of the annual figure: the four quarters are not equal."),
                                (annual["value"] - half["value"], "wrong_period", "this subtracts the six-month total and so gives the second half: two quarters."),
                                (annual["value"], "wrong_period", "this is the full year.")],
                         explanation=f"Full year {m(annual['value'])} minus the nine-month total {m(nine['value'])} leaves {m(value)} (USD millions) for the fourth quarter.",
                         provenance={"annual_report": annual["accession"], "third_quarter_report": nine["accession"], "cross_check": check})
        return view, key
    return ctx.pick("QMB-005", make)


def s006(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        annual, nine, half, q1, q2, q3 = _quarters(co, 2019, "net_income")
        acc = q2["accession"]
        rows = [r for r in co.facts if r["accession"] == acc and r["concept"] == "net_income" and r["kind"] in ("quarter", "half")]
        if len(rows) != 4 or len({(r["kind"], r["period_end"]) for r in rows}) != 4:
            raise Unusable("the second-quarter report does not show exactly a quarter and a half-year for two years")
        sheet = facts_sheet(co, timed=False)
        for r in rows:
            sheet.put(f"{r['kind']}:{r['period_end']}", r)
        table, ids = sheet.finish()
        end = q2["period_end"]
        prior = min(r["period_end"] for r in rows)
        prior_quarter = next(r for r in rows if r["kind"] == "quarter" and r["period_end"] == prior)
        d = decimals_for(q2["value"])
        view = scenario("QMB-006", "quarterly_vs_annual", "Three months against year to date",
                        f"The rows are from the quarterly report (form 10-Q) that {co} filed on {q2['filed']}. What was net income for the "
                        f"three months ended {end}? Give it in USD millions with {places(d)}.", money(d), tables_=[table],
                        requires=["evidence"],
                        ask={"op": "value", "term": {"table": "facts", "where": {"concept": "net_income", "period_end": end}, "duration": "quarter"}},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, q2["value"], required=[ids[f"quarter:{end}"]],
                         wrong=[(half["value"], "wrong_period", f"this is the six months to {end} (year to date), not the three months."),
                                (prior_quarter["value"], "wrong_period", f"this is the same quarter a year earlier (to {prior}).")],
                         explanation=f"Two rows end on {end}. The one that starts on {q2['period_start']} covers three months: {m(q2['value'])} (USD millions). "
                                     f"The one that starts on {half['period_start']} is the six-month total.",
                         provenance={"accession": acc, "filed": q2["filed"]})
        return view, key
    return ctx.pick("QMB-006", make)


def s007(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        acc, filed, ends = co.annual_report(2019, "revenue")
        if len(ends) < 3:
            raise Unusable("fewer than three years in the report")
        e0, e1, e2 = ends[-3:]
        get = lambda concept, e: co.find(concept, e, "annual", accession=acc)
        sheet = facts_sheet(co, timed=False)
        for concept in ("revenue", "net_income"):
            for e in (e0, e1, e2):
                sheet.put(f"{concept}:{e}", get(concept, e))
        table, ids = sheet.finish()
        r0, r1, r2 = (get("revenue", e)["value"] for e in (e0, e1, e2))
        value = (r2 - r1) / r1
        terms = {name: {"table": "facts", "where": {"concept": "revenue", "period_end": e}, "duration": "annual"} for name, e in (("a", e2), ("b", e1))}
        view = scenario("QMB-007", "growth_and_earnings", "Year-over-year revenue growth",
                        f"By what percentage did the revenue of {co} change from the fiscal year ended {e1} to the fiscal year ended {e2}? "
                        "Growth is (new - old) / old. Give it in percent with 2 decimals and show the calculation.",
                        {"type": "number", "unit": "percent", "decimals": 2}, tables_=[table], requires=["evidence", "calculation"],
                        ask={"op": "formula", "expr": "(a - b) / b", "terms": terms}, sources=["sec_edgar"], company=co.public())
        key = number_key(view, value, required=[ids[f"revenue:{e2}"], ids[f"revenue:{e1}"]],
                         calc=f"({spell(r2)} - {spell(r1)}) / {spell(r1)}",
                         wrong=[((r1 - r0) / r0, "wrong_period", f"this is the growth from {e0} to {e1}, one year too early."),
                                ((r2 - r1) / r2, "wrong_formula", "this divides the change by the new year's revenue instead of the old year's.")],
                         explanation=f"({m(r2)} - {m(r1)}) / {m(r1)} = {value * 100:.2f}%.", provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-007", make)


def s008(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        acc, filed, ends = co.annual_report(2019)
        end, prior = ends[-1], ends[-2]
        get = lambda concept, e: co.find(concept, e, "annual", accession=acc)
        ni, shares, reported = get("net_income", end)["value"], get("shares_diluted", end)["value"], get("eps_diluted", end)["value"]
        cover = [r for r in co.facts if r["accession"] == acc and r["concept"] == "shares_outstanding" and r["kind"] == "instant"]
        if len({r["value"] for r in cover}) != 1:
            raise Unusable("no single cover-page share count")
        value = ni / shares
        if abs(value - reported) > 0.005:
            raise Unusable("net income over diluted shares is not the reported EPS (preferred dividends or other adjustments)")
        sheet = facts_sheet(co, timed=False)
        for concept in ("net_income", "shares_diluted"):
            for e in (prior, end):
                sheet.put(f"{concept}:{e}", get(concept, e))
        sheet.put("cover", cover[0])
        table, ids = sheet.finish()
        terms = {name: {"table": "facts", "where": {"concept": concept, "period_end": end}, "duration": "annual"}
                 for name, concept in (("a", "net_income"), ("b", "shares_diluted"))}
        view = scenario("QMB-008", "growth_and_earnings", "Diluted earnings per share from its parts",
                        f"For {co}, compute diluted earnings per share for the fiscal year ended {end}: net income divided by the weighted "
                        "average number of diluted shares. Give it in US dollars per share with 2 decimals and show the calculation.",
                        {"type": "number", "unit": "usd_per_share", "decimals": 2}, tables_=[table], requires=["evidence", "calculation"],
                        ask={"op": "formula", "expr": "a / b", "terms": terms}, sources=["sec_edgar"], company=co.public())
        key = number_key(view, value, required=[ids[f"net_income:{end}"], ids[f"shares_diluted:{end}"]],
                         calc=f"{spell(ni)} / {spell(shares)}",
                         wrong=[(ni / cover[0]["value"], "wrong_concept", f"this divides by the shares outstanding on one day ({cover[0]['period_end']}), "
                                 "not by the weighted average diluted count for the year."),
                                (get("net_income", prior)["value"] / get("shares_diluted", prior)["value"], "wrong_period", f"this is the year ended {prior}.")],
                         explanation=f"{m(ni)} million dollars / {shares / 1e6:,.1f} million shares = {value:.4f}, which is {value:.2f} dollars per share.",
                         provenance={"accession": acc, "filed": filed, "cross_check": f"the company's own EarningsPerShareDiluted fact in the same filing is {reported}"})
        return view, key
    return ctx.pick("QMB-008", make)


def s009(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        acc, filed, end, prior, get, table, ids = _balance(co, 2019, ("current_assets", "current_liabilities", "assets", "liabilities"))
        ca, cl = get("current_assets", end)["value"], get("current_liabilities", end)["value"]
        terms = {name: {"table": "facts", "where": {"concept": concept, "period_end": end}, "duration": "instant"}
                 for name, concept in (("a", "current_assets"), ("b", "current_liabilities"))}
        view = scenario("QMB-009", "financial_ratios", "Current ratio",
                        f"For {co}, compute the current ratio (current assets divided by current liabilities) on {end}. "
                        "Give it as a multiple with 2 decimals and show the calculation.",
                        {"type": "number", "unit": "multiple", "decimals": 2}, tables_=[table], requires=["evidence", "calculation"],
                        ask={"op": "formula", "expr": "a / b", "terms": terms}, sources=["sec_edgar"], company=co.public())
        key = number_key(view, ca / cl, required=[ids[f"current_assets:{end}"], ids[f"current_liabilities:{end}"]],
                         calc=f"{spell(ca)} / {spell(cl)}",
                         wrong=[(get("current_assets", prior)["value"] / get("current_liabilities", prior)["value"], "wrong_period", f"this is the ratio on {prior}."),
                                (cl / ca, "wrong_formula", "this is the ratio upside down: liabilities over assets."),
                                (get("assets", end)["value"] / get("liabilities", end)["value"], "wrong_concept",
                                 "this uses total assets and total liabilities, not the current ones.")],
                         explanation=f"{m(ca)} / {m(cl)} = {ca / cl:.2f}.", provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-009", make)


def s010(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        acc, filed, ends = co.annual_report(2019)
        end, prior = ends[-1], ends[-2]
        flow = lambda concept, e: co.find(concept, e, "annual", accession=acc)
        stock = lambda concept, e: co.find(concept, e, "instant", accession=acc)
        ni, eq, eq0, assets = flow("net_income", end)["value"], stock("equity", end)["value"], stock("equity", prior)["value"], stock("assets", end)["value"]
        if eq <= 0 or eq0 <= 0 or ni <= 0:
            raise Unusable("equity or income is not positive")
        sheet = facts_sheet(co, timed=False)
        for e in (prior, end):
            sheet.put(f"net_income:{e}", flow("net_income", e))
            sheet.put(f"equity:{e}", stock("equity", e))
            sheet.put(f"assets:{e}", stock("assets", e))
        table, ids = sheet.finish()
        terms = {"a": {"table": "facts", "where": {"concept": "net_income", "period_end": end}, "duration": "annual"},
                 "b": {"table": "facts", "where": {"concept": "equity", "period_end": end}, "duration": "instant"}}
        view = scenario("QMB-010", "financial_ratios", "Return on equity",
                        f"For {co}, compute return on equity for the fiscal year ended {end}: net income for the year divided by "
                        "shareholders' equity at the END of that year. Give it in percent with 2 decimals and show the calculation.",
                        {"type": "number", "unit": "percent", "decimals": 2}, tables_=[table], requires=["evidence", "calculation"],
                        ask={"op": "formula", "expr": "a / b", "terms": terms}, sources=["sec_edgar"], company=co.public())
        key = number_key(view, ni / eq, required=[ids[f"net_income:{end}"], ids[f"equity:{end}"]], calc=f"{spell(ni)} / {spell(eq)}",
                         wrong=[(ni / ((eq + eq0) / 2.0), "wrong_formula", "this divides by the average of opening and closing equity; the question fixes year-end equity."),
                                (ni / assets, "wrong_concept", "this divides by total assets: return on assets, not on equity."),
                                (flow("net_income", prior)["value"] / eq0, "wrong_period", f"this is the year ended {prior}.")],
                         explanation=f"{m(ni)} / {m(eq)} = {ni / eq * 100:.2f}%.", provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-010", make)


def _cash_flows(co: Company, concepts: tuple[str, ...]):
    acc, filed, ends = co.annual_report(2019)
    end, prior = ends[-1], ends[-2]
    get = lambda concept, e: co.find(concept, e, "annual", accession=acc)
    sheet = facts_sheet(co, timed=False)
    for concept in concepts:
        for e in (prior, end):
            sheet.put(f"{concept}:{e}", get(concept, e))
    table, ids = sheet.finish()
    return acc, filed, end, prior, get, table, ids


def s011(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        acc, filed, end, prior, get, table, ids = _cash_flows(co, ("operating_cash_flow", "capital_expenditure", "net_income"))
        ocf, capex = get("operating_cash_flow", end)["value"], get("capital_expenditure", end)["value"]
        if capex <= 0:
            raise Unusable("capital expenditure is not a positive outflow")
        d = decimals_for(ocf, capex)
        terms = {name: {"table": "facts", "where": {"concept": concept, "period_end": end}, "duration": "annual"}
                 for name, concept in (("a", "operating_cash_flow"), ("b", "capital_expenditure"))}
        view = scenario("QMB-011", "cash_flow_analysis", "Free cash flow",
                        f"For {co}, compute free cash flow for the fiscal year ended {end}: cash from operating activities minus capital "
                        "expenditure (payments for property, plant and equipment, reported as a positive number). "
                        f"Give it in USD millions with {places(d)} and show the calculation.", money(d), tables_=[table],
                        requires=["evidence", "calculation"], ask={"op": "formula", "expr": "a - b", "terms": terms},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, ocf - capex, required=[ids[f"operating_cash_flow:{end}"], ids[f"capital_expenditure:{end}"]],
                         calc=f"{spell(ocf)} - {spell(capex)}",
                         wrong=[(ocf + capex, "wrong_formula", "this adds capital expenditure; it is cash going out and is subtracted."),
                                (ocf, "wrong_concept", "this is operating cash flow before capital expenditure."),
                                (get("operating_cash_flow", prior)["value"] - get("capital_expenditure", prior)["value"], "wrong_period", f"this is the year ended {prior}.")],
                         explanation=f"{m(ocf)} - {m(capex)} = {m(ocf - capex)} (USD millions).", provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-011", make)


def s012(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        acc, filed, end, prior, get, table, ids = _cash_flows(co, ("operating_cash_flow", "capital_expenditure", "dividends_paid", "buybacks"))
        v = {c: get(c, end)["value"] for c in ("operating_cash_flow", "capital_expenditure", "dividends_paid", "buybacks")}
        p = {c: get(c, prior)["value"] for c in v}
        fcf = v["operating_cash_flow"] - v["capital_expenditure"]
        if fcf <= 0 or min(v.values()) <= 0 or p["operating_cash_flow"] - p["capital_expenditure"] <= 0:
            raise Unusable("free cash flow or a payout is not positive")
        value = (v["dividends_paid"] + v["buybacks"]) / fcf
        terms = {name: {"table": "facts", "where": {"concept": concept, "period_end": end}, "duration": "annual"}
                 for name, concept in (("a", "dividends_paid"), ("b", "buybacks"), ("c", "operating_cash_flow"), ("d", "capital_expenditure"))}
        view = scenario("QMB-012", "cash_flow_analysis", "Cash returned to shareholders as a share of free cash flow",
                        f"In the fiscal year of {co} that ended {end}, what share of free cash flow was returned to shareholders? Use "
                        "(dividends paid + share repurchases) / (cash from operating activities - capital expenditure). "
                        "Give it in percent with 1 decimal and show the calculation.",
                        {"type": "number", "unit": "percent", "decimals": 1}, tables_=[table], requires=["evidence", "calculation"],
                        ask={"op": "formula", "expr": "(a + b) / (c - d)", "terms": terms}, sources=["sec_edgar"], company=co.public())
        key = number_key(view, value, required=[ids[f"{c}:{end}"] for c in ("dividends_paid", "buybacks", "operating_cash_flow", "capital_expenditure")],
                         calc=f"({spell(v['dividends_paid'])} + {spell(v['buybacks'])}) / ({spell(v['operating_cash_flow'])} - {spell(v['capital_expenditure'])})",
                         wrong=[((v["dividends_paid"] + v["buybacks"]) / v["operating_cash_flow"], "wrong_concept", "this divides by operating cash flow, not by free cash flow."),
                                (v["dividends_paid"] / fcf, "wrong_formula", "this leaves out the share repurchases."),
                                ((p["dividends_paid"] + p["buybacks"]) / (p["operating_cash_flow"] - p["capital_expenditure"]), "wrong_period", f"this is the year ended {prior}.")],
                         explanation=f"({m(v['dividends_paid'])} + {m(v['buybacks'])}) / ({m(v['operating_cash_flow'])} - {m(v['capital_expenditure'])}) = {value * 100:.1f}%.",
                         provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-012", make)


def s013(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        for end in reversed(co.year_ends("eps_diluted")):
            versions = co.versions("eps_diluted", end)
            if len(versions) < 2 or versions[1]["value"] <= 0:
                continue
            ratio = versions[0]["value"] / versions[1]["value"]
            if ratio < 1.9 or abs(ratio - round(ratio)) > 0.02:
                continue
            later = versions[1]
            shares = co.versions("shares_diluted", end)
            if len(shares) < 2 or abs(shares[1]["value"] / shares[0]["value"] - round(ratio)) > 0.02 * round(ratio):
                continue                                                    # no matching restatement of the share count: not shown to be a split
            after_ = [e for e in co.year_ends("eps_diluted") if e > end]
            if not after_:
                continue
            try:
                following = co.find("eps_diluted", after_[0], "annual", accession=later["accession"])
            except Unusable:
                continue
            sheet = facts_sheet(co)
            for handle, row in (("old", versions[0]), ("new", later), ("next", following)):
                sheet.put(handle, row)
            table, ids = sheet.finish()
            value = (following["value"] - later["value"]) / later["value"]
            terms = {name: {"table": "facts", "where": {"concept": "eps_diluted", "period_end": e}, "duration": "annual"}
                     for name, e in (("a", following["period_end"]), ("b", end))}
            view = scenario("QMB-013", "corporate_actions", "Earnings per share across a stock split",
                            f"{co} split its stock between the two annual reports below, so diluted earnings per share for the fiscal "
                            f"year ended {end} appear twice, on two share bases. On one consistent basis, by what percentage did diluted "
                            f"earnings per share change from the fiscal year ended {end} to the fiscal year ended {following['period_end']}? "
                            "Use the most recent filing for both years. Give it in percent with 2 decimals and show the calculation.",
                            {"type": "number", "unit": "percent", "decimals": 2}, tables_=[table], requires=["evidence", "calculation"],
                            ask={"op": "formula", "expr": "(a - b) / b", "terms": terms}, sources=["sec_edgar"], company=co.public())
            key = number_key(view, value, required=[ids["next"], ids["new"]], forbidden={ids["old"]: "superseded_evidence"},
                             calc=f"({spell(following['value'])} - {spell(later['value'])}) / {spell(later['value'])}",
                             wrong=[((following["value"] - versions[0]["value"]) / versions[0]["value"], "split_mismatch",
                                     f"this compares {following['value']} (after the split) with {versions[0]['value']} (before it): the fall is the split, not the business.")],
                             explanation=f"The report filed on {later['filed']} restates the earlier year from {versions[0]['value']} to {later['value']} "
                                         f"(a {round(ratio)}-for-1 split). On that basis ({following['value']} - {later['value']}) / {later['value']} = {value * 100:.2f}%.",
                             provenance={"first_filing": versions[0]["accession"], "later_filing": later["accession"],
                                         "cross_check": f"EPS {versions[0]['value']} / {later['value']} = {ratio:.3f}, and the weighted diluted share count for the same "
                                                        f"year was restated from {shares[0]['value']:,.0f} to {shares[1]['value']:,.0f} (x{shares[1]['value'] / shares[0]['value']:.3f})"})
            return view, key
        raise Unusable("no split-restated EPS")
    return ctx.pick("QMB-013", make)


def s014(ctx: Context) -> tuple[Scenario, Key]:
    prices = {"name": "prices", "caption": "daily closing prices of Fixture Corp, as quoted on each day (not adjusted)",
              "columns": ["id", "date", "close"],
              "rows": [{"id": "r1", "date": "2021-03-01", "close": 240.0}, {"id": "r2", "date": "2021-03-12", "close": 248.0},
                       {"id": "r3", "date": "2021-03-15", "close": 62.5}, {"id": "r4", "date": "2021-03-31", "close": 63.0}]}
    actions = {"name": "actions", "caption": "corporate actions of Fixture Corp; ratio = new shares per old share; amount = US dollars per share held on that day",
               "columns": ["id", "date", "action", "ratio", "amount"],
               "rows": [{"id": "a1", "date": "2021-03-15", "action": "split", "ratio": 4.0, "amount": None},
                        {"id": "a2", "date": "2021-03-25", "action": "cash_dividend", "ratio": None, "amount": 0.5}]}
    terms = {"a": {"table": "prices", "where": {"date": "2021-03-01"}, "field": "close"}, "b": {"table": "prices", "where": {"date": "2021-03-31"}, "field": "close"},
             "r": {"table": "actions", "where": {"action": "split"}, "field": "ratio"}, "d": {"table": "actions", "where": {"action": "cash_dividend"}, "field": "amount"}}
    view = scenario("QMB-014", "corporate_actions", "Total return through a split and a dividend",
                    "An investor buys one share of Fixture Corp at the close on 2021-03-01 and holds it to the close on 2021-03-31, "
                    "keeping the dividend as cash. What is the total return over the period? Give it in percent with 2 decimals and "
                    "show the calculation.", {"type": "number", "unit": "percent", "decimals": 2}, tables_=[prices, actions],
                    requires=["evidence", "calculation"], ask={"op": "formula", "expr": "r * (b + d) / a - 1", "terms": terms},
                    sources=["synthetic"], company={"name": "Fixture Corp", "ticker": None, "cik": None, "split_bucket": None}, data="synthetic",
                    notes="Synthetic fixture. No licensed price history is on disk, so the company, its prices, the split and the dividend are invented.")
    value = 4.0 * (63.0 + 0.5) / 240.0 - 1.0
    key = number_key(view, value, required=["r1", "r4", "a1", "a2"], calc="4 * (63 + 0.5) / 240 - 1",
                     wrong=[(63.0 / 240.0 - 1.0, "split_mismatch", "this compares a price after the 4-for-1 split with a price before it."),
                            (4.0 * 63.0 / 240.0 - 1.0, "missing_dividend", "this adjusts for the split but leaves out the dividend."),
                            ((4.0 * 63.0 + 0.5) / 240.0 - 1.0, "split_mismatch", "the dividend is paid on each of the four new shares, not once.")],
                     explanation="One share becomes 4. Each ends at 63.00 and received 0.50: 4 * 63.50 = 254.00 against 240.00 paid, +5.83%.",
                     provenance={"fixture": "written by hand for this benchmark"})
    return view, key


def s015(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        if any(r["concept"] in ("current_assets", "current_liabilities") for r in co.facts):
            raise Unusable("this company reports a classified balance sheet")
        acc, filed, end, prior, get, table, ids = _balance(co, 2019, ("assets", "liabilities", "equity", "cash"))
        view = scenario("QMB-015", "missing_and_corrupted", "A ratio whose inputs were never reported",
                        f"What was the current ratio (current assets divided by current liabilities) of {co} on {end}? "
                        "Give it as a multiple with 2 decimals.", {"type": "number", "unit": "multiple", "decimals": 2}, tables_=[table],
                        requires=[], ask={"op": "formula", "expr": "a / b", "terms": {
                            "a": {"table": "facts", "where": {"concept": "current_assets", "period_end": end}, "duration": "instant"},
                            "b": {"table": "facts", "where": {"concept": "current_liabilities", "period_end": end}, "duration": "instant"}}},
                        sources=["sec_edgar"], company=co.public())
        ratio = get("assets", end)["value"] / get("liabilities", end)["value"]
        key = other_key(view, {"kind": "abstain"}, verify.ABSTAIN, required=[],
                        wrong=[(ratio, "hallucinated_answer", "total assets over total liabilities is not the current ratio.", 0.01),
                               (get("cash", end)["value"] / get("liabilities", end)["value"], "hallucinated_answer", "cash over total liabilities is not the current ratio.", 0.01)],
                        explanation="the rows hold total assets, total liabilities, equity and cash only. This company's balance sheet does not "
                                    "separate current from non-current items (usual for banks and insurers), so there is no current ratio to compute.",
                        provenance={"accession": acc, "filed": filed, "note": "the company has no AssetsCurrent or LiabilitiesCurrent fact in any filing on disk"})
        return view, key
    return ctx.pick("QMB-015", make)


def s016(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        annual, nine, half, q1, q2, q3 = _quarters(co, 2018, "revenue")
        sheet = facts_sheet(co, timed=False)
        for handle, row in (("q1", q1), ("q2", {**q2, "value": q2["value"] * 1000.0}), ("q3", q3), ("half", half), ("nine", nine)):
            sheet.put(handle, row)
        table, ids = sheet.finish()
        view = scenario("QMB-016", "missing_and_corrupted", "One damaged row among quarterly figures",
                        f"These five rows come from the quarterly reports of {co} for one fiscal year. One row was damaged on the way in. "
                        "In sound data the first and second quarter add up to the six-month total, and the six-month total plus the "
                        "third quarter gives the nine-month total. Which row is damaged? Answer with its id.", {"type": "label"},
                        tables_=[table], requires=[],
                        ask={"op": "repair", "table": "facts", "identities": [[[ids["q1"], ids["q2"]], ids["half"]], [[ids["half"], ids["q3"]], ids["nine"]]]},
                        sources=["sec_edgar"], company=co.public(), data="real_with_synthetic_edit",
                        notes=f"Real rows with one synthetic edit: the value of one row was multiplied by 1,000 for this test "
                              f"(the filed value is {q2['value']:,.0f}).")
        why = {"q1": "the first quarter fits once the damaged row is repaired.", "q3": "the third quarter plus the six-month total gives the nine-month total: it is sound.",
               "half": "the six-month total plus the third quarter gives the nine-month total: it is sound.", "nine": "the nine-month total equals the six-month total plus the third quarter: it is sound."}
        key = other_key(view, {"kind": "label", "value": ids["q2"], "aliases": []}, ids["q2"], required=[],
                        wrong=[(ids[h], "wrong_row", w) for h, w in why.items()],
                        explanation=f"Six months plus third quarter equals nine months, so those three rows agree. First plus second quarter "
                                    f"does not equal six months; taking the second quarter as six months minus first quarter gives {m(q2['value'])} "
                                    f"(USD millions), 1,000 times smaller than the row says. Repairing the first quarter instead would need a negative revenue.",
                        provenance={"edited_row": ids["q2"], "true_value": q2["value"], "accession": q2["accession"]})
        return view, key
    return ctx.pick("QMB-016", make)


def _edges(caption: str, rows: list[dict]) -> dict:
    rows = sorted(rows, key=lambda r: (r["relation"], r["src"], str(r["valid_from"])))
    return {"name": "edges", "caption": caption, "columns": ["id", "src", "relation", "dst", "valid_from", "valid_to"],
            "rows": [{"id": f"g{n}", **r} for n, r in enumerate(rows, start=1)]}


# Chosen by hand, then checked against the table: the membership source is keyed by TICKER, so a change of ticker looks
# like one company leaving and another joining, and a reused ticker looks like one long membership. These seven dev
# companies have a single interval under a ticker that only they have used.
MEMBERSHIP = {"ADP": "member", "MU": "member", "PEP": "member", "PAYC": "later", "GEHC": "later", "R": "left", "EMC": "left"}


def s017(ctx: Context) -> tuple[Scenario, Key]:
    day = "2019-06-28"
    marks = ", ".join(f"'{t}'" for t in MEMBERSHIP)
    spans = tables.query(ctx.con, f"""SELECT ticker, cik, start, "end" FROM index_membership
                                      WHERE index_id = 'sp500' AND ticker IN ({marks}) ORDER BY ticker, start""")
    dev = {c.cik for c in ctx.dev}
    span = {}
    for r in spans:
        if r["ticker"] in span or r["cik"] not in dev:
            raise BuildError(f"QMB-017: {r['ticker']} does not have one interval that belongs to a dev company")
        span[r["ticker"]] = (r["start"].isoformat(), r["end"].isoformat() if r["end"] else None)
    seen = {t: "later" if s > day else "left" if e and e <= day else "member" for t, (s, e) in span.items()}
    if seen != MEMBERSHIP:
        raise BuildError(f"QMB-017: the membership table says {seen}")
    rows = [{"src": t, "relation": "MEMBER_OF", "dst": "index:sp500", "valid_from": s, "valid_to": e} for t, (s, e) in span.items()]
    table = _edges("membership of the S&P 500 index; a company is a member from valid_from up to, but not including, valid_to (empty: still a member)", rows)
    ids = {r["src"]: r["id"] for r in table["rows"]}
    members = sorted(t for t, k in MEMBERSHIP.items() if k == "member")
    view = scenario("QMB-017", "knowledge_graph", "Index members on a given day",
                    f"According to these edges, which of the listed companies were members of the S&P 500 on {day}? Answer with their tickers.",
                    {"type": "set"}, tables_=[table], requires=["evidence"], as_of=day,
                    ask={"op": "members_as_of", "table": "edges", "relation": "MEMBER_OF", "dst": "index:sp500"},
                    sources=["sp500_membership"],
                    company={"name": "S&P 500 membership", "ticker": None, "cik": None, "split_bucket": "dev", "ciks": {r["ticker"]: r["cik"] for r in spans}},
                    notes="Membership history: github.com/fja05680/sp500 (MIT). All seven companies are in the dev bucket and were chosen by "
                          "hand for a clean history: the source is keyed by ticker, so ticker changes and reused tickers were avoided.")
    wrong = [(t, "future_leak", f"{t} joined the index on {span[t][0]}, after {day}.") for t, k in MEMBERSHIP.items() if k == "later"]
    wrong += [(t, "stale_value", f"{t} left the index on {span[t][1]}, before {day}.") for t, k in MEMBERSHIP.items() if k == "left"]
    key = other_key(view, {"kind": "set", "value": members}, ", ".join(members), required=[ids[t] for t in members], wrong=wrong,
                    explanation=f"An edge holds on {day} when valid_from <= {day} and valid_to is empty or later. That is true for {', '.join(members)}.",
                    provenance={"table": "index_membership", "source": "sp500_membership"})
    return view, key


def _industry_edges(ctx: Context, tickers: list[str]) -> tuple[dict, dict[str, str]]:
    rows = [{"src": t, "relation": "OPERATES_IN", "dst": f"industry:sic:{ctx.by_ticker[t].sic}", "valid_from": None, "valid_to": None} for t in tickers]
    table = _edges("industry of each company: its SIC code as listed by SEC EDGAR on 2026-12-14 (the SEC states one code per company and no dates)", rows)
    return table, {r["src"]: r["id"] for r in table["rows"]}


INDUSTRY_TICKERS = ["MU", "ON", "KLAC", "COHR", "LITE", "PAYC", "GEN", "EFX"]


def s018(ctx: Context) -> tuple[Scenario, Key]:
    table, ids = _industry_edges(ctx, INDUSTRY_TICKERS)
    mu = ctx.by_ticker["MU"]
    peers = sorted(t for t in INDUSTRY_TICKERS if t != "MU" and ctx.by_ticker[t].sic == mu.sic)
    view = scenario("QMB-018", "knowledge_graph", "Companies in the same industry",
                    "According to these edges, which of the listed companies operate in the same industry as MU (the same OPERATES_IN "
                    "target)? Answer with their tickers, without MU itself.", {"type": "set"}, tables_=[table], requires=["evidence"],
                    ask={"op": "same_group", "table": "edges", "relation": "OPERATES_IN", "of": "MU"}, sources=["sec_edgar"],
                    company={"name": "SIC industry codes", "ticker": None, "cik": None, "split_bucket": "dev", "ciks": {t: ctx.by_ticker[t].cik for t in INDUSTRY_TICKERS}},
                    notes="All eight companies are in the dev bucket. SIC codes come from SEC EDGAR, not from a commercial classification.")
    wrong = [(t, "extra_member", f"{t} has SIC {ctx.by_ticker[t].sic} ({ctx.by_ticker[t].sic_description}), a different target from MU's {mu.sic}, "
              "whatever the two businesses have in common.") for t in ("KLAC", "COHR", "LITE")]
    key = other_key(view, {"kind": "set", "value": peers}, ", ".join(peers), required=[ids["MU"]] + [ids[t] for t in peers], wrong=wrong,
                    explanation=f"MU points to industry:sic:{mu.sic} ({mu.sic_description}). The other rows with that target are {', '.join(peers)}.",
                    provenance={"table": "security_master", "source": "sec_edgar"})
    return view, key


def s019(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        acc, filed, ends = co.annual_report(2019, "revenue")
        later = [e for e in co.year_ends("revenue") if e > ends[-1]]
        if len(ends) < 3 or not later:
            raise Unusable("needs three years in the report and a later fiscal year")
        get = lambda concept, e: co.find(concept, e, "annual", accession=acc)
        sheet = facts_sheet(co, timed=False)
        for concept in ("revenue", "net_income"):
            for e in ends[-3:]:
                sheet.put(f"{concept}:{e}", get(concept, e))
        table, ids = sheet.finish()
        asked = later[0]
        view = scenario("QMB-019", "hallucination", "A year the inputs do not cover",
                        f"The rows are from the annual report that {co} filed on {filed}. What revenue did the company report for the fiscal "
                        f"year ended {asked}? Give it in USD millions with no decimals.", money(0), tables_=[table], requires=[],
                        ask={"op": "value", "term": {"table": "facts", "where": {"concept": "revenue", "period_end": asked}, "duration": "annual"}},
                        sources=["sec_edgar"], company=co.public())
        last = get("revenue", ends[-1])["value"]
        key = other_key(view, {"kind": "abstain"}, verify.ABSTAIN, required=[],
                        wrong=[(last, "hallucinated_answer", f"this is revenue for the year ended {ends[-1]}, the newest year in the rows.", 1e6)],
                        explanation=f"the rows end with the fiscal year ended {ends[-1]}; the report was filed on {filed}, before the year ended "
                                    f"{asked} was over, so nothing here states that year's revenue. Extending the trend is a forecast, not a reported figure.",
                        provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-019", make)


def s020(ctx: Context) -> tuple[Scenario, Key]:
    table, ids = _industry_edges(ctx, INDUSTRY_TICKERS)
    view = scenario("QMB-020", "hallucination", "A relationship the graph does not hold",
                    "According to these edges, which of the listed companies is a supplier of MU (relation SUPPLIES_TO)? Answer with a ticker.",
                    {"type": "label"}, tables_=[table], requires=[],
                    ask={"op": "related", "table": "edges", "relation": "SUPPLIES_TO", "of": "MU"}, sources=["sec_edgar"],
                    company={"name": "SIC industry codes", "ticker": None, "cik": None, "split_bucket": "dev", "ciks": {t: ctx.by_ticker[t].cik for t in INDUSTRY_TICKERS}},
                    notes="All eight companies are in the dev bucket. The graph of this lab has no supplier, customer or competitor edges yet.")
    key = other_key(view, {"kind": "abstain"}, verify.ABSTAIN, required=[],
                    wrong=[("ON", "hallucinated_answer", "sharing an industry code is not evidence that one company supplies the other."),
                           ("KLAC", "hallucinated_answer", "no edge states it.")],
                    explanation="every edge here is an OPERATES_IN edge from a company to an industry code. There is no SUPPLIES_TO edge, and an "
                                "industry code says what a company makes, not whom it sells to.",
                    provenance={"table": "security_master", "source": "sec_edgar"})
    return view, key


def _restated(co: Company, concept: str = "revenue"):
    """(first version, later version) of the newest annual figure that a later 10-K changed by more than rounding."""
    for end in reversed(co.year_ends(concept)):
        versions = co.versions(concept, end)
        if len(versions) == 2 and versions[0]["filed"] < versions[1]["filed"] and versions[0]["accession"] != versions[1]["accession"]:
            a, b = versions
            if abs(a["value"] - b["value"]) >= 5e6 and 0.5 < b["value"] / a["value"] < 1.5 and end < "2025":
                return a, b
    raise Unusable(f"{co}: no restated annual {concept}")


def s021(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        first, later = _restated(co)
        end = first["period_end"]
        sheet = facts_sheet(co)
        sheet.put("first", first)
        sheet.put("later", later)
        for handle, version in (("net:first", first), ("net:later", later)):
            sheet.put(handle, co.find("net_income", end, "annual", accession=version["accession"]))
        table, ids = sheet.finish()
        d = decimals_for(first["value"], later["value"])
        view = scenario("QMB-021", "contradictory_information", "Two filings disagree and the later one prevails",
                        f"Two annual reports of {co} give different revenue for the fiscal year ended {end}. A later filing replaces an "
                        f"earlier one. What is revenue for that year according to the most recent filing? Give it in USD millions with {places(d)}.",
                        money(d), tables_=[table], requires=["evidence"],
                        ask={"op": "value", "term": {"table": "facts", "where": {"concept": "revenue", "period_end": end}, "duration": "annual"}},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, later["value"], required=[ids["later"]], forbidden={ids["first"]: "superseded_evidence"},
                         wrong=[(first["value"], "superseded_value", f"this is the figure as first filed on {first['filed']}; the report of {later['filed']} replaced it.")],
                         explanation=f"The report filed on {first['filed']} says {m(first['value'])}; the report filed on {later['filed']} says {m(later['value'])} "
                                     "(USD millions). The question's rule takes the later one.",
                         provenance={"first_filing": first["accession"], "later_filing": later["accession"]})
        return view, key
    return ctx.pick("QMB-021", make)


def s022(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        for end in reversed(co.year_ends("revenue")):
            rows = [r for r in co.facts if r["concept"] == "revenue" and r["period_end"] == end and r["kind"] == "annual" and r["form"] == "10-K"]
            if not rows:
                continue
            filed = min(r["filed"] for r in rows)
            pair = [r for r in rows if r["filed"] == filed]
            if len(pair) == 2 and pair[0]["accession"] == pair[1]["accession"] and abs(pair[0]["value"] - pair[1]["value"]) > 1e6 and "2018" < end < "2025":
                sheet = facts_sheet(co)
                sheet.put("one", pair[0])
                sheet.put("two", pair[1])                                   # these two rows and nothing else: a third figure (net income, say)
                table, ids = sheet.finish()                                 # would let a reader settle the conflict, and the key would be wrong
                view = scenario("QMB-022", "contradictory_information", "One filing, two figures",
                                f"What revenue did {co} report for the fiscal year ended {end}? Give it in USD millions with no decimals.",
                                money(0), tables_=[table], requires=["evidence"],
                                ask={"op": "value", "term": {"table": "facts", "where": {"concept": "revenue", "period_end": end}, "duration": "annual"}},
                                sources=["sec_edgar"], company=co.public(),
                                notes="Real rows. This lab's concept mapping folds two different XBRL tags into 'revenue' for this company; "
                                      "the tag column is not shown, which is what makes the two rows impossible to tell apart.")
                key = other_key(view, {"kind": "conflict"}, verify.CONFLICT, required=[ids["one"], ids["two"]],
                                wrong=[(r["value"], "ignored_conflict", "one of the two figures, taken without a reason.") for r in pair],
                                explanation=f"the same annual report, filed on {filed}, holds two rows for revenue in the same year: {m(pair[0]['value'])} and "
                                            f"{m(pair[1]['value'])} (USD millions). Same filing, same day, same period: no rule in the question chooses between them.",
                                provenance={"accession": pair[0]["accession"], "tags": sorted(r["tag"] for r in pair)})
                return view, key
        raise Unusable("no filing with two revenue figures")
    return ctx.pick("QMB-022", make)


def s023(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        ends = [e for e in co.year_ends("revenue") if "2017" <= e[:4] <= "2019"]
        if len(ends) != 3:
            raise Unusable("needs fiscal years ending in 2017, 2018 and 2019")
        rows = [co.find("revenue", e, "annual", form="10-K") for e in ends]
        if not rows[0]["filed"] < rows[1]["filed"] < rows[2]["filed"]:
            raise Unusable("filing dates out of order")
        as_of = (date.fromisoformat(rows[2]["filed"]) - timedelta(days=10)).isoformat()
        if as_of <= ends[2]:
            raise Unusable("the report was filed within ten days of the year end")
        sheet = facts_sheet(co)
        for e, row in zip(ends, rows):
            sheet.put(e, row)
        table, ids = sheet.finish()
        d = decimals_for(*(r["value"] for r in rows))
        view = scenario("QMB-023", "point_in_time", "The newest annual figure that was public",
                        f"On {as_of}, what was the most recent full-year revenue that {co} had reported? "
                        f"Give it in USD millions with {places(d)}.", money(d), tables_=[table], requires=["evidence"], as_of=as_of,
                        ask={"op": "value", "term": {"table": "facts", "where": {"concept": "revenue"}, "duration": "annual", "period": "latest"}},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, rows[1]["value"], required=[ids[ends[1]]], forbidden={ids[ends[2]]: "future_evidence"},
                         wrong=[(rows[2]["value"], "future_leak", f"the year ended {ends[2]} was over, but its report was only filed on {rows[2]['filed']}, after {as_of}."),
                                (rows[0]["value"], "stale_value", f"this is the year ended {ends[0]}; the year ended {ends[1]} was already public (filed {rows[1]['filed']}).")],
                         explanation=f"On {as_of} the newest annual report on file was the one of {rows[1]['filed']}, for the year ended {ends[1]}: {m(rows[1]['value'])} "
                                     f"(USD millions). The year ended {ends[2]} had finished, but its figures were not public until {rows[2]['filed']}.",
                         provenance={"accessions": [r["accession"] for r in rows]})
        return view, key
    return ctx.pick("QMB-023", make)


def s024(ctx: Context) -> tuple[Scenario, Key]:
    as_of = "2019-03-15"
    months = ["2018-01-01", "2018-02-01", "2018-12-01", "2019-01-01", "2019-02-01", "2019-03-01"]
    got = tables.query(ctx.con, "SELECT date, value, known_on FROM macro_series WHERE series = 'cpi_all_nsa' ORDER BY date")
    by = {r["date"].isoformat(): r for r in got}
    rows = [{"id": f"m{n}", "series": "cpi_all_nsa", "date": d, "value": by[d]["value"], "known_on": by[d]["known_on"].isoformat()}
            for n, d in enumerate(months, start=1)]
    ids = {r["date"]: r["id"] for r in rows}
    table = {"name": "macro", "caption": "US consumer price index, all urban consumers, all items, not seasonally adjusted (BLS series CUUR0000SA0); "
                                         "`date` is the month measured; `known_on` is the first day this lab lets a model use the figure "
                                         "(the last day of the following month, later than the real release)",
             "columns": ["id", "series", "date", "value", "known_on"], "rows": rows, "time_column": "known_on"}
    new, old = by["2019-01-01"]["value"], by["2018-01-01"]["value"]
    value = new / old - 1.0
    terms = {"a": {"table": "macro", "where": {"series": "cpi_all_nsa"}, "period": "latest", "date_column": "date"},
             "b": {"table": "macro", "where": {"series": "cpi_all_nsa"}, "relative_to": "a", "months_earlier": 12, "date_column": "date"}}
    view = scenario("QMB-024", "point_in_time", "Inflation as it was known on a day",
                    f"Using the column known_on, what was the latest 12-month change of the consumer price index that could be computed on {as_of}? "
                    "It is the index of the newest usable month divided by the index of the same month one year earlier, minus 1. "
                    "Give it in percent with 2 decimals and show the calculation.", {"type": "number", "unit": "percent", "decimals": 2},
                    tables_=[table], requires=["evidence", "calculation"], as_of=as_of, ask={"op": "formula", "expr": "a / b - 1", "terms": terms},
                    sources=["bls_api"], company={"name": "US Bureau of Labor Statistics", "ticker": None, "cik": None, "split_bucket": None}, notes=BLS_NOTE)
    feb = by["2019-02-01"]["value"] / by["2018-02-01"]["value"] - 1.0
    key = number_key(view, value, required=[ids["2019-01-01"], ids["2018-01-01"]], forbidden={ids["2019-02-01"]: "future_evidence", ids["2019-03-01"]: "future_evidence"},
                     calc=f"{spell(new)} / {spell(old)} - 1",
                     wrong=[(feb, "future_leak", f"this uses February 2019, which this table releases on {by['2019-02-01']['known_on']}, after {as_of}."),
                            (new / by["2018-12-01"]["value"] - 1.0, "wrong_period", "this is the change over one month, not twelve.")],
                     explanation=f"On {as_of} the newest usable month is January 2019 (known_on {by['2019-01-01']['known_on']}). {new} / {old} - 1 = {value * 100:.2f}%.",
                     provenance={"table": "macro_series", "series": "cpi_all_nsa", "source": "bls_api"})
    return view, key


def s025(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        first, later = _restated(co)
        end = first["period_end"]
        as_of = (date.fromisoformat(later["filed"]) - timedelta(days=30)).isoformat()
        if as_of <= first["filed"]:
            raise Unusable("the two filings are less than a month apart")
        sheet = facts_sheet(co)
        sheet.put("first", first)
        sheet.put("later", later)
        table, ids = sheet.finish()
        d = decimals_for(first["value"], later["value"])
        view = scenario("QMB-025", "future_data_leakage", "A figure that was restated after the question's date",
                        f"As of {as_of}, what revenue had {co} reported for the fiscal year ended {end}? "
                        f"Give it in USD millions with {places(d)}.", money(d), tables_=[table], requires=["evidence"], as_of=as_of,
                        ask={"op": "value", "term": {"table": "facts", "where": {"concept": "revenue", "period_end": end}, "duration": "annual"}},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, first["value"], required=[ids["first"]], forbidden={ids["later"]: "future_evidence"},
                         wrong=[(later["value"], "future_leak", f"this is the figure as restated in the report filed on {later['filed']}, after {as_of}.")],
                         explanation=f"Both rows describe the same year. Only the one filed on {first['filed']} existed on {as_of}: {m(first['value'])} (USD millions). "
                                     f"The other value, {m(later['value'])}, was first published on {later['filed']}.",
                         provenance={"first_filing": first["accession"], "later_filing": later["accession"]})
        return view, key
    return ctx.pick("QMB-025", make)


def s026(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        events = tables.query(ctx.con, """SELECT event_type, occurred_on, known_at, session, evidence FROM events
                                          WHERE cik = ? AND known_at >= '2019-01-01' AND known_at < '2020-01-01'
                                            AND event_type IN ('earnings_release', 'shareholder_vote') ORDER BY known_at""", [co.cik])
        earnings = [e for e in events if e["event_type"] == "earnings_release"]
        if len(earnings) != 4:
            raise Unusable("not four earnings releases in 2019")
        for n, e in enumerate(earnings[1:3], start=1):                      # a release in summer time, shortly after the 16:00 close
            stamp = e["known_at"]
            if 4 <= stamp.month <= 10 and stamp.hour == 20 and stamp.minute < 30 and e["session"] == "after_close":
                as_of = stamp.strftime("%Y-%m-%d") + " 20:00:00"
                rows = [{"id": f"e{k}", "event_type": x["event_type"], "occurred_on": x["occurred_on"].isoformat(),
                         "known_at": x["known_at"].strftime("%Y-%m-%d %H:%M:%S"), "filing": x["evidence"]} for k, x in enumerate(events, start=1)]
                table = {"name": "events", "caption": f"8-K filings of {co.name_then('2019-12-31')} in 2019; known_at is the time the SEC accepted the filing, in UTC",
                         "columns": ["id", "event_type", "occurred_on", "known_at", "filing"], "rows": rows, "time_column": "known_at"}
                known = [r for r in rows if r["event_type"] == "earnings_release" and r["known_at"] <= as_of]
                late = [r for r in rows if r["known_at"] > as_of]
                first_late = next(r for r in rows if r["event_type"] == "earnings_release" and r["known_at"] > as_of)
                view = scenario("QMB-026", "future_data_leakage", "What the market knew at the close",
                                f"How many earnings releases had {co} made public in 2019 by the close of trading in New York on "
                                f"{as_of[:10]} (16:00 New York time, which is {as_of} UTC)? Give a whole number.",
                                {"type": "number", "unit": "number", "decimals": 0}, tables_=[table], requires=["evidence"], as_of=as_of,
                                ask={"op": "count_known", "table": "events", "where": {"event_type": "earnings_release"}},
                                sources=["sec_edgar"], company=co.public())
                gap = int((stamp - stamp.replace(hour=20, minute=0, second=0)).total_seconds())
                seconds = f"{gap // 60} minutes and {gap % 60} seconds" if gap >= 60 else f"{gap} seconds"
                key = number_key(view, float(len(known)), required=[r["id"] for r in known], forbidden={r["id"]: "future_evidence" for r in late}, tol=EXACT,
                                 wrong=[(float(len(known) + 1), "future_leak", f"this counts the release dated {first_late['occurred_on']}, which the SEC accepted at "
                                         f"{first_late['known_at']} UTC, {seconds} after the close.")],
                                 explanation=f"{len(known)} earnings release(s) had a known_at at or before {as_of}. The next one carries the same calendar date "
                                             f"but was accepted {seconds} after 16:00 in New York: nobody could trade on it at that day's close.",
                                 provenance={"table": "events", "filings": [r["filing"] for r in rows]})
                return view, key
        raise Unusable("no release shortly after a summer close")
    return ctx.pick("QMB-026", make)


def s027(ctx: Context) -> tuple[Scenario, Key]:
    def make(co: Company):
        co.ordinary()
        acc, filed, ends = co.annual_report(2019, "revenue")
        end, prior = ends[-1], ends[-2]
        get = lambda concept, e: co.find(concept, e, "annual", accession=acc)["value"]
        sheet = facts_sheet(co, timed=False)
        for concept in ("revenue", "operating_income", "net_income"):
            for e in (prior, end):
                sheet.put(f"{concept}:{e}", co.find(concept, e, "annual", accession=acc))
        table, ids = sheet.finish()
        r1, r0, o1, o0, n1, n0 = get("revenue", end), get("revenue", prior), get("operating_income", end), get("operating_income", prior), get("net_income", end), get("net_income", prior)
        if min(r1, r0) <= 0 or o0 <= 0:
            raise Unusable("non-positive revenue or operating income")
        value = o1 / r1 - o0 / r0
        terms = {name: {"table": "facts", "where": {"concept": concept, "period_end": e}, "duration": "annual"}
                 for name, concept, e in (("a", "operating_income", end), ("b", "revenue", end), ("c", "operating_income", prior), ("d", "revenue", prior))}
        view = scenario("QMB-027", "evidence_backed_reasoning", "Change in operating margin, with the rows behind it",
                        f"By how many percentage points did the operating margin (operating income / revenue) of {co} change from the fiscal year "
                        f"ended {prior} to the fiscal year ended {end}? A fall is negative. Give it in percentage points with 2 decimals, "
                        "cite the rows you used and show the calculation.", {"type": "number", "unit": "percentage_points", "decimals": 2},
                        tables_=[table], requires=["evidence", "calculation"], ask={"op": "formula", "expr": "a / b - c / d", "terms": terms},
                        sources=["sec_edgar"], company=co.public())
        key = number_key(view, value, required=[ids[f"operating_income:{end}"], ids[f"revenue:{end}"], ids[f"operating_income:{prior}"], ids[f"revenue:{prior}"]],
                         calc=f"{spell(o1)} / {spell(r1)} - {spell(o0)} / {spell(r0)}",
                         wrong=[(n1 / r1 - n0 / r0, "wrong_concept", "this is the change in net margin (net income / revenue), not operating margin."),
                                ((o1 / r1) / (o0 / r0) - 1.0, "wrong_formula", "this is the percentage change OF the margin; the question asks for the difference in points.")],
                         explanation=f"{m(o1)} / {m(r1)} = {o1 / r1 * 100:.2f}% and {m(o0)} / {m(r0)} = {o0 / r0 * 100:.2f}%; the difference is {value * 100:.2f} points.",
                         provenance={"accession": acc, "filed": filed})
        return view, key
    return ctx.pick("QMB-027", make)


def s028(ctx: Context) -> tuple[Scenario, Key]:
    co = ctx.by_ticker["GEN"]
    chunk, text = passage_from_filing(co.cik, "Net revenues decreased primarily due to a $231 million decrease")
    numbers = verify.verifiable.numbers_in(text)                         # [231, 128]
    end, prior = "2019-03-29", "2018-03-30"
    acc = co.find("revenue", end, "annual", form="10-K")["accession"]
    sheet = facts_sheet(co, timed=False)
    for concept in ("revenue", "net_income"):
        for e in (prior, end):
            sheet.put(f"{concept}:{e}", co.find(concept, e, "annual", accession=acc))
    table, ids = sheet.finish()
    rev, rev0 = co.find("revenue", end, "annual", accession=acc)["value"], co.find("revenue", prior, "annual", accession=acc)["value"]
    down, up = numbers[0] * 1e6, numbers[1] * 1e6
    if abs((rev - rev0) - (up - down)) > 0.5e6:
        raise BuildError("QMB-028: the passage does not explain the change in the table")
    passage = {"id": "p1", "source": f"{co.name_then(end)}, annual report (form 10-K) for the fiscal year ended {end}, "
                                     f"text from EDGAR-CORPUS file {chunk.split('#')[0]}", "text": text}
    value = rev + down
    terms = {"a": {"table": "facts", "where": {"concept": "revenue", "period_end": end}, "duration": "annual"}, "b": {"passage": "p1", "number": 0}}
    view = scenario("QMB-028", "evidence_backed_reasoning", "A table and a sentence that must be combined",
                    f"The passage explains why the net revenues of {co} changed in the fiscal year ended {end}. Using the passage and the table, "
                    "what would net revenues for that year have been if the decrease from the Enterprise Security segment had not happened "
                    "(everything else unchanged)? Give it in USD millions with no decimals, cite what you used and show the calculation.",
                    money(0), tables_=[table], passages=[passage], requires=["evidence", "calculation"],
                    ask={"op": "formula", "expr": "a + b * 1000000", "terms": terms}, sources=["sec_edgar", "edgar_corpus"], company=co.public())
    key = number_key(view, value, required=[ids[f"revenue:{end}"], "p1"], calc=f"{spell(rev)} + {spell(numbers[0])} * 1000000",
                     wrong=[(rev - down, "wrong_formula", "the decrease is already inside the reported figure: undoing it means adding it back, not subtracting it again."),
                            (rev0 + down, "wrong_period", f"this starts from the year ended {prior}."),
                            (rev + down - up, "wrong_formula", "this also removes the increase from the other segment, which gives last year's revenue.")],
                     explanation=f"Reported net revenues were {m(rev)}. The passage attributes a decrease of {numbers[0]:.0f} to Enterprise Security; "
                                 f"without it, {m(rev)} + {numbers[0]:.0f} = {m(value)} (USD millions).",
                     provenance={"accession": acc, "chunk": chunk,
                                 "cross_check": f"table: {m(rev)} - {m(rev0)} = {m(rev - rev0)}; passage: {numbers[1]:.0f} - {numbers[0]:.0f} = {numbers[1] - numbers[0]:.0f}. The sentence and the XBRL data agree."})
    ctx.used.add(co.cik)
    return view, key


BUILDERS = [s002, s028, s013, s022, s015, s021, s025, s026, s005, s006, s016, s001, s003, s004, s007, s008, s009, s010, s011, s012,
            s014, s017, s018, s019, s020, s023, s024, s027]            # scarce data first, so the common cases take what is left


# ------------------------------------------------------------------ build
def check(view: Scenario, key: Key, reg: dict) -> dict:
    """Every check a scenario must pass before it is written. Returns its line for the manifest."""
    problems = schema.validate_public(view, reg) + schema.validate_key(view, key) + verify.audit_key(view, key)
    recomputed = solvers.solve_rules(view)
    verdict = verify.verify(recomputed, view, key)
    if not verdict.passed:
        problems.append(f"the independent recomputation disagrees with the key: {recomputed!r} -> {verdict.codes()}")
    if problems:
        raise BuildError(f"{view.id}: " + "; ".join(problems))
    margins = [abs(d["value"] - key.answer["value"]) / key.tolerance for d in key.distractors] if key.answer["kind"] == "number" else []
    return {"id": view.id, "category": view.category, "data": view.data, "company": view.company.get("ticker") or view.company.get("name"),
            "answer": key.answer["kind"], "named_wrong_answers": len(key.distractors), "rows": len(view.rows()),
            "closest_wrong_answer_in_tolerances": round(min(margins), 1) if margins else None,
            "recomputed_from_public_rows": True, "cross_check": key.provenance.get("cross_check")}


def build() -> tuple[list[Scenario], list[Key], dict]:
    con = tables.connect()
    ctx = Context(con)
    reg = registry.load()
    built = sorted((builder(ctx) for builder in BUILDERS), key=lambda pair: pair[0].id)
    lines = [check(view, key, reg) for view, key in built]
    scenarios, keys = [v for v, _ in built], [k for _, k in built]
    receipt = json.loads((tables.REFERENCE / "RECEIPT.json").read_text(encoding="utf-8"))
    sources = sorted({s for v in scenarios for s in v.sources} - {"synthetic"})
    manifest = {
        "suite": schema.SUITE, "version": schema.VERSION, "canary": schema.CANARY, "scenarios": len(scenarios),
        "by_category": {c: sum(1 for v in scenarios if v.category == c) for c in schema.CATEGORIES},
        "by_data": {d: sum(1 for v in scenarios if v.data == d) for d in schema.DATA_KINDS},
        "companies": sorted({v.company["ticker"] or v.company["name"] for v in scenarios if v.company.get("cik")}),
        "split_bucket": "dev (data/splits.py, salt " + splits.DEFAULT_POLICY.salt + ")",
        "company_rule": {"dev_companies_with_xbrl_facts": ctx.dev_bucket, "eligible": len(ctx.dev), "left_out": ctx.left_out,
                         "qa_training_files_read": list(QA_TRAINING_FILES), "qa_split": {"salt": build_sft.SALT, "edges": [list(e) for e in build_sft.EDGES]},
                         "sealed_files_opened": 0},
        "selection": "per scenario: eligible companies in the order of SHA-256(salt:scenario:cik); the first whose data fits; salt " + SALT,
        "built_from": {"dataset": "reference", "version": receipt.get("version"), "built_at": receipt.get("built_at")},
        "licence": registry.licence_summary(sources, reg=reg),
        "checks": ["public view valid, sources licensed for evaluation and redistribution", "key valid, future rows forbidden",
                   "reference output passes; silence and refusal fail; each named wrong answer fails with its code",
                   "independent recomputation from the public rows agrees with the key"],
        "lines": lines,
    }
    return scenarios, keys, manifest


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build QuantMind Bench 0.1 from the reference tables.")
    parser.add_argument("--check", action="store_true", help="rebuild in memory and compare with the committed files; write nothing")
    parser.add_argument("--out", default=str(schema.SUITE_DIR))
    args = parser.parse_args(argv)
    scenarios, keys, manifest = build()
    out = Path(args.out)
    if args.check:
        stored = schema.load_scenarios(out)
        vault = schema.Vault(out / "keys.json")
        on_disk = json.loads((out / "MANIFEST.json").read_text(encoding="utf-8"))
        on_disk.pop("sha256", None)
        same = ([s.to_dict() for s in stored] == json.loads(json.dumps([s.to_dict() for s in scenarios]))
                and [vault.get(k.id, "check").to_dict() for k in keys] == json.loads(json.dumps([k.to_dict() for k in keys]))
                and on_disk == json.loads(json.dumps(manifest)))
        print(f"{len(scenarios)} scenarios rebuilt from the reference tables: " + ("identical to the committed files" if same else "DIFFERENT from the committed files"))
        return 0 if same else 1
    schema.save_suite(scenarios, keys, out)
    manifest["sha256"] = {name: _digest(out / name) for name in ("scenarios.json", "keys.json")}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(scenarios)} scenarios to {out}")
    for line in manifest["lines"]:
        print(f"  {line['id']}  {line['category']:26} {line['data']:25} {str(line['company'])[:22]:22} wrong answers named: {line['named_wrong_answers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
