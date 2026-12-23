"""
Financial data quality, measured (Phase 3.7): checks on the reference tables and versioned corrections.

    .venv-research/bin/python -m research.llm_lab.data.quality                 # every check, printed and saved
    .venv-research/bin/python -m research.llm_lab.data.quality --statements    # fetch the income statements of the disputed groups (SEC; on 2026-12-19: 435 files, 38.1 MB)
    .venv-research/bin/python -m research.llm_lab.data.quality --build         # write corrections/v1 (frozen datasets untouched)

Reads artifacts/datasets/reference/v1 (built from the SEC bulk archives). Writes
artifacts/eval/phase_3_7/quality/quality.{json,md} and, with --build,
artifacts/datasets/corrections/v1/. Nothing here edits a frozen dataset: a
correction is a NEW table that names the original row and says what is wrong
with it, so every earlier result can still be reproduced from v1.

WHY A FIGURE CAN BE WRONG WITHOUT ANYONE LYING

An XBRL fact is (company, tag, unit, period, value, filing). Each part can
mislead a model or a factor:

  tag       several tags can mean "revenue"; which one is the company's total?
            (the 3.6 finding, re-measured and tested against the filings here)
  period    a 10-K repeats the two earlier years, a 10-Q carries 3-month and
            year-to-date figures; a period end AFTER the filing date is a typo
  unit      a USD concept reported in EUR, a per-share figure in shares/USD
  version   the same period reported again later with a different value is a
            restatement: "as known on day d" must use the version filed by d
  time      a filing is public when the SEC accepts it (a UTC timestamp), not
            at midnight of its filing date

THE REVENUE RULE, AS A VERSIONED CHOICE

    v1_largest       the largest revenue tag in a filing wins (the frozen datasets)
    v2_total_first   `Revenues` when present and > 0; otherwise the value the
                     other tags agree on; otherwise a CONFLICT (no guess)

Both are kept. Which one matches what the company itself presents as total
revenue is a question about the filing, so `--statements` reads the income
statement the SEC renders for each sampled filing (FilingSummary.xml, then the
statement page R<n>.htm, where every line carries its tag) and records which
revenue line is the presented total. The rule is judged on that evidence.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb

from research.llm_lab.data import contracts

LAB = Path(__file__).resolve().parents[1]
REFERENCE = LAB / "artifacts" / "datasets" / "reference" / "v1"
OUT = LAB / "artifacts" / "eval" / "phase_3_7" / "quality"
CORRECTIONS = LAB / "artifacts" / "datasets" / "corrections" / "v1"
REVENUE_TAGS = contracts.CONCEPTS["revenue"]
INCLUDING_TAX = "RevenueFromContractWithCustomerIncludingAssessedTax"
EXCLUDING_TAX = "RevenueFromContractWithCustomerExcludingAssessedTax"
RULES = ("v1_largest", "v2_total_first")
NEW_YORK = ZoneInfo("America/New_York")

# Annual revenue facts from 10-K filings, one row per (company, filing, period, tag). Pinned here because
# Phase 3.6 quoted counts from a query that was not kept; this one reproduces its first five counts exactly.
ANNUAL_REVENUE_SQL = """
    SELECT cik, accession, period_start, period_end, tag, value
    FROM fundamentals
    WHERE concept = 'revenue' AND unit = 'USD' AND form = '10-K'
      AND datediff('day', period_start, period_end) BETWEEN 350 AND 380
"""

MONETARY = ("revenue", "cost_of_revenue", "gross_profit", "research_and_development", "operating_income", "net_income",
            "assets", "current_assets", "liabilities", "current_liabilities", "equity", "cash", "long_term_debt",
            "operating_cash_flow", "capital_expenditure", "dividends_paid", "buybacks")
PER_SHARE = ("eps_diluted", "eps_basic")
SHARES = ("shares_outstanding", "shares_diluted")
INSTANT = ("assets", "current_assets", "liabilities", "current_liabilities", "equity", "cash", "long_term_debt",
           "shares_outstanding")
DURATIONS = (("quarter", 84, 98), ("half year", 175, 190), ("nine months", 266, 280), ("year", 350, 380))


def connect(directory: Path = REFERENCE) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    for path in sorted(Path(directory).glob("*.parquet")):
        con.execute(f"CREATE VIEW {path.stem} AS SELECT * FROM read_parquet('{path.as_posix()}')")
    return con


def rows(con, sql: str, params: list | None = None) -> list[dict]:
    cur = con.execute(sql, params or [])
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


# ---------------------------------------------------------------- revenue
def revenue_groups(con) -> list[dict]:
    """One dict per (company, filing, period): {"cik", "accession", "period_start", "period_end", "values": {tag: value}}."""
    groups: dict[tuple, dict] = {}
    for r in rows(con, ANNUAL_REVENUE_SQL):
        key = (r["cik"], r["accession"], r["period_start"], r["period_end"])
        g = groups.setdefault(key, {"cik": r["cik"], "accession": r["accession"], "period_start": r["period_start"],
                                    "period_end": r["period_end"], "values": {}})
        g["values"][r["tag"]] = float(r["value"])
    return list(groups.values())


def resolve(values: dict[str, float], rule: str) -> tuple[float | None, str]:
    """
    One revenue figure for a filing and period, under a named rule. Returns (value, how).

    v1_largest      -> (max value, "largest"); ties go to the contract order
    v2_total_first  -> ("Revenues" > 0, "revenues") | (the one value the other
                       positive tags agree on, "agreed" or "single") |
                       (None, "conflict") | (None, "none")
    """
    if not values:
        return None, "none"
    if rule == "v1_largest":
        order = {t: i for i, t in enumerate(REVENUE_TAGS)}
        tag = max(values, key=lambda t: (values[t], -order.get(t, 99)))
        return values[tag], "largest"
    if rule == "v2_total_first":
        if values.get("Revenues", 0) > 0:
            return values["Revenues"], "revenues"
        others = sorted({v for t, v in values.items() if t != "Revenues" and v > 0})
        if not others:
            return None, "none"
        if len(others) == 1:
            how = "single" if sum(1 for t, v in values.items() if t != "Revenues" and v > 0) == 1 else "agreed"
            return others[0], how
        return None, "conflict"
    raise ValueError(f"unknown revenue rule {rule!r}; known: {RULES}")


def revenue_summary(groups: list[dict]) -> dict:
    """The Phase 3.6 table, recomputed, and what each rule does with every group."""
    multi = [g for g in groups if len(g["values"]) > 1]
    disagree = [g for g in multi if len(set(g["values"].values())) > 1]
    larger = [g for g in groups if "Revenues" in g["values"] and max(g["values"].values()) > g["values"]["Revenues"]]
    winners = Counter()
    companies = defaultdict(set)
    for g in larger:
        tag = max(g["values"], key=lambda t: (g["values"][t], t))
        winners[tag] += 1
        companies[tag].add(g["cik"])
    outcomes = Counter(resolve(g["values"], "v2_total_first")[1] for g in groups)
    differ = [g for g in groups if resolve(g["values"], "v1_largest")[0] != resolve(g["values"], "v2_total_first")[0]]
    return {
        "groups": len(groups), "more_than_one_tag": len(multi), "tags_disagree": len(disagree),
        "companies_disagree": len({g["cik"] for g in disagree}),
        "smaller_under_half": sum(1 for g in multi if min(g["values"].values()) < 0.5 * max(g["values"].values())),
        "revenues_present_but_another_larger": len(larger),
        "by_larger_tag": {t: {"groups": n, "companies": len(companies[t])} for t, n in winners.most_common()},
        "v2_outcomes": dict(outcomes.most_common()),
        "rules_differ": len(differ),
        "rules_differ_companies": len({g["cik"] for g in differ}),
    }


def kind_of(values: dict[str, float]) -> str:
    """Why the two rules might disagree on a group: the stratum it is sampled from."""
    rev = values.get("Revenues")
    others = [v for t, v in values.items() if t != "Revenues"]
    if rev is not None and rev > 0 and others and max(others) > rev:
        return "revenues_smaller_than_another_tag"
    if rev is not None and rev <= 0 and any(v > 0 for v in others):
        return "revenues_zero"
    if rev is None and len(set(v for v in others if v > 0)) > 1:
        return "no_revenues_tags_disagree"
    return "rules_agree"


def disputed(groups: list[dict]) -> list[dict]:
    """The groups where the two rules give different figures: the only ones where the choice of rule matters."""
    return [{**g, "kind": kind_of(g["values"])} for g in groups
            if resolve(g["values"], "v1_largest")[0] != resolve(g["values"], "v2_total_first")[0]]


def controls(groups: list[dict], n: int = 6) -> list[dict]:
    """A few groups where `Revenues` is tagged 0 and the rules agree: the statement should confirm them (a check of the check)."""
    pool = sorted((g for g in groups if kind_of(g["values"]) == "revenues_zero"), key=lambda g: (g["period_end"], g["accession"]), reverse=True)
    seen, out = set(), []
    for g in pool:
        if g["cik"] not in seen:
            seen.add(g["cik"])
            out.append({**g, "kind": "revenues_zero"})
        if len(out) == n:
            break
    return out


def statement_targets(groups: list[dict]) -> list[dict]:
    """Every group whose income statement is read: all disputed groups, then the controls."""
    return disputed(groups) + controls(groups)


def resolve_with_statement(values: dict[str, float], presented: dict | None) -> tuple[float | None, str]:
    """
    The corrected figure for a disputed group (corrections v1): the revenue line the filing itself presents as
    its total, when its statement confirms it; the net-of-excise-tax line under the stated convention; otherwise
    a conflict (no figure). No size rule and no tag preference.
    """
    if presented and presented.get("status") == "confirmed":
        return presented["value"], "presented_total"
    if presented and presented.get("status") == "convention":
        return presented["value"], "net_of_assessed_tax"
    return None, "conflict"


_REPORT = re.compile(r"<Report\b.*?</Report>", re.S | re.I)
_FIELD = lambda name: re.compile(rf"<{name}>(.*?)</{name}>", re.S | re.I)
_INCOME = re.compile(r"income|operations|earnings|statements? of (consolidated )?(net )?(loss|profit)", re.I)
_NOT_INCOME = re.compile(r"comprehensive|parenthetical|balance|cash flow|equity|position|condition", re.I)


def income_statement_files(filing_summary: str) -> list[str]:
    """
    R files of the statements whose name says income statement, best first. A statement is a report whose
    MenuCategory is "Statements", or, in summaries before about 2015 that have no MenuCategory, whose LongName
    says " - Statement - ". Plain income statements come first; a combined "statement of comprehensive income"
    (income and other comprehensive income on one page, used by some companies) comes after them.
    """
    plain, combined = [], []
    for block in _REPORT.findall(filing_summary):
        get = lambda name: (_FIELD(name).search(block) or [None, ""])[1].strip()
        category, long_name = get("MenuCategory").lower(), html_lib.unescape(get("LongName"))
        is_statement = category == "statements" or (not category and " - statement - " in long_name.lower())
        if not is_statement or not get("HtmlFileName"):
            continue
        name = html_lib.unescape(get("ShortName") or long_name)
        if re.search(r"parenthetical", name, re.I) or not _INCOME.search(name):
            continue
        if not _NOT_INCOME.search(name):
            plain.append(get("HtmlFileName"))
        elif re.search(r"comprehensive", name, re.I) and not re.search(r"other comprehensive|balance|cash flow|equity", name, re.I):
            combined.append(get("HtmlFileName"))
    return plain + combined


_HIDDEN = re.compile(r"<span[^>]*display:\s*none[^>]*>.*?</span>|<sup[^>]*>.*?</sup>", re.S | re.I)


def _number(cell: str) -> float | None:
    """One figure cell -> float. Pages before about 2014 repeat the tag name in a hidden <span> after the number."""
    text = html_lib.unescape(re.sub(r"<[^>]+>", "", _HIDDEN.sub("", cell)))
    text = re.sub(r"\[\d+\]", "", text).replace("$", "").replace(",", "").replace("\xa0", " ").strip()
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("() ").strip()
    try:
        value = float(text)
    except ValueError:
        return None
    return -value if negative else value


def dollar_scale(header: str) -> float:
    """
    The multiplier of the dollar figures, read from the statement header only. "$ in Millions" scales dollars;
    "shares in Millions" scales share counts only, so it is removed first; a bare "In Millions, except per share
    data" (pages before about 2014) scales dollars. No scale words: the figures are printed in full.
    """
    words = {"thousands": 1e3, "millions": 1e6, "billions": 1e9}
    found = re.search(r"\$\s*in\s*(thousands|millions|billions)", header, re.I)
    if not found:
        found = re.search(r"\bin\s+(thousands|millions|billions)", re.sub(r"shares\s+in\s+\w+", "", header, flags=re.I), re.I)
    return words[found[1].lower()] if found else 1.0


def parse_statement(page: str) -> dict:
    """
    A rendered statement page (R<n>.htm) -> {"title", "scale", "rows": [{"tag", "label", "numbers"}]}.
    Every line of the page carries its XBRL tag in an onclick 'defref_us-gaap_<Tag>'. The scale comes from the
    header ("$ in Millions"); numbers are multiplied by it, so they compare with the raw facts in USD.
    """
    title = html_lib.unescape(re.sub(r"<[^>]+>", " ", (re.search(r"<th[^>]*>(.*?)</th>", page, re.S | re.I) or [None, ""])[1]))
    scale = dollar_scale(title)
    out = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, re.S | re.I):
        tag = re.search(r"defref_([A-Za-z0-9-]+)_([A-Za-z0-9]+)", row)
        if not tag:
            continue
        label = re.search(r"<a[^>]*>(.*?)</a>", row, re.S | re.I)
        cells = re.findall(r'<td class="nump?[^"]*"[^>]*>(.*?)</td>', row, re.S | re.I)
        numbers = [n * scale for n in (_number(c) for c in cells) if n is not None]
        out.append({"tag": tag[2], "prefix": tag[1], "label": " ".join(html_lib.unescape(re.sub(r"<[^>]+>", "", label[1] if label else "")).split()),
                    "numbers": numbers})
    return {"title": " ".join(title.split()), "scale": scale, "rows": out}


def presented_total(statement: dict, values: dict[str, float]) -> dict:
    """
    Which revenue line does the company present as its total, and does the statement show the filing's figure?
      1. revenue-tag lines (the five tags of contracts.CONCEPTS["revenue"]) that show the group's XBRL value for
         their tag; this drops segment rows, which repeat the tag with other numbers, and other periods' columns
      2. among them, the lines labelled "total": one tag -> confirmed; two different tags (a contract-revenue
         total and a broader "total revenues and other income") -> "two_totals", a conflict, not a guess
      3. no total label: the only revenue tag shown -> confirmed; the two contract tags with and without
         assessed (excise) taxes -> the smaller, net line, as a stated convention (tags are sometimes swapped,
         so the line is chosen by value, not by tag name); anything else -> "unclear"
    """
    lines = [r for r in statement["rows"] if r["tag"] in REVENUE_TAGS]
    if not lines:
        return {"status": "no_revenue_line", "tags_on_statement": []}
    distinct = list(dict.fromkeys(r["tag"] for r in lines))
    tolerance = statement["scale"] / 2 + 1
    shown = [r for r in lines if values.get(r["tag"]) is not None and any(abs(n - values[r["tag"]]) <= tolerance for n in r["numbers"])]
    shown_tags = list(dict.fromkeys(r["tag"] for r in shown))
    totals = [r for r in shown if re.search(r"\btotal\b", r["label"], re.I)]
    total_tags = list(dict.fromkeys(r["tag"] for r in totals))
    base = {"tags_on_statement": distinct}
    if len(total_tags) > 1:
        return {**base, "status": "two_totals", "labels": [r["label"] for r in totals]}
    if total_tags:
        pick, basis, status = totals[0], "labelled_total", "confirmed"
    elif len(shown_tags) == 1 and len(distinct) == 1:
        pick, basis, status = shown[0], "only_revenue_line", "confirmed"
    elif set(shown_tags) == set(distinct) == {INCLUDING_TAX, EXCLUDING_TAX}:
        net = min(shown_tags, key=lambda t: values[t])
        pick, basis, status = next(r for r in shown if r["tag"] == net), "net_of_assessed_tax", "convention"
    elif not shown:
        return {**base, "status": "value_not_shown"}
    else:
        return {**base, "status": "unclear"}
    return {**base, "status": status, "basis": basis, "tag": pick["tag"], "label": pick["label"], "value": values[pick["tag"]]}


def judge_rules(targets: list[dict], statements: dict[str, dict]) -> dict:
    """
    For each group whose statement was read: which revenue line is presented as the total, and did each rule
    pick its figure? Groups are judged one by one (a 10-K shows three years, and each year is its own group).
    """
    cases, tally = [], defaultdict(Counter)
    for g in targets:
        st = statements.get(g["accession"])
        if st is None:
            tally[g["kind"]]["statement_not_read"] += 1
            continue
        found = presented_total(st, g["values"])
        case = {"cik": g["cik"], "accession": g["accession"], "period_end": str(g["period_end"]), "kind": g["kind"],
                "values": g["values"], "presented": found}
        if found["status"] == "confirmed":
            for rule in RULES:
                value, how = resolve(g["values"], rule)
                verdict = "abstained" if value is None else "right" if value == found["value"] else "wrong"
                case[rule] = {"value": value, "how": how, "verdict": verdict}
                tally[g["kind"]][f"{rule}:{verdict}"] += 1
        tally[g["kind"]][found["status"]] += 1
        cases.append(case)
    total = Counter()
    for c in tally.values():
        total.update(c)
    return {"by_kind": {k: dict(v) for k, v in tally.items()}, "total": dict(total), "cases": cases}


def _filings(targets: list[dict]) -> list[tuple[int, str]]:
    return list(dict.fromkeys((int(g["cik"]), g["accession"]) for g in targets))


def fetch_statements(targets: list[dict], client) -> dict[str, dict]:
    """Download FilingSummary.xml and the income statement page of each filing once (kept in data/downloads)."""
    out = {}
    for cik, accession in _filings(targets):
        try:
            summary = client.archive_file(cik, accession, "FilingSummary.xml", 3_000_000).path.read_text(encoding="utf-8", errors="replace")
            for name in income_statement_files(summary)[:2]:
                page = client.archive_file(cik, accession, name, 3_000_000).path.read_text(encoding="utf-8", errors="replace")
                parsed = parse_statement(page)
                if any(r["tag"] in REVENUE_TAGS for r in parsed["rows"]):
                    out[accession] = {**parsed, "file": name}
                    break
        except Exception as error:                                         # a missing file is a result, not a crash
            out.setdefault("_errors", {})[accession] = f"{type(error).__name__}: {str(error)[:160]}"
    return out


def load_statements(targets: list[dict], downloads: Path | None = None) -> dict[str, dict]:
    """The statements fetched earlier, read back from data/downloads (no network)."""
    from research.llm_lab.data.store import DOWNLOADS
    root = (downloads or DOWNLOADS) / "sec_edgar" / "archives"
    out = {}
    for cik, accession in _filings(targets):
        folder = root / str(cik) / accession.replace("-", "")
        summary = folder / "FilingSummary.xml"
        if not summary.exists():
            continue
        for name in income_statement_files(summary.read_text(encoding="utf-8", errors="replace"))[:2]:
            page = folder / name
            if page.exists():
                parsed = parse_statement(page.read_text(encoding="utf-8", errors="replace"))
                if any(r["tag"] in REVENUE_TAGS for r in parsed["rows"]):
                    out[accession] = {**parsed, "file": name}
                    break
    return out


# ---------------------------------------------------------------- other checks
def period_checks(con) -> dict:
    future = rows(con, """SELECT count(*) n, count(DISTINCT cik) companies FROM fundamentals WHERE period_end > filed""")[0]
    examples = rows(con, """SELECT cik, concept, tag, period_start, period_end, filed, form, accession, value FROM fundamentals
                            WHERE period_end > filed ORDER BY datediff('day', filed, period_end) DESC LIMIT 5""")
    buckets = " ".join(f"WHEN d BETWEEN {lo} AND {hi} THEN '{name}'" for name, lo, hi in DURATIONS)
    durations = rows(con, f"""WITH x AS (SELECT form, datediff('day', period_start, period_end) d FROM fundamentals
                                         WHERE period_start IS NOT NULL)
                              SELECT CASE {buckets} ELSE 'other' END AS bucket, count(*) n FROM x GROUP BY 1 ORDER BY 2 DESC""")
    odd = rows(con, """SELECT form, count(*) n FROM fundamentals WHERE period_start IS NOT NULL
                       AND NOT (datediff('day', period_start, period_end) BETWEEN 84 AND 98 OR datediff('day', period_start, period_end) BETWEEN 175 AND 190
                             OR datediff('day', period_start, period_end) BETWEEN 266 AND 280 OR datediff('day', period_start, period_end) BETWEEN 350 AND 380)
                       GROUP BY 1 ORDER BY 2 DESC LIMIT 6""")
    instants = ", ".join(f"'{c}'" for c in INSTANT)
    instant_with_start = rows(con, f"SELECT count(*) n FROM fundamentals WHERE concept IN ({instants}) AND period_start IS NOT NULL")[0]["n"]
    flows_without_start = rows(con, f"SELECT count(*) n FROM fundamentals WHERE concept NOT IN ({instants}) AND period_start IS NULL")[0]["n"]
    return {"period_end_after_filed": future, "examples": examples, "durations": durations, "odd_durations_by_form": odd,
            "instant_concepts_with_a_start": instant_with_start, "flow_concepts_without_a_start": flows_without_start}


def unit_checks(con) -> dict:
    expect = {**{c: "USD" for c in MONETARY}, **{c: "USD/shares" for c in PER_SHARE}, **{c: "shares" for c in SHARES}}
    cases = " ".join(f"WHEN concept = '{c}' THEN '{u}'" for c, u in expect.items())
    found = rows(con, f"""SELECT concept, unit, count(*) n, count(DISTINCT cik) companies, min(accession) example
                          FROM fundamentals WHERE unit <> (CASE {cases} END) GROUP BY 1, 2 ORDER BY 3 DESC""")
    currency = [r for r in found if re.fullmatch(r"[A-Z]{3}(/shares)?", r["unit"]) and not r["unit"].startswith("USD")]
    return {"unexpected_units": found, "rows": sum(r["n"] for r in found), "non_usd_currency_rows": sum(r["n"] for r in currency)}


def restatements(con) -> dict:
    stats = rows(con, """
        WITH v AS (SELECT cik, tag, unit, period_start, period_end, count(DISTINCT value) nv, count(DISTINCT accession) na,
                          max(value) hi, min(value) lo, bool_or(form LIKE '%/A') amended
                   FROM fundamentals GROUP BY 1, 2, 3, 4, 5)
        SELECT count(*) facts, sum((na > 1)::INT) reported_more_than_once, sum((nv > 1)::INT) revised,
               count(DISTINCT CASE WHEN nv > 1 THEN cik END) companies, sum((nv > 1 AND amended)::INT) revised_with_an_amendment,
               median(CASE WHEN nv > 1 AND lo <> 0 THEN abs(hi / lo - 1) END) median_relative_change FROM v""")[0]
    example = rows(con, """
        WITH v AS (SELECT cik, tag, period_start, period_end FROM fundamentals WHERE concept = 'revenue' AND form = '10-K'
                   AND datediff('day', period_start, period_end) BETWEEN 350 AND 380
                   GROUP BY 1, 2, 3, 4 HAVING count(DISTINCT value) > 1 ORDER BY period_end DESC, cik LIMIT 1)
        SELECT f.cik, f.tag, f.period_end, f.value, f.filed, f.form, f.accession FROM fundamentals f JOIN v USING (cik, tag, period_start, period_end)
        WHERE f.form = '10-K' ORDER BY f.filed""")
    return {**stats, "example": example}


def duplicates(con) -> dict:
    total = rows(con, "SELECT count(*) n FROM fundamentals")[0]["n"]
    distinct = rows(con, "SELECT count(*) n FROM (SELECT DISTINCT * FROM fundamentals)")[0]["n"]
    same_key = rows(con, """SELECT count(*) n FROM (SELECT cik, tag, unit, period_start, period_end, accession FROM fundamentals
                            GROUP BY ALL HAVING count(*) > 1)""")[0]["n"]
    repeated = rows(con, """SELECT count(*) n FROM (SELECT cik, tag, unit, period_start, period_end, value FROM fundamentals
                            GROUP BY ALL HAVING count(DISTINCT accession) > 1)""")[0]["n"]
    return {"rows": total, "exact_duplicate_rows": total - distinct, "same_fact_twice_in_one_filing": same_key,
            "same_value_repeated_in_later_filings": repeated}


def predicted_filing_date(accepted: datetime, zone) -> date:
    """EDGAR dates a filing accepted after 17:30 Eastern to the next business day (weekends skipped; holidays unknown)."""
    local = accepted.replace(tzinfo=zone).astimezone(NEW_YORK)
    day = local.date() + (timedelta(days=1) if (local.hour, local.minute) > (17, 30) else timedelta(0))
    while day.weekday() >= 5:
        day += timedelta(days=1)
    return day


def timestamp_checks(con) -> dict:
    missing = rows(con, "SELECT count(*) n, sum((accepted_at IS NULL)::INT) no_time FROM filings")[0]
    # The filings table starts in 2015 (build_reference.FILINGS_SINCE) and keeps periodic reports and 8-Ks only, so
    # older facts and facts from proxies or 20-Fs have no acceptance time: they fall back to the filing DATE.
    orphan = rows(con, """SELECT CASE WHEN f.filed >= DATE '2015-01-01' THEN 'filed since 2015' ELSE 'filed before 2015' END AS era,
                                 f.form IN ('10-K', '10-Q', '10-K/A', '10-Q/A', '10-KT', '10-QT', '8-K', '8-K/A') AS kept_form, count(*) n
                          FROM fundamentals f ANTI JOIN filings USING (accession) GROUP BY 1, 2 ORDER BY 1, 2""")
    early = rows(con, "SELECT count(*) n FROM events WHERE CAST(known_at AS DATE) < occurred_on")[0]["n"]
    tenk = rows(con, "SELECT accepted_at, filed FROM filings WHERE form = '10-K' AND accepted_at IS NOT NULL")
    utc = sum(predicted_filing_date(r["accepted_at"], timezone.utc) == r["filed"] for r in tenk)
    eastern = sum(predicted_filing_date(r["accepted_at"], NEW_YORK) == r["filed"] for r in tenk)
    return {"filings": missing["n"], "filings_without_acceptance_time": missing["no_time"],
            "fact_rows_whose_filing_is_not_in_the_filings_table": orphan,
            "events_known_before_their_date": early,
            "ten_k_filing_date_predicted": {"filings": len(tenk), "reading_utc": utc, "reading_new_york": eastern}}


def negative_cash_flow(con) -> dict:
    stats = rows(con, """
        WITH y AS (SELECT cik, period_end, arg_max(value, filed) v FROM fundamentals
                   WHERE concept = 'operating_cash_flow' AND tag = 'NetCashProvidedByUsedInOperatingActivities' AND form = '10-K'
                     AND datediff('day', period_start, period_end) BETWEEN 350 AND 380 GROUP BY 1, 2)
        SELECT count(*) company_years, sum((v < 0)::INT) negative, count(DISTINCT CASE WHEN v < 0 THEN cik END) companies FROM y""")[0]
    fcf = rows(con, """
        WITH o AS (SELECT cik, period_end, arg_max(value, filed) v FROM fundamentals WHERE concept = 'operating_cash_flow'
                   AND tag = 'NetCashProvidedByUsedInOperatingActivities' AND form = '10-K' AND datediff('day', period_start, period_end) BETWEEN 350 AND 380 GROUP BY 1, 2),
             c AS (SELECT cik, period_end, arg_max(value, filed) v FROM fundamentals WHERE concept = 'capital_expenditure'
                   AND form = '10-K' AND datediff('day', period_start, period_end) BETWEEN 350 AND 380 GROUP BY 1, 2)
        SELECT count(*) company_years, sum((o.v - c.v < 0)::INT) negative_free_cash_flow FROM o JOIN c USING (cik, period_end)""")[0]
    return {**stats, **fcf}


def missing_values(con) -> dict:
    out = {}
    for table in ("fundamentals", "filings", "events", "security_master", "index_membership", "ticker_links", "macro_series"):
        cols = [r["column_name"] for r in rows(con, f"DESCRIBE {table}")]
        counts = rows(con, f"SELECT count(*) n, " + ", ".join(f"sum((\"{c}\" IS NULL)::INT) AS \"{c}\"" for c in cols) + f" FROM {table}")[0]
        out[table] = {"rows": counts.pop("n"), "null": {c: n for c, n in counts.items() if n}}
    coverage = rows(con, """SELECT concept, count(DISTINCT cik) companies FROM fundamentals WHERE form = '10-K' GROUP BY 1 ORDER BY 2""")
    out["companies_with_a_10k_figure"] = {r["concept"]: r["companies"] for r in coverage}
    out["companies"] = rows(con, "SELECT count(*) n FROM security_master")[0]["n"]
    return out


def survivorship(directory: Path = REFERENCE) -> dict:
    receipt = json.loads((directory / "RECEIPT.json").read_text(encoding="utf-8"))
    unresolved = json.loads((directory / "unresolved_tickers.json").read_text(encoding="utf-8"))
    return {"linked_member_days_pct_by_year": {y: c["linked_pct"] for y, c in receipt["coverage"].items()},
            "links": receipt["links"]["by_validation"], "unresolved_tickers": len(unresolved),
            "acceptance_clock_check": receipt["acceptance_clock_check"]}


# ---------------------------------------------------------------- report and corrections
def run(directory: Path = REFERENCE, statements: dict | None = None) -> dict:
    started = time.perf_counter()
    con = connect(directory)
    groups = revenue_groups(con)
    targets = statement_targets(groups)
    fetched = statements if statements is not None else load_statements(targets)
    result = {
        "revenue": revenue_summary(groups),
        "revenue_vs_statements": {"groups": len(targets), "filings": len(_filings(targets)),
                                  "statements_read": sum(1 for _, a in _filings(targets) if a in fetched), **judge_rules(targets, fetched)},
        "periods": period_checks(con), "units": unit_checks(con), "restatements": restatements(con),
        "duplicates": duplicates(con), "timestamps": timestamp_checks(con), "negative_cash_flow": negative_cash_flow(con),
        "missing": missing_values(con), "survivorship": survivorship(directory),
    }
    result["seconds"] = round(time.perf_counter() - started, 1)
    return json.loads(json.dumps(result, default=str))


def build_corrections(directory: Path = REFERENCE, out: Path = CORRECTIONS, downloads: Path | None = None) -> dict:
    """
    corrections/v1: flags on facts (the facts themselves are not changed) and, for every annual revenue group,
    the figure under both rules plus a corrected figure. Where the rules agree the corrected figure is theirs;
    where they differ it comes from the filing's own income statement (read from data/downloads, no network),
    or it is left empty as a conflict. A later dataset version reads these instead of repeating the judgement.
    """
    con = connect(directory)
    out.mkdir(parents=True, exist_ok=True)
    expect = {**{c: "USD" for c in MONETARY}, **{c: "USD/shares" for c in PER_SHARE}, **{c: "shares" for c in SHARES}}
    cases = " ".join(f"WHEN concept = '{c}' THEN '{u}'" for c, u in expect.items())
    con.execute(f"""COPY (
        SELECT cik, concept, tag, unit, period_start, period_end, value, form, filed, accession, 'period_end_after_filed' AS flag
        FROM fundamentals WHERE period_end > filed
        UNION ALL
        SELECT cik, concept, tag, unit, period_start, period_end, value, form, filed, accession, 'unexpected_unit'
        FROM fundamentals WHERE unit <> (CASE {cases} END)
        UNION ALL
        SELECT f.cik, f.concept, f.tag, f.unit, f.period_start, f.period_end, f.value, f.form, f.filed, f.accession, 'revenues_tagged_zero'
        FROM fundamentals f WHERE f.concept = 'revenue' AND f.tag = 'Revenues' AND f.value = 0
        UNION ALL
        SELECT cik, concept, tag, unit, period_start, period_end, value, form, filed, accession, 'flow_without_period_start'
        FROM fundamentals WHERE concept NOT IN ({", ".join(f"'{c}'" for c in INSTANT)}) AND period_start IS NULL
        ) TO '{(out / 'fact_flags.parquet').as_posix()}' (FORMAT PARQUET)""")
    groups = revenue_groups(con)
    statements = load_statements(disputed(groups), downloads)
    resolved = []
    for g in groups:
        v1, _ = resolve(g["values"], "v1_largest")
        v2, how2 = resolve(g["values"], "v2_total_first")
        if v1 == v2:                                                       # the rules agree: nothing to judge
            corrected, how, presented = v1, "rules_agree", None
        else:
            st = statements.get(g["accession"])
            presented = presented_total(st, g["values"]) if st else {"status": "statement_not_read"}
            corrected, how = resolve_with_statement(g["values"], presented)
        resolved.append({"cik": g["cik"], "accession": g["accession"], "period_start": str(g["period_start"]),
                         "period_end": str(g["period_end"]), "tags": g["values"], "v1_largest": v1, "v2_total_first": v2,
                         "v2_how": how2, "corrected": corrected, "corrected_how": how,
                         "presented_tag": (presented or {}).get("tag"), "presented_label": (presented or {}).get("label"),
                         "kind": kind_of(g["values"])})
    path = out / "revenue_resolution.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in resolved), encoding="utf-8")
    flags = dict(con.execute(f"SELECT flag, count(*) FROM read_parquet('{(out / 'fact_flags.parquet').as_posix()}') GROUP BY 1").fetchall())
    receipt = {"dataset": "corrections", "version": "v1", "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "reads": "reference v1 (unchanged)", "rules": {"revenue": list(RULES)}, "fact_flags": flags,
               "corrected_rule": {"rules_agree": "both rules give the same figure",
                                  "presented_total": "the revenue line the income statement labels total (or its only revenue line), shown with the XBRL value",
                                  "net_of_assessed_tax": "convention: when the statement shows sales with and without excise taxes, the net line",
                                  "conflict": "no figure: statement not found, unclear, or the value is not shown"},
               "evidence": {"source": "SEC rendered statements (FilingSummary.xml and R pages) in data/downloads/sec_edgar/archives",
                            "disputed_groups": sum(1 for r in resolved if r["corrected_how"] != "rules_agree"),
                            "filings_with_a_statement": len(statements)},
               "revenue_groups": len(resolved), "v2_outcomes": dict(Counter(r["v2_how"] for r in resolved)),
               "corrected_outcomes": dict(Counter(r["corrected_how"] for r in resolved)),
               "corrected_differs_from_v1": sum(1 for r in resolved if r["corrected"] != r["v1_largest"]),
               "files": ["fact_flags.parquet", "revenue_resolution.jsonl"]}
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return receipt


def markdown(r: dict) -> str:
    rev, vs = r["revenue"], r["revenue_vs_statements"]
    lines = ["# Financial data quality (Phase 3.7)", "", f"Computed in {r['seconds']} s from reference v1.", "",
             "## Revenue tags", "", "| Measure | Count |", "|---|---|"]
    for k in ("groups", "more_than_one_tag", "tags_disagree", "companies_disagree", "smaller_under_half",
              "revenues_present_but_another_larger", "rules_differ"):
        lines.append(f"| {k.replace('_', ' ')} | {rev[k]:,} |")
    lines += ["", "| Larger tag | Groups | Companies |", "|---|---|---|"]
    lines += [f"| {t} | {v['groups']} | {v['companies']} |" for t, v in rev["by_larger_tag"].items()]
    lines += ["", f"v2 outcomes: {rev['v2_outcomes']}", "", "## Rules against the income statements", "",
              f"{vs['groups']} groups in {vs['filings']} filings; statements read for {vs['statements_read']} filings.", "",
              "| Stratum | Result |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in vs["by_kind"].items()]
    lines += ["", f"Total: {vs['total']}", ""]
    for name in ("periods", "units", "restatements", "duplicates", "timestamps", "negative_cash_flow", "survivorship"):
        lines += [f"## {name}", "", "```", json.dumps(r[name], indent=1, default=str)[:3000], "```", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Measure the quality of the reference tables; write versioned corrections.")
    parser.add_argument("--statements", action="store_true", help="download the income statements of the sample (sec.gov, a few MB)")
    parser.add_argument("--build", action="store_true", help="write artifacts/datasets/corrections/v1")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    statements = None
    if args.statements:
        from research.llm_lab.data.sources.sec_edgar import SecClient
        from research.llm_lab.data.store import RawStore
        con = connect()
        targets = statement_targets(revenue_groups(con))
        print(f"fetching the income statements of {len(_filings(targets))} filings from sec.gov (two or three small files each) ...", flush=True)
        statements = fetch_statements(targets, SecClient(RawStore()))
        errors = statements.pop("_errors", {})
        print(f"  read {len(statements)} statements; {len(errors)} errors", flush=True)
        for accession, error in list(errors.items())[:10]:
            print(f"    {accession}: {error}")
    result = run(statements=statements)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "quality.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (args.out / "quality.md").write_text(markdown(result) + "\n", encoding="utf-8")
    print(markdown(result)[:6000])
    if args.build:
        print(json.dumps(build_corrections(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
