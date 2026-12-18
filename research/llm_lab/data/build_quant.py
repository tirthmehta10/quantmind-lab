"""
Pipeline 3 of 4: quantitative stock prediction.

    .venv-research/bin/python -m research.llm_lab.data.build_quant             # build
    .venv-research/bin/python -m research.llm_lab.data.build_quant --report

Objective: predict a NUMBER (how a stock will do relative to the benchmark
over the next 1, 5 or 20 days) from NUMBERS (factors). No text and no tokens:
the rows of this dataset are companies on dates.

    features x[t, i]   factor values of company i, computed from what was public before day t
    label    y[t, i]   excess return of company i from t to t+h          (quant/targets.py)

WHAT THIS BUILDER PRODUCES TODAY

  factor_values.parquet   one row per company, date and factor (contract in
                          data/contracts.py), for the factor families whose
                          inputs are collected: fundamentals, earnings timing
                          and macro. Market-wide factors use company id 0.

WHAT IT CANNOT PRODUCE YET

  Labels, and every price-based factor family (valuation, momentum,
  technical, volatility, liquidity, sector-relative), need daily prices, and
  no licensed price source is connected. The label and validation code exists
  and is tested on simulated prices (quant/targets.py, quant/baselines.py);
  the receipt says plainly that no real label has been built.

THE THREE RULES THAT KEEP THE FUTURE OUT

  1. Universe: the companies that were IN the index on day t, including those
     that later left or disappeared (index_membership intervals). Using
     today's members for past dates would keep only the survivors.
  2. Versions: for day t, every reported figure is taken in the newest version
     filed BEFORE t (`filed < t`). A restatement filed in 2021 does not change
     the factor value of a date in 2020.
  3. No filling in: a factor that cannot be computed exactly from fresh
     figures is absent for that company and date, and the receipt counts how
     often. A model must be told that a value is missing, not handed a guess.

Dates: without prices there is no trading calendar, so the cross-sections are
taken on the last weekday of each month. With prices, the same function runs
on the benchmark's own trading days.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from research.llm_lab.data import contracts, tables
from research.llm_lab.quant import factors

LAB = Path(__file__).resolve().parents[1]
VERSION = "v1"
OUT = LAB / "artifacts" / "datasets" / "quant" / VERSION
FIRST = date(2016, 1, 1)
MARKET = 0                                                   # the "company id" of market-wide factors
FLOWS = ("revenue", "gross_profit", "cost_of_revenue", "operating_income", "net_income", "operating_cash_flow")
LEVELS = ("assets", "equity")
COMPANY_FACTORS = ("revenue_growth_yoy", "gross_margin", "operating_margin", "return_on_equity", "leverage", "accruals",
                   "days_since_earnings")
MARKET_FACTORS = ("yield_curve_10y_2y", "cpi_yoy", "unemployment_change_3m")
MACRO_SERIES = ("tsy_10y", "tsy_2y", "cpi_all_nsa", "unemployment_rate")
LOOK_BACK = 1300                                             # days of reporting periods a cross-section needs (two comparison years)


def month_ends(first: date, last: date) -> list[date]:
    """The last weekday of every month whose last weekday falls in [first, last]."""
    out, year, month = [], first.year, first.month
    while (year, month) <= (last.year, last.month):
        day = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
        while day.weekday() > 4:
            day -= timedelta(days=1)
        if first <= day <= last:
            out.append(day)
        year, month = year + month // 12, month % 12 + 1
    return out


def connect(reference: str | Path = tables.REFERENCE, out: str | Path | None = None):
    """The reference tables, a working copy of the facts the factors read, and (if built) this pipeline's own tables."""
    con = tables.connect(reference)
    priority = [(tag, rank) for tags in contracts.CONCEPTS.values() for rank, tag in enumerate(tags)]
    con.execute("CREATE TEMP TABLE tag_priority (tag VARCHAR, tag_rank INTEGER)")
    con.executemany("INSERT INTO tag_priority VALUES (?, ?)", priority)
    wanted = ", ".join(f"'{c}'" for c in FLOWS + LEVELS)
    con.execute(f"""CREATE TEMP TABLE facts AS
        SELECT f.cik, f.concept, f.period_start, f.period_end, f.value, f.filed, f.accession, p.tag_rank
        FROM fundamentals f JOIN tag_priority p USING (tag) WHERE f.concept IN ({wanted}) AND f.unit = 'USD'""")
    if out is not None:
        for path in sorted(Path(out).glob("*.parquet")):
            con.execute(f"CREATE VIEW \"{path.stem}\" AS SELECT * FROM read_parquet('{path}')")
    return con


MEMBERS = """SELECT DISTINCT cik FROM index_membership
             WHERE index_id = 'sp500' AND cik IS NOT NULL AND start <= $1 AND ("end" IS NULL OR "end" > $1)"""

# One version per reported period: the newest filing before the day. Inside one filing a company may tag the same
# figure twice; for revenue the larger tag is the total, for everything else the order in contracts.CONCEPTS decides.
KNOWN = f"""
WITH members AS ({MEMBERS}),
ranked AS (
    SELECT f.cik, f.concept, f.period_start, f.period_end, f.value, f.filed,
           row_number() OVER (PARTITION BY f.cik, f.concept, f.period_start, f.period_end
                              ORDER BY f.filed DESC, f.accession DESC,
                                       CASE WHEN f.concept = 'revenue' THEN -f.value ELSE f.tag_rank END) AS n
    FROM facts f JOIN members m USING (cik)
    WHERE f.filed < $1 AND f.period_end >= $2)
SELECT cik, concept, period_start, period_end, value, filed FROM ranked WHERE n = 1"""


def cross_section(con, day: date) -> tuple[list[dict], dict]:
    """Every factor value for one day, from what was public before it. Returns (rows, counts for the receipt)."""
    members = {r[0] for r in con.execute(MEMBERS, [day]).fetchall()}
    unlinked = tables.scalar(con, f"""SELECT count(DISTINCT ticker) FROM index_membership WHERE index_id = 'sp500' AND cik IS NULL
                                      AND start <= DATE '{day}' AND ("end" IS NULL OR "end" > DATE '{day}')""")
    flows: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    levels: dict[int, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for cik, concept, start, end, value, filed in con.execute(KNOWN, [day, day - timedelta(days=LOOK_BACK)]).fetchall():
        if concept in LEVELS:
            levels[cik][concept].append((end, value, filed))
        elif start is not None:
            flows[cik][concept].append((start, end, value, filed))
    stamp = lambda d: f"{d.isoformat()} 00:00:00"
    row = lambda cik, name, value, known: {"cik": cik, "date": day.isoformat(), "factor": name, "value": repr(float(value)),
                                           "known_at": known, "version": VERSION}
    rows = []
    for cik in sorted(members):
        for name, (value, known) in factors.fundamental_factors(flows[cik], levels[cik], day).items():
            rows.append(row(cik, name, value, stamp(known)))
    midnight = datetime(day.year, day.month, day.day)
    releases = con.execute("""SELECT cik, max(known_at) FROM events WHERE event_type = 'earnings_release'
                              AND known_at < $1 AND known_at >= $2 GROUP BY 1""",
                           [midnight, midnight - timedelta(days=factors.MAX_AGE)]).fetchall()
    for cik, known in releases:
        if cik in members:
            rows.append(row(cik, "days_since_earnings", (day - known.date()).days, known.strftime("%Y-%m-%d %H:%M:%S")))
    series: dict[str, list] = defaultdict(list)
    wanted = ", ".join(f"'{s}'" for s in MACRO_SERIES)
    for name, about, value, known in con.execute(f"""SELECT series, date, value, known_on FROM macro_series
            WHERE series IN ({wanted}) AND known_on <= $1 AND date >= $2""", [day, day - timedelta(days=500)]).fetchall():
        series[name].append((about, value, known))
    for name, (value, known) in factors.macro_factors(series).items():
        rows.append(row(MARKET, name, value, stamp(known)))
    return rows, {"members": len(members), "unlinked_tickers": unlinked}


def panel_sql() -> str:
    """
    The wide table a model reads: one row per (date, company in the index on that date), one column per factor.
    A member with no computable value still has its row (all empty): leaving such companies out would quietly
    keep only the tidy ones. Needs the views made by connect(reference, out).
    """
    pick = lambda names: ", ".join(f"max(CASE WHEN factor = '{n}' THEN value END) AS {n}" for n in names)
    return f"""
    WITH days AS (SELECT DISTINCT date FROM factor_values),
    spine AS (SELECT DISTINCT d.date, m.cik FROM days d JOIN index_membership m
              ON m.index_id = 'sp500' AND m.cik IS NOT NULL AND m.start <= d.date AND (m."end" IS NULL OR m."end" > d.date)),
    company AS (SELECT date, cik, {pick(COMPANY_FACTORS)} FROM factor_values WHERE cik <> {MARKET} GROUP BY date, cik),
    market AS (SELECT date, {pick(MARKET_FACTORS)} FROM factor_values WHERE cik = {MARKET} GROUP BY date)
    SELECT * FROM spine LEFT JOIN company USING (date, cik) LEFT JOIN market USING (date)"""


def build(reference: str | Path = tables.REFERENCE, out: str | Path = OUT, today: date | None = None,
          dates: list[date] | None = None) -> dict:
    started = time.time()
    out = Path(out)
    today = today or datetime.now(timezone.utc).date()
    con = connect(reference)
    dates = dates if dates is not None else month_ends(FIRST, today - timedelta(days=1))
    members_by_year, unlinked_by_year = Counter(), Counter()

    def rows() -> Iterator[dict]:
        for day in dates:
            got, counts = cross_section(con, day)
            members_by_year[day.year] += counts["members"]
            unlinked_by_year[day.year] += counts["unlinked_tickers"]
            yield from got

    written = tables.write("factor_values", rows(), out)
    con.close()
    con = connect(reference, out)
    q = lambda sql: tables.query(con, sql)
    by_year = defaultdict(dict)
    for r in q("SELECT factor, year(date) AS y, count(*) AS n FROM factor_values GROUP BY 1, 2"):
        base = len([d for d in dates if d.year == r["y"]]) if r["factor"] in MARKET_FACTORS else members_by_year[r["y"]]
        by_year[r["factor"]][str(r["y"])] = round(100 * r["n"] / base, 1) if base else None
    total_members = sum(members_by_year.values())
    summary = {r["factor"]: {"rows": r["n"], "p01": r["lo"], "median": r["mid"], "p99": r["hi"],
                             "coverage_pct": round(100 * r["n"] / (len(dates) if r["factor"] in MARKET_FACTORS else total_members), 1)}
               for r in q("""SELECT factor, count(*) AS n, round(quantile_cont(value, 0.01), 4) AS lo,
                             round(median(value), 4) AS mid, round(quantile_cont(value, 0.99), 4) AS hi FROM factor_values GROUP BY 1 ORDER BY 1""")}
    panel = q(f"SELECT count(*) AS n, count(*) FILTER (WHERE {' AND '.join(f'{n} IS NULL' for n in COMPANY_FACTORS)}) AS empty FROM ({panel_sql()})")[0]
    have = set(tables.available(reference)) | {"factor_values"}
    ready = contracts.factor_readiness(have)
    computed = set(COMPANY_FACTORS + MARKET_FACTORS)
    receipt = {
        "dataset": "quant", "version": VERSION, "objective": "predict benchmark-relative returns from point-in-time factors",
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seconds": round(time.time() - started, 1),
        "calendar": "last weekday of each month (no trading calendar without prices)",
        "dates": {"first": str(dates[0]), "last": str(dates[-1]), "count": len(dates)} if dates else {},
        "as_of_rule": "statements: newest version filed before the date; events: public before 00:00 UTC of the date; "
                      "macro: known_on <= date",
        "factor_values": {"rows": written["rows"], "bytes": written["bytes"]},
        "definitions": {name: text for family in contracts.FACTORS.values() for name, (text, _) in family.items() if name in computed},
        "factors": summary, "coverage_pct_by_year": {f: dict(sorted(v.items())) for f, v in sorted(by_year.items())},
        "universe": {"company_dates": total_members, "unlinked_ticker_dates": sum(unlinked_by_year.values()),
                     "panel_rows": panel["n"], "panel_rows_with_no_company_factor": panel["empty"]},
        "rows_known_after_their_date": tables.scalar(con, "SELECT count(*) FROM factor_values WHERE known_at > CAST(date AS TIMESTAMP)"),
        "not_computed": {name: ("inputs collected, not computed in v1" if ok else "inputs not collected")
                         for family in ready.values() for name, ok in family.items() if name not in computed},
        "labels": "none: prices_daily has no rows, so no forward return exists. quant/targets.py is tested on simulated prices only.",
        "limits": ["month-end dates, not trading days", "BLS figures are today's version: the unemployment rate is "
                   "seasonally adjusted and gets small revisions that a past date could not have known",
                   "tickers without a company link have no rows (counted under universe)"],
    }
    con.close()
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return json.loads((out / "RECEIPT.json").read_text(encoding="utf-8"))


def report(receipt: dict) -> str:
    d, u = receipt["dates"], receipt["universe"]
    lines = [f"quant {receipt['version']}  built {receipt['built_at']} in {receipt['seconds']} s",
             f"  {d['count']} cross-sections, {d['first']} to {d['last']}: {receipt['calendar']}",
             f"  factor_values: {receipt['factor_values']['rows']:,} rows, {receipt['factor_values']['bytes'] / 1e6:.2f} MB",
             f"  universe: {u['company_dates']:,} company-dates in the index; {u['unlinked_ticker_dates']:,} ticker-dates with no "
             f"company link; {u['panel_rows_with_no_company_factor']:,} of {u['panel_rows']:,} panel rows have no company factor",
             f"  rows known after their own date (must be 0): {receipt['rows_known_after_their_date']}", "",
             f"  {'factor':<24}{'rows':>9}{'cover %':>9}{'1%':>10}{'median':>10}{'99%':>10}"]
    for name, s in receipt["factors"].items():
        lines.append(f"  {name:<24}{s['rows']:>9,}{s['coverage_pct']:>9}{s['p01']:>10}{s['median']:>10}{s['p99']:>10}")
    years = sorted({y for v in receipt["coverage_pct_by_year"].values() for y in v})
    lines += ["", "  coverage % by year", "  " + f"{'factor':<24}" + "".join(f"{y:>7}" for y in years)]
    for name, v in receipt["coverage_pct_by_year"].items():
        lines.append("  " + f"{name:<24}" + "".join(f"{v.get(y, 0):>7}" for y in years))
    waiting = Counter(receipt["not_computed"].values())
    lines += ["", f"  not computed: {dict(waiting)}", f"  labels: {receipt['labels']}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the point-in-time factor table.")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    if args.report:
        print(report(json.loads((OUT / "RECEIPT.json").read_text(encoding="utf-8"))))
        return 0
    print(report(build()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
