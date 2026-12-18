"""
The reference tables: who the companies are, what they filed, what they reported, and when.

    .venv-research/bin/python -m research.llm_lab.data.build_reference            # build
    .venv-research/bin/python -m research.llm_lab.data.build_reference --report   # counts and coverage

Reads only files already in data/downloads (no network):
    S&P 500 membership snapshots, the current S&P 500 list, the SEC ticker file,
    the two SEC bulk archives (submissions, company facts), Federal Reserve H.15, BLS.
Writes artifacts/datasets/reference/v1/*.parquet, each against its contract
(data/contracts.py), plus RECEIPT.json and unresolved_tickers.json.

THE HARD PART IS IDENTITY. The membership history is a list of TICKERS per
day. SEC data is keyed by CIK, the company's permanent number. A ticker is a
label that gets renamed (FB became META), reused by another company years
later, and removed from the SEC's ticker file the day a company is delisted.
So "which company was XLNX in 2017?" needs evidence, and the builder accepts
only three kinds:

  current_list      today's S&P 500 list gives the ticker's CIK
  document_prefix   companies name their report files after their ticker
                    ("xlnx-20220101.htm"); a company whose 10-K/10-Q files
                    carried the prefix during the membership interval
  sec_ticker_file   the SEC's own file of current tickers

Every candidate must also have been filing periodic reports DURING the
membership interval, which is what protects against a reused ticker. Two
agreeing kinds make a link "validated", one makes it "unverified", competing
candidates make it a "conflict" and no link is written. A ticker with no
evidence stays unresolved and is listed by name: an unlinked company is
missing data, a wrongly linked company is wrong data.

Why this matters for a model: dropping the companies that are hard to link
(mostly the ones that were acquired, merged or went bankrupt) is exactly
survivorship bias. The receipt therefore reports coverage as the share of
member-DAYS that are linked, year by year.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from research.llm_lab.data import contracts, registry, tables
from research.llm_lab.data.sources import macro, membership, sec_edgar
from research.llm_lab.data.store import RawStore

SINCE = date(2016, 1, 1)                    # the universe starts here
FILINGS_SINCE = date(2015, 1, 1)            # one extra year, so 2016 has a "same quarter last year"
PERIODIC = frozenset({"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT"})
KEPT_FORMS = PERIODIC | {"8-K", "8-K/A"}
NEW_YORK = ZoneInfo("America/New_York")
_PREFIX = re.compile(r"^([a-z]{1,6})[-_](?:10-?[kq][-_]?)?(?:\d{8}|\d{6})")


def document_prefix(name: str) -> str | None:
    """'xlnx-20220101.htm' -> 'xlnx'; 'twtr-10q_20150930.htm' -> 'twtr'; 'd17062d10k.htm' -> None"""
    match = _PREFIX.match((name or "").lower())
    return match.group(1) if match else None


def ticker_key(ticker: str) -> str:
    """BRK.B -> brkb: the form a ticker takes inside a file name."""
    return re.sub(r"[^a-z]", "", ticker.lower())


def session_of(accepted_utc: datetime) -> str:
    """Where the acceptance time falls in the New York trading day, by the clock only (holidays are not known here)."""
    local = accepted_utc.astimezone(NEW_YORK)
    minutes = local.hour * 60 + local.minute
    return "before_open" if minutes < 9 * 60 + 30 else "market_hours" if minutes < 16 * 60 else "after_close"


def parse_accepted(text: str) -> datetime | None:
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


# ------------------------------------------------------------ periodic scan
def scan_periodic(archive: sec_edgar.BulkArchive, ciks: set[int], since: date = FILINGS_SINCE) -> dict[int, list[tuple]]:
    """For each company: its periodic reports as (filed, form, file-name prefix or None), oldest first."""
    out = {}
    for cik in sorted(ciks):
        rows = sec_edgar.full_filing_index(archive, cik, since, PERIODIC)
        if rows:
            out[cik] = [(r["filed"], r["form"], document_prefix(r["document"])) for r in rows]
    return out


def reports_in(periodic: list[tuple], start: date, end: date, prefix: str | None = None) -> int:
    return sum(1 for filed, _, p in periodic if start <= filed <= end and (prefix is None or p == prefix))


# ---------------------------------------------------------------- identity
def resolve(ticker: str, start: date, end: date | None, *, today: date, current: dict[str, int], sec_tickers: dict[str, int],
            periodic: dict[int, list[tuple]], by_prefix: dict[str, set[int]], proxies=None) -> dict:
    """
    One ticker during one membership interval -> a link row (cik may be None).
    proxies(cik, start, end) -> number of proxy statements (form DEF 14A) the company sent to shareholders in that
    time. It settles the common tie between a listed parent and the subsidiary it files joint reports with: only a
    company with public shareholders sends proxy statements.
    """
    first, last = max(start, SINCE), (end or today)
    margin = timedelta(days=200)
    expected = max(1, int(0.5 * (last - first).days / 91))              # half the quarters, at least one report

    def active(cik: int) -> int:
        n = reports_in(periodic.get(cik, []), first - margin, last + margin)
        return n if n >= expected else 0

    key = ticker_key(ticker)
    named = {cik: reports_in(periodic[cik], first - margin, last + margin, key) for cik in by_prefix.get(key, ())}
    named = {cik: n for cik, n in named.items() if n >= 2 and active(cik)}
    listed = current.get(ticker)
    on_file = sec_tickers.get(ticker.replace(".", "-"))
    row = {"ticker": ticker, "valid_from": start, "valid_to": end, "source": "sec_edgar"}

    def link(cik: int, method: str, support: list[str], agreeing: int) -> dict:
        return {**row, "cik": cik, "method": method, "evidence": "; ".join(support),
                "validation": "validated" if agreeing >= 2 else "unverified"}

    if listed and active(listed):
        support = [f"S&P 500 list gives CIK {listed}", f"{active(listed)} periodic reports in the interval"]
        agree = 1
        if listed in named:
            support.append(f"{named[listed]} report files named '{key}-...'")
            agree += 1
        if on_file == listed:
            support.append("SEC ticker file agrees")
            agree += 1
        return link(listed, "current_list", support, agree)
    if named:
        ranked = sorted(named.items(), key=lambda kv: -kv[1])
        chosen, extra = None, []
        if on_file in named:
            chosen, extra = on_file, ["SEC ticker file agrees"]
        elif len(ranked) == 1 or ranked[0][1] >= 3 * ranked[1][1]:
            chosen = ranked[0][0]
        elif proxies is not None:
            holders = [cik for cik, _ in ranked if proxies(cik, first - margin, last + margin)]
            if len(holders) == 1:
                chosen = holders[0]
                extra = [f"the only one of {len(ranked)} companies sharing these files that sent proxy statements to shareholders"]
        if chosen is not None:
            support = [f"{named[chosen]} report files named '{key}-...' in the interval",
                       f"{active(chosen)} periodic reports in the interval", *extra]
            return link(chosen, "document_prefix", support, 2 if on_file == chosen else 1)
        return {**row, "cik": None, "method": "none", "validation": "conflict",
                "evidence": "several companies used this file-name prefix in the interval: "
                            + ", ".join(f"CIK {c} ({n} files)" for c, n in ranked[:4])}
    if on_file and active(on_file):
        return link(on_file, "sec_ticker_file", [f"SEC ticker file gives CIK {on_file}",
                                                 f"{active(on_file)} periodic reports in the interval"], 1)
    reasons = []
    if listed:
        reasons.append(f"the S&P 500 list's CIK {listed} filed too few reports in the interval (ticker reused?)")
    if on_file:
        reasons.append(f"the SEC ticker file's CIK {on_file} filed too few reports in the interval (ticker reused?)")
    return {**row, "cik": None, "method": "none", "validation": "unresolved",
            "evidence": "; ".join(reasons) or "not in today's lists and no company used the ticker as a file-name prefix"}


# ------------------------------------------------------------------- build
def fresher_than_archive(store: RawStore, folder: str) -> dict[int, Path]:
    """
    Per-company SEC files (folder "submissions" or "companyfacts") downloaded AFTER the bulk archive of the same
    kind: {cik: path}. Only these may take precedence over the archive; an older single file would hide newer data.
    """
    rows = store.manifest("sec_edgar")
    archive_at = max((r["fetched_at"] for r in rows if r["name"] == f"bulk/{folder}.zip"), default="")
    newest: dict[int, Path] = {}
    for r in rows:
        name = r["name"]
        if name.startswith(f"{folder}/CIK") and name.endswith(".json") and r["fetched_at"] > archive_at:
            newest[int(name[len(folder) + 4:len(folder) + 14])] = store.path("sec_edgar", name)
    return {cik: path for cik, path in newest.items() if path.exists()}


def build(downloads: Path, out: Path = tables.REFERENCE, today: date | None = None) -> dict:
    started = time.time()
    store = RawStore(downloads)
    for source in ("sp500_membership", "sp500_current", "sec_edgar", "frb_h15", "bls_api"):
        registry.require(source, "quant")                                   # the licence gate, once per source
    history = membership.Membership.from_csv(store.path("sp500_membership", "history.csv"))
    today = today or history.dates[-1]
    current_rows = membership.read_current(store.path("sp500_current", "constituents.csv"))
    current = {r["ticker"]: r["cik"] for r in current_rows}
    gics = {r["cik"]: r for r in current_rows}
    sec_tickers = sec_edgar.parse_tickers(json.loads(store.path("sec_edgar", "company_tickers.json").read_text(encoding="utf-8")))
    submissions = sec_edgar.BulkArchive(store.path("sec_edgar", "bulk/submissions.zip"), fresher_than_archive(store, "submissions"))
    facts = sec_edgar.BulkArchive(store.path("sec_edgar", "bulk/companyfacts.zip"), fresher_than_archive(store, "companyfacts"))
    archive_day = max((date.fromisoformat(r["fetched_at"][:10]) for r in store.manifest("sec_edgar")
                       if r["name"] == "bulk/submissions.zip"), default=today)

    # 1. every company with financial data: its periodic reports and the prefixes of their file names
    with_facts = facts.ciks()
    periodic = scan_periodic(submissions, with_facts & submissions.ciks())
    by_prefix: dict[str, set[int]] = defaultdict(set)
    for cik, rows in periodic.items():
        for prefix in {p for _, _, p in rows if p}:
            by_prefix[prefix].add(cik)

    # 2. identity: one link per ticker and membership interval since 2016
    proxy_dates: dict[int, list[date]] = {}

    def proxies(cik: int, start: date, end: date) -> int:
        if cik not in proxy_dates:
            proxy_dates[cik] = [r["filed"] for r in sec_edgar.full_filing_index(submissions, cik, FILINGS_SINCE, frozenset({"DEF 14A"}))]
        return sum(1 for filed in proxy_dates[cik] if start <= filed <= end)

    links = []
    for ticker, spans in sorted(history.intervals().items()):
        for start, end in spans:
            if end is None or end > SINCE:
                links.append(resolve(ticker, start, end, today=today, current=current, sec_tickers=sec_tickers,
                                     periodic=periodic, by_prefix=by_prefix, proxies=proxies))
    universe = sorted({l["cik"] for l in links if l["cik"]})
    counts = [tables.write("ticker_links", links, out)]
    counts.append(tables.write("index_membership", (
        {"index_id": "sp500", "ticker": l["ticker"], "cik": l["cik"], "start": l["valid_from"], "end": l["valid_to"],
         "source": "sp500_membership"} for l in links), out))

    # 3. companies, filings and 8-K events
    master, filing_rows, event_rows, clock = [], [], [], Counter()
    for cik in universe:
        meta = submissions.read(cik)
        master.append({"cik": cik, "name": meta["name"], "sic": meta.get("sic") or None,
                       "sic_description": meta.get("sicDescription") or None,
                       "fiscal_year_end": meta.get("fiscalYearEnd") or None,
                       "current_tickers": ",".join(meta.get("tickers") or []) or None,
                       "gics_sector": gics.get(cik, {}).get("sector"), "gics_sub_industry": gics.get(cik, {}).get("sub_industry"),
                       "has_xbrl_facts": cik in with_facts, "as_of": archive_day, "source": "sec_edgar"})
        seen = set()
        for r in sec_edgar.full_filing_index(submissions, cik, FILINGS_SINCE, KEPT_FORMS):
            accepted = parse_accepted(r["accepted"])
            if r["accession"] in seen or accepted is None:
                continue
            seen.add(r["accession"])
            local = accepted.astimezone(NEW_YORK)
            late = local.hour * 60 + local.minute > 17 * 60 + 30            # after 17:30 the SEC dates a filing the next business day
            clock["consistent" if (r["filed"] > local.date()) == late or local.weekday() >= 5 else "inconsistent"] += 1
            stamp = accepted.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            filing_rows.append({"cik": cik, "accession": r["accession"], "form": r["form"], "filed": r["filed"],
                                "accepted_at": stamp, "period": r["period"], "items": ",".join(r["items"]) or None,
                                "primary_document": r["document"] or None, "size": r["size"], "source": "sec_edgar"})
            if r["form"] == "8-K":
                for item in sorted(set(r["items"])):                          # a filing can list an item twice
                    if item in contracts.EIGHT_K_EVENTS:
                        # The company is part of the id: a parent and its subsidiary can file one 8-K jointly.
                        event_rows.append({"event_id": f"{cik}:{r['accession']}:{item}", "cik": cik,
                                           "event_type": contracts.EIGHT_K_EVENTS[item], "occurred_on": r["period"],
                                           "known_at": stamp, "session": session_of(accepted), "evidence": r["accession"],
                                           "validation": "validated", "source": "sec_edgar"})
    counts.append(tables.write("security_master", master, out))
    counts.append(tables.write("filings", filing_rows, out))
    counts.append(tables.write("events", event_rows, out))

    # 4. fundamentals: every reported version of every chosen tag, with the day it was filed
    def fundamental_rows():
        seen = set()
        for cik in universe:
            doc = facts.read(cik)
            if doc is None:
                continue
            for concept, tags in contracts.CONCEPTS.items():
                for tag in tags:
                    for taxonomy in ("us-gaap", "dei"):
                        for unit, observations in doc.get("facts", {}).get(taxonomy, {}).get(tag, {}).get("units", {}).items():
                            for o in observations:
                                key = (cik, tag, unit, o.get("start"), o.get("end"), o.get("accn"))
                                if "filed" not in o or "end" not in o or key in seen:
                                    continue
                                seen.add(key)
                                yield {"cik": cik, "concept": concept, "tag": tag, "unit": unit, "period_start": o.get("start"),
                                       "period_end": o["end"], "value": o["val"], "filing_fiscal_year": o.get("fy"),
                                       "filing_fiscal_period": o.get("fp"), "form": o.get("form"), "filed": o["filed"],
                                       "accession": o.get("accn"), "source": "sec_edgar"}
    counts.append(tables.write("fundamentals", fundamental_rows(), out))

    # 5. macro series with their release dates
    counts.append(tables.write("macro_series", (
        {**r, "source": "frb_h15" if r["series"].startswith("tsy_") else "bls_api"} for r in macro.load(store)), out))

    unresolved = [{"ticker": l["ticker"], "from": str(l["valid_from"]), "to": str(l["valid_to"]) if l["valid_to"] else None,
                   "status": l["validation"], "why": l["evidence"]} for l in links if not l["cik"]]
    (out / "unresolved_tickers.json").write_text(json.dumps(unresolved, indent=1) + "\n", encoding="utf-8")
    receipt = {
        "dataset": "reference", "version": "v1", "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.time() - started, 1), "universe_since": str(SINCE), "membership_until": str(history.dates[-1]),
        "sec_archive_day": str(archive_day), "companies_scanned_for_prefixes": len(periodic),
        "fresher_company_files_used": {"submissions": len(submissions.overlay), "companyfacts": len(facts.overlay)},
        "tables": {c["table"]: {"rows": c["rows"], "bytes": c["bytes"]} for c in counts},
        "links": {"intervals": len(links), "tickers": len({l["ticker"] for l in links}),
                  "by_method": dict(Counter(l["method"] for l in links)),
                  "by_validation": dict(Counter(l["validation"] for l in links)),
                  "companies": len(universe), "unresolved_tickers": len({u["ticker"] for u in unresolved})},
        "acceptance_clock_check": dict(clock),
        "coverage": coverage(out, history),
        "licence": registry.licence_summary(["sp500_membership", "sp500_current", "sec_edgar", "frb_h15", "bls_api"]),
    }
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return receipt


def coverage(out: Path, history: membership.Membership) -> dict:
    """Year by year: how much of the real, point-in-time index is linked and has data. Counted in member-days."""
    con = tables.connect(out)
    rows = tables.query(con, """
        WITH days AS (SELECT unnest(generate_series(DATE '2016-01-01', ?::DATE, INTERVAL 1 DAY))::DATE AS day),
        member_days AS (
            SELECT year(d.day) AS year, m.ticker, m.cik, d.day
            FROM days d JOIN index_membership m ON m.start <= d.day AND (m."end" IS NULL OR d.day < m."end")),
        with_facts AS (SELECT DISTINCT cik FROM fundamentals),
        with_filings AS (SELECT DISTINCT cik FROM filings WHERE form IN ('10-K', '10-Q'))
        SELECT year, count(*) AS member_days, count(DISTINCT ticker) AS tickers,
               round(100.0 * count(md.cik) / count(*), 2) AS linked_pct,
               round(100.0 * count(f.cik) / count(*), 2) AS with_fundamentals_pct,
               round(100.0 * count(g.cik) / count(*), 2) AS with_reports_pct
        FROM member_days md LEFT JOIN with_facts f ON f.cik = md.cik LEFT JOIN with_filings g ON g.cik = md.cik
        GROUP BY year ORDER BY year""", [history.dates[-1]])
    con.close()
    return {str(r["year"]): {k: (float(v) if k.endswith("pct") else v) for k, v in r.items() if k != "year"} for r in rows}


def report(receipt: dict) -> str:
    lines = [f"reference {receipt['version']}  built {receipt['built_at']} in {receipt['seconds']} s", "",
             f"{'table':<20}{'rows':>12}{'MB':>9}"]
    lines += [f"{name:<20}{t['rows']:>12,}{t['bytes'] / 1e6:>9.2f}" for name, t in receipt["tables"].items()]
    k = receipt["links"]
    lines += ["", f"identity: {k['tickers']} tickers in {k['intervals']} membership intervals since {receipt['universe_since']} "
                  f"-> {k['companies']} companies; {k['unresolved_tickers']} tickers not linked",
              f"  by method      {k['by_method']}", f"  by validation  {k['by_validation']}", "",
              f"{'year':<6}{'tickers':>8}{'member-days':>13}{'linked %':>10}{'fundamentals %':>16}{'reports %':>11}"]
    lines += [f"{year:<6}{c['tickers']:>8}{c['member_days']:>13,}{c['linked_pct']:>10.2f}{c['with_fundamentals_pct']:>16.2f}"
              f"{c['with_reports_pct']:>11.2f}" for year, c in receipt["coverage"].items()]
    lines += ["", f"acceptance time vs filing date (UTC reading of the timestamps): {receipt['acceptance_clock_check']}"]
    return "\n".join(lines)


def main(argv=None) -> int:
    from research.llm_lab.data.store import DOWNLOADS

    parser = argparse.ArgumentParser(description="Build the point-in-time reference tables from downloaded files.")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    if args.report:
        print(report(json.loads((tables.REFERENCE / "RECEIPT.json").read_text(encoding="utf-8"))))
        return 0
    print(report(build(DOWNLOADS)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
