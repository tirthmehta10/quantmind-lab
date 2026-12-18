"""
Incremental ingestion: collect what is new, check it, and only then let the tables change.

    .venv-research/bin/python -m research.llm_lab.data.ingest --plan      # what a run would fetch; no network
    .venv-research/bin/python -m research.llm_lab.data.ingest --run       # collect, rebuild in staging, verify, promote
    .venv-research/bin/python -m research.llm_lab.data.ingest --status

A dataset that is built once goes stale the next morning. A dataset that is
updated carelessly is worse: one bad download and every table that depends on
it is quietly wrong. So a daily run has four steps, and the tables only change
in the last one:

    1. COLLECT   Ask the SEC which companies filed something since the last
                 run (one small index file per business day), then fetch fresh
                 files for those companies only. Refresh the small macro and
                 index-membership files. Raw downloads are append-only and
                 hashed (data/store.py); nothing is overwritten in place.
    2. STAGE     Rebuild the reference tables into a separate "staging"
                 folder. The live tables are not touched.
    3. VERIFY    Compare staging with the live tables. History must not
                 shrink, no filing already recorded may disappear, no checked
                 company link may silently change, and nothing may be dated in
                 the future. Any failure stops the run and leaves the live
                 tables exactly as they were.
    4. PROMOTE   Swap the folders. The old tables are kept as "previous", so
                 one step back is always possible.

    A cursor (the last day whose index was read) makes the run resumable and
    repeatable: running twice fetches nothing twice.

WHAT INGESTION NEVER DOES

It never trains, fine-tunes or evaluates a model, and it never rebuilds a
training set. New data lands in the reference tables only. The training sets
(pretrain, sft, rl) are versioned snapshots with receipts and sealed test
splits; a new version of one is a decision a person takes after looking at
what changed. This module does not import the training code at all, and a
test keeps it that way.

Cost of a normal day: one index file (about 1 MB) plus one or two small files
for each universe company that filed (typically 20 to 80 companies, more in
earnings weeks), at two requests a second. Once a week, or whenever
verification fails, the base should be renewed from the SEC's two nightly bulk
archives (about 3 GB): that is a large download and stays a manual decision.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from research.llm_lab.data import tables

LAB = Path(__file__).resolve().parents[1]
STATE_DIR = LAB / "artifacts" / "ingest"
PERIODIC = ("10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT")
EVENT_FORMS = ("8-K", "8-K/A")
APPEND_ONLY = ("filings", "events", "fundamentals", "macro_series")     # tables whose history may only grow
SHRINK_TOLERANCE = 0.001                                                # the SEC occasionally withdraws a fact


def business_days(after: date, until: date) -> list[date]:
    """Weekdays d with after < d <= until. Market holidays are found at fetch time: they have no index file."""
    days, d = [], after + timedelta(days=1)
    while d <= until:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def load_state(state_dir: Path = STATE_DIR) -> dict:
    path = Path(state_dir) / "state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def start_cursor(state: dict, reference: Path) -> date:
    """The last day already covered: the cursor, or (first run) two days before the bulk archive the tables were built from."""
    if state.get("cursor"):
        return date.fromisoformat(state["cursor"])
    receipt = json.loads((Path(reference) / "RECEIPT.json").read_text(encoding="utf-8"))
    return date.fromisoformat(receipt["sec_archive_day"]) - timedelta(days=2)


def universe(reference: Path) -> set[int]:
    con = tables.connect(reference)
    ciks = {r[0] for r in con.execute("SELECT cik FROM security_master").fetchall()}
    con.close()
    return ciks


def changed_companies(index_rows: list[dict], ciks: set[int]) -> dict[int, set[str]]:
    """Universe companies that filed an annual, quarterly or current report: {cik: forms}."""
    changed: dict[int, set[str]] = {}
    for r in index_rows:
        if r["cik"] in ciks and r["form"] in PERIODIC + EVENT_FORMS:
            changed.setdefault(r["cik"], set()).add(r["form"])
    return changed


def plan(today: date, reference: Path = tables.REFERENCE, state_dir: Path = STATE_DIR) -> dict:
    """What a run would do. Reads only local files."""
    cursor = start_cursor(load_state(state_dir), reference)
    days = business_days(cursor, today - timedelta(days=1))                 # today's index is published late in the evening
    return {"cursor": str(cursor), "days_to_scan": [str(d) for d in days], "universe_companies": len(universe(reference)),
            "requests_at_most": len(days) + 2 * len(universe(reference)) + 4,
            "note": "one index per day; then 1 file per company that filed an 8-K, 2 per company that filed a 10-K or 10-Q"}


def collect(client, days: list[date], ciks: set[int], max_companies: int | None = None, refresh_small: Callable | None = None) -> dict:
    """
    Step 1. `client` is a sources.sec_edgar.SecClient (or a stand-in with the same three methods).
    Returns what was fetched and the last day whose index was read.
    """
    from research.llm_lab.data.store import FetchError                       # local import keeps --plan free of network code
    changed: dict[int, set[str]] = {}
    read, missing = [], []
    for day in days:
        try:
            rows = client.daily_index(day)
        except FetchError as exc:
            missing.append({"day": str(day), "why": str(exc)[-60:]})         # a holiday, or not published yet
            continue
        read.append(day)
        for cik, forms in changed_companies(rows, ciks).items():
            changed.setdefault(cik, set()).update(forms)
    chosen = sorted(changed)[:max_companies] if max_companies is not None else sorted(changed)
    facts = 0
    for cik in chosen:
        client.submissions(cik, refresh=True)
        if changed[cik] & set(PERIODIC):                                     # new financial statements
            client.company_facts(cik, refresh=True)
            facts += 1
    if refresh_small:
        refresh_small()
    complete = len(chosen) == len(changed)
    return {"days_read": [str(d) for d in read], "days_without_index": missing, "companies_changed": len(changed),
            "companies_fetched": len(chosen), "company_facts_fetched": facts, "complete": complete,
            "cursor": str(max(read)) if read and complete else None}


def verify(staging: Path, current: Path, now: datetime | None = None) -> list[dict]:
    """Step 3. Every check as {"check", "ok", "detail"}. The run may promote only if all are ok."""
    now = now or datetime.now(timezone.utc)
    new, old = tables.available(staging), tables.available(current)
    checks = []
    add = lambda name, ok, detail: checks.append({"check": name, "ok": bool(ok), "detail": detail})
    missing = sorted(set(old) - set(new))
    add("every table is still there", not missing, f"missing: {missing}" if missing else f"{len(new)} tables")
    for name in APPEND_ONLY:
        if name in old:
            floor = old[name] * (1 - SHRINK_TOLERANCE)
            add(f"{name} did not shrink", new.get(name, 0) >= floor, f"{old[name]:,} -> {new.get(name, 0):,}")
    con = tables.connect(staging)
    attach = lambda table: f"read_parquet('{Path(current) / (table + '.parquet')}')"
    if "filings" in old and "filings" in new:
        lost = tables.scalar(con, f"SELECT count(*) FROM {attach('filings')} o ANTI JOIN filings n USING (cik, accession)")
        add("no recorded filing disappeared", lost == 0, f"{lost:,} filings of the live table are not in staging")
        future = tables.scalar(con, f"SELECT count(*) FROM filings WHERE accepted_at > TIMESTAMP '{now.strftime('%Y-%m-%d %H:%M:%S')}'")
        add("no filing is dated in the future", future == 0, f"{future:,} filings accepted after {now:%Y-%m-%d %H:%M} UTC")
    if "ticker_links" in old and "ticker_links" in new:
        moved = tables.scalar(con, f"""SELECT count(*) FROM {attach('ticker_links')} o JOIN ticker_links n USING (ticker, valid_from)
                                       WHERE o.validation = 'validated' AND o.cik IS DISTINCT FROM n.cik""")
        add("no checked company link changed", moved == 0, f"{moved:,} validated ticker links point to another company")
    con.close()
    return checks


def promote(staging: Path, current: Path) -> Path:
    """Step 4. staging becomes the live folder; the old live folder is kept beside it as 'previous'."""
    staging, current = Path(staging), Path(current)
    previous = current.with_name("previous")
    if previous.exists():
        shutil.rmtree(previous)
    if current.exists():
        current.rename(previous)
    staging.rename(current)
    return previous


def run(today: date, *, collect_fn: Callable[[list[date], set[int]], dict], build_fn: Callable[[Path], dict],
        reference: Path = tables.REFERENCE, state_dir: Path = STATE_DIR, downstream: tuple[Callable[[], dict], ...] = ()) -> dict:
    """
    One ingestion run. collect_fn(days, ciks) does step 1 and build_fn(staging_dir) does step 2; both are passed in
    so that a test can run the whole procedure without the network. Returns the log entry it wrote.
    """
    reference, state_dir = Path(reference), Path(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    state = load_state(state_dir)
    cursor = start_cursor(state, reference)
    days = business_days(cursor, today - timedelta(days=1))
    entry = {"started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "cursor_before": str(cursor), "promoted": False}
    entry["collected"] = collect_fn(days, universe(reference))
    staging = reference.with_name("staging")
    if staging.exists():
        shutil.rmtree(staging)                                               # a leftover from a run that was interrupted
    entry["built"] = {name: t["rows"] for name, t in build_fn(staging)["tables"].items()}
    entry["checks"] = verify(staging, reference)
    if all(c["ok"] for c in entry["checks"]):
        before = tables.available(reference)
        promote(staging, reference)
        entry["promoted"] = True
        entry["rows_added"] = {name: rows - before.get(name, 0) for name, rows in entry["built"].items() if rows != before.get(name, 0)}
        if entry["collected"].get("cursor"):
            state["cursor"] = entry["collected"]["cursor"]
        entry["downstream"] = [step() for step in downstream]                # feature tables only; never a training run
    else:
        entry["rejected_because"] = [c for c in entry["checks"] if not c["ok"]]
        shutil.rmtree(staging)                                               # the live tables were never touched
    state.update(last_run=entry["started_at"], last_result="promoted" if entry["promoted"] else "rejected",
                 runs=state.get("runs", 0) + 1)
    (state_dir / "state.json").write_text(json.dumps(state, indent=1) + "\n", encoding="utf-8")
    entry["cursor_after"] = state.get("cursor", str(cursor))
    with open(state_dir / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")
    return entry


def status(state_dir: Path = STATE_DIR) -> str:
    state, log = load_state(state_dir), Path(state_dir) / "log.jsonl"
    if not state:
        return "no ingestion run yet"
    last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    lines = [f"runs: {state['runs']}   last: {state['last_run']} ({state['last_result']})   cursor: {state.get('cursor', 'not set')}",
             f"  collected: {last['collected']}", f"  rows added: {last.get('rows_added', {})}"]
    lines += [f"  {'ok  ' if c['ok'] else 'FAIL'} {c['check']}: {c['detail']}" for c in last["checks"]]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Incremental ingestion of the reference tables.")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--max-companies", type=int, help="fetch at most this many changed companies (a pilot; the cursor then stays put)")
    args = parser.parse_args(argv)
    today = datetime.now(timezone.utc).date()
    if args.plan:
        print(json.dumps(plan(today), indent=1))
    elif args.run:
        from research.llm_lab.data import build_quant, build_reference, registry
        from research.llm_lab.data.sources import macro, membership, sec_edgar
        from research.llm_lab.data.store import RawStore
        from research.llm_lab.graph import kg
        store = RawStore()
        client = sec_edgar.SecClient(store)

        def small() -> None:                                                 # three small files, replaced whole
            for source in ("sp500_current", "frb_h15", "bls_api"):
                registry.require(source, "quant")
            membership.fetch_current(store, refresh=True)
            macro.fetch_h15(store, refresh=True)
            macro.fetch_bls(store, macro.FIRST_YEAR, today.year, refresh=True)

        entry = run(today, collect_fn=lambda days, ciks: collect(client, days, ciks, args.max_companies, small),
                    build_fn=lambda staging: build_reference.build(store.root, staging),
                    downstream=(lambda: {"quant_rows": build_quant.build()["factor_values"]["rows"]},
                                lambda: {"graph_edges": kg.build()["tables"]["kg_edges"]["rows"]}))
        print(status())
        return 0 if entry["promoted"] else 1
    else:
        print(status())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
