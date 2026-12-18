"""
S&P 500 membership, point in time.

The question a backtest must be able to answer is "which companies were in the
index ON THAT DAY?", not "which are in it now". Using today's list for the
past is survivorship bias: the companies that went bankrupt, shrank or were
bought have been removed from today's list, so a strategy tested on it only
ever meets survivors and looks better than it would have been.

Two sources (see sources.json):
  sp500_membership   every snapshot of the index since 1996 (tickers only)
  sp500_current      today's members with their SEC number (CIK)

    .venv-research/bin/python -m research.llm_lab.data.sources.membership      # print a summary
"""

from __future__ import annotations

import csv
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import quote

from research.llm_lab.data.store import Fetched, RawStore

HISTORY_REVISION = "a2430f2af0c79ddf0748e91de11bdeb1616ab5a7"       # commit of 2026-09-07
HISTORY_FILE = "S&P 500 Historical Components & Changes (Updated).csv"
HISTORY_URL = f"https://raw.githubusercontent.com/fja05680/sp500/{HISTORY_REVISION}/{quote(HISTORY_FILE)}"
CURRENT_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"


def fetch_history(store: RawStore) -> Fetched:
    return store.fetch("sp500_membership", "history.csv", HISTORY_URL, purpose="lookup", max_bytes=20_000_000)


def fetch_current(store: RawStore, name: str = "constituents.csv", refresh: bool = False) -> Fetched:
    return store.fetch("sp500_current", name, CURRENT_URL, purpose="lookup", max_bytes=2_000_000, refresh=refresh)


@dataclass(frozen=True)
class Membership:
    dates: tuple[date, ...]                    # snapshot dates, ascending
    members: tuple[frozenset[str], ...]        # the tickers in the index from dates[i] until dates[i+1]

    @classmethod
    def from_csv(cls, path: str | Path) -> "Membership":
        rows: dict[date, frozenset[str]] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                tickers = frozenset(t.strip().upper() for t in row["tickers"].split(",") if t.strip())
                rows[date.fromisoformat(row["date"].strip())] = tickers
        if not rows:
            raise ValueError(f"{path}: no membership rows")
        ordered = sorted(rows)
        return cls(tuple(ordered), tuple(rows[d] for d in ordered))

    def on(self, day: date) -> frozenset[str]:
        """Members on `day`: the newest snapshot dated on or before it."""
        i = bisect_right(self.dates, day) - 1
        if i < 0:
            raise ValueError(f"{day} is before the first snapshot ({self.dates[0]})")
        return self.members[i]

    def ever(self, start: date, end: date | None = None) -> frozenset[str]:
        """Every ticker that was a member at any time in [start, end]. This is the survivorship-free universe."""
        end = end or self.dates[-1]
        out = set(self.on(start))
        for d, m in zip(self.dates, self.members):
            if start <= d <= end:
                out |= m
        return frozenset(out)

    def changes(self, start: date | None = None, end: date | None = None) -> list[dict]:
        """One entry per snapshot that differs from the one before it."""
        out = []
        for i in range(1, len(self.dates)):
            d = self.dates[i]
            if (start and d < start) or (end and d > end):
                continue
            added, removed = self.members[i] - self.members[i - 1], self.members[i - 1] - self.members[i]
            if added or removed:
                out.append({"date": d, "added": sorted(added), "removed": sorted(removed)})
        return out

    def intervals(self) -> dict[str, list[tuple[date, date | None]]]:
        """
        ticker -> list of [first day in, first day out). The end is None while
        the ticker is still a member in the newest snapshot. A ticker can have
        several intervals: companies leave and come back.
        """
        out: dict[str, list[tuple[date, date | None]]] = {}
        open_since: dict[str, date] = {}
        previous: frozenset[str] = frozenset()
        for d, m in zip(self.dates, self.members):
            for t in m - previous:
                open_since[t] = d
            for t in previous - m:
                out.setdefault(t, []).append((open_since.pop(t), d))
            previous = m
        for t, since in open_since.items():
            out.setdefault(t, []).append((since, None))
        return out


def read_current(path: str | Path) -> list[dict]:
    """Today's members: ticker, name, sector, sub_industry, date_added, cik (int)."""
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append({
                "ticker": row["Symbol"].strip().upper(),
                "name": row["Security"].strip(),
                "sector": row["GICS Sector"].strip(),
                "sub_industry": row["GICS Sub-Industry"].strip(),
                "date_added": row["Date added"].strip(),
                "cik": int(row["CIK"]),
            })
    return out


def coverage(history: Membership, current: list[dict], since: date) -> dict:
    """
    How much of the survivorship-free universe can be linked to SEC filings
    with the current-members table alone. The unlinked tickers are companies
    that have left the index: exactly the ones survivorship bias hides.
    """
    universe = history.ever(since)
    linked = {c["ticker"] for c in current}
    newest = history.members[-1]
    return {
        "since": since.isoformat(),
        "tickers_ever_members": len(universe),
        "tickers_linked_to_cik": len(universe & linked),
        "tickers_not_linked": len(universe - linked),
        "share_linked": len(universe & linked) / len(universe),
        "newest_snapshot": history.dates[-1].isoformat(),
        "in_newest_snapshot_not_in_current_list": sorted(newest - linked),
        "in_current_list_not_in_newest_snapshot": sorted(linked - newest),
    }


def main() -> int:
    store = RawStore()
    history = Membership.from_csv(fetch_history(store).path)
    current = read_current(fetch_current(store).path)
    start = date(2016, 1, 1)
    cov = coverage(history, current, start)
    changes = history.changes(start)
    print(f"snapshots: {len(history.dates)} from {history.dates[0]} to {history.dates[-1]}")
    print(f"members on 2016-01-04: {len(history.on(date(2016, 1, 4)))}   newest snapshot: {len(history.members[-1])}")
    print(f"changes since 2016: {len(changes)} dates, {sum(len(c['added']) for c in changes)} additions, "
          f"{sum(len(c['removed']) for c in changes)} removals")
    for k, v in cov.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
