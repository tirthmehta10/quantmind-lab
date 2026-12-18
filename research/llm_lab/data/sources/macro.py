"""
Macroeconomic series from their publishers.

FRED would be the convenient place to get all of these, but its terms forbid
using it to develop or train machine-learning systems (see "fred" in
sources.json). The same numbers are public-domain at the source:

  frb_h15   Federal Reserve Board, H.15: daily Treasury constant-maturity yields
  bls_api   Bureau of Labor Statistics: monthly consumer prices, unemployment, payrolls

Every row carries TWO dates:
  date       the period the number describes
  known_on   the first day a model may use it

They differ because data are published late. October's consumer price index
comes out in mid November; a model that uses it on 31 October has seen the
future (look-ahead bias). Without revision history (ALFRED was the source for
that and is off limits) the lab uses fixed, cautious rules:

  daily yields      usable from the SECOND weekday after their own day
  monthly series    usable from the last day of the FOLLOWING month

Why two weekdays for a yield. The Treasury describes these rates as taken from
quotes at about 3:30 pm New York time. The Board's H.15 file, which is what we
download, carries a day's rates on the following business day; we could not
confirm the hour. A morning forecast on that following day might therefore be
made before our own source showed the number. One more day is safe under
either reading, and for a slow series it costs nothing. Late is safe; early is
a leak. US holidays are not modelled: after a holiday the stamp can be a day
early relative to the Board's file.

    .venv-research/bin/python -m research.llm_lab.data.sources.macro      # fetch and summarise
"""

from __future__ import annotations

import csv
import json
from bisect import bisect_right
from datetime import date, timedelta
from pathlib import Path

from research.llm_lab.data.store import Fetched, RawStore

# History starts two years before the universe does (2016). A year-over-year change on the first date needs it:
# at the end of January 2016 the newest usable price index is November 2015's, and its partner is November 2014's.
FIRST_YEAR = 2014

# The Board's download address for the "Treasury constant maturities" package of release H.15.
H15_URL = ("https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&series=bf17364827e38702b42a58cf8eaa3f78"
           f"&lastobs=&from=01/01/{FIRST_YEAR}&to=12/31/2030&filetype=csv&label=include&layout=seriescolumn")
H15_NAMES = {
    "RIFLGFCM01_N.B": "tsy_1m", "RIFLGFCM03_N.B": "tsy_3m", "RIFLGFCM06_N.B": "tsy_6m",
    "RIFLGFCY01_N.B": "tsy_1y", "RIFLGFCY02_N.B": "tsy_2y", "RIFLGFCY03_N.B": "tsy_3y",
    "RIFLGFCY05_N.B": "tsy_5y", "RIFLGFCY07_N.B": "tsy_7y", "RIFLGFCY10_N.B": "tsy_10y",
    "RIFLGFCY20_N.B": "tsy_20y", "RIFLGFCY30_N.B": "tsy_30y",
}

BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"
BLS_SERIES = {
    "CUUR0000SA0": "cpi_all_nsa",            # consumer prices, all items, not seasonally adjusted (never revised)
    "CUUR0000SA0L1E": "cpi_core_nsa",        # the same without food and energy
    "LNS14000000": "unemployment_rate",      # seasonally adjusted; small yearly revisions
    "CES0000000001": "payrolls_thousands",   # seasonally adjusted; revised in the two following months
}
BLS_YEARS_PER_REQUEST = 10                   # limit of the keyless version-1 interface


def fetch_h15(store: RawStore, name: str = "h15.csv", refresh: bool = False) -> Fetched:
    return store.fetch("frb_h15", name, H15_URL, purpose="quant", max_bytes=5_000_000, refresh=refresh)


def fetch_bls(store: RawStore, start_year: int, end_year: int, refresh: bool = False) -> list[Fetched]:
    out = []
    for first in range(start_year, end_year + 1, BLS_YEARS_PER_REQUEST):
        last = min(first + BLS_YEARS_PER_REQUEST - 1, end_year)
        body = json.dumps({"seriesid": list(BLS_SERIES), "startyear": str(first), "endyear": str(last)}).encode()
        out.append(store.fetch("bls_api", f"bls_{first}_{last}.json", BLS_URL, purpose="quant", max_bytes=5_000_000,
                               headers={"Content-Type": "application/json"}, data=body, refresh=refresh))
    return out


def next_weekday(day: date) -> date:
    step = {4: 3, 5: 2}.get(day.weekday(), 1)          # Friday -> Monday, Saturday -> Monday, otherwise tomorrow
    return day + timedelta(days=step)


def yield_usable_from(day: date) -> date:
    """The first morning a daily yield may be used: two weekdays after the day it describes."""
    return next_weekday(next_weekday(day))


def end_of_following_month(day: date) -> date:
    first_of_month_after_next = date(day.year + (day.month + 1) // 12, (day.month + 1) % 12 + 1, 1)
    return first_of_month_after_next - timedelta(days=1)


def parse_h15(path: str | Path) -> list[dict]:
    """Rows {series, date, value, known_on}. "ND" (no data: holidays) is skipped."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = next(i for i, r in enumerate(rows) if r and r[0].strip() == "Time Period")
    names = [H15_NAMES.get(col.strip()) for col in rows[header][1:]]
    out = []
    for r in rows[header + 1:]:
        if not r or not r[0].strip():
            continue
        day = date.fromisoformat(r[0].strip())
        for name, cell in zip(names, r[1:]):
            cell = cell.strip()
            if name and cell and cell != "ND":
                out.append({"series": name, "date": day, "value": float(cell), "known_on": yield_usable_from(day)})
    return out


def parse_bls(path: str | Path) -> list[dict]:
    """Rows {series, date (first day of the month), value, known_on}. Annual averages (M13) are skipped."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("status") != "REQUEST_SUCCEEDED":
        raise ValueError(f"{path}: BLS answered {doc.get('status')}: {doc.get('message')}")
    out = []
    for s in doc["Results"]["series"]:
        name = BLS_SERIES.get(s["seriesID"])
        for obs in s["data"]:
            period, value = obs["period"], obs["value"].strip()
            if not name or not period.startswith("M") or period == "M13" or value in ("", "-"):
                continue
            day = date(int(obs["year"]), int(period[1:]), 1)
            out.append({"series": name, "date": day, "value": float(value), "known_on": end_of_following_month(day)})
    return out


class PointInTime:
    """as_of(series, day): the newest value that was already known on `day`."""

    def __init__(self, rows: list[dict]) -> None:
        self._by_series: dict[str, tuple[list[date], list[dict]]] = {}
        grouped: dict[str, list[dict]] = {}
        for r in rows:
            grouped.setdefault(r["series"], []).append(r)
        for name, rs in grouped.items():
            rs.sort(key=lambda r: (r["known_on"], r["date"]))
            self._by_series[name] = ([r["known_on"] for r in rs], rs)

    def series(self) -> list[str]:
        return sorted(self._by_series)

    def as_of(self, series: str, day: date) -> dict | None:
        known, rows = self._by_series[series]
        i = bisect_right(known, day) - 1
        return rows[i] if i >= 0 else None


def load(store: RawStore) -> list[dict]:
    """
    Every macro row already in the store (nothing is downloaded here). When
    the same (series, date) is in several stored files, the file downloaded
    last wins, so a refreshed download replaces revised values.
    """
    seen: dict[tuple[str, date], dict] = {}
    for source, parse in (("frb_h15", parse_h15), ("bls_api", parse_bls)):
        newest = {r["name"]: r for r in store.manifest(source)}          # one line per file: its newest download
        for row in sorted(newest.values(), key=lambda r: r["fetched_at"]):
            for obs in parse(store.path(source, row["name"])):
                seen[(obs["series"], obs["date"])] = obs
    return list(seen.values())


def main() -> int:
    store = RawStore()
    fetch_h15(store)
    fetch_bls(store, FIRST_YEAR, date.today().year)
    rows = load(store)
    by = {}
    for r in rows:
        by.setdefault(r["series"], []).append(r)
    for name in sorted(by):
        rs = sorted(by[name], key=lambda r: r["date"])
        print(f"{name:20s} {len(rs):5d} values  {rs[0]['date']} .. {rs[-1]['date']}   latest {rs[-1]['value']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
