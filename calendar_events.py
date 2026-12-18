"""
The day's scheduled catalysts: economic releases and notable earnings.

Sourcing strategy (three tiers, degrading gracefully)
----------------------------------------------------
1. Nasdaq's public calendar JSON (no key, needs a browser-ish User-Agent).
   Best data when it works: real release times, consensus, and prior.
2. yfinance earnings dates for a small mega-cap watchlist — covers the names
   people actually care about when tier 1 is down.
3. A rules-based skeleton of the recurring US releases whose timing is fixed by
   convention (jobless claims every Thursday, payrolls first Friday, EIA
   inventories Wednesday). Never wrong, just incomplete — and honest about it.

Plus `econ_calendar.json`, an optional file you can drop in the repo root to
pin known one-off dates (FOMC, CPI). If present it is merged in at tier 0.
"""

from __future__ import annotations

import calendar
import datetime as dt
import json
import os
from dataclasses import dataclass

import requests

import config
from utils import log, retry

_NASDAQ_HEADERS = {
    # Nasdaq's endpoint returns 403 to a default python-requests UA.
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
}

# Only surface earnings from names large enough to be conversation-worthy.
_MIN_EARNINGS_MARKET_CAP = 50_000_000_000  # $50bn
_MAX_EARNINGS_SHOWN = 5
_MAX_EVENTS_SHOWN = 5


@dataclass
class Event:
    time_label: str      # e.g. "8:30a" or "" when the time is unknown
    name: str
    detail: str = ""     # e.g. "cons. 0.2%"

    def render(self) -> str:
        head = f"{self.time_label} " if self.time_label else ""
        tail = f" · {self.detail}" if self.detail else ""
        return f"{head}{self.name}{tail}".strip()


@dataclass
class Earnings:
    symbol: str
    when: str = ""       # "BMO" (before open) / "AMC" (after close)

    def render(self) -> str:
        return f"{self.symbol}{f' ({self.when})' if self.when else ''}"


# --------------------------------------------------------------------------- #
#  Tier 0 — user-pinned calendar file
# --------------------------------------------------------------------------- #
def _pinned_events(day: dt.date) -> list[Event]:
    """Read optional econ_calendar.json: {"2026-08-12": ["8:30a CPI", ...]}."""
    path = os.path.join(os.path.dirname(__file__), "econ_calendar.json")
    if not os.path.exists(path):
        return []
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not read econ_calendar.json: %s", exc)
        return []
    entries = data.get(day.isoformat(), [])
    return [Event(time_label="", name=str(e)) for e in entries if e]


# --------------------------------------------------------------------------- #
#  Tier 1 — Nasdaq public calendar
# --------------------------------------------------------------------------- #
@retry(attempts=2, what="Nasdaq calendar")
def _nasdaq_json(path: str, day: dt.date) -> dict:
    url = f"https://api.nasdaq.com/api/calendar/{path}?date={day.isoformat()}"
    response = requests.get(url, headers=_NASDAQ_HEADERS, timeout=config.HTTP_TIMEOUT)
    response.raise_for_status()
    return response.json() or {}


# The releases that actually move the tape. Anything matching tier 1 is shown
# first; a day with CPI on it should never be crowded out by a housing revision.
_TIER1_KEYWORDS = (
    "cpi", "consumer price", "ppi", "producer price", "pce",
    "nonfarm payroll", "employment situation", "unemployment rate",
    "fomc", "interest rate decision", "fed interest rate", "beige book",
    "powell", "fed chair", "gdp", "retail sales", "ism ",
    "jobless claims", "consumer confidence", "consumer sentiment",
    "durable goods", "jolts", "adp employment", "trade balance",
)
_TIER2_KEYWORDS = (
    "fed ", "housing starts", "building permits", "existing home",
    "new home sales", "industrial production", "capacity utilization",
    "auction", "inventories", "factory orders", "leading index",
)
# Long-tail noise: per-country OPEC production lines, unit-level detail rows.
_EVENT_BLOCKLIST = (
    "opec crude oil production",
    "(barrel)",
    "redbook",
    "api weekly",
)


def _event_score(name: str) -> int:
    lowered = name.lower()
    if any(term in lowered for term in _EVENT_BLOCKLIST):
        return 0
    if any(term in lowered for term in _TIER1_KEYWORDS):
        return 3
    if any(term in lowered for term in _TIER2_KEYWORDS):
        return 2
    return 1


def _clean_value(raw) -> str:
    """Nasdaq uses '', ' ', '-' and 'n/a' interchangeably for 'no figure'."""
    text = str(raw or "").strip()
    return "" if text in {"", "-", "--", "n/a", "N/A"} else text


def _nasdaq_econ(day: dt.date) -> list[Event]:
    payload = _nasdaq_json("economicevents", day)
    rows = ((payload.get("data") or {}).get("rows")) or []

    scored: list[tuple[int, Event]] = []
    for row in rows:
        if (row.get("country") or "").strip() not in {"United States", "US", ""}:
            continue
        name = (row.get("eventName") or "").strip()
        if not name:
            continue
        score = _event_score(name)
        if score == 0:
            continue

        detail_bits = []
        consensus = _clean_value(row.get("consensus"))
        previous = _clean_value(row.get("previous"))
        if consensus:
            detail_bits.append(f"cons. {consensus}")
        if previous:
            detail_bits.append(f"prev {previous}")

        scored.append(
            (
                score,
                Event(
                    time_label=_shorten_time(row.get("gmt") or row.get("time") or ""),
                    name=name,
                    detail=", ".join(detail_bits),
                ),
            )
        )

    # If anything tier-1 is scheduled, drop the long tail entirely — a brief
    # listing "CPI" plus four filler lines reads worse than one listing "CPI".
    if any(score >= 3 for score, _ in scored):
        scored = [pair for pair in scored if pair[0] >= 2]

    scored.sort(key=lambda pair: (-pair[0], pair[1].time_label))
    return [event for _, event in scored]


def _nasdaq_earnings(day: dt.date) -> list[Earnings]:
    payload = _nasdaq_json("earnings", day)
    rows = ((payload.get("data") or {}).get("rows")) or []
    scored: list[tuple[float, Earnings]] = []
    for row in rows:
        symbol = (row.get("symbol") or "").strip().upper()
        if not symbol:
            continue
        cap = _parse_money(row.get("marketCap"))
        # No cap figure means we cannot tell a mega-cap from a shell company,
        # and an unrecognisable ticker in the brief is worse than a short list.
        if cap is None or cap < _MIN_EARNINGS_MARKET_CAP:
            continue
        when = ""
        raw_time = (row.get("time") or "").lower()
        if "before" in raw_time or "pre" in raw_time:
            when = "BMO"
        elif "after" in raw_time or "post" in raw_time:
            when = "AMC"
        scored.append((cap or 0.0, Earnings(symbol=symbol, when=when)))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [earnings for _, earnings in scored]


def _parse_money(raw) -> float | None:
    """'$1,234,567,890' -> 1234567890.0"""
    if raw in (None, "", "N/A"):
        return None
    try:
        return float(str(raw).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def _shorten_time(raw: str) -> str:
    """'08:30 ET' / '8:30 AM' / '14:00' -> '8:30a' / '8:30a' / '2:00p'"""
    text = (raw or "").strip().upper().replace(" ET", "").strip()
    if not text:
        return ""

    for suffix, short in (("AM", "a"), ("PM", "p")):
        if suffix in text:
            head = text.split(suffix)[0].strip()
            return f"{head.lstrip('0')}{short}"

    # Bare 24-hour clock, e.g. "14:00".
    if ":" in text:
        hour_text, _, minute_text = text.partition(":")
        try:
            hour = int(hour_text)
        except ValueError:
            return text
        meridiem = "a" if hour < 12 else "p"
        display_hour = hour % 12 or 12
        return f"{display_hour}:{minute_text[:2]}{meridiem}"

    return text


# --------------------------------------------------------------------------- #
#  Tier 2 — yfinance mega-cap earnings watchlist
# --------------------------------------------------------------------------- #
_EARNINGS_WATCHLIST = [
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "JPM",
    "WMT", "COST", "HD", "LLY", "UNH", "XOM", "NFLX", "AMD", "ORCL", "CRM",
    "DIS", "BAC", "V", "MA", "PG", "KO", "PEP", "INTC", "MU", "GS", "TGT",
]


def _yfinance_earnings(day: dt.date) -> list[Earnings]:
    try:
        import yfinance as yf
    except ImportError:
        return []

    found: list[Earnings] = []
    for symbol in _EARNINGS_WATCHLIST:
        try:
            cal = yf.Ticker(symbol).calendar
            dates = []
            if isinstance(cal, dict):
                dates = cal.get("Earnings Date") or []
            elif cal is not None and hasattr(cal, "loc") and "Earnings Date" in getattr(cal, "index", []):
                dates = list(cal.loc["Earnings Date"])
            for value in dates if isinstance(dates, (list, tuple)) else [dates]:
                as_date = getattr(value, "date", lambda: value)()
                if as_date == day:
                    found.append(Earnings(symbol=symbol))
                    break
        except Exception:  # noqa: BLE001 - a single ticker must never break this
            continue
    return found


# --------------------------------------------------------------------------- #
#  Tier 3 — rules-based recurring releases
# --------------------------------------------------------------------------- #
def _rules_based_events(day: dt.date) -> list[Event]:
    """
    The US releases whose timing is fixed by convention, so they can be derived
    offline with certainty. Deliberately conservative: better to list four
    things we are sure about than to guess at CPI's date.
    """
    events: list[Event] = []
    weekday = day.weekday()  # Mon=0

    if weekday == 3:  # Thursday
        events.append(Event("8:30a", "Initial jobless claims", "weekly"))
    if weekday == 2:  # Wednesday
        events.append(Event("10:30a", "EIA crude oil inventories", "weekly"))
    if weekday == 4 and day.day <= 7:  # first Friday
        events.append(Event("8:30a", "Nonfarm payrolls + unemployment rate", "monthly"))
    if weekday == 4:  # Friday
        events.append(Event("1:00p", "Baker Hughes rig count", "weekly"))

    # Quad witching: third Friday of Mar/Jun/Sep/Dec — a real volume event.
    if weekday == 4 and day.month in (3, 6, 9, 12):
        third_friday = _nth_weekday(day.year, day.month, weekday=4, n=3)
        if day == third_friday:
            events.append(Event("", "Quadruple witching (index + single-stock expiry)"))

    # Month-end rebalancing flows.
    if day.day == calendar.monthrange(day.year, day.month)[1]:
        events.append(Event("", "Month-end index rebalancing flows"))

    return events


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


# --------------------------------------------------------------------------- #
#  Public API
# --------------------------------------------------------------------------- #
def get_day_catalysts(day: dt.date) -> tuple[list[Event], list[Earnings], bool]:
    """
    Return ``(events, earnings, complete)`` for ``day``.

    ``complete`` is False when we fell back to the rules-based skeleton, which
    the message renderer uses to add an honest "partial list" hint rather than
    implying nothing else is scheduled.
    """
    events: list[Event] = _pinned_events(day)
    earnings: list[Earnings] = []
    complete = True

    try:
        events.extend(_nasdaq_econ(day))
    except Exception as exc:  # noqa: BLE001
        log.warning("Nasdaq economic calendar unavailable: %s", exc)
        events.extend(_rules_based_events(day))
        complete = False

    try:
        earnings = _nasdaq_earnings(day)
    except Exception as exc:  # noqa: BLE001
        log.warning("Nasdaq earnings calendar unavailable: %s", exc)
        earnings = _yfinance_earnings(day)
        complete = False

    # De-duplicate while preserving order.
    seen_events: set[str] = set()
    unique_events: list[Event] = []
    for event in events:
        key = event.name.lower()
        if key not in seen_events:
            seen_events.add(key)
            unique_events.append(event)

    seen_symbols: set[str] = set()
    unique_earnings: list[Earnings] = []
    for item in earnings:
        if item.symbol not in seen_symbols:
            seen_symbols.add(item.symbol)
            unique_earnings.append(item)

    return (
        unique_events[:_MAX_EVENTS_SHOWN],
        unique_earnings[:_MAX_EARNINGS_SHOWN],
        complete,
    )
