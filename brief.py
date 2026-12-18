"""
Data gathering: turn a mode ("premarket" / "midday" / "close") into a Snapshot.

One batch download per run
--------------------------
Every quote a message could need is requested in a single `fetch_quotes` call.
That is deliberate: yfinance rate-limits per-request far more aggressively than
per-symbol, so one 170-symbol batch is dramatically more reliable than 170
one-symbol calls — and it makes the whole run finish in a few seconds.

Partial failure is normal and expected. A Snapshot is always returned; fields
that could not be resolved are simply empty or `None`.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

import calendar_events
import config
import market_data
import universe
from market_data import Quote
from scheduling import TradingDay
from utils import log, safe


@dataclass
class Mover:
    symbol: str
    pct: float
    last: float | None = None


@dataclass
class Snapshot:
    """Everything a message might need, fetched once."""

    mode: str
    day: dt.date
    trading_day: TradingDay

    indices: list[Quote] = field(default_factory=list)     # spot S&P/Nasdaq/Dow
    futures: list[Quote] = field(default_factory=list)     # ES/NQ/YM
    asia: list[Quote] = field(default_factory=list)
    europe: list[Quote] = field(default_factory=list)
    macro: list[Quote] = field(default_factory=list)       # 10y, oil, gold, BTC, DXY
    vix: Quote | None = None
    volume_proxy: Quote | None = None                      # SPY

    sectors: list[tuple[str, str, float]] = field(default_factory=list)  # (tkr, name, pct)
    gainers: list[Mover] = field(default_factory=list)
    losers: list[Mover] = field(default_factory=list)
    advancers: int = 0
    decliners: int = 0

    events: list[calendar_events.Event] = field(default_factory=list)
    earnings: list[calendar_events.Earnings] = field(default_factory=list)
    calendar_complete: bool = True

    # --- convenience lookups -------------------------------------------------
    def macro_by_label(self, label: str) -> Quote | None:
        for quote in self.macro:
            if quote.label == label:
                return quote
        return None

    @property
    def breadth_total(self) -> int:
        return self.advancers + self.decliners


# --------------------------------------------------------------------------- #
#  Gathering
# --------------------------------------------------------------------------- #
def build_snapshot(mode: str, trading_day: TradingDay) -> Snapshot:
    snapshot = Snapshot(mode=mode, day=trading_day.date, trading_day=trading_day)

    wants_movers = mode in {"midday", "close"}
    wants_futures = mode == "premarket"
    wants_overseas = mode == "premarket"

    # ---- assemble the one big symbol list -----------------------------------
    symbols: list[str] = []
    symbols += market_data.symbols_for(config.INDEX_SPOT)
    symbols += market_data.symbols_for(config.MACRO)
    symbols += config.VIX[1]
    symbols += config.VOLUME_PROXY[1]
    if wants_futures:
        symbols += market_data.symbols_for(config.INDEX_FUTURES)
    if wants_overseas:
        symbols += market_data.symbols_for(config.ASIA)
        symbols += market_data.symbols_for(config.EUROPE)
    if wants_movers:
        symbols += list(config.SECTOR_ETFS)
        symbols += universe.MOVERS_UNIVERSE

    quotes = safe(market_data.fetch_quotes, symbols, default={}, what="fetch_quotes") or {}

    # ---- core blocks --------------------------------------------------------
    snapshot.indices = market_data.resolve(config.INDEX_SPOT, quotes)
    snapshot.macro = market_data.resolve(config.MACRO, quotes)
    snapshot.vix = market_data.resolve([config.VIX], quotes)[0]
    snapshot.volume_proxy = market_data.resolve([config.VOLUME_PROXY], quotes)[0]

    if wants_futures:
        snapshot.futures = market_data.resolve(config.INDEX_FUTURES, quotes)
    if wants_overseas:
        snapshot.asia = market_data.resolve(config.ASIA, quotes)
        snapshot.europe = market_data.resolve(config.EUROPE, quotes)

    if wants_movers:
        snapshot.sectors = _sector_performance(quotes)
        gainers, losers, advancers, decliners = _movers(quotes)
        snapshot.gainers = gainers
        snapshot.losers = losers
        snapshot.advancers = advancers
        snapshot.decliners = decliners

    # ---- catalysts (pre-market only) ---------------------------------------
    if mode == "premarket":
        result = safe(
            calendar_events.get_day_catalysts,
            trading_day.date,
            default=([], [], False),
            what="get_day_catalysts",
        )
        snapshot.events, snapshot.earnings, snapshot.calendar_complete = result

    _log_coverage(snapshot)
    return snapshot


def _sector_performance(quotes: dict[str, Quote]) -> list[tuple[str, str, float]]:
    rows: list[tuple[str, str, float]] = []
    for ticker, name in config.SECTOR_ETFS.items():
        quote = quotes.get(ticker)
        if quote and quote.ok and quote.pct is not None:
            rows.append((ticker, name, quote.pct))
    rows.sort(key=lambda row: row[2], reverse=True)
    return rows


def _movers(quotes: dict[str, Quote]) -> tuple[list[Mover], list[Mover], int, int]:
    """Top/bottom movers plus advance-decline breadth, from the fixed universe."""
    moves: list[Mover] = []
    advancers = decliners = 0
    for symbol in universe.MOVERS_UNIVERSE:
        quote = quotes.get(symbol)
        if not quote or not quote.ok or quote.pct is None:
            continue
        # Guard against bad prints: a >40% single-day move in a mega-cap is
        # almost always a split or a data error, not news.
        if abs(quote.pct) > 40:
            log.debug("Ignoring implausible move: %s %.1f%%", symbol, quote.pct)
            continue
        moves.append(Mover(symbol=symbol, pct=quote.pct, last=quote.last))
        if quote.pct > 0:
            advancers += 1
        elif quote.pct < 0:
            decliners += 1

    moves.sort(key=lambda mover: mover.pct, reverse=True)
    return moves[:3], list(reversed(moves[-3:])), advancers, decliners


def _log_coverage(snapshot: Snapshot) -> None:
    """One line summarising how much of the data we actually got."""
    blocks = {
        "indices": snapshot.indices,
        "futures": snapshot.futures,
        "asia": snapshot.asia,
        "europe": snapshot.europe,
        "macro": snapshot.macro,
    }
    parts = []
    for name, quotes in blocks.items():
        if quotes:
            parts.append(f"{name} {sum(1 for q in quotes if q.ok)}/{len(quotes)}")
    if snapshot.sectors:
        parts.append(f"sectors {len(snapshot.sectors)}/{len(config.SECTOR_ETFS)}")
    if snapshot.breadth_total:
        parts.append(f"universe {snapshot.breadth_total}/{len(universe.MOVERS_UNIVERSE)}")
    log.info("Data coverage — %s", "; ".join(parts) if parts else "nothing resolved")
