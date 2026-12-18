"""
Market data fetching: yfinance primary, Stooq fallback.

Analyst's note on source choice
-------------------------------
yfinance is free and covers everything we need, but it is an unofficial scrape
and *will* intermittently return an empty frame for a ticker. Stooq is used as
the fallback because it is a genuinely independent source (different operator,
different infrastructure) served as plain CSV over HTTPS with no key — a
fallback that shares a backend with the primary is not a fallback.

Engineer's note on shape
------------------------
Everything returns a `Quote`. A `Quote` that failed to resolve still exists,
with `last=None`; the formatter renders that as "n/a". No caller ever has to
handle a missing key, and one bad ticker can never break a message.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd
import requests

import config
from utils import chunks, log, retry


# --------------------------------------------------------------------------- #
#  Data model
# --------------------------------------------------------------------------- #
@dataclass
class Quote:
    symbol: str
    label: str = ""
    last: float | None = None
    prev: float | None = None
    change: float | None = None
    pct: float | None = None
    volume: float | None = None
    avg_volume: float | None = None
    source: str = "none"
    history: list[float] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.last is not None

    @property
    def volume_ratio(self) -> float | None:
        """Today's volume as a multiple of the 20-day average."""
        if not self.volume or not self.avg_volume:
            return None
        return self.volume / self.avg_volume


# --------------------------------------------------------------------------- #
#  Symbol quirks
# --------------------------------------------------------------------------- #
def _normalise(symbol: str, value: float | None) -> float | None:
    """
    Fix known per-symbol quirks.

    ^TNX is the CBOE 10-year yield index. Depending on the feed it arrives
    either as a percentage (4.28) or as ten times the percentage (42.8). We
    normalise to a percentage — a 10-year yield above 20% has not happened in
    the history of the instrument, so the threshold is safe.
    """
    if value is None:
        return None
    if symbol == "^TNX" and value > 20:
        return value / 10.0
    return value


# --------------------------------------------------------------------------- #
#  Primary source: yfinance
# --------------------------------------------------------------------------- #
@retry(what="yfinance batch download")
def _yf_download(symbols: list[str], period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf  # imported lazily so --help works without the dep

    df = yf.download(
        tickers=symbols,
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=False,
        actions=False,
        progress=False,
        threads=True,
        timeout=config.HTTP_TIMEOUT,
    )
    if df is None or df.empty:
        raise ValueError(f"yfinance returned no rows for {len(symbols)} symbols")
    return df


def _split_frames(df: pd.DataFrame, symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Normalise yfinance's single-vs-multi-ticker column shapes into a dict."""
    frames: dict[str, pd.DataFrame] = {}
    if isinstance(df.columns, pd.MultiIndex):
        level0 = set(df.columns.get_level_values(0))
        for symbol in symbols:
            if symbol in level0:
                frames[symbol] = df[symbol]
    elif len(symbols) == 1:
        frames[symbols[0]] = df
    return frames


def _quote_from_frame(symbol: str, df: pd.DataFrame | None, source: str) -> Quote | None:
    """Build a Quote from an OHLCV frame, or None if it is unusable."""
    if df is None or df.empty or "Close" not in df:
        return None

    closes = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if len(closes) < 1:
        return None

    last = _normalise(symbol, float(closes.iloc[-1]))
    prev = _normalise(symbol, float(closes.iloc[-2])) if len(closes) >= 2 else None

    change = pct = None
    if last is not None and prev not in (None, 0):
        change = last - prev
        pct = (change / prev) * 100.0

    volume = avg_volume = None
    if "Volume" in df:
        vols = pd.to_numeric(df["Volume"], errors="coerce").dropna()
        vols = vols[vols > 0]
        if len(vols) >= 1:
            volume = float(vols.iloc[-1])
        if len(vols) >= 6:
            # Average of the prior sessions, excluding today's partial bar.
            avg_volume = float(vols.iloc[-21:-1].mean())

    return Quote(
        symbol=symbol,
        last=last,
        prev=prev,
        change=change,
        pct=pct,
        volume=volume,
        avg_volume=avg_volume,
        source=source,
        history=[float(x) for x in closes.tail(30)],
    )


# --------------------------------------------------------------------------- #
#  Fallback source: Stooq
# --------------------------------------------------------------------------- #
# Stooq uses its own symbology. Anything not mapped here falls back to the
# US-equity convention (`aapl.us`), which covers every stock and ETF we use.
_STOOQ_MAP: dict[str, str] = {
    "^GSPC": "^spx",
    "^IXIC": "^ndq",
    "^DJI": "^dji",
    "^VIX": "^vix",
    "^N225": "^nkx",
    "^HSI": "^hsi",
    "^FTSE": "^ukx",
    "^GDAXI": "^dax",
    "ES=F": "es.f",
    "NQ=F": "nq.f",
    "YM=F": "ym.f",
    "CL=F": "cl.f",
    "GC=F": "gc.f",
    "BTC-USD": "btcusd",
    "^TNX": "10usy.b",
}


def _stooq_symbol(symbol: str) -> str | None:
    if symbol in _STOOQ_MAP:
        return _STOOQ_MAP[symbol]
    # Plain US equity / ETF ticker.
    if symbol.isalpha() and len(symbol) <= 5:
        return f"{symbol.lower()}.us"
    return None


@retry(attempts=2, what="stooq fallback")
def _stooq_frame(stooq_sym: str) -> pd.DataFrame:
    url = f"https://stooq.com/q/d/l/?s={stooq_sym}&i=d"
    response = requests.get(
        url,
        timeout=config.HTTP_TIMEOUT,
        headers={"User-Agent": "Mozilla/5.0 (compatible; market-brief/1.0)"},
    )
    response.raise_for_status()
    text = response.text.strip()
    if not text or text.lower().startswith("<"):
        raise ValueError(f"Stooq returned no CSV for {stooq_sym}")
    df = pd.read_csv(io.StringIO(text))
    if df.empty or "Close" not in df.columns:
        raise ValueError(f"Stooq CSV unusable for {stooq_sym}")
    return df.tail(40)


def _stooq_quote(symbol: str) -> Quote | None:
    stooq_sym = _stooq_symbol(symbol)
    if not stooq_sym:
        return None
    try:
        df = _stooq_frame(stooq_sym)
    except Exception as exc:  # noqa: BLE001
        log.debug("Stooq fallback failed for %s: %s", symbol, exc)
        return None
    return _quote_from_frame(symbol, df, source="stooq")


# --------------------------------------------------------------------------- #
#  Public API
# --------------------------------------------------------------------------- #
def fetch_quotes(symbols: list[str], period: str = "3mo") -> dict[str, Quote]:
    """
    Fetch daily quotes for ``symbols``, falling back per-symbol as needed.

    Always returns one entry per requested symbol. Entries that could not be
    resolved from any source have ``last=None`` and ``ok == False``.
    """
    symbols = list(dict.fromkeys(s for s in symbols if s))  # de-dupe, keep order
    if not symbols:
        return {}

    results: dict[str, Quote] = {s: Quote(symbol=s) for s in symbols}
    frames: dict[str, pd.DataFrame] = {}

    # yfinance rate-limits aggressive multi-ticker requests, so batch in 40s.
    for batch in chunks(symbols, 40):
        try:
            raw = _yf_download(batch, period=period, interval="1d")
            frames.update(_split_frames(raw, batch))
        except Exception as exc:  # noqa: BLE001
            log.warning("yfinance batch of %d symbols failed: %s", len(batch), exc)

    failed: list[str] = []
    for symbol in symbols:
        quote = _quote_from_frame(symbol, frames.get(symbol), source="yfinance")
        if quote is None:
            quote = _stooq_quote(symbol)
        if quote is None:
            failed.append(symbol)
        else:
            results[symbol] = quote

    if failed:
        # One consolidated line rather than a wall of per-ticker noise.
        log.warning("No data from any source for: %s", ", ".join(failed))
    return results


def resolve(
    spec: list[tuple[str, list[str]]],
    quotes: dict[str, Quote],
) -> list[Quote]:
    """
    Turn a config spec — (label, [candidate symbols]) — into labelled Quotes.

    The first candidate that actually resolved wins; if none did, a labelled
    empty Quote is returned so the formatter can print "n/a" in the right slot.
    """
    out: list[Quote] = []
    for label, candidates in spec:
        chosen: Quote | None = None
        for symbol in candidates:
            quote = quotes.get(symbol)
            if quote and quote.ok:
                chosen = quote
                break
        if chosen is None:
            chosen = Quote(symbol=candidates[0] if candidates else "?")
        chosen.label = label
        out.append(chosen)
    return out


def symbols_for(spec: list[tuple[str, list[str]]]) -> list[str]:
    """Flatten a config spec into the list of symbols to request."""
    return [symbol for _, candidates in spec for symbol in candidates]
