"""
Market lookups the live Q&A bot can call while answering a question.

Each function returns plain text (a compact fact sheet) for Claude to read.
Nothing here raises: a failed lookup comes back as a line saying so, and
Claude is told to say the number was unavailable rather than guess it.

Results are cached for a few minutes, so five people asking about the market
in the same five minutes cost one download, not five.
"""

from __future__ import annotations

import datetime as dt
import math
import re
import threading
import time

import pandas as pd

import calendar_events
import config
import market_data
import scheduling
from brief import build_snapshot
from utils import fmt_pct, log

CACHE_SECONDS = 300
MAX_SYMBOLS = 5
_SYMBOL_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-=^]{0,11}$")

_cache: dict[str, tuple[float, str]] = {}
_lock = threading.Lock()


def _cached(key: str, build) -> str:
    with _lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_SECONDS:
            return hit[1]
    value = build()
    with _lock:
        _cache[key] = (time.time(), value)
    return value


# --------------------------------------------------------------------------- #
#  Whole-market overview
# --------------------------------------------------------------------------- #
def market_overview() -> str:
    return _cached("overview", _build_overview)


def _build_overview() -> str:
    now = scheduling.now_et()
    trading_day = scheduling.get_trading_day(now.date())
    lines = [f"As of {now:%A %d %B %Y, %H:%M} ET."]
    if not trading_day.is_trading_day:
        lines.append("US markets are closed today; prices below are from the last session.")
    elif trading_day.market_open_et and now < trading_day.market_open_et:
        lines.append("Before the opening bell: index levels are yesterday's close; futures show today's lean.")
    elif trading_day.market_close_et and now > trading_day.market_close_et:
        lines.append("After the closing bell: today's session is final.")
    else:
        lines.append("Market is open: prices are live-ish (free data, may lag ~15 min).")

    # Sectors, movers, breadth, indices, macro, VIX.
    snapshot = build_snapshot("midday", trading_day)
    from analysis import recap_facts, market_mood  # local import: avoids a cycle at startup

    lines.append(recap_facts(snapshot))

    # Futures and overseas, which the midday snapshot does not fetch.
    extra = config.INDEX_FUTURES + config.ASIA + config.EUROPE
    quotes = market_data.fetch_quotes(market_data.symbols_for(extra), period="1mo")
    for quote in market_data.resolve(extra, quotes):
        if quote.ok:
            kind = "futures" if quote.symbol.endswith("=F") else "index"
            lines.append(f"{quote.label} {kind}: {quote.last:,.2f} ({fmt_pct(quote.pct)})")

    try:
        label, emoji, reason = market_mood(snapshot)
        lines.append(f"Built-in risk read: {label} ({reason})")
    except Exception:  # noqa: BLE001 - optional line
        pass
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  One or more stocks / ETFs
# --------------------------------------------------------------------------- #
def stock_report(symbols: list[str]) -> str:
    clean: list[str] = []
    for raw in symbols[:MAX_SYMBOLS]:
        sym = str(raw).strip().upper().lstrip("$")
        if _SYMBOL_RE.match(sym):
            clean.append(sym)
    if not clean:
        return "No valid ticker symbols given. Use Yahoo Finance symbols, e.g. AAPL, BRK-B, SPY."
    return "\n\n".join(_cached(f"stock:{s}", lambda s=s: _build_stock(s)) for s in clean)


def _pct_change(closes: pd.Series, sessions: int) -> float | None:
    if len(closes) <= sessions:
        return None
    then = float(closes.iloc[-1 - sessions])
    return (float(closes.iloc[-1]) / then - 1) * 100 if then else None


def _rsi(closes: pd.Series, period: int = 14) -> float | None:
    if len(closes) <= period:
        return None
    delta = closes.diff().dropna()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean().iloc[-1]
    if loss == 0:
        return 100.0
    return 100 - 100 / (1 + gain / loss)


def _fmt_money(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if abs(value) >= threshold:
            return f"${value / threshold:.1f}{suffix}"
    return f"${value:,.0f}"


def _num(value, decimals: int = 2, suffix: str = "") -> str:
    if value is None or not isinstance(value, (int, float)) or math.isnan(value):
        return "n/a"
    return f"{value:.{decimals}f}{suffix}"


def _build_stock(symbol: str) -> str:
    import yfinance as yf

    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="1y", interval="1d", auto_adjust=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("Price history failed for %s: %s", symbol, exc)
        return f"{symbol}: price data unavailable right now."
    if hist is None or hist.empty or "Close" not in hist:
        return f"{symbol}: no price data found (wrong symbol, or delisted?)."

    closes = pd.to_numeric(hist["Close"], errors="coerce").dropna()
    last = float(closes.iloc[-1])
    lines = [f"{symbol}: last {last:,.2f} (as of {closes.index[-1]:%d %b %Y})"]

    returns = {
        "1 day": _pct_change(closes, 1),
        "1 week": _pct_change(closes, 5),
        "1 month": _pct_change(closes, 21),
        "3 months": _pct_change(closes, 63),
        "6 months": _pct_change(closes, 126),
        "1 year": _pct_change(closes, len(closes) - 1),
    }
    this_year = closes[closes.index.year == closes.index[-1].year]
    if len(this_year) > 1:
        returns["year to date"] = (last / float(this_year.iloc[0]) - 1) * 100
    lines.append("Returns: " + ", ".join(f"{k} {fmt_pct(v)}" for k, v in returns.items() if v is not None))

    high, low = float(closes.max()), float(closes.min())
    lines.append(
        f"52-week range {low:,.2f}-{high:,.2f}; now {fmt_pct((last / high - 1) * 100)} from the high"
    )
    sma50 = float(closes.tail(50).mean()) if len(closes) >= 50 else None
    sma200 = float(closes.tail(200).mean()) if len(closes) >= 200 else None
    trend = []
    if sma50:
        trend.append(f"50-day avg {sma50:,.2f} (price {'above' if last > sma50 else 'below'})")
    if sma200:
        trend.append(f"200-day avg {sma200:,.2f} (price {'above' if last > sma200 else 'below'})")
    rsi = _rsi(closes)
    if rsi is not None:
        trend.append(f"RSI(14) {rsi:.0f}")
    if trend:
        lines.append("Trend: " + "; ".join(trend))

    daily = closes.pct_change().dropna().tail(63)
    if len(daily) > 10:
        lines.append(f"Volatility (3-month, annualised): {daily.std() * math.sqrt(252) * 100:.0f}%")

    if "Volume" in hist:
        vols = pd.to_numeric(hist["Volume"], errors="coerce").dropna()
        if len(vols) > 21 and vols.iloc[-21:-1].mean():
            lines.append(f"Volume vs 20-day avg: {vols.iloc[-1] / vols.iloc[-21:-1].mean():.2f}x")

    try:
        info = ticker.info or {}
    except Exception as exc:  # noqa: BLE001
        log.debug("Fundamentals failed for %s: %s", symbol, exc)
        info = {}
    if info:
        name = info.get("longName") or info.get("shortName")
        sector = " / ".join(x for x in (info.get("sector"), info.get("industry")) if x)
        if name or sector:
            lines.append(f"Company: {name or symbol}{f' ({sector})' if sector else ''}")
        if info.get("quoteType") == "ETF":
            lines.append(
                f"ETF: assets {_fmt_money(info.get('totalAssets'))}, "
                f"yield {_num((info.get('yield') or 0) * 100, 2, '%')}"
            )
        else:
            # yfinance's dividendYield field has changed units over time, so
            # derive the yield from the annual dividend in dollars instead.
            rate = info.get("dividendRate")
            dividend = (rate / last * 100) if isinstance(rate, (int, float)) and last else 0.0
            lines.append(
                "Valuation: "
                f"market cap {_fmt_money(info.get('marketCap'))}, "
                f"P/E {_num(info.get('trailingPE'), 1)} trailing / {_num(info.get('forwardPE'), 1)} forward, "
                f"PEG {_num(info.get('trailingPegRatio') or info.get('pegRatio'))}, "
                f"price/sales {_num(info.get('priceToSalesTrailing12Months'), 1)}, "
                f"dividend yield {_num(dividend, 2, '%')}, beta {_num(info.get('beta'))}"
            )
            lines.append(
                "Fundamentals: "
                f"revenue growth {_num((info.get('revenueGrowth') or float('nan')) * 100, 1, '%')}, "
                f"earnings growth {_num((info.get('earningsGrowth') or float('nan')) * 100, 1, '%')}, "
                f"profit margin {_num((info.get('profitMargins') or float('nan')) * 100, 1, '%')}, "
                f"debt/equity {_num(info.get('debtToEquity'), 0)}"
            )
            target = info.get("targetMeanPrice")
            if target:
                lines.append(
                    f"Analysts: mean target {target:,.2f} ({fmt_pct((target / last - 1) * 100)} vs now), "
                    f"consensus '{info.get('recommendationKey', 'n/a')}' "
                    f"from {info.get('numberOfAnalystOpinions', 'n/a')} analysts"
                )
            earnings_ts = info.get("earningsTimestamp") or info.get("earningsTimestampStart")
            if isinstance(earnings_ts, (int, float)):
                when = dt.datetime.fromtimestamp(earnings_ts, tz=config.ET).date()
                label = "Next earnings" if when >= dt.date.today() else "Last earnings"
                lines.append(f"{label}: {when:%d %b %Y}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Calendar
# --------------------------------------------------------------------------- #
def economic_calendar(date: str = "") -> str:
    try:
        day = dt.date.fromisoformat(date) if date else scheduling.now_et().date()
    except ValueError:
        return "Date must be YYYY-MM-DD."
    if abs((day - dt.date.today()).days) > 14:
        return "Only dates within two weeks of today are available."
    return _cached(f"cal:{day}", lambda: _build_calendar(day))


def _build_calendar(day: dt.date) -> str:
    events, earnings, complete = calendar_events.get_day_catalysts(day)
    lines = [f"US calendar for {day:%A %d %B %Y}:"]
    lines += [f"- {event.render()}" for event in events] or ["- No major economic releases found."]
    if earnings:
        lines.append("Large-cap earnings: " + ", ".join(e.render() for e in earnings))
    if not complete:
        lines.append("(Partial list: a calendar source was unavailable.)")
    return "\n".join(lines)
