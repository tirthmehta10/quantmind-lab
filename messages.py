"""
Message formatting for WhatsApp.

Formatting rules that actually matter on a phone
------------------------------------------------
*  WhatsApp supports *bold* and _italic_ only. There are no tables and no
   monospace alignment that survives across iOS/Android, so every line is
   written to read correctly when it wraps.
*  One idea per line. Related small numbers are joined with " · " so a section
   is three lines rather than nine.
*  The emoji is the label, not decoration — 🟢/🔴 encodes direction at a
   glance, which is the whole point on a phone screen.
*  Every value can be "n/a". A missing data point degrades one line; it never
   removes a section or blocks the message.
"""

from __future__ import annotations

import datetime as dt

import analysis
import llm_recap
from brief import Mover, Snapshot
from market_data import Quote
from utils import NA, arrow, fmt_big, fmt_bp, fmt_num, fmt_pct, safe

BULLET = "•"
DOT = " · "


# --------------------------------------------------------------------------- #
#  Shared line builders
# --------------------------------------------------------------------------- #
def _stamp(moment: dt.datetime) -> str:
    """'Mon 11 Aug · 8:02am ET' — built without %-I, which is not portable."""
    hour = moment.hour % 12 or 12
    meridiem = "am" if moment.hour < 12 else "pm"
    return f"{moment:%a %d %b} · {hour}:{moment:%M}{meridiem} ET"


def _quote_line(quote: Quote, decimals: int = 2, prefix: str = "") -> str:
    """'🟢 S&P 500 6,120.50 +0.42%'"""
    if not quote.ok:
        return f"⚪ {quote.label} {NA}"
    return (
        f"{arrow(quote.pct)} {quote.label} "
        f"{prefix}{fmt_num(quote.last, decimals)} {fmt_pct(quote.pct)}"
    )


def _compact_pcts(quotes: list[Quote]) -> str:
    """'Nikkei +1.10% · Hang Seng -0.40%'"""
    parts = []
    for quote in quotes:
        if quote.ok:
            parts.append(f"{arrow(quote.pct)} {quote.label} {fmt_pct(quote.pct)}")
        else:
            parts.append(f"⚪ {quote.label} {NA}")
    return DOT.join(parts)


def _movers_line(movers: list[Mover]) -> str:
    if not movers:
        return NA
    return DOT.join(f"{m.symbol} {fmt_pct(m.pct, 1)}" for m in movers)


def _macro_block(snapshot: Snapshot) -> list[str]:
    """Rates, FX, commodities and crypto — the risk-appetite cross-checks."""
    icons = {
        "US 10-yr": "🏛",
        "Crude (WTI)": "🛢",
        "Gold": "🥇",
        "Bitcoin": "₿",
        "Dollar (DXY)": "💵",
    }
    lines: list[str] = []
    for quote in snapshot.macro:
        icon = icons.get(quote.label, "•")
        if not quote.ok:
            lines.append(f"{icon} {quote.label} {NA}")
            continue
        if quote.label == "US 10-yr":
            # A yield is quoted in percent and its change in basis points —
            # quoting a "percent change on a percent" would be meaningless.
            lines.append(f"{icon} {quote.label} {quote.last:.2f}% ({fmt_bp(quote.change)})")
        elif quote.label == "Bitcoin":
            lines.append(f"{icon} {quote.label} ${fmt_num(quote.last, 0)} {fmt_pct(quote.pct)}")
        else:
            lines.append(f"{icon} {quote.label} {fmt_num(quote.last)} {fmt_pct(quote.pct)}")
    return lines


def _vix_line(snapshot: Snapshot) -> str:
    vix = snapshot.vix
    if not vix or not vix.ok:
        return f"😬 VIX {NA}"
    tone = "😬" if (vix.pct or 0) > 0 else "😌"
    return f"{tone} VIX {fmt_num(vix.last, 2)} {fmt_pct(vix.pct)}"


def _sector_lines(snapshot: Snapshot, count: int = 3) -> list[str]:
    if not snapshot.sectors:
        return [f"Sector data {NA}"]
    best = snapshot.sectors[:count]
    worst = list(reversed(snapshot.sectors[-count:]))
    return [
        "🟢 " + DOT.join(f"{name} {fmt_pct(pct, 1)}" for _, name, pct in best),
        "🔴 " + DOT.join(f"{name} {fmt_pct(pct, 1)}" for _, name, pct in worst),
    ]


def _breadth_text(snapshot: Snapshot) -> str:
    if not snapshot.breadth_total:
        return f"Breadth {NA}"
    return f"Breadth {snapshot.advancers}↑ / {snapshot.decliners}↓"


def _volume_text(snapshot: Snapshot) -> str:
    proxy = snapshot.volume_proxy
    if not proxy or not proxy.ok or not proxy.volume_ratio:
        return ""
    ratio = proxy.volume_ratio
    if ratio >= 1.25:
        descriptor = "heavy"
    elif ratio <= 0.8:
        descriptor = "light"
    else:
        descriptor = "average"
    return f"Volume {ratio:.2f}× the 20-day avg ({descriptor}, {fmt_big(proxy.volume)} SPY shares)"


# --------------------------------------------------------------------------- #
#  A) Pre-market brief  — ~8:00 AM ET
# --------------------------------------------------------------------------- #
def format_premarket(snapshot: Snapshot, moment: dt.datetime) -> str:
    lines = ["📊 *PRE-MARKET BRIEF*", f"_{_stamp(moment)}_", ""]

    # --- futures vs prior cash close ---------------------------------------
    lines.append("*US FUTURES* _(vs prior close)_")
    prior_by_label = {q.label: q for q in snapshot.indices}
    futures = snapshot.futures or []
    if futures:
        for future in futures:
            prior = prior_by_label.get(future.label)
            prior_text = (
                f" _(prev {fmt_num(prior.last)})_" if prior and prior.ok else ""
            )
            if future.ok:
                lines.append(f"{arrow(future.pct)} {future.label} {fmt_pct(future.pct)}{prior_text}")
            else:
                lines.append(f"⚪ {future.label} {NA}{prior_text}")
    else:
        for quote in snapshot.indices:
            lines.append(_quote_line(quote))
    lines.append("")

    # --- overnight ----------------------------------------------------------
    if snapshot.asia or snapshot.europe:
        lines.append("*OVERNIGHT*")
        if snapshot.asia:
            lines.append(f"🌏 {_compact_pcts(snapshot.asia)}")
        if snapshot.europe:
            lines.append(f"🇪🇺 {_compact_pcts(snapshot.europe)}")
        lines.append("")

    # --- rates, FX, commodities --------------------------------------------
    lines.append("*RATES, FX & COMMODITIES*")
    lines.extend(_macro_block(snapshot))
    lines.append(_vix_line(snapshot))
    lines.append("")

    # --- catalysts ----------------------------------------------------------
    lines.append("*TODAY'S CATALYSTS*")
    if snapshot.events:
        for event in snapshot.events:
            lines.append(f"{BULLET} {event.render()}")
    else:
        lines.append(f"{BULLET} No major scheduled US releases")
    if snapshot.earnings:
        lines.append("📈 Earnings: " + DOT.join(e.render() for e in snapshot.earnings))
    if not snapshot.calendar_complete:
        lines.append("_(partial calendar — some sources were unreachable)_")
    lines.append("")

    # --- mood ---------------------------------------------------------------
    label, emoji, why = safe(
        analysis.market_mood, snapshot, default=("MIXED", "🟡", ""), what="market_mood"
    )
    lines.append(f"{emoji} *MOOD: {label}*")
    if why:
        lines.append(why)

    if snapshot.trading_day.is_half_day:
        lines.append("")
        lines.append("⏰ _Early close today at 1:00pm ET._")

    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
#  B) Midday pulse  — ~12:30 PM ET
# --------------------------------------------------------------------------- #
def format_midday(snapshot: Snapshot, moment: dt.datetime) -> str:
    lines = ["🕧 *MIDDAY PULSE*", f"_{_stamp(moment)}_", ""]

    for quote in snapshot.indices:
        lines.append(_quote_line(quote))
    lines.append(_vix_line(snapshot))
    lines.append("")

    lines.append("*SECTORS*")
    lines.extend(_sector_lines(snapshot, count=2))
    lines.append("")

    lines.append("*NOTABLE MOVERS*")
    lines.append(f"🟢 {_movers_line(snapshot.gainers)}")
    lines.append(f"🔴 {_movers_line(snapshot.losers)}")
    lines.append("")

    lines.append(f"📊 {_breadth_text(snapshot)}")

    close_text = "1:00pm" if snapshot.trading_day.is_half_day else "4:00pm"
    lines.append(f"_Bell at {close_text} ET._")

    return "\n".join(lines).strip()


# --------------------------------------------------------------------------- #
#  C) Closing wrap  — ~4:15 PM ET
# --------------------------------------------------------------------------- #
def format_close(snapshot: Snapshot, moment: dt.datetime) -> str:
    header = "🔔 *CLOSING WRAP*"
    lines = [header, f"_{_stamp(moment)}_", ""]

    lines.append("*FINAL*")
    for quote in snapshot.indices:
        lines.append(_quote_line(quote))
    lines.append("")

    lines.append("*SECTOR WINNERS & LOSERS*")
    lines.extend(_sector_lines(snapshot, count=3))
    lines.append("")

    lines.append("*BIGGEST MOVERS*")
    lines.append(f"🟢 {_movers_line(snapshot.gainers)}")
    lines.append(f"🔴 {_movers_line(snapshot.losers)}")
    lines.append("")

    stats = [_breadth_text(snapshot), _vix_line(snapshot).replace("😬 ", "").replace("😌 ", "")]
    volume_text = _volume_text(snapshot)
    if volume_text:
        stats.insert(1, volume_text)
    lines.append("📊 " + DOT.join(s for s in stats if s))
    lines.append("")

    lines.append("*WHY IT MOVED*")
    lines.append(_recap_text(snapshot))

    if snapshot.trading_day.is_half_day:
        lines.append("")
        lines.append("⏰ _Shortened session — the bell rang at 1:00pm ET._")

    return "\n".join(lines).strip()


def _recap_text(snapshot: Snapshot) -> str:
    """Claude-written recap when configured and healthy; deterministic otherwise."""
    facts = safe(analysis.recap_facts, snapshot, default="", what="recap_facts") or ""
    if facts:
        ai_text = safe(llm_recap.generate_recap, facts, default=None, what="llm_recap")
        if ai_text:
            return ai_text
    return safe(
        analysis.closing_narrative,
        snapshot,
        default="Full session data was unavailable, so no recap today.",
        what="closing_narrative",
    )


# --------------------------------------------------------------------------- #
#  Dispatch + holiday note
# --------------------------------------------------------------------------- #
FORMATTERS = {
    "premarket": format_premarket,
    "midday": format_midday,
    "close": format_close,
}


def build_message(snapshot: Snapshot, moment: dt.datetime) -> str:
    return FORMATTERS[snapshot.mode](snapshot, moment)


def format_holiday_note(day: dt.date) -> str:
    return (
        "🏦 *US markets are closed today*\n"
        f"_{day:%A %d %B}_\n\n"
        "Back with the usual updates on the next trading day."
    )
