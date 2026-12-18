"""
Interpretation: turning numbers into the two judgement calls the group cares about
— "what's the mood?" before the open, and "why did it move?" after the close.

Analyst's reasoning, made explicit
----------------------------------
Risk-on / risk-off is not a single number, it is a *confluence*. The scoring
below weights the signals the way a desk actually reads them:

  * Equity direction is the headline but the weakest confirmation on its own.
  * Volatility (VIX) is the highest-signal cross-check: equities up on a rising
    VIX is a warning, not a rally.
  * The classic haven complex — gold and the dollar — is the tiebreaker. Both
    bid while stocks rise is the signature of a move nobody trusts.
  * Overseas direction shows whether the move is global or a US idiosyncrasy.
  * Bitcoin is included as a pure retail risk-appetite proxy, weighted lightly.

Every conclusion is stated with its evidence, because "risk-off" alone tells a
reader nothing they can act on.
"""

from __future__ import annotations

import config
from brief import Snapshot
from utils import fmt_bp, fmt_pct, log


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #
def _avg_pct(quotes) -> float | None:
    values = [q.pct for q in quotes if q.ok and q.pct is not None]
    return sum(values) / len(values) if values else None


def headline_move(snapshot: Snapshot) -> float | None:
    """The single number that best represents 'the market' right now."""
    if snapshot.mode == "premarket" and snapshot.futures:
        return _avg_pct(snapshot.futures)
    return _avg_pct(snapshot.indices)


# --------------------------------------------------------------------------- #
#  Market mood (pre-market brief)
# --------------------------------------------------------------------------- #
def market_mood(snapshot: Snapshot) -> tuple[str, str, str]:
    """
    Return ``(label, emoji, why)``.

    ``why`` is one sentence naming the two or three signals that actually drove
    the call, so the reader can disagree with it.
    """
    score = 0
    bullish: list[str] = []
    bearish: list[str] = []

    equities = headline_move(snapshot)
    if equities is not None:
        if equities > 0.15:
            score += 2
            bullish.append(f"US futures {fmt_pct(equities)}")
        elif equities < -0.15:
            score -= 2
            bearish.append(f"US futures {fmt_pct(equities)}")

    vix = snapshot.vix
    if vix and vix.ok and vix.pct is not None:
        if vix.pct < -2:
            score += 2
            bullish.append(f"VIX easing to {vix.last:.1f}")
        elif vix.pct > 3:
            score -= 2
            bearish.append(f"VIX up {fmt_pct(vix.pct, 1)} to {vix.last:.1f}")

    overseas = _avg_pct(snapshot.asia + snapshot.europe)
    if overseas is not None:
        if overseas > 0.4:
            score += 1
            bullish.append("Asia and Europe higher")
        elif overseas < -0.4:
            score -= 1
            bearish.append("weak overnight session in Asia/Europe")

    gold = snapshot.macro_by_label("Gold")
    if gold and gold.ok and gold.pct is not None:
        if gold.pct > 0.8:
            score -= 1
            bearish.append("a bid for gold")
        elif gold.pct < -0.8:
            score += 1
            bullish.append("gold offered")

    dollar = snapshot.macro_by_label("Dollar (DXY)")
    if dollar and dollar.ok and dollar.pct is not None:
        if dollar.pct > 0.4:
            score -= 1
            bearish.append("a firmer dollar")
        elif dollar.pct < -0.4:
            score += 1
            bullish.append("a softer dollar")

    bitcoin = snapshot.macro_by_label("Bitcoin")
    if bitcoin and bitcoin.ok and bitcoin.pct is not None:
        if bitcoin.pct > 2:
            score += 1
            bullish.append(f"bitcoin {fmt_pct(bitcoin.pct, 1)}")
        elif bitcoin.pct < -2:
            score -= 1
            bearish.append(f"bitcoin {fmt_pct(bitcoin.pct, 1)}")

    if score >= 3:
        label, emoji = "RISK-ON", "🟢"
        drivers = bullish
    elif score <= -3:
        label, emoji = "RISK-OFF", "🔴"
        drivers = bearish
    else:
        label, emoji = "MIXED", "🟡"
        drivers = (bullish + bearish) or []

    why = _sentence_from_drivers(label, drivers, snapshot)
    log.debug("Mood score %+d -> %s", score, label)
    return label, emoji, why


def _sentence_from_drivers(label: str, drivers: list[str], snapshot: Snapshot) -> str:
    if not drivers:
        return "A quiet tape with no clear directional signal — the calendar is the thing to watch."

    lead = ", ".join(drivers[:2])
    if len(drivers) > 2:
        lead += f", and {drivers[2]}"

    yields_note = ""
    tnx = snapshot.macro_by_label("US 10-yr")
    if tnx and tnx.ok and tnx.change is not None and abs(tnx.change) >= 0.03:
        direction = "higher" if tnx.change > 0 else "lower"
        yields_note = f"; 10-yr yields {direction} at {fmt_bp(tnx.change)}"

    if label == "MIXED":
        return f"Cross-currents — {lead}{yields_note}. No conviction either way yet."
    # Upper-case the first letter only; .capitalize() would lower-case "VIX".
    return f"{lead[:1].upper()}{lead[1:]}{yields_note}."


# --------------------------------------------------------------------------- #
#  Closing recap (deterministic fallback / LLM input)
# --------------------------------------------------------------------------- #
def sector_split(snapshot: Snapshot) -> tuple[float | None, float | None]:
    """Average performance of cyclical vs defensive sectors."""
    cyclical = [pct for tkr, _, pct in snapshot.sectors if tkr in config.CYCLICAL_SECTORS]
    defensive = [pct for tkr, _, pct in snapshot.sectors if tkr in config.DEFENSIVE_SECTORS]
    return (
        sum(cyclical) / len(cyclical) if cyclical else None,
        sum(defensive) / len(defensive) if defensive else None,
    )


def closing_narrative(snapshot: Snapshot) -> str:
    """
    A 2–3 sentence plain-English explanation of the session.

    Deterministic and free. This is also the fallback whenever the optional
    Claude-written recap is unavailable, so it has to stand on its own.
    """
    sentences: list[str] = []

    # --- 1. What happened ---------------------------------------------------
    move = _avg_pct(snapshot.indices)
    named = {q.label: q for q in snapshot.indices if q.ok and q.pct is not None}
    if move is None or not named:
        sentences.append("Index data was incomplete today, so treat the numbers above as indicative.")
    else:
        magnitude = _magnitude_word(abs(move))
        direction = "higher" if move > 0.05 else "lower" if move < -0.05 else "flat"
        if direction == "flat":
            sentences.append("Stocks finished close to unchanged in a narrow, low-conviction session.")
        else:
            spread = max(q.pct for q in named.values()) - min(q.pct for q in named.values())
            if spread > 0.8:
                best = max(named.values(), key=lambda q: q.pct)
                worst = min(named.values(), key=lambda q: q.pct)
                sentences.append(
                    f"A split tape: {best.label} {fmt_pct(best.pct)} while "
                    f"{worst.label} {fmt_pct(worst.pct)}."
                )
            else:
                sentences.append(f"Stocks closed {magnitude} {direction} across the board.")

    # --- 2. Where the money went -------------------------------------------
    leadership = _leadership_sentence(snapshot)
    if leadership:
        sentences.append(leadership)

    # --- 3. Context: volatility, rates, commodities -------------------------
    context = _context_sentence(snapshot)
    if context:
        sentences.append(context)

    return " ".join(sentences)


def _magnitude_word(abs_pct: float) -> str:
    if abs_pct >= 1.5:
        return "sharply"
    if abs_pct >= 0.7:
        return "solidly"
    if abs_pct >= 0.25:
        return "modestly"
    return "marginally"


def _leadership_sentence(snapshot: Snapshot) -> str:
    if not snapshot.sectors:
        return ""

    best_ticker, best_name, best_pct = snapshot.sectors[0]
    worst_ticker, worst_name, worst_pct = snapshot.sectors[-1]
    cyclical, defensive = sector_split(snapshot)

    sentence = (
        f"{best_name} led ({fmt_pct(best_pct)}) "
        f"and {worst_name} lagged ({fmt_pct(worst_pct)})"
    )

    if cyclical is not None and defensive is not None:
        gap = cyclical - defensive
        if gap > 0.4:
            sentence += ", with cyclicals clearly outpacing defensives — the shape of a risk-on session"
        elif gap < -0.4:
            sentence += ", with money rotating into defensives, which is the more cautious read"

    if snapshot.breadth_total >= 20:
        share = snapshot.advancers / snapshot.breadth_total
        if share >= 0.7:
            sentence += f", and breadth was broad ({snapshot.advancers} up vs {snapshot.decliners} down)"
        elif share <= 0.3:
            sentence += f", and breadth was poor ({snapshot.advancers} up vs {snapshot.decliners} down)"
        elif 0.45 <= share <= 0.55:
            sentence += ", though breadth split roughly down the middle"

    return sentence + "."


def _context_sentence(snapshot: Snapshot) -> str:
    bits: list[str] = []

    vix = snapshot.vix
    if vix and vix.ok and vix.pct is not None and abs(vix.pct) >= 4:
        verb = "spiked" if vix.pct > 0 else "collapsed"
        bits.append(f"the VIX {verb} {fmt_pct(abs(vix.pct), 0, signed=False)} to {vix.last:.1f}")

    tnx = snapshot.macro_by_label("US 10-yr")
    if tnx and tnx.ok and tnx.change is not None and abs(tnx.change) >= 0.04:
        direction = "rose" if tnx.change > 0 else "fell"
        bits.append(f"the 10-year yield {direction} {fmt_bp(abs(tnx.change))} to {tnx.last:.2f}%")

    oil = snapshot.macro_by_label("Crude (WTI)")
    if oil and oil.ok and oil.pct is not None and abs(oil.pct) >= 2:
        bits.append(f"crude moved {fmt_pct(oil.pct, 1)}")

    if not bits:
        return ""

    prefix = "Underneath it, " if len(bits) > 1 else "Elsewhere, "
    return prefix + _join_clauses(bits) + "."


def _join_clauses(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f" and {items[-1]}"


# --------------------------------------------------------------------------- #
#  Facts bundle (fed to the optional LLM recap)
# --------------------------------------------------------------------------- #
def recap_facts(snapshot: Snapshot) -> str:
    """A compact, unambiguous fact sheet — the only input the LLM recap gets."""
    lines: list[str] = [f"Date: {snapshot.day:%A %d %B %Y} (US session)"]

    for quote in snapshot.indices:
        if quote.ok:
            lines.append(f"{quote.label}: close {quote.last:,.2f}, {fmt_pct(quote.pct)}")

    if snapshot.vix and snapshot.vix.ok:
        lines.append(f"VIX: {snapshot.vix.last:.2f} ({fmt_pct(snapshot.vix.pct)})")

    for quote in snapshot.macro:
        if quote.ok:
            lines.append(f"{quote.label}: {quote.last:,.2f} ({fmt_pct(quote.pct)})")

    if snapshot.sectors:
        ranked = ", ".join(f"{name} {fmt_pct(pct)}" for _, name, pct in snapshot.sectors)
        lines.append(f"Sectors best→worst: {ranked}")

    if snapshot.breadth_total:
        lines.append(
            f"Breadth in a 130-name large-cap universe: "
            f"{snapshot.advancers} advancing, {snapshot.decliners} declining"
        )

    if snapshot.gainers:
        lines.append("Top gainers: " + ", ".join(f"{m.symbol} {fmt_pct(m.pct)}" for m in snapshot.gainers))
    if snapshot.losers:
        lines.append("Top losers: " + ", ".join(f"{m.symbol} {fmt_pct(m.pct)}" for m in snapshot.losers))

    proxy = snapshot.volume_proxy
    if proxy and proxy.volume_ratio:
        lines.append(f"SPY volume vs 20-day average: {proxy.volume_ratio:.2f}x")

    return "\n".join(lines)
