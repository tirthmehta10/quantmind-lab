"""
Units and tolerances: when are two financial numbers "the same"?

A reported revenue of 4,731,000,000 dollars can be written as 4,731 (USD
millions), 4.731 (USD billions) or 4,731,000 (USD thousands). A margin can be
0.3782, 37.82% or 3,782 basis points. A verifier that compares the digits a
model typed with the digits in the key would call most right answers wrong
and, worse, would accept "4,731" for a question that asked for dollars.

So every number is handled as a pair (value, unit) and compared in a BASE
unit that is the same for the whole family:

    family      base unit           members and their factor
    money       1 US dollar         usd 1, usd_thousands 1e3, usd_millions 1e6, usd_billions 1e9
    ratio       1 (a fraction)      fraction 1, percent 1e-2, percentage_points 1e-2, basis_points 1e-4
    multiple    1 (times)           multiple 1                    a current ratio of 1.54x
    per_share   1 dollar a share    usd_per_share 1, cents_per_share 1e-2
    count       1 share             shares 1, shares_thousands 1e3, shares_millions 1e6
    number      1                   number 1                      a split ratio, a count of filings
    index       1 index point       index_points 1                a price index such as the CPI

        base value = written value * factor          4,731 USD millions -> 4,731 * 1e6 = 4.731e9 dollars

Two units of different families cannot be converted: a percentage is never a
dollar amount, so that mismatch is an error of its own kind (unit_error) and
not a wrong number.

THE TOLERANCE. Each question states the unit and the number of decimals it
wants ("USD millions, no decimals"; "percent, two decimals"). The tolerance
is one unit in the last place that was asked for:

    tolerance (base units) = factor * 10 ** -decimals

    USD millions, 0 decimals   1e6 * 1     = 1,000,000 dollars     4,731 is right, so is 4,730.6
    percent, 2 decimals        1e-2 * 0.01 = 0.0001                37.82 is right, 37.8 (error 0.02) is not
    USD per share, 2 decimals  1 * 0.01    = one cent

One unit, not half a unit: a correct figure may be rounded or cut off, and
both are within one unit of the exact value. It is an ABSOLUTE tolerance
because the question fixed the precision; a relative tolerance (0.1% of the
value) is the right tool when it did not, and it would be far too loose here:
0.1% of 260 billion dollars is 260 million, wider than many restatements.

A COUNT IS EXACT. "How many earnings releases" has the answer 1, and 1.37
is not a near miss. Whole-number answers get a tolerance of one millionth, so
only the integer itself passes. (The first version of this benchmark gave
counts half a unit; the mutation suite showed that it then accepted 1.37.)

The tolerance has to be smaller than the distance to every answer that is
wrong for a known reason (last year's figure, the restated figure, the
year-to-date figure). `separation` measures that distance in tolerances; the
builder refuses a scenario where it is under 2.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Unit:
    name: str
    family: str      # numbers in one family can be converted into each other
    factor: float    # one of this unit in the family's base unit
    words: str       # how a question names it


UNITS: dict[str, Unit] = {u.name: u for u in (
    Unit("usd", "money", 1.0, "US dollars"),
    Unit("usd_thousands", "money", 1e3, "USD thousands"),
    Unit("usd_millions", "money", 1e6, "USD millions"),
    Unit("usd_billions", "money", 1e9, "USD billions"),
    Unit("fraction", "ratio", 1.0, "a fraction"),
    Unit("percent", "ratio", 1e-2, "percent"),
    Unit("percentage_points", "ratio", 1e-2, "percentage points"),
    Unit("basis_points", "ratio", 1e-4, "basis points"),
    Unit("multiple", "multiple", 1.0, "a multiple (x)"),
    Unit("usd_per_share", "per_share", 1.0, "US dollars per share"),
    Unit("cents_per_share", "per_share", 1e-2, "cents per share"),
    Unit("shares", "count", 1.0, "shares"),
    Unit("shares_thousands", "count", 1e3, "thousands of shares"),
    Unit("shares_millions", "count", 1e6, "millions of shares"),
    Unit("number", "number", 1.0, "a plain number"),
    Unit("index_points", "index", 1.0, "index points"),
)}

_SCALES = (("billions", {"billion", "billions", "bn"}),
           ("millions", {"million", "millions", "mn", "mm", "m"}),
           ("thousands", {"thousand", "thousands", "k"}))


def parse_unit(text: str | None, family: str | None = None) -> str | None:
    """
    The unit a piece of text names, or None when it names none.
      'USD millions' -> usd_millions   '$ bn' -> usd_billions   '%' -> percent   'bps' -> basis_points
      'x' -> multiple   'per share' -> usd_per_share   'percentage points' -> percentage_points
    A bare scale word takes the family the question asked for: 'million' with
    family='money' -> usd_millions, with family='count' -> shares_millions.
    """
    if not text or not text.strip():
        return None
    lowered = text.lower().replace("us$", " usd ").replace("$", " usd ").replace("%", " percent ")
    words = set(re.sub(r"[^a-z]+", " ", lowered).split())
    scale = next((name for name, names in _SCALES if words & names), None)
    if words & {"share", "shares", "eps"}:
        if words & {"per", "eps", "usd", "dollar", "dollars", "cents"}:
            return "cents_per_share" if "cents" in words else "usd_per_share"
        return f"shares_{scale}" if scale else "shares"
    if words & {"percent", "pct", "percentage", "pp", "ppt", "ppts"}:
        return "percentage_points" if words & {"point", "points", "pp", "ppt", "ppts"} else "percent"
    if words & {"bps", "bp", "basis"}:
        return "basis_points"
    if words & {"fraction", "decimal", "ratio"}:
        return "fraction"
    if words & {"x", "times", "multiple"}:
        return "multiple"
    if words & {"usd", "dollar", "dollars"}:
        return f"usd_{scale}" if scale else "usd"
    if scale and family in ("money", "count"):
        return f"usd_{scale}" if family == "money" else f"shares_{scale}"
    return None


def to_base(value: float, unit: str) -> float:
    """4731 in usd_millions -> 4,731,000,000.0 (dollars)"""
    return value * UNITS[unit].factor


def from_base(value: float, unit: str) -> float:
    return value / UNITS[unit].factor


def tolerance(unit: str, decimals: int) -> float:
    """One unit in the last requested decimal place, in base units."""
    return UNITS[unit].factor * 10.0 ** -decimals


def format_value(base_value: float, unit: str, decimals: int) -> str:
    """A base value written the way the question asked: 4731000000 as usd_millions, 0 decimals -> '4,731'"""
    text = f"{from_base(base_value, unit):,.{decimals}f}"
    return "0" if text.strip("-0.,") == "" else text       # never "-0.00"


def within(value: float, reference: float, tol: float) -> bool:
    """|value - reference| <= tol, with room for floating-point noise in the last bits."""
    return abs(value - reference) <= tol * (1.0 + 1e-9) + 1e-12 * max(1.0, abs(reference))


def separation(reference: float, other: float, tol: float) -> float:
    """How many tolerances a known wrong value lies from the reference. Under 1 the verifier could not tell them apart."""
    return abs(other - reference) / tol if tol > 0 else float("inf")
