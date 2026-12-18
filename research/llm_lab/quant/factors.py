"""
Fundamental and macro factors, computed point in time.

A FACTOR is one number per company per day that might help rank stocks:
profit margin, revenue growth, leverage. The arithmetic is easy. The hard part
is the question "what did the market know on day D?", because financial
statements arrive late, in pieces, and are later revised.

THE PIECES A COMPANY REPORTS

    annual report (10-K)       one figure for the whole fiscal year (12 months)
    quarterly report (10-Q)    the quarter (3 months) and the year so far (6 or 9 months)

There is usually no separate report for the fourth quarter, and cash-flow
statements give only "year so far" figures. So a fresh twelve-month total has
to be assembled:

    trailing twelve months (TTM) = last full fiscal year
                                 + this year so far
                                 - the same part of last year

    Apple, as known on 2020-08-15 (billions of dollars of revenue):
        fiscal year to 2019-09-28              260.174
      + nine months to 2020-06-27              209.817
      - nine months to 2019-06-29              196.134
      = twelve months to 2020-06-27            273.857

Every period that goes into the sum is the version that was public before day
D (the builder selects those). A factor is produced only when it can be
computed exactly: if a piece is missing, or the newest report is older than
MAX_AGE days, there is no value. A missing value is honest; a stale or
half-assembled one looks like data and is not.

This is not learned: there are no parameters. These numbers become the INPUT
columns x of the forecasting models of the next phase.
"""

from __future__ import annotations

from datetime import date, timedelta

TOLERANCE = 10            # days. Fiscal years of 52 or 53 weeks move period ends by up to a week.
MAX_AGE = 200             # days. A newest period older than this means a report is missing: the value would be stale.
FULL_YEAR = (350, 380)    # the length of a fiscal year in days

Flow = tuple[date, date, float, date]     # period start, period end, value, date the version became public
Level = tuple[date, float, date]          # balance-sheet date, value, date the version became public
Window = tuple[float, date, date]         # value, end of the window, newest filing date among the pieces


def years_before(day: date, years: int) -> date:
    return day - timedelta(days=round(365.25 * years))


def _find(periods: list[Flow], start: date, end: date) -> Flow | None:
    """The period that starts and ends within TOLERANCE days of the two dates."""
    near = [p for p in periods if abs((p[0] - start).days) <= TOLERANCE and abs((p[1] - end).days) <= TOLERANCE]
    return min(near, key=lambda p: abs((p[0] - start).days) + abs((p[1] - end).days)) if near else None


def trailing(periods: list[Flow], years_back: int = 0) -> Window | None:
    """
    The total over the twelve months that end at the newest known period end
    (years_back=0), or over the twelve months that ended one year before that
    (years_back=1, used for growth rates). None when a piece is missing.
    """
    full = [p for p in periods if FULL_YEAR[0] <= (p[1] - p[0]).days <= FULL_YEAR[1]]
    if not full:
        return None
    last = max(full, key=lambda p: p[1])                                   # the newest full fiscal year
    since = last[1] + timedelta(days=1)
    parts = [p for p in periods if abs((p[0] - since).days) <= TOLERANCE and p[1] > last[1] and (p[1] - p[0]).days < FULL_YEAR[0]]
    part = max(parts, key=lambda p: p[1]) if parts else None               # the next fiscal year, as far as reported
    year = _find(full, years_before(last[0], years_back), years_before(last[1], years_back)) if years_back else last
    if year is None:
        return None
    if part is None:                                                       # the annual report is the newest news
        return year[2], year[1], year[3]
    this = _find(periods, years_before(part[0], years_back), years_before(part[1], years_back)) if years_back else part
    before = _find(periods, years_before(part[0], years_back + 1), years_before(part[1], years_back + 1))
    if this is None or before is None:
        return None
    return year[2] + this[2] - before[2], this[1], max(year[3], this[3], before[3])


def level_at(levels: list[Level], day: date) -> Level | None:
    """The balance-sheet figure for the date within TOLERANCE days of `day`."""
    near = [x for x in levels if abs((x[0] - day).days) <= TOLERANCE]
    return min(near, key=lambda x: abs((x[0] - day).days)) if near else None


def fundamental_factors(flows: dict[str, list[Flow]], levels: dict[str, list[Level]], day: date) -> dict[str, tuple[float, date]]:
    """
    flows[concept] and levels[concept] hold what was public before `day` (one version per period).
    Returns factor -> (value, date its newest input became public). Factors that cannot be computed are absent.
    """
    fresh = lambda end: (day - end).days <= MAX_AGE
    out: dict[str, tuple[float, date]] = {}
    ttm = {c: trailing(flows.get(c, [])) for c in ("revenue", "gross_profit", "cost_of_revenue", "operating_income",
                                                   "net_income", "operating_cash_flow")}
    ttm = {c: w for c, w in ttm.items() if w is not None and fresh(w[1])}
    together = lambda a, b: a in ttm and b in ttm and abs((ttm[a][1] - ttm[b][1]).days) <= TOLERANCE   # same twelve months
    revenue = ttm.get("revenue")

    if revenue and revenue[0] > 0:
        earlier = trailing(flows.get("revenue", []), years_back=1)
        if earlier and earlier[0] > 0:
            out["revenue_growth_yoy"] = (revenue[0] / earlier[0] - 1, max(revenue[2], earlier[2]))
        if together("gross_profit", "revenue"):
            out["gross_margin"] = (ttm["gross_profit"][0] / revenue[0], max(ttm["gross_profit"][2], revenue[2]))
        elif together("cost_of_revenue", "revenue"):
            cost = ttm["cost_of_revenue"]
            out["gross_margin"] = ((revenue[0] - cost[0]) / revenue[0], max(cost[2], revenue[2]))
        if together("operating_income", "revenue"):
            out["operating_margin"] = (ttm["operating_income"][0] / revenue[0], max(ttm["operating_income"][2], revenue[2]))

    income = ttm.get("net_income")
    if income:
        equity = level_at(levels.get("equity", []), income[1])
        if equity and equity[1] > 0:                                       # with negative equity the ratio means nothing
            out["return_on_equity"] = (income[0] / equity[1], max(income[2], equity[2]))
        assets = level_at(levels.get("assets", []), income[1])
        if together("net_income", "operating_cash_flow") and assets and assets[1] > 0:
            cash = ttm["operating_cash_flow"]
            out["accruals"] = ((income[0] - cash[0]) / assets[1], max(income[2], cash[2], assets[2]))

    if levels.get("assets"):
        assets = max(levels["assets"], key=lambda x: x[0])                 # the newest balance sheet
        equity = level_at(levels.get("equity", []), assets[0])
        if fresh(assets[0]) and assets[1] > 0 and equity:
            out["leverage"] = (1 - equity[1] / assets[1], max(assets[2], equity[2]))
    return out


Point = tuple[date, float, date]          # the day or month the value is about, value, first day it may be used


def macro_factors(series: dict[str, list[Point]]) -> dict[str, tuple[float, date]]:
    """series[name] holds the points usable on the day in question. Returns factor -> (value, newest known_on used)."""
    out: dict[str, tuple[float, date]] = {}
    long_, short = ({p[0]: p for p in series.get(name, [])} for name in ("tsy_10y", "tsy_2y"))
    both = set(long_) & set(short)
    if both:
        d = max(both)
        out["yield_curve_10y_2y"] = (long_[d][1] - short[d][1], max(long_[d][2], short[d][2]))

    def change(name: str, months: int, ratio: bool) -> tuple[float, date] | None:
        points = {p[0]: p for p in series.get(name, [])}
        if not points:
            return None
        now = max(points)
        index = now.year * 12 + now.month - 1 - months
        then = points.get(date(index // 12, index % 12 + 1, 1))
        if then is None or (ratio and then[1] <= 0):
            return None
        value = points[now][1] / then[1] - 1 if ratio else points[now][1] - then[1]
        return value, max(points[now][2], then[2])

    for factor, args in (("cpi_yoy", ("cpi_all_nsa", 12, True)), ("unemployment_change_3m", ("unemployment_rate", 3, False))):
        value = change(*args)
        if value is not None:
            out[factor] = value
    return out
