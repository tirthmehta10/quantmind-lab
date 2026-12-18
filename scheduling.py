"""
Trading-calendar awareness, daylight-saving-proof send windows, and idempotency.

The daylight saving problem, and how it is solved
-------------------------------------------------
GitHub Actions cron is UTC-only and has no notion of ET. A cron pinned to
12:00 UTC is 08:00 ET in summer and 07:00 ET in winter — the message drifts by
an hour twice a year. The fix used here:

  * The workflow fires each job at BOTH candidate UTC times (one for EDT, one
    for EST).
  * The script computes the real ET time and exits 0 unless it falls inside a
    narrow window around the intended ET time.

Only one of the two firings can land inside the window, so the message goes out
once, at the right local time, in both halves of the year — with no
DST-transition special case to maintain.

Half-days are handled by anchoring the closing-wrap window to the actual
closing bell from pandas_market_calendars rather than to a fixed clock time.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from dataclasses import dataclass

import config
from utils import log, retry

_CALENDAR_NAME = "XNYS"  # NYSE


@dataclass
class TradingDay:
    date: dt.date
    is_trading_day: bool
    market_open_et: dt.datetime | None = None
    market_close_et: dt.datetime | None = None

    @property
    def is_half_day(self) -> bool:
        """A regular close is 16:00 ET; anything earlier is an early close."""
        if not self.market_close_et:
            return False
        return (self.market_close_et.hour, self.market_close_et.minute) < (16, 0)


# --------------------------------------------------------------------------- #
#  Calendar
# --------------------------------------------------------------------------- #
@retry(attempts=2, what="market calendar lookup")
def _schedule_for(day: dt.date):
    import pandas_market_calendars as mcal

    calendar = mcal.get_calendar(_CALENDAR_NAME)
    return calendar.schedule(start_date=day.isoformat(), end_date=day.isoformat())


def get_trading_day(day: dt.date) -> TradingDay:
    """
    Resolve whether ``day`` is a trading day and when the bell rings.

    If pandas_market_calendars itself fails (import error, network-free data
    corruption), we fail *open* on weekdays: posting a brief on a surprise
    holiday is a far smaller failure than going silent for a week because a
    dependency broke. The uncertainty is logged.
    """
    try:
        schedule = _schedule_for(day)
    except Exception as exc:  # noqa: BLE001
        log.error("Market calendar unavailable (%s) — falling back to weekday check", exc)
        is_weekday = day.weekday() < 5
        return TradingDay(date=day, is_trading_day=is_weekday)

    if schedule is None or schedule.empty:
        return TradingDay(date=day, is_trading_day=False)

    row = schedule.iloc[0]
    open_et = row["market_open"].tz_convert(config.ET).to_pydatetime()
    close_et = row["market_close"].tz_convert(config.ET).to_pydatetime()
    return TradingDay(
        date=day,
        is_trading_day=True,
        market_open_et=open_et,
        market_close_et=close_et,
    )


# --------------------------------------------------------------------------- #
#  Windows
# --------------------------------------------------------------------------- #
def now_et() -> dt.datetime:
    return dt.datetime.now(config.ET)


def _minutes(moment: dt.datetime) -> int:
    return moment.hour * 60 + moment.minute


def close_window(trading_day: TradingDay) -> tuple[int, int]:
    """
    The closing-wrap window, anchored to the actual bell.

    Normal day  (bell 16:00) -> 16:10 .. 17:00 ET
    Half day    (bell 13:00) -> 13:10 .. 14:00 ET
    """
    if trading_day.market_close_et:
        bell = _minutes(trading_day.market_close_et)
    else:
        bell = 16 * 60
    start = bell + config.CLOSE_DELAY_MIN
    return start, start + config.CLOSE_WINDOW_MIN


def window_check(mode: str, trading_day: TradingDay, moment: dt.datetime) -> tuple[bool, str]:
    """
    Decide whether ``mode`` may send right now. Returns ``(allowed, reason)``.

    The reason string is written for a human reading the Actions log.
    """
    minutes = _minutes(moment)

    if mode == "close":
        start, end = close_window(trading_day)
        allowed = start <= minutes <= end
        window_text = f"{start // 60:02d}:{start % 60:02d}–{end // 60:02d}:{end % 60:02d} ET"
        if trading_day.is_half_day:
            window_text += " (half-day close)"
    else:
        window = config.WINDOWS[mode]
        allowed = window.contains(minutes)
        window_text = window.human()

    clock = moment.strftime("%H:%M %Z")
    if allowed:
        return True, f"{clock} is inside the {mode} window ({window_text})."
    return False, f"{clock} is outside the {mode} window ({window_text}) — nothing to do."


# --------------------------------------------------------------------------- #
#  Idempotency
# --------------------------------------------------------------------------- #
def _state_path() -> str:
    return config.STATE_FILE or ".state/sent.json"


def _load_state() -> dict:
    path = _state_path()
    if not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not read state file (%s); treating as empty", exc)
        return {}


def already_sent(day: dt.date, mode: str) -> bool:
    """Has this (day, mode) message already gone out?"""
    return f"{day.isoformat()}:{mode}" in _load_state()


def mark_sent(day: dt.date, mode: str) -> None:
    """
    Record a successful send.

    The state file is persisted between GitHub Actions runs via actions/cache.
    Cache is best-effort, so this is a second line of defence behind the
    narrow send windows rather than the primary duplicate guard — which is why
    a failure to write it is logged but never fatal.
    """
    path = _state_path()
    state = _load_state()
    state[f"{day.isoformat()}:{mode}"] = dt.datetime.now(config.UTC).isoformat()

    # Keep the file small: 30 days of history is plenty.
    cutoff = (day - dt.timedelta(days=30)).isoformat()
    state = {k: v for k, v in state.items() if k.split(":", 1)[0] >= cutoff}

    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2, sort_keys=True)
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not write state file (%s); duplicate protection reduced", exc)
