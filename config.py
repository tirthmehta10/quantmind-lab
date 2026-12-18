"""
Central configuration: environment variables, tickers, and the ET send-windows.

Everything that could reasonably need tuning lives here so the rest of the
codebase never hard-codes a symbol, a secret, or a chat id.

SECURITY MODEL (enforced, not just documented)
----------------------------------------------
*  Every credential and every chat id is read from the environment. There are
   no defaults, no fallbacks, and no literals anywhere in this repository.
*  Outbound messages are restricted to a startup-built allowlist. Any attempt
   to send to a chat id outside it raises and aborts the run — see
   `assert_allowed_target()`.
*  The scheduled jobs (main.py) are SEND-ONLY: they call exactly one Green
   API endpoint, `sendMessage`.
*  The live Q&A server (live_bot.py) additionally reads the bot account's own
   notification queue via `receiveNotification` / `deleteNotification`. It
   acts only on text messages in ALLOWED_GROUP_ID that mention the bot; every
   other notification is discarded unread. It never calls readChat,
   getChatHistory, lastIncomingMessages or any other chat-reading endpoint.
*  Secrets are redacted from every log line and every error string via
   `utils.redact()`. This matters because Green API puts the API token in the
   URL path, so an un-redacted request exception would leak it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from zoneinfo import ZoneInfo

# Load a local .env when present. On GitHub Actions the variables come from
# encrypted repository secrets, so python-dotenv simply finds nothing.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional at runtime
    pass


# --------------------------------------------------------------------------- #
#  Time zones
# --------------------------------------------------------------------------- #
# ZoneInfo("America/New_York") handles the EST/EDT switch automatically, so the
# bot never drifts by an hour in winter. All scheduling decisions are made in
# ET *inside the script* — the cron in GitHub Actions is deliberately fired
# twice (once for each possible UTC offset) and the window guard below decides
# which firing is the real one.
ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


# --------------------------------------------------------------------------- #
#  Secrets / environment
# --------------------------------------------------------------------------- #
def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name, default)
    if value is not None:
        value = value.strip()
    return value or None


def _env_bool(name: str, default: bool = False) -> bool:
    raw = _env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "y", "on"}


# --- Green API credentials (never logged, never printed) ---
GREEN_API_ID_INSTANCE = _env("GREEN_API_ID_INSTANCE")
GREEN_API_TOKEN = _env("GREEN_API_TOKEN")
GREEN_API_URL = _env("GREEN_API_URL")

# --- The ONE permitted destination ---
ALLOWED_GROUP_ID = _env("ALLOWED_GROUP_ID")

# --- Optional second destination: error alerts to your personal chat ---
# OFF by default. To enable you must BOTH set ALERT_CHAT_ID and set
# ALLOW_ALERT_CHAT=true. Leaving either unset gives literal single-target
# behaviour: the group is the only chat this bot can ever message.
ALERT_CHAT_ID = _env("ALERT_CHAT_ID")
ALLOW_ALERT_CHAT = _env_bool("ALLOW_ALERT_CHAT", False)

ENABLE_MIDDAY = _env_bool("ENABLE_MIDDAY", True)
ANNOUNCE_HOLIDAYS = _env_bool("ANNOUNCE_HOLIDAYS", False)

ANTHROPIC_API_KEY = _env("ANTHROPIC_API_KEY")


def _env_int(name: str, default: int) -> int:
    raw = _env(name)
    try:
        return int(raw) if raw is not None else default
    except ValueError:
        return default


# --- Live Q&A (live_bot.py only; the GitHub Actions runs never read) -------
# Extra ids that count as "mentioning the bot". WhatsApp sometimes writes a
# group @mention as an internal id instead of the phone number; run
# `python live_bot.py --debug-mentions` to see which one your group uses.
BOT_MENTION_IDS = {
    part.strip().lstrip("@").split("@", 1)[0]
    for part in (_env("BOT_MENTION_IDS") or "").split(",")
    if part.strip()
}
QA_MAX_PER_PERSON_PER_HOUR = _env_int("QA_MAX_PER_PERSON_PER_HOUR", 5)
QA_MAX_PER_DAY = _env_int("QA_MAX_PER_DAY", 30)
QA_MAX_QUESTION_CHARS = 600
# Questions older than this when the bot sees them are ignored rather than
# answered late (e.g. a backlog that built up while the server was down).
QA_MAX_AGE_SECONDS = 300
# When true, the live server also posts the three daily updates, so you do not
# need the GitHub Actions schedule. Turn it off if GitHub Actions is posting
# them, or the group gets everything twice.
ENABLE_SCHEDULED_POSTS = _env_bool("ENABLE_SCHEDULED_POSTS", True)

STATE_FILE = _env("STATE_FILE", ".state/sent.json")
LOG_LEVEL = (_env("LOG_LEVEL", "INFO") or "INFO").upper()

# Network behaviour
HTTP_TIMEOUT = 30          # seconds, per request
RETRY_ATTEMPTS = 4         # total tries per network/data call
RETRY_BASE_DELAY = 1.5     # seconds; doubles each attempt, plus jitter


def missing_required_env() -> list[str]:
    """Return the names of required variables that are not set."""
    required = {
        "GREEN_API_ID_INSTANCE": GREEN_API_ID_INSTANCE,
        "GREEN_API_TOKEN": GREEN_API_TOKEN,
        "GREEN_API_URL": GREEN_API_URL,
        "ALLOWED_GROUP_ID": ALLOWED_GROUP_ID,
    }
    return [name for name, value in required.items() if not value]


# --------------------------------------------------------------------------- #
#  Outbound allowlist — the hard security boundary
# --------------------------------------------------------------------------- #
class DisallowedTarget(RuntimeError):
    """Raised when something tries to message a chat outside the allowlist."""


def allowed_targets() -> set[str]:
    """
    Build the set of chat ids this process is permitted to message.

    Contains ALLOWED_GROUP_ID and nothing else, unless the operator has
    explicitly opted in to error alerts by setting BOTH ALERT_CHAT_ID and
    ALLOW_ALERT_CHAT=true.
    """
    targets: set[str] = set()
    if ALLOWED_GROUP_ID:
        targets.add(ALLOWED_GROUP_ID)
    if ALLOW_ALERT_CHAT and ALERT_CHAT_ID:
        targets.add(ALERT_CHAT_ID)
    return targets


def assert_allowed_target(chat_id: str | None) -> str:
    """
    Gate every outbound message. Raises DisallowedTarget on anything unexpected.

    Note the error message contains the *rejected* id only — never the
    allowlist — so a mistyped target cannot be used to enumerate the real one
    from CI logs.
    """
    if not chat_id:
        raise DisallowedTarget("Refusing to send: no chat id supplied.")
    if chat_id not in allowed_targets():
        raise DisallowedTarget(
            f"Refusing to send: target {chat_id!r} is not the configured "
            "ALLOWED_GROUP_ID. This bot may only post to one group."
        )
    return chat_id


def validate_group_id(chat_id: str | None) -> list[str]:
    """Sanity-check the configured group id shape; returns a list of problems."""
    problems: list[str] = []
    if not chat_id:
        problems.append("ALLOWED_GROUP_ID is not set.")
        return problems
    if not chat_id.endswith("@g.us"):
        problems.append(
            "ALLOWED_GROUP_ID must be a GROUP id ending in '@g.us' "
            "(a personal chat ends in '@c.us'). Refusing to start."
        )
    if "@" in chat_id and not chat_id.split("@", 1)[0].isdigit():
        problems.append("ALLOWED_GROUP_ID must be <digits>@g.us.")
    return problems


# --------------------------------------------------------------------------- #
#  Send windows (all in ET)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Window:
    """An allowed [start, end] send window, in ET minutes-since-midnight."""

    label: str
    start_min: int
    end_min: int

    def contains(self, minutes_since_midnight: int) -> bool:
        return self.start_min <= minutes_since_midnight <= self.end_min

    def human(self) -> str:
        def fmt(m: int) -> str:
            return f"{m // 60:02d}:{m % 60:02d}"

        return f"{fmt(self.start_min)}–{fmt(self.end_min)} ET"


def _hm(hour: int, minute: int) -> int:
    return hour * 60 + minute


# Windows are deliberately *narrow*. Each GitHub Actions cron is scheduled at
# two UTC times (one for EST, one for EDT); only the correct one lands inside
# the window, so the bot posts exactly once regardless of daylight saving.
WINDOWS: dict[str, Window] = {
    # Target 08:00 ET. 12:00 UTC = 08:00 EDT ✓ / 07:00 EST ✗
    #                  13:00 UTC = 09:00 EDT ✗ / 08:00 EST ✓
    "premarket": Window("Pre-market brief", _hm(7, 45), _hm(8, 30)),
    # Target 12:30 ET. 16:30 UTC = 12:30 EDT ✓ / 11:30 EST ✗
    #                  17:30 UTC = 13:30 EDT ✗ / 12:30 EST ✓
    "midday": Window("Midday pulse", _hm(12, 15), _hm(13, 0)),
    # Close is special-cased in scheduling.py: its window is anchored to the
    # *actual* closing bell, which is 13:00 ET on half-days.
    "close": Window("Closing wrap", _hm(15, 35), _hm(16, 55)),
}

# How long after the closing bell the wrap may be sent (minutes).
CLOSE_DELAY_MIN = 10   # earliest: bell + 10 minutes (let settle prints land)
CLOSE_WINDOW_MIN = 50  # latest:   bell + 10 + 50 = bell + 1h


# --------------------------------------------------------------------------- #
#  Instruments
# --------------------------------------------------------------------------- #
# Each entry is (label, [candidate symbols in priority order]). Multiple
# candidates give us a second chance when a single ticker misbehaves.
INDEX_SPOT = [
    ("S&P 500", ["^GSPC"]),
    ("Nasdaq", ["^IXIC"]),
    ("Dow", ["^DJI"]),
]

INDEX_FUTURES = [
    ("S&P 500", ["ES=F"]),
    ("Nasdaq", ["NQ=F"]),
    ("Dow", ["YM=F"]),
]

ASIA = [
    ("Nikkei", ["^N225"]),
    ("Hang Seng", ["^HSI"]),
]

EUROPE = [
    ("FTSE", ["^FTSE"]),
    ("DAX", ["^GDAXI"]),
]

MACRO = [
    ("US 10-yr", ["^TNX"]),
    ("Crude (WTI)", ["CL=F"]),
    ("Gold", ["GC=F"]),
    ("Bitcoin", ["BTC-USD"]),
    ("Dollar (DXY)", ["DX-Y.NYB", "DX=F"]),
]

VIX = ("VIX", ["^VIX"])

# SPY is used purely for the volume comparison in the closing wrap.
VOLUME_PROXY = ("SPY", ["SPY"])

# Sector SPDRs — the cleanest, most reliable read on sector rotation.
SECTOR_ETFS: dict[str, str] = {
    "XLK": "Technology",
    "XLC": "Communication",
    "XLY": "Cons. Discretionary",
    "XLP": "Cons. Staples",
    "XLE": "Energy",
    "XLF": "Financials",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLU": "Utilities",
}

# Cyclical vs defensive split — used to describe *why* the tape moved.
CYCLICAL_SECTORS = {"XLK", "XLC", "XLY", "XLE", "XLF", "XLI", "XLB"}
DEFENSIVE_SECTORS = {"XLP", "XLV", "XLU", "XLRE"}
