"""
Small shared helpers: logging, retry-with-backoff, and number formatting.

Design rule for the whole project: *nothing* here raises on bad input. A
missing data point becomes ``None`` and is rendered as "n/a" — a single failed
ticker must never take down the whole message.

Second design rule: no secret ever reaches a log line. Green API embeds the API
token in the URL path, so any un-redacted `requests` exception would print it
straight into the GitHub Actions log, where it is retained and visible to
anyone with repo access. `redact()` below is installed as a logging filter so
this holds even for third-party libraries' log output.
"""

from __future__ import annotations

import functools
import logging
import random
import re
import sys
import time
from typing import Any, Callable, Iterable, TypeVar

import config

T = TypeVar("T")

NA = "n/a"


# --------------------------------------------------------------------------- #
#  Secret redaction
# --------------------------------------------------------------------------- #
def _secret_values() -> list[str]:
    """Every value that must never appear in output, longest first."""
    values = [
        config.GREEN_API_TOKEN,
        config.GREEN_API_ID_INSTANCE,
        config.ANTHROPIC_API_KEY,
        config.ALLOWED_GROUP_ID,
        config.ALERT_CHAT_ID,
    ]
    # Longest first so a token containing an instance id is masked as a whole.
    return sorted({v for v in values if v and len(v) >= 6}, key=len, reverse=True)


def redact(text: Any) -> str:
    """
    Mask every configured secret in ``text``.

    Also masks anything that *looks* like a Green API path segment, which
    catches tokens belonging to a mis-configured or rotated instance that are
    no longer in the environment.
    """
    out = str(text)
    for secret in _secret_values():
        out = out.replace(secret, "***REDACTED***")
    # /waInstance1101234567/sendMessage/<token>  ->  /waInstance***/sendMessage/***
    out = re.sub(r"waInstance\d+", "waInstance***", out)
    out = re.sub(
        r"(sendMessage|sendFileByUrl|getStateInstance|receiveNotification|deleteNotification)/[A-Za-z0-9]{8,}",
        r"\1/***REDACTED***",
        out,
    )
    return out


class _RedactingFilter(logging.Filter):
    """Applies `redact()` to every log record, including third-party output."""

    @staticmethod
    def _scrub(value):
        # Only touch strings and exceptions. Redacting numbers would turn them
        # into str and break %d/%f format specifiers in the log message.
        if isinstance(value, str):
            return redact(value)
        if isinstance(value, BaseException):
            return redact(value)
        return value

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if isinstance(record.msg, str):
                record.msg = redact(record.msg)
            if record.args:
                if isinstance(record.args, dict):
                    record.args = {k: self._scrub(v) for k, v in record.args.items()}
                else:
                    record.args = tuple(self._scrub(a) for a in record.args)
        except Exception:  # noqa: BLE001 - logging must never raise
            pass
        return True


# --------------------------------------------------------------------------- #
#  Logging
# --------------------------------------------------------------------------- #
def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure root logging once and return the project logger."""
    log_level = getattr(logging, (level or config.LOG_LEVEL), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    # Redact on every handler attached to the root logger.
    redactor = _RedactingFilter()
    for handler in logging.getLogger().handlers:
        handler.addFilter(redactor)
    # yfinance is chatty about individual ticker failures; we handle those
    # ourselves and report them in one consolidated line.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("peewee").setLevel(logging.WARNING)
    return logging.getLogger("marketbot")


log = logging.getLogger("marketbot")


# --------------------------------------------------------------------------- #
#  Retry with exponential backoff
# --------------------------------------------------------------------------- #
def retry(
    attempts: int | None = None,
    base_delay: float | None = None,
    exceptions: tuple[type[BaseException], ...] = (Exception,),
    what: str = "call",
):
    """
    Decorator: retry a flaky network/data call with exponential backoff + jitter.

    Jitter matters here: GitHub Actions fires all three jobs from the same
    handful of IPs, and un-jittered retries synchronise into a thundering herd
    against Yahoo's rate limiter.
    """
    n = attempts if attempts is not None else config.RETRY_ATTEMPTS
    delay0 = base_delay if base_delay is not None else config.RETRY_BASE_DELAY

    def decorator(fn: Callable[..., T]) -> Callable[..., T]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> T:
            last: BaseException | None = None
            for attempt in range(1, n + 1):
                try:
                    return fn(*args, **kwargs)
                except exceptions as exc:  # noqa: PERF203 - retry is the point
                    last = exc
                    if attempt == n:
                        break
                    sleep_for = delay0 * (2 ** (attempt - 1))
                    sleep_for += random.uniform(0, delay0)
                    log.warning(
                        "%s failed (attempt %d/%d): %s — retrying in %.1fs",
                        what,
                        attempt,
                        n,
                        exc,
                        sleep_for,
                    )
                    time.sleep(sleep_for)
            assert last is not None
            raise last

        return wrapper

    return decorator


def safe(fn: Callable[..., T], *args: Any, default: T | None = None, what: str = "", **kwargs: Any):
    """
    Run ``fn`` and swallow any exception, returning ``default``.

    This is the "never crash the whole run" primitive. Every optional section of
    a message is wrapped in it.
    """
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - deliberate catch-all
        log.warning("Non-fatal failure in %s: %s", what or getattr(fn, "__name__", "call"), exc)
        return default


# --------------------------------------------------------------------------- #
#  Formatting
# --------------------------------------------------------------------------- #
def arrow(pct: float | None) -> str:
    """Coloured circle for a percentage move (renders well on WhatsApp)."""
    if pct is None:
        return "⚪"
    if pct > 0.05:
        return "🟢"
    if pct < -0.05:
        return "🔴"
    return "⚪"


def fmt_pct(pct: float | None, decimals: int = 2, signed: bool = True) -> str:
    if pct is None:
        return NA
    sign = "+" if (signed and pct >= 0) else ""
    return f"{sign}{pct:.{decimals}f}%"


def fmt_num(value: float | None, decimals: int = 2) -> str:
    if value is None:
        return NA
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:,.{decimals}f}"


def fmt_price(value: float | None, decimals: int = 2, prefix: str = "") -> str:
    if value is None:
        return NA
    return f"{prefix}{fmt_num(value, decimals)}"


def fmt_bp(delta_pct_points: float | None) -> str:
    """Format a yield change given in percentage *points* as basis points."""
    if delta_pct_points is None:
        return NA
    bp = delta_pct_points * 100
    return f"{'+' if bp >= 0 else ''}{bp:.0f}bp"


def fmt_big(value: float | None) -> str:
    """Compact human formatting for volumes: 1.2B / 340M / 12.4K."""
    if value is None:
        return NA
    absolute = abs(value)
    for threshold, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if absolute >= threshold:
            return f"{value / threshold:.1f}{suffix}"
    return f"{value:.0f}"


def chunks(seq: list[T], size: int) -> Iterable[list[T]]:
    for i in range(0, len(seq), size):
        yield seq[i : i + size]
