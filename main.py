#!/usr/bin/env python3
"""
whatsapp-market-bot — entry point.

    python main.py --mode premarket        # normal scheduled run
    python main.py --test                  # build all three messages, print, send nothing
    python main.py --test --mode close     # build just one, print it
    python main.py --mode close --send     # bypass guards and actually send once
    python main.py --check-config          # verify secrets/target without sending

Exit codes
    0  message sent, or deliberately skipped (holiday, wrong time, already sent)
    1  hard failure (bad configuration, or the send itself failed)

A deliberate skip is exit 0 on purpose: GitHub Actions fires each job twice a
day (once per possible UTC offset) and only one firing is the real one. Marking
the other as a failure would fill the repo with false red crosses.
"""

from __future__ import annotations

import argparse
import sys

import config
import messages
import scheduling
from brief import build_snapshot
from notifier import GreenAPISender, SendError, send_error_alert
from utils import redact, setup_logging

MODES = ("premarket", "midday", "close")


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="market-bot",
        description="Post US market updates to one WhatsApp group.",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        help="Which update to build. Required unless --test or --check-config.",
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Build the message(s) and print them. Ignores the time window and "
             "the trading calendar. Sends nothing unless --send is also given.",
    )
    parser.add_argument(
        "--send",
        action="store_true",
        help="With --test, actually deliver the message to the group.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass the send window and the already-sent check (still respects "
             "the trading calendar).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do everything except the final send.",
    )
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="Validate configuration and exit. Never prints secret values.",
    )
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
#  Configuration checks
# --------------------------------------------------------------------------- #
def check_config(log) -> int:
    """Validate configuration without contacting anything. Never prints secrets."""
    problems: list[str] = []

    missing = config.missing_required_env()
    if missing:
        problems.append("Missing required environment variables: " + ", ".join(missing))
    problems.extend(config.validate_group_id(config.ALLOWED_GROUP_ID))

    log.info("Green API instance configured : %s", bool(config.GREEN_API_ID_INSTANCE))
    log.info("Green API token configured    : %s", bool(config.GREEN_API_TOKEN))
    log.info("Green API URL configured      : %s", bool(config.GREEN_API_URL))
    log.info("Allowed group id configured   : %s", bool(config.ALLOWED_GROUP_ID))
    log.info("Permitted send targets        : %d", len(config.allowed_targets()))
    log.info("Error alerts enabled          : %s", bool(config.ALLOW_ALERT_CHAT and config.ALERT_CHAT_ID))
    log.info("Midday pulse enabled          : %s", config.ENABLE_MIDDAY)
    log.info("AI recap enabled              : %s", bool(config.ANTHROPIC_API_KEY))

    if problems:
        for problem in problems:
            log.error("%s", problem)
        return 1

    log.info("Configuration looks good.")
    return 0


def preflight(log) -> None:
    """Fail fast and loudly on a misconfiguration, before any work is done."""
    missing = config.missing_required_env()
    if missing:
        raise SystemExit(
            "Refusing to start — missing required environment variables: "
            + ", ".join(missing)
            + ". See .env.example."
        )
    problems = config.validate_group_id(config.ALLOWED_GROUP_ID)
    if problems:
        raise SystemExit("Refusing to start — " + " ".join(problems))


# --------------------------------------------------------------------------- #
#  One run
# --------------------------------------------------------------------------- #
def run_mode(
    mode: str,
    *,
    log,
    force: bool = False,
    ignore_calendar: bool = False,
    deliver: bool = True,
) -> int:
    now = scheduling.now_et()
    today = now.date()
    log.info("--- %s | %s ---", mode, now.strftime("%Y-%m-%d %H:%M:%S %Z"))

    # 1. Feature toggle -------------------------------------------------------
    if mode == "midday" and not config.ENABLE_MIDDAY and not force:
        log.info("Midday pulse is disabled (ENABLE_MIDDAY=false) — nothing to do.")
        return 0

    # 2. Trading calendar -----------------------------------------------------
    trading_day = scheduling.get_trading_day(today)
    if not trading_day.is_trading_day and not ignore_calendar:
        log.info("%s is not a US trading day — nothing to do.", today)
        if mode == "premarket" and config.ANNOUNCE_HOLIDAYS and deliver:
            # Same window + once-a-day guard as a normal brief, so a holiday
            # note is never sent twice (or every minute, on the live server).
            in_window, _ = scheduling.window_check(mode, trading_day, now)
            if (in_window or force) and not scheduling.already_sent(today, "holiday"):
                _deliver(messages.format_holiday_note(today), log)
                scheduling.mark_sent(today, "holiday")
        return 0
    if trading_day.is_half_day:
        log.info("Half-day session: the bell rings at %s.", trading_day.market_close_et.strftime("%H:%M %Z"))

    # 3. Send window ----------------------------------------------------------
    if not force:
        allowed, reason = scheduling.window_check(mode, trading_day, now)
        log.info("%s", reason)
        if not allowed:
            return 0

    # 4. Idempotency ----------------------------------------------------------
    if not force and scheduling.already_sent(today, mode):
        log.info("The %s message for %s has already been sent — nothing to do.", mode, today)
        return 0

    # 5. Build ----------------------------------------------------------------
    snapshot = build_snapshot(mode, trading_day)
    text = messages.build_message(snapshot, now)

    # 6. Deliver --------------------------------------------------------------
    if not deliver:
        print("\n" + "=" * 60)
        print(f"[{mode}] — {len(text)} chars — NOT SENT (dry run)")
        print("=" * 60)
        print(text)
        print("=" * 60 + "\n")
        return 0

    _deliver(text, log)
    scheduling.mark_sent(today, mode)
    return 0


def _deliver(text: str, log) -> None:
    """Send to the single permitted group. Any other target raises."""
    sender = GreenAPISender()
    sender.send(config.ALLOWED_GROUP_ID, text)
    log.info("Sent %d characters to the configured group.", len(text))


# --------------------------------------------------------------------------- #
#  Entry point
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    log = setup_logging()

    if args.check_config:
        return check_config(log)

    if not args.mode and not args.test:
        log.error("Nothing to do: pass --mode {premarket|midday|close}, or --test.")
        return 1

    deliver = not args.dry_run
    if args.test and not args.send:
        deliver = False

    # Only need credentials when we are actually going to send.
    if deliver:
        preflight(log)

    modes = [args.mode] if args.mode else list(MODES)
    mode_for_alert = args.mode or "all"

    try:
        exit_code = 0
        for mode in modes:
            exit_code |= run_mode(
                mode,
                log=log,
                force=args.force or args.test,
                ignore_calendar=args.test,
                deliver=deliver,
            )
        return exit_code
    except SystemExit:
        raise
    except config.DisallowedTarget as exc:
        # A blocked target is a security event, not a transient fault: fail
        # hard and do not try to message anyone about it.
        log.error("BLOCKED: %s", redact(exc))
        return 1
    except (SendError, Exception) as exc:  # noqa: BLE001 - top-level safety net
        log.exception("Run failed: %s", redact(exc))
        try:
            send_error_alert(mode_for_alert, exc)
        except Exception as alert_exc:  # noqa: BLE001
            log.error("Alerting also failed: %s", redact(alert_exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
