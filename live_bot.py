#!/usr/bin/env python3
"""
The always-on market bot: answers @mentions in the group, and (optionally)
posts the three daily updates itself.

    python live_bot.py                    # run the server (what the cloud host runs)
    python live_bot.py --ask "is NVDA a buy?"   # try one question in the terminal; no WhatsApp
    python live_bot.py --check            # validate configuration, print no secrets
    python live_bot.py --debug-mentions   # show how mentions arrive; answers nothing

Ways to ask the bot in the group
    @mention it:            "@Market Bot should I buy AMD?"
    reply to its message:   (swipe-reply to any bot message) "and what about INTC?"
    start with /ask:        "/ask how did tech do today?"   (works even if mentions don't)

The process runs forever. If it crashes, the host restarts it.
"""

from __future__ import annotations

import argparse
import sys
import time

import config
import scheduling
from inbox import GreenAPIInbox, InboxError, RateLimiter, bot_ids, parse_question
from notifier import GreenAPISender
from utils import redact, setup_logging

HELP_REPLY = (
    "Ask me anything about the US market 📈\n"
    "• _how's the market today?_\n"
    "• _should I buy NVDA or AMD?_\n"
    "• _why is TSLA down?_\n"
    "• _what's on the calendar this week?_"
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="live-bot", description=__doc__.split("\n\n")[0])
    parser.add_argument("--ask", metavar="QUESTION", help="Answer one question in the terminal and exit.")
    parser.add_argument("--check", action="store_true", help="Validate configuration and exit.")
    parser.add_argument(
        "--debug-mentions",
        action="store_true",
        help="Print, for each message in the group, whether it counts as a question for the bot. Sends nothing.",
    )
    return parser.parse_args(argv)


def check(log) -> int:
    problems = []
    missing = config.missing_required_env()
    if missing:
        problems.append("Missing: " + ", ".join(missing))
    problems += config.validate_group_id(config.ALLOWED_GROUP_ID)
    if not config.ANTHROPIC_API_KEY:
        problems.append("Missing: ANTHROPIC_API_KEY (the live bot needs it to answer questions)")
    log.info("Green API configured       : %s", not any(m.startswith("GREEN") for m in missing))
    log.info("Group id configured        : %s", bool(config.ALLOWED_GROUP_ID))
    log.info("Claude API key configured  : %s", bool(config.ANTHROPIC_API_KEY))
    log.info("Extra mention ids          : %d", len(config.BOT_MENTION_IDS))
    log.info("Per person per hour / day  : %d / %d", config.QA_MAX_PER_PERSON_PER_HOUR, config.QA_MAX_PER_DAY)
    log.info("Posts daily updates itself : %s", config.ENABLE_SCHEDULED_POSTS)
    for problem in problems:
        log.error("%s", problem)
    if not problems:
        log.info("Configuration looks good.")
    return 1 if problems else 0


# --------------------------------------------------------------------------- #
#  Daily updates, run from inside the server
# --------------------------------------------------------------------------- #
class Scheduler:
    """Once a minute, send any daily update whose window is open and not yet sent."""

    def __init__(self, log) -> None:
        self.log = log
        self._last_minute = None
        self._day = None
        self._trading_day = None

    def tick(self) -> None:
        if not config.ENABLE_SCHEDULED_POSTS:
            return
        now = scheduling.now_et()
        minute = now.replace(second=0, microsecond=0)
        if minute == self._last_minute:
            return
        self._last_minute = minute

        if self._day != now.date():
            self._day = now.date()
            self._trading_day = scheduling.get_trading_day(now.date())
        trading_day = self._trading_day

        import main  # imported here so --ask works without the scheduled-post modules loading

        for mode in main.MODES:
            if mode == "midday" and not config.ENABLE_MIDDAY:
                continue
            if not trading_day.is_trading_day:
                # Only the optional holiday note can go out; run_mode guards it.
                if mode != "premarket" or not config.ANNOUNCE_HOLIDAYS:
                    continue
                if scheduling.already_sent(now.date(), "holiday"):
                    continue
            elif scheduling.already_sent(now.date(), mode):
                continue
            in_window, _ = scheduling.window_check(mode, trading_day, now)
            if not in_window:
                continue
            try:
                main.run_mode(mode, log=self.log)
            except Exception as exc:  # noqa: BLE001 - retried next minute while the window is open
                self.log.error("Scheduled %s update failed (will retry): %s", mode, redact(exc))


# --------------------------------------------------------------------------- #
#  The server loop
# --------------------------------------------------------------------------- #
def serve(log, debug_mentions: bool = False) -> int:
    import assistant  # needs the anthropic package

    inbox = GreenAPIInbox()
    sender = GreenAPISender()
    limiter = RateLimiter(config.QA_MAX_PER_PERSON_PER_HOUR, config.QA_MAX_PER_DAY)
    scheduler = Scheduler(log)
    warned: dict[str, float] = {}
    failures = 0

    log.info("Live bot started. Listening for questions in the configured group.")
    while True:
        if not debug_mentions:
            try:
                scheduler.tick()
            except Exception as exc:  # noqa: BLE001
                log.error("Scheduler error: %s", redact(exc))

        try:
            item = inbox.receive()
            failures = 0
        except InboxError as exc:
            failures += 1
            wait = min(60, 5 * failures)
            log.warning("%s; retrying in %ds", exc, wait)
            time.sleep(wait)
            continue
        if item is None:
            continue

        receipt_id, body = item
        # Remove it from the queue first, so a question that crashes the
        # handler is not retried forever.
        inbox.delete(receipt_id)

        if debug_mentions:
            _debug(body, log)
            continue

        question = parse_question(body)
        if question is None:
            continue

        if not question.text:  # a bare @mention: show what it can do (costs nothing)
            _reply(sender, question.message_id, HELP_REPLY, log)
            continue

        reason = limiter.check(question.sender)
        if reason:
            last = warned.get(question.sender + reason, 0)
            if time.time() - last > 3600:
                warned[question.sender + reason] = time.time()
                note = (
                    f"You've hit the limit of {config.QA_MAX_PER_PERSON_PER_HOUR} questions an hour. Try again later."
                    if reason == "person"
                    else "That's all the questions I can take today. Back tomorrow."
                )
                _reply(sender, question.message_id, note, log)
            log.info("Rate limited (%s): %s", reason, question.sender_name or "someone")
            continue

        log.info("Question from %s (%d chars)", question.sender_name or "someone", len(question.text))
        log.debug("Question text: %s", question.text)
        reply = assistant.answer(question.text, question.sender_name, question.quoted_text)
        _reply(sender, question.message_id, reply, log)


def _reply(sender: GreenAPISender, message_id: str, text: str, log) -> None:
    try:
        sender.send(config.ALLOWED_GROUP_ID, text, quoted_message_id=message_id or None)
    except config.DisallowedTarget as exc:
        log.error("BLOCKED: %s", redact(exc))
    except Exception as exc:  # noqa: BLE001
        log.error("Could not send reply: %s", redact(exc))


def _debug(body: dict, log) -> None:
    """Show only group messages: what the text looks like and whether it triggers."""
    sender_data = body.get("senderData") or {}
    if body.get("typeWebhook") != "incomingMessageReceived":
        return
    if sender_data.get("chatId") != config.ALLOWED_GROUP_ID:
        log.info("(message in another chat: ignored)")
        return
    message_data = body.get("messageData") or {}
    ext = message_data.get("extendedTextMessageData") or {}
    text = (message_data.get("textMessageData") or {}).get("textMessage") or ext.get("text") or ""
    question = parse_question(body)
    log.info("Group message: %r", text[:200])
    log.info("  bot ids known : %s", ", ".join(sorted(bot_ids(body))) or "none")
    if ext.get("mentionedJidList") or ext.get("mentionedJid"):
        log.info("  mentions      : %s", ext.get("mentionedJidList") or ext.get("mentionedJid"))
    log.info("  counts as a question for the bot: %s", "YES" if question else "no")
    if not question and "@" in text:
        log.info(
            "  If you @mentioned the bot here, copy the number after '@' into "
            "BOT_MENTION_IDS and restart."
        )


def main(argv=None) -> int:
    args = parse_args(argv)
    log = setup_logging()

    if args.check:
        return check(log)

    if args.ask:
        if not config.ANTHROPIC_API_KEY:
            log.error("Set ANTHROPIC_API_KEY first (in .env).")
            return 1
        import assistant

        print("\n" + assistant.answer(args.ask) + "\n")
        return 0

    if check(log):
        log.error("Refusing to start until the configuration problems above are fixed.")
        return 1
    try:
        return serve(log, debug_mentions=args.debug_mentions)
    except KeyboardInterrupt:
        log.info("Stopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
