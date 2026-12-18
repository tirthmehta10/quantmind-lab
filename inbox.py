"""
Inbound side of the live bot: pull questions from Green API's notification queue.

How it works
------------
Green API keeps a queue of events (incoming messages, delivery receipts, ...)
for the WhatsApp account linked to the instance. We long-poll it with
`receiveNotification`, decide what to do with the event, and remove it with
`deleteNotification` so the next one comes through. Polling means the server
needs no public URL and nothing on the internet can call into it.

What it reads, and what it ignores
----------------------------------
Only one kind of event is ever acted on: a text message, in ALLOWED_GROUP_ID,
that mentions the bot (an @mention, a reply to one of the bot's messages, or a
message starting with "/ask"). Every other event (other chats, private
messages, receipts, images, the bot's own messages) is deleted from the queue
without its contents being logged or looked at further.

This module never calls readChat, getChatHistory, lastIncomingMessages or any
other endpoint that reads a chat. It sees only what arrives live.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import requests

import config
from utils import log, redact

# Long-poll: Green API holds the request open up to this many seconds.
RECEIVE_TIMEOUT = 20
FALLBACK_PREFIX = "/ask"


@dataclass
class Question:
    message_id: str       # to reply to it
    sender: str           # "<digits>@c.us" (or an internal id); for rate limits only
    sender_name: str
    text: str             # the question, with the bot mention removed
    quoted_text: str = "" # when replying to the bot: the bot message being replied to


class InboxError(RuntimeError):
    pass


class GreenAPIInbox:
    """Long-polling reader for the bot account's own notification queue."""

    def __init__(self) -> None:
        self._id = config.GREEN_API_ID_INSTANCE
        self._token = config.GREEN_API_TOKEN
        self._url = (config.GREEN_API_URL or "").rstrip("/")
        if not (self._id and self._token and self._url):
            raise InboxError("Green API is not configured.")
        self._session = requests.Session()

    # NEVER log these URLs: the last path segment is the API token.
    def _receive_url(self) -> str:
        return f"{self._url}/waInstance{self._id}/receiveNotification/{self._token}"

    def _delete_url(self, receipt_id: int) -> str:
        return f"{self._url}/waInstance{self._id}/deleteNotification/{self._token}/{int(receipt_id)}"

    def receive(self) -> tuple[int, dict] | None:
        """Wait for the next notification. Returns (receipt_id, body) or None."""
        try:
            response = self._session.get(
                self._receive_url(),
                params={"receiveTimeout": RECEIVE_TIMEOUT},
                timeout=RECEIVE_TIMEOUT + 15,
            )
        except requests.RequestException as exc:
            raise InboxError(redact(f"receiveNotification failed: {type(exc).__name__}")) from None
        if response.status_code >= 400:
            raise InboxError(f"receiveNotification returned HTTP {response.status_code}")
        if not response.content or response.text.strip() == "null":
            return None
        try:
            data = response.json()
        except ValueError:
            return None
        if not isinstance(data, dict) or "receiptId" not in data:
            return None
        return int(data["receiptId"]), data.get("body") or {}

    def delete(self, receipt_id: int) -> None:
        try:
            response = self._session.delete(self._delete_url(receipt_id), timeout=config.HTTP_TIMEOUT)
            if response.status_code >= 400:
                log.warning("deleteNotification returned HTTP %d", response.status_code)
        except requests.RequestException as exc:
            log.warning("deleteNotification failed: %s", redact(type(exc).__name__))


# --------------------------------------------------------------------------- #
#  Deciding whether an event is a question for the bot
# --------------------------------------------------------------------------- #
def _digits(jid: str | None) -> str:
    return (jid or "").split("@", 1)[0]


def _message_text(message_data: dict) -> tuple[str, dict | None]:
    """Return (text, quoted_message) for text-bearing message types, else ("", None)."""
    kind = message_data.get("typeMessage")
    if kind == "textMessage":
        return (message_data.get("textMessageData") or {}).get("textMessage", "") or "", None
    if kind in ("extendedTextMessage", "quotedMessage"):
        ext = message_data.get("extendedTextMessageData") or {}
        return ext.get("text", "") or "", message_data.get("quotedMessage")
    return "", None


def bot_ids(body: dict) -> set[str]:
    """Every id that refers to the bot: its own number plus any configured extras."""
    ids = set(config.BOT_MENTION_IDS)
    own = _digits((body.get("instanceData") or {}).get("wid"))
    if own:
        ids.add(own)
    # Short ids would match random numbers in a message; real ones are long.
    return {i for i in ids if len(i) >= 6}


def parse_question(body: dict, now: float | None = None) -> Question | None:
    """
    Turn a raw notification into a Question, or None if the bot should ignore it.

    Pure function (no network), so the security self-check can test it.
    """
    if body.get("typeWebhook") != "incomingMessageReceived":
        return None

    sender_data = body.get("senderData") or {}
    if sender_data.get("chatId") != config.ALLOWED_GROUP_ID:
        return None  # not our group: ignore, read nothing further

    ids = bot_ids(body)
    sender = sender_data.get("sender") or ""
    if _digits(sender) in ids:
        return None  # the bot's own message

    timestamp = body.get("timestamp")
    current = now if now is not None else time.time()
    if isinstance(timestamp, (int, float)) and current - timestamp > config.QA_MAX_AGE_SECONDS:
        return None  # too old to answer now

    message_data = body.get("messageData") or {}
    text, quoted = _message_text(message_data)
    text = text.strip()
    if not text:
        return None

    mentioned = any(f"@{bot_id}" in text for bot_id in ids)
    if not mentioned:
        # Mentions can also arrive as a list of ids next to the text.
        mentioned = any(bot_id and bot_id in json.dumps(message_data.get("extendedTextMessageData") or {})
                        for bot_id in ids)
    replied_to_bot = bool(quoted) and _digits(quoted.get("participant")) in ids
    prefixed = text.lower().startswith(FALLBACK_PREFIX)

    if not (mentioned or replied_to_bot or prefixed):
        return None

    clean = text
    for bot_id in ids:
        clean = clean.replace(f"@{bot_id}", " ")
    if clean.lower().lstrip().startswith(FALLBACK_PREFIX):
        clean = clean.lstrip()[len(FALLBACK_PREFIX):]
    clean = " ".join(clean.split())[: config.QA_MAX_QUESTION_CHARS]

    quoted_text = ""
    if replied_to_bot:
        quoted_text = (quoted.get("textMessage") or quoted.get("text") or "")[:2000]

    return Question(
        message_id=str(body.get("idMessage") or ""),
        sender=sender,
        sender_name=(sender_data.get("senderName") or "").strip()[:40],
        text=clean,
        quoted_text=quoted_text,
    )


# --------------------------------------------------------------------------- #
#  Rate limiting (in memory; resets if the server restarts)
# --------------------------------------------------------------------------- #
class RateLimiter:
    def __init__(self, per_person_per_hour: int, per_day: int) -> None:
        self.per_person = per_person_per_hour
        self.per_day = per_day
        self._by_person: dict[str, list[float]] = {}
        self._all: list[float] = []

    def check(self, sender: str, now: float | None = None) -> str | None:
        """Return None if allowed (and record it), else the reason it is refused."""
        t = now if now is not None else time.time()
        self._all = [x for x in self._all if t - x < 86_400]
        mine = [x for x in self._by_person.get(sender, []) if t - x < 3_600]
        if len(self._all) >= self.per_day:
            return "day"
        if len(mine) >= self.per_person:
            return "person"
        mine.append(t)
        self._by_person[sender] = mine
        self._all.append(t)
        return None
