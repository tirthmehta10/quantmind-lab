"""
Green API sender — SEND-ONLY, single-target, secret-safe.

Why Green API at all
--------------------
Meta's official WhatsApp Cloud API and Twilio's WhatsApp API cannot post to
WhatsApp *groups* — they are built around 1:1 business-to-customer messaging.
Green API drives a linked WhatsApp Web session, which is the only practical way
to post to a normal friends group programmatically. That is the entire reason
for the choice.

Security properties enforced in this module
-------------------------------------------
1. ONE endpoint. `sendMessage` is the only Green API method this file knows how
   to construct. There is no code path here that can read, poll, reply to, or
   mark-as-read any chat — not for the target group, not for anything else.
2. ONE destination. Every send passes through `config.assert_allowed_target()`,
   which rejects anything outside the configured allowlist and aborts the run.
3. NO secret ever reaches a log. Green API puts the API token in the URL path,
   so the URL is never logged or included in an exception message; all
   outbound text passes through `utils.redact()` as a second line of defence.
4. No signature. Messages are sent exactly as composed, with nothing appended.
"""

from __future__ import annotations

import requests

import config
from utils import log, redact, retry

# Green API's fair-use guidance is roughly one message per second per instance.
MAX_MESSAGE_CHARS = 3500  # well inside Green API's limit; keeps phones happy


class SendError(RuntimeError):
    """Raised when a message could not be delivered after all retries."""


class GreenAPISender:
    """Minimal, send-only Green API client."""

    def __init__(
        self,
        id_instance: str | None = None,
        api_token: str | None = None,
        api_url: str | None = None,
    ) -> None:
        self._id_instance = id_instance or config.GREEN_API_ID_INSTANCE
        self._api_token = api_token or config.GREEN_API_TOKEN
        self._api_url = (api_url or config.GREEN_API_URL or "").rstrip("/")

        if not (self._id_instance and self._api_token and self._api_url):
            raise SendError(
                "Green API is not configured. Set GREEN_API_ID_INSTANCE, "
                "GREEN_API_TOKEN and GREEN_API_URL."
            )

        self._session = requests.Session()

    # -- internals ---------------------------------------------------------- #
    def _send_message_url(self) -> str:
        """
        Build the sendMessage URL.

        NEVER log or embed this in an exception: the final path segment is the
        API token.
        """
        return (
            f"{self._api_url}/waInstance{self._id_instance}"
            f"/sendMessage/{self._api_token}"
        )

    @retry(what="Green API sendMessage")
    def _post(self, chat_id: str, text: str, quoted_message_id: str | None = None) -> str:
        payload_out = {"chatId": chat_id, "message": text}
        if quoted_message_id:
            # Shows the reply under the question it answers. Still the same
            # sendMessage endpoint and the same allowlisted chat.
            payload_out["quotedMessageId"] = quoted_message_id
        response = self._session.post(
            self._send_message_url(),
            json=payload_out,
            timeout=config.HTTP_TIMEOUT,
        )
        if response.status_code >= 400:
            # Deliberately reconstruct the error without the URL.
            body = redact(response.text)[:300]
            raise SendError(f"Green API returned HTTP {response.status_code}: {body}")
        try:
            payload = response.json()
        except ValueError:
            payload = {}
        message_id = str(payload.get("idMessage") or "")
        if not message_id:
            raise SendError(f"Green API response missing idMessage: {redact(payload)}")
        return message_id

    # -- public API --------------------------------------------------------- #
    def send(
        self,
        chat_id: str | None,
        text: str,
        quoted_message_id: str | None = None,
    ) -> list[str]:
        """
        Send ``text`` to ``chat_id``, optionally as a reply to one message.

        The target is validated against the allowlist first; a disallowed
        target raises `config.DisallowedTarget` and the run aborts without any
        network call being made.
        """
        target = config.assert_allowed_target(chat_id)

        parts = _split_message(text)
        message_ids: list[str] = []
        for index, part in enumerate(parts, start=1):
            # Only the first part quotes the question; the rest follow it.
            quote = quoted_message_id if index == 1 else None
            message_id = self._post(target, part, quote)
            message_ids.append(message_id)
            log.info(
                "Delivered message %d/%d (%d chars, id %s)",
                index,
                len(parts),
                len(part),
                message_id,
            )
        return message_ids


def _split_message(text: str, limit: int = MAX_MESSAGE_CHARS) -> list[str]:
    """
    Split on blank lines if a message somehow exceeds the limit.

    Splitting on paragraph boundaries keeps each part readable on its own; a
    naive character split would cut a section header away from its numbers.
    """
    if len(text) <= limit:
        return [text]

    parts: list[str] = []
    current = ""
    for block in text.split("\n\n"):
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                parts.append(current)
            current = block[:limit]
    if current:
        parts.append(current)
    return parts


# --------------------------------------------------------------------------- #
#  Error alerting
# --------------------------------------------------------------------------- #
def send_error_alert(mode: str, error: BaseException) -> None:
    """
    Best-effort failure alert.

    Goes to ALERT_CHAT_ID only when the operator has explicitly opted in by
    setting ALLOW_ALERT_CHAT=true. With the default configuration this bot can
    message exactly one chat — the group — and failures are visible in the
    GitHub Actions log instead.

    This function never raises: a failure to report a failure must not mask the
    original error.
    """
    if not (config.ALLOW_ALERT_CHAT and config.ALERT_CHAT_ID):
        log.info("Error alerts are not enabled (ALLOW_ALERT_CHAT unset) — logging only")
        return

    summary = redact(f"{type(error).__name__}: {error}")[:400]
    text = (
        f"⚠️ Market brief failed\n"
        f"Mode: {mode}\n"
        f"Error: {summary}\n\n"
        f"Check the GitHub Actions run log for the full trace."
    )
    try:
        GreenAPISender().send(config.ALERT_CHAT_ID, text)
        log.info("Error alert delivered")
    except Exception as exc:  # noqa: BLE001 - alerting must never raise
        log.error("Could not deliver error alert: %s", redact(exc))
