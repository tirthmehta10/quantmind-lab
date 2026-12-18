#!/usr/bin/env python3
"""
Security self-check. Run it any time you change the code:

    python test_guards.py

It verifies the promises this bot makes, without sending anything:

    1. It can only ever message the one configured group.
    2. No secret can reach a log line or an error message.
    3. The sender only sends; nothing reads chat history.
    5. The live bot acts only on mentions of it inside the one group, and
       ignores everything else (other chats, private messages, old messages).

Exits 0 if every check passes, 1 otherwise. Uses fake credentials, so it is
safe to run anywhere and never touches the network.
"""

from __future__ import annotations

import os
import sys

# Fake credentials, set before importing config so it picks them up.
FAKE = {
    "GREEN_API_ID_INSTANCE": "1101234567",
    "GREEN_API_TOKEN": "fake-token-do-not-use-abcdef123456",
    "GREEN_API_URL": "https://api.green-api.com",
    "ALLOWED_GROUP_ID": "120363000000000000@g.us",
    "ALERT_CHAT_ID": "919876543210@c.us",
    "ALLOW_ALERT_CHAT": "false",
}
os.environ.update(FAKE)

import config  # noqa: E402
import inbox  # noqa: E402
import notifier  # noqa: E402
import utils  # noqa: E402

failures: list[str] = []


def check(description: str, condition: bool) -> None:
    print(f"  {'PASS' if condition else 'FAIL'}  {description}")
    if not condition:
        failures.append(description)


def blocked(chat_id) -> bool:
    try:
        config.assert_allowed_target(chat_id)
        return False
    except config.DisallowedTarget:
        return True


print("\n1. Single-target enforcement")
check("the configured group is allowed", not blocked(FAKE["ALLOWED_GROUP_ID"]))
check("a different group is refused", blocked("120363999999999999@g.us"))
check("a personal chat is refused", blocked("919876543210@c.us"))
check("an empty target is refused", blocked(""))
check("a missing target is refused", blocked(None))
check(
    "ALERT_CHAT_ID alone does not grant access (needs ALLOW_ALERT_CHAT=true)",
    blocked(FAKE["ALERT_CHAT_ID"]),
)
check("exactly one permitted target", len(config.allowed_targets()) == 1)

print("\n2. Secret redaction")
leaky = (
    f"POST {FAKE['GREEN_API_URL']}/waInstance{FAKE['GREEN_API_ID_INSTANCE']}"
    f"/sendMessage/{FAKE['GREEN_API_TOKEN']} -> 500"
)
redacted = utils.redact(leaky)
check("the API token is masked", FAKE["GREEN_API_TOKEN"] not in redacted)
check("the instance id is masked", FAKE["GREEN_API_ID_INSTANCE"] not in redacted)
check("the group id is masked", FAKE["ALLOWED_GROUP_ID"] not in utils.redact(FAKE["ALLOWED_GROUP_ID"]))
check(
    "numeric log arguments survive redaction (no %d breakage)",
    utils._RedactingFilter._scrub(42) == 42,
)

print("\n3. Send-only surface")
public_methods = {m for m in dir(notifier.GreenAPISender) if not m.startswith("_")}
check("the sender exposes only send()", public_methods == {"send"})
here = os.path.dirname(os.path.abspath(__file__))
source = open(os.path.join(here, "notifier.py"), encoding="utf-8").read()
for endpoint in ("receiveNotification", "lastIncomingMessages", "readChat", "getChatHistory"):
    # Mentions in the security comment are fine; an f-string URL build is not.
    check(f"the sender builds no request for {endpoint}", f"/{endpoint}/" not in source)
inbox_source = open(os.path.join(here, "inbox.py"), encoding="utf-8").read()
for endpoint in ("lastIncomingMessages", "readChat", "getChatHistory", "sendMessage"):
    check(f"the inbox builds no request for {endpoint}", f"/{endpoint}/" not in inbox_source)
check(
    "a receiveNotification URL is redacted in logs",
    FAKE["GREEN_API_TOKEN"] not in utils.redact(
        f"/waInstance1/receiveNotification/{FAKE['GREEN_API_TOKEN']}"
    ),
)

print("\n4. Group id validation")
check("a personal chat id is rejected as ALLOWED_GROUP_ID", bool(config.validate_group_id("911234@c.us")))
check("a valid group id is accepted", not config.validate_group_id(FAKE["ALLOWED_GROUP_ID"]))

print("\n5. Live bot: what counts as a question")
BOT = "15550001111"
NOW = 1_800_000_000


def note(text, chat=FAKE["ALLOWED_GROUP_ID"], sender="15552223333@c.us", age=0,
         kind="incomingMessageReceived", quoted=None):
    data = {"typeMessage": "textMessage", "textMessageData": {"textMessage": text}}
    if quoted is not None:
        data = {
            "typeMessage": "quotedMessage",
            "extendedTextMessageData": {"text": text},
            "quotedMessage": quoted,
        }
    return {
        "typeWebhook": kind,
        "instanceData": {"wid": f"{BOT}@c.us"},
        "timestamp": NOW - age,
        "idMessage": "ABC",
        "senderData": {"chatId": chat, "sender": sender, "senderName": "Sam"},
        "messageData": data,
    }


q = inbox.parse_question(note(f"@{BOT} is NVDA a buy?"), now=NOW)
check("an @mention in the group is a question", q is not None and q.text == "is NVDA a buy?")
check("'/ask' in the group is a question", inbox.parse_question(note("/ask how is tech"), now=NOW) is not None)
check(
    "a reply to the bot is a question",
    inbox.parse_question(note("and AMD?", quoted={"participant": f"{BOT}@c.us", "textMessage": "x"}), now=NOW)
    is not None,
)
check("ordinary group chat is ignored", inbox.parse_question(note("lunch at 1?"), now=NOW) is None)
check(
    "a reply to someone else is ignored",
    inbox.parse_question(note("lol", quoted={"participant": "15559998888@c.us"}), now=NOW) is None,
)
check(
    "a mention in ANOTHER group is ignored",
    inbox.parse_question(note(f"@{BOT} hi", chat="120363999999999999@g.us"), now=NOW) is None,
)
check(
    "a private message to the bot is ignored",
    inbox.parse_question(note(f"@{BOT} hi", chat="15552223333@c.us"), now=NOW) is None,
)
check(
    "the bot's own messages are ignored",
    inbox.parse_question(note(f"/ask x", sender=f"{BOT}@c.us"), now=NOW) is None,
)
check(
    "old questions (backlog) are ignored",
    inbox.parse_question(note(f"@{BOT} hi", age=config.QA_MAX_AGE_SECONDS + 60), now=NOW) is None,
)
check(
    "non-message events are ignored",
    inbox.parse_question(note(f"@{BOT} hi", kind="outgoingMessageReceived"), now=NOW) is None,
)
long_q = inbox.parse_question(note("/ask " + "x" * 5000), now=NOW)
check("very long questions are cut down", long_q is not None and len(long_q.text) <= config.QA_MAX_QUESTION_CHARS)

limiter = inbox.RateLimiter(per_person_per_hour=2, per_day=3)
results = [limiter.check("a", now=NOW + i) for i in range(3)]
check("per-person hourly limit applies", results == [None, None, "person"])
check("daily limit applies across people", [limiter.check("b", now=NOW), limiter.check("c", now=NOW)] == [None, "day"])

print("\n6. Isolation from the research lab")
import glob  # noqa: E402
import re  # noqa: E402

LAB_IMPORT = re.compile(r"^\s*(?:import|from)\s+research\b", re.MULTILINE)
for path in sorted(glob.glob(os.path.join(here, "*.py"))):
    text = open(path, encoding="utf-8").read()
    check(
        f"{os.path.basename(path)} does not import the research lab",
        not LAB_IMPORT.search(text),
    )
prod_reqs = open(os.path.join(here, "requirements.txt"), encoding="utf-8").read().lower()
check("requirements.txt has no ML training libraries", not any(
    lib in prod_reqs for lib in ("torch", "mlx", "transformers", "peft", "trl")
))

if failures:
    print(f"\n{len(failures)} check(s) FAILED:")
    for item in failures:
        print(f"  - {item}")
    sys.exit(1)

print("\nAll security checks passed.\n")
sys.exit(0)
