"""
OPTIONAL: a Claude-written "why the market moved" paragraph for the closing wrap.

This module is strictly additive. If ANTHROPIC_API_KEY is unset, the package is
missing, the call errors, or the model declines, the caller silently uses the
deterministic recap from `analysis.closing_narrative()`. Nothing downstream
knows or cares which one it got.

Why it is worth having: the rules-based recap is accurate but templated. Given
the same fact sheet, a model writes the causal link between rate moves, sector
rotation and breadth in ordinary English — which is exactly the sentence a
group of friends actually reads.

Guardrails
----------
*  The model receives ONLY the numbers the bot already fetched. It is
   instructed not to invent causes, and told explicitly that it has no news
   access — an LLM guessing at "why" from price action alone is how you end up
   confidently attributing a selloff to an event that never happened.
*  Output is length-capped and stripped; anything suspicious is discarded in
   favour of the deterministic text.
"""

from __future__ import annotations

import config
from utils import log

# Claude Opus 5. Thinking is on by default on this model, so `max_tokens` must
# cover reasoning *and* the visible answer — hence 2000 for a ~60-word output.
# Effort is set to "low": this is a short, well-specified writing task, and low
# effort on Opus 5 is both fast and strong. (We deliberately do NOT disable
# thinking — on Opus 5 that can leak internal tags into the visible response.)
MODEL = "claude-opus-5"
MAX_TOKENS = 2000
MAX_RECAP_CHARS = 700

SYSTEM_PROMPT = """You write the closing paragraph of a daily US stock market \
wrap-up for a WhatsApp group of non-professional investors.

Write 2-3 sentences explaining what happened today and, where the data supports \
it, why. Plain English, no jargon, no bullet points, no headings, no emoji, no \
preamble. Do not address the reader or refer to yourself.

You are given only market data. You have NO access to news, headlines, or \
company announcements. Therefore:
- Explain moves in terms of what the data actually shows: index direction, \
sector rotation, breadth, volatility, rates, commodities.
- Never invent or assume a news event, earnings result, policy decision, or \
economic release as the cause.
- If the data does not support a clear explanation, say the move lacked an \
obvious driver rather than manufacturing one.
- Do not give investment advice or make predictions.

Do not repeat the raw numbers back verbatim; they are already shown above your \
paragraph. Interpret them."""


def generate_recap(facts: str) -> str | None:
    """Return a recap paragraph, or None to signal 'use the built-in one'."""
    if not config.ANTHROPIC_API_KEY:
        return None

    try:
        import anthropic
    except ImportError:
        log.info("anthropic package not installed — using the built-in recap")
        return None

    try:
        client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Today's market data:\n\n"
                        f"{facts}\n\n"
                        "Write the 2-3 sentence recap."
                    ),
                }
            ],
        )
    except Exception as exc:  # noqa: BLE001 - optional feature, never fatal
        log.warning("Claude recap unavailable (%s) — using the built-in recap", exc)
        return None

    # Always check stop_reason before touching content: on a refusal the
    # content list can be empty, and indexing it would raise.
    if getattr(response, "stop_reason", None) == "refusal":
        log.warning("Claude declined the recap request — using the built-in recap")
        return None

    text = "".join(
        block.text for block in response.content if getattr(block, "type", "") == "text"
    ).strip()

    if not text or len(text) > MAX_RECAP_CHARS:
        log.warning("Claude recap was empty or over-long — using the built-in recap")
        return None

    log.info("Using Claude-written recap (%d chars)", len(text))
    return text
