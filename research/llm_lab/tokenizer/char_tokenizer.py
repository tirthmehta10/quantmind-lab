"""
Character-level tokenizer.

A tokenizer turns text into a list of integers (token ids) and back. A language
model never sees letters, only these ids.

Character-level is the simplest possible scheme: every distinct character in
the training text becomes one token. "AAPL +2%" becomes 8 ids, one per
character, including the space.

    vocabulary  = ["<unk>", " ", "%", "+", "2", "A", "L", "P", ...]
    encode("AP") = [5, 7]            # index of each character in the vocabulary
    decode([5, 7]) = "AP"

Trade-off, and why later phases move to subword (BPE) tokens:
    + tiny vocabulary (~80 ids), no out-of-vocabulary words, trivial to read
    - sequences are long (one id per character), so the model must spend its
      capacity learning to spell before it can learn meaning

Id 0 is reserved for <unk>: a character that never appeared in training
(e.g. an emoji) encodes to 0 instead of crashing, and decodes to "?".
"""

from __future__ import annotations

import json
from pathlib import Path

UNK_TOKEN = "<unk>"
UNK_ID = 0


class CharTokenizer:
    def __init__(self, chars: list[str]) -> None:
        if len(set(chars)) != len(chars):
            raise ValueError("characters must be unique")
        if any(len(c) != 1 for c in chars):
            raise ValueError("every vocabulary entry must be exactly one character")
        self.chars = list(chars)
        # id 0 is <unk>; real characters start at 1.
        self.stoi = {c: i + 1 for i, c in enumerate(self.chars)}
        self.itos = {i + 1: c for i, c in enumerate(self.chars)}

    # -- construction --------------------------------------------------------
    @classmethod
    def train(cls, text: str) -> "CharTokenizer":
        """Build the vocabulary from text. Sorted, so the same text always gives the same ids."""
        if not text:
            raise ValueError("cannot train a tokenizer on empty text")
        return cls(sorted(set(text)))

    # -- core ----------------------------------------------------------------
    @property
    def vocab_size(self) -> int:
        return len(self.chars) + 1  # +1 for <unk>

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, UNK_ID) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos.get(int(i), "?") for i in ids)

    # -- persistence ---------------------------------------------------------
    def save(self, path: str | Path) -> None:
        payload = {"type": "char", "unk_token": UNK_TOKEN, "chars": self.chars}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "char":
            raise ValueError(f"not a character tokenizer file: {path}")
        return cls(payload["chars"])
