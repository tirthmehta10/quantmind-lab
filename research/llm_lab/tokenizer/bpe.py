"""
Byte-pair encoding (BPE) tokenizer, written from scratch.

Why not keep the character tokenizer of Phases 1-2?
    A character model spends its capacity learning to spell. "revenue" is
    seven predictions, and a context of 64 characters is about ten words. With
    BPE, frequent strings become single tokens (" revenue", " million",
    " fiscal"), so the same context length reaches three to four times further
    back and the model works on words rather than letters.

How it learns the vocabulary
    1. Start with 256 tokens: one per byte value. Any text at all is a
       sequence of bytes (UTF-8), so nothing is ever "unknown".
    2. Count every pair of neighbouring tokens in the training text.
    3. Replace the most frequent pair by one new token. Remember the rule.
    4. Repeat from 2 until the vocabulary has the wanted size.
    The ordered list of rules ("merges") IS the tokenizer.

    Worked example on the text "low lower lowest" (bytes shown as letters):
       pairs: (l,o) x3, (o,w) x3, (w,e) x2, ...   -> merge (l,o)  = token 256 "lo"
       pairs: (lo,w) x3, (w,e) x2, ...            -> merge (lo,w) = token 257 "low"
       pairs: (low,e) x2, ...                     -> merge (low,e) = token 258 "lowe"
    "lowest" is now [lowe][s][t]: 3 tokens instead of 6 bytes.

How it encodes new text
    Apply the same rules in the same order: find the pair in the text whose
    rule was learned earliest, merge it, repeat until no rule applies.

Two details that make it practical
  * Text is first cut into chunks (a word with its leading space, a run of at
    most three digits, a run of punctuation, a run of whitespace) and merges
    never cross a chunk border. Counting then works on the table of DISTINCT
    chunks and how often each occurs, which is thousands of times smaller than
    the text. Digits are capped at three per chunk so that numbers are built
    from a small set of pieces instead of one token per number.
  * Training keeps, for every pair, its count and the chunks that contain it,
    so a merge only touches the chunks it changes.

Round trip: decode(encode(text)) == text for every string. Bytes are never
dropped or normalised, which matters for figures: "1,234.5" must come back
exactly.

Comparing models that use different tokenizers
    Loss per token is not comparable: a BPE token carries about four bytes, a
    byte token one. The common unit is bits per byte:
        bits per byte = (total nats over the text) / (ln 2 x bytes of the text)

    .venv-research/bin/python -m research.llm_lab.tokenizer.bpe --demo "Net revenue rose 4.5% to $1,234 million."
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

END_OF_TEXT = "<|endoftext|>"

# Every character belongs to exactly one of five classes: whitespace, letter,
# digit, underscore, other. Each alternative below matches a run of one class
# (with at most one leading space), so the chunks always join back into the
# original text.
PATTERN = re.compile(r" ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+| ?_+|\s+")


def _merge(symbols: list[int], a: int, b: int, new: int) -> list[int]:
    """Replace every neighbouring (a, b) in `symbols` by `new`, left to right."""
    out, i, n = [], 0, len(symbols)
    while i < n:
        if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
            out.append(new)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int]], special_tokens: tuple[str, ...] = (END_OF_TEXT,),
                 info: dict | None = None) -> None:
        self.merges = [tuple(m) for m in merges]
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}     # pair -> the order it was learned in
        self.token_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.token_bytes.append(self.token_bytes[a] + self.token_bytes[b])
        self.special_tokens = tuple(special_tokens)
        self.special_ids = {name: len(self.token_bytes) + i for i, name in enumerate(self.special_tokens)}
        self.info = info or {}
        self._cache: dict[str, tuple[int, ...]] = {}

    # ------------------------------------------------------------ properties
    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes) + len(self.special_tokens)

    @property
    def eot_id(self) -> int:
        return self.special_ids[END_OF_TEXT]

    # ----------------------------------------------------------------- train
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, special_tokens: tuple[str, ...] = (END_OF_TEXT,),
              min_pair_count: int = 2) -> "BPETokenizer":
        """
        Learn merges from an iterable of strings. The texts are consumed one
        at a time and only the table of distinct chunks is kept, so memory
        does not grow with the amount of text.

        vocab_size counts everything: 256 bytes + merges + special tokens.
        Training stops early when the best remaining pair occurs fewer than
        min_pair_count times (merging a pair seen once teaches nothing).
        """
        n_merges = vocab_size - 256 - len(special_tokens)
        if n_merges < 0:
            raise ValueError(f"vocab_size must be at least {256 + len(special_tokens)}")

        table: Counter[str] = Counter()
        n_texts = n_bytes = 0
        for text in texts:
            table.update(PATTERN.findall(text))
            n_texts += 1
            n_bytes += len(text.encode("utf-8"))

        words = [list(chunk.encode("utf-8")) for chunk in table]         # each distinct chunk as byte tokens
        freq = list(table.values())                                       # how often that chunk occurs
        pair_count: dict[tuple[int, int], int] = {}
        pair_words: dict[tuple[int, int], set[int]] = {}
        for wi, symbols in enumerate(words):
            for pair in zip(symbols, symbols[1:]):
                pair_count[pair] = pair_count.get(pair, 0) + freq[wi]
                pair_words.setdefault(pair, set()).add(wi)

        # A heap gives the most frequent pair without scanning all pairs each
        # round. Counts change, so entries go stale; an entry is used only if
        # it still shows the pair's current count. Ties go to the smaller pair,
        # which makes training deterministic.
        heap = [(-count, pair) for pair, count in pair_count.items()]
        heapq.heapify(heap)
        merges: list[tuple[int, int]] = []
        while len(merges) < n_merges and heap:
            negative, pair = heapq.heappop(heap)
            if pair_count.get(pair, 0) != -negative:
                continue                                                  # stale entry
            if -negative < min_pair_count:
                break
            a, b = pair
            new = 256 + len(merges)
            merges.append(pair)
            touched: set[tuple[int, int]] = set()
            for wi in list(pair_words[pair]):
                old, f = words[wi], freq[wi]
                merged = _merge(old, a, b, new)
                for p in zip(old, old[1:]):                               # take this chunk's old pairs out ...
                    pair_count[p] -= f
                    pair_words[p].discard(wi)
                    touched.add(p)
                for p in zip(merged, merged[1:]):                         # ... and put its new pairs in
                    pair_count[p] = pair_count.get(p, 0) + f
                    pair_words.setdefault(p, set()).add(wi)
                    touched.add(p)
                words[wi] = merged
            for p in touched:
                if pair_count[p] > 0:
                    heapq.heappush(heap, (-pair_count[p], p))
                else:
                    del pair_count[p], pair_words[p]
        info = {"texts": n_texts, "bytes": n_bytes, "chunks": sum(freq), "distinct_chunks": len(freq),
                "requested_vocab_size": vocab_size, "min_pair_count": min_pair_count}
        return cls(merges, special_tokens, info)

    # ---------------------------------------------------------------- encode
    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # The pair that was learned first is merged first, as in training.
            pair = min(zip(ids, ids[1:]), key=lambda p: self.ranks.get(p, len(self.ranks)))
            if pair not in self.ranks:
                break
            ids = _merge(ids, pair[0], pair[1], 256 + self.ranks[pair])
        return tuple(ids)

    def encode(self, text: str) -> list[int]:
        """
        Text -> token ids. Special tokens are never produced from text: the
        string "<|endoftext|>" inside a document is encoded as ordinary
        characters, so a document cannot fake an end-of-text marker.
        """
        if not self.merges:                                               # the byte tokenizer: nothing to merge
            return list(text.encode("utf-8"))
        out: list[int] = []
        cache = self._cache
        for chunk in PATTERN.findall(text):
            ids = cache.get(chunk)
            if ids is None:
                if len(cache) >= 1_000_000:                               # bound memory on very large corpora
                    cache.clear()
                ids = cache[chunk] = self._encode_chunk(chunk)
            out.extend(ids)
        return out

    def encode_document(self, text: str) -> list[int]:
        """The document's tokens followed by the end-of-text id (how documents are joined into one stream)."""
        return self.encode(text) + [self.eot_id]

    # ---------------------------------------------------------------- decode
    def decode(self, ids: Iterable[int]) -> str:
        n = len(self.token_bytes)
        parts = []
        for i in ids:
            parts.append(self.token_bytes[i] if i < n else self.special_tokens[i - n].encode("utf-8"))
        # A model may stop in the middle of a multi-byte character; show that as U+FFFD instead of failing.
        return b"".join(parts).decode("utf-8", errors="replace")

    def token_text(self, token_id: int) -> str:
        return self.decode([token_id])

    # ------------------------------------------------------------- save/load
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "type": "byte_bpe", "version": 1, "pattern": PATTERN.pattern,
            "merges": [list(m) for m in self.merges], "special_tokens": list(self.special_tokens), "info": self.info,
        }), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc.get("type") != "byte_bpe" or doc.get("pattern") != PATTERN.pattern:
            raise ValueError(f"{path} was not written by this tokenizer (type or chunk pattern differs)")
        return cls([tuple(m) for m in doc["merges"]], tuple(doc["special_tokens"]), doc.get("info"))


def bytes_tokenizer() -> BPETokenizer:
    """
    BPE with zero merges: one token per byte (257 tokens with end-of-text).
    For English text this is the character tokenizer of Phases 1-2 without an
    <unk> token, and it is the fixed point every BPE vocabulary is compared with.
    """
    return BPETokenizer([])


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--demo", default="Net revenue rose 4.5% to $1,234 million.", help="text to tokenize")
    parser.add_argument("--tokenizer", help="a saved tokenizer JSON; without it a tiny one is trained on the demo text")
    args = parser.parse_args(argv)
    tok = BPETokenizer.load(args.tokenizer) if args.tokenizer else BPETokenizer.train([args.demo] * 3, 270)
    ids = tok.encode(args.demo)
    print(f"vocabulary {tok.vocab_size} tokens ({len(tok.merges)} merges)")
    print(f"{len(args.demo.encode('utf-8'))} bytes -> {len(ids)} tokens")
    print(" | ".join(repr(tok.token_text(i))[1:-1] for i in ids))
    assert tok.decode(ids) == args.demo
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
