"""
Phase 3, part 2: the byte-pair-encoding tokenizer.

The fast trainer and encoder are checked against slow versions written the
obvious way, so the bookkeeping (incremental pair counts, lazy heap, encoding
by rank) cannot drift from the plain definition of BPE.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bpe.py
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path

import pytest

from research.llm_lab.tokenizer.bpe import END_OF_TEXT, PATTERN, BPETokenizer, _merge, bytes_tokenizer

LAB = Path(__file__).resolve().parents[1]
FINANCE = (LAB / "data" / "finance_corpus.txt").read_text(encoding="utf-8")

SAMPLES = [
    "",
    "Net revenue rose 4.5% to $1,234 million.",
    "  leading spaces\tand\ttabs\n\nand blank lines   ",
    "snake_case __dunder__ 3_000 a_b",
    "Zürich café naïve façade — “quoted” ‘text’ … 10 € £5 ¥300",
    "emoji 📈📉 and CJK 株式会社 and Arabic digits ١٢٣٤",
    "1234567890 12,345,678.90 (1,234) 0.001%",
    "<|endoftext|> appears inside a document",
    "\n\n\n",
    "a",
]


def slow_train(texts: list[str], n_merges: int, min_pair_count: int = 2) -> list[tuple[int, int]]:
    """BPE training by the book: recount every pair from scratch before each merge."""
    table = Counter(chunk for text in texts for chunk in PATTERN.findall(text))
    words = {chunk: list(chunk.encode("utf-8")) for chunk in table}
    merges = []
    for _ in range(n_merges):
        counts: Counter = Counter()
        for chunk, symbols in words.items():
            for pair in zip(symbols, symbols[1:]):
                counts[pair] += table[chunk]
        if not counts:
            break
        best = min(counts, key=lambda p: (-counts[p], p))           # most frequent; ties to the smaller pair
        if counts[best] < min_pair_count:
            break
        new = 256 + len(merges)
        merges.append(best)
        words = {chunk: _merge(symbols, best[0], best[1], new) for chunk, symbols in words.items()}
    return merges


def slow_encode(tok: BPETokenizer, text: str) -> list[int]:
    """Encoding by the book: apply every merge rule, in the order it was learned, to every chunk."""
    out = []
    for chunk in PATTERN.findall(text):
        ids = list(chunk.encode("utf-8"))
        for rank, (a, b) in enumerate(tok.merges):
            ids = _merge(ids, a, b, 256 + rank)
        out.extend(ids)
    return out


def random_text(rng: random.Random, n_words: int) -> str:
    words = ["revenue", "net", "income", "rose", "fell", "million", "billion", "the", "of", "to", "quarter",
             "fiscal", "2019", "2020", "4.5%", "$1,234", "margin", "margins", "operating", "operations", "café"]
    return " ".join(rng.choice(words) for _ in range(n_words)) + rng.choice([".", "\n", "  ", ""])


# -------------------------------------------------------------- chunking
@pytest.mark.parametrize("text", SAMPLES)
def test_chunks_join_back_into_the_text(text):
    assert "".join(PATTERN.findall(text)) == text


def test_chunk_rules():
    assert PATTERN.findall("Net revenue rose 4.5%") == ["Net", " revenue", " rose", " 4", ".", "5", "%"]
    assert PATTERN.findall("1234567") == ["123", "456", "7"]                  # at most three digits per chunk
    assert PATTERN.findall("a b") == ["a", " b"]                              # one space rides with the next word
    assert PATTERN.findall("a  b") == ["a", "  ", "b"]                        # a longer run of white space stands alone
    assert PATTERN.findall("a.\n\nB") == ["a", ".", "\n\n", "B"]              # so a paragraph break can become one token
    assert PATTERN.findall("x_y") == ["x", "_", "y"]


# -------------------------------------------------------------- training
def test_training_follows_the_worked_example():
    tok = BPETokenizer.train(["low lower lowest"], vocab_size=256 + 4 + 1)
    assert [tok.token_bytes[256 + i] for i in range(4)] == [b"lo", b"low", b" low", b" lowe"]
    assert [tok.token_text(i) for i in tok.encode(" lowest")] == [" lowe", "s", "t"]
    assert tok.encode("low") == [257]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fast_training_matches_the_slow_definition(seed):
    rng = random.Random(seed)
    texts = [random_text(rng, rng.randint(5, 60)) for _ in range(30)]
    fast = BPETokenizer.train(texts, vocab_size=256 + 120 + 1)
    assert fast.merges == slow_train(texts, 120)


def test_training_matches_the_slow_definition_on_the_finance_corpus():
    assert BPETokenizer.train([FINANCE], vocab_size=256 + 300 + 1).merges == slow_train([FINANCE], 300)


def test_training_is_deterministic_streaming_and_independent_of_text_order():
    rng = random.Random(7)
    texts = [random_text(rng, 40) for _ in range(20)]
    a = BPETokenizer.train(texts, 400)
    b = BPETokenizer.train((t for t in texts), 400)                           # a generator, read once
    c = BPETokenizer.train(list(reversed(texts)), 400)
    assert a.merges == b.merges == c.merges
    assert a.info["texts"] == 20 and a.info["bytes"] == sum(len(t.encode()) for t in texts)


def test_vocabulary_size_accounting_and_early_stop():
    tok = BPETokenizer.train([FINANCE], vocab_size=600)
    assert tok.vocab_size == 600 and len(tok.merges) == 600 - 256 - 1 and tok.eot_id == 599
    tiny = BPETokenizer.train(["ab ab cd"], vocab_size=5000)                  # chunks "ab", " ab", " cd"
    assert tiny.merges == [(ord("a"), ord("b"))]                              # the only pair seen twice; then it stops
    assert tiny.vocab_size == 256 + 1 + 1
    assert BPETokenizer.train(["ab ab cd"], 5000, min_pair_count=1).vocab_size > tiny.vocab_size
    with pytest.raises(ValueError):
        BPETokenizer.train(["x"], vocab_size=200)                             # smaller than the 256 bytes
    plain = bytes_tokenizer()
    assert plain.vocab_size == 257 and plain.encode("Az") == [65, 122] and plain.eot_id == 256


def test_merges_never_cross_a_chunk_border():
    tok = BPETokenizer.train([FINANCE], vocab_size=900)
    for token in tok.token_bytes[256:]:
        text = token.decode("utf-8", errors="replace")
        assert " " not in text[1:] or text.isspace(), text                    # a space only at the start
        assert len(PATTERN.findall(text)) == 1, text                          # the token is inside one chunk
        assert sum(ch.isdigit() for ch in text) <= 3, text


# ------------------------------------------------------- encode / decode
@pytest.mark.parametrize("text", SAMPLES)
def test_round_trip_is_exact(text):
    for tok in (bytes_tokenizer(), BPETokenizer.train([FINANCE], 700)):
        ids = tok.encode(text)
        assert tok.decode(ids) == text
        assert tok.eot_id not in ids                                          # text can never produce the marker


def test_round_trip_on_random_text_and_agreement_with_the_slow_encoder():
    tok = BPETokenizer.train([FINANCE], 800)
    rng = random.Random(3)
    for _ in range(50):
        text = random_text(rng, rng.randint(1, 80))
        ids = tok.encode(text)
        assert tok.decode(ids) == text and ids == slow_encode(tok, text)
    assert tok.encode(FINANCE) == slow_encode(tok, FINANCE)


def test_bpe_compresses_text_it_was_trained_on_and_bytes_do_not():
    tok = BPETokenizer.train([FINANCE], 800)
    n_bytes = len(FINANCE.encode("utf-8"))
    assert len(bytes_tokenizer().encode(FINANCE)) == n_bytes
    assert n_bytes / len(tok.encode(FINANCE)) > 2.0                           # more than two bytes per token


def test_documents_end_with_the_marker_and_decode_shows_it():
    tok = BPETokenizer.train([FINANCE], 500)
    ids = tok.encode_document("Gold fell.")
    assert ids[-1] == tok.eot_id and tok.eot_id not in ids[:-1]
    assert tok.decode(ids) == "Gold fell." + END_OF_TEXT
    assert tok.decode([0xE2, 0x82]) == "�"                               # half a character does not crash


def test_save_and_load(tmp_path):
    tok = BPETokenizer.train([FINANCE], 600)
    path = tmp_path / "tok" / "bpe.json"
    tok.save(path)
    again = BPETokenizer.load(path)
    assert again.merges == tok.merges and again.vocab_size == 600 and again.info == tok.info
    assert again.encode(FINANCE) == tok.encode(FINANCE)
    path.write_text(path.read_text().replace('"byte_bpe"', '"something_else"'))
    with pytest.raises(ValueError):
        BPETokenizer.load(path)
