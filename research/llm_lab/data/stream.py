"""
Streaming data: chunks, a shuffle that works on disk, token files and batches.

Phases 1-2 held the whole corpus in one tensor in memory. That stops working
long before the data is interesting: the 10-K sample here is 0.9 GB of text
and the full corpus is tens of gigabytes. Nothing in this module needs more
memory than one small piece at a time.

The path of a document:

  filing text (about 250 KB)
     |  chunk_text        cut at paragraph borders into pieces of <= 4 KB
     v
  chunk records           {"id", "cik", "year", "text"}
     |  ExternalShuffle   put them in a fixed pseudo-random order using files
     v
  parts/part_00000.jsonl  the split, in its final order
     |  write_tokens      tokenizer -> numbers, 2 bytes each
     v
  tokens_00000.bin        [EOT] chunk [EOT] chunk [EOT] ...  (uint16)
     |  TokenStream       memory-maps the files; reads only the windows it needs
     v
  x, y                    (B, T) batches for training; ordered windows for evaluation

Why chunks. A filing is far longer than the model's context, and the smallest
experiment (100 KB) is smaller than one filing. Cutting into 4 KB pieces and
shuffling them means a 100 KB sample already draws on about 25 different
companies, and "the first N bytes of the shuffled stream" is a fair random
sample for every N.

Why the shuffle is a sort. Each chunk gets a 64-bit key, a hash of (seed, id).
Sorting by the key IS a shuffle: the order looks random, but it is the same
order on every machine and every rebuild, so the 100 KB experiment is exactly
the first part of the 1 MB experiment, which is the first part of the 10 MB
one ("nested prefixes"). To sort without holding everything in memory, the top
bits of the key choose a bucket file; buckets are then sorted one at a time
and written out in bucket order. That is an external sort.

Why memory-mapping. np.memmap makes a file look like an array without reading
it. Asking for 32 windows touches only the few pages of the file that hold
them; the operating system keeps recently used pages cached and drops them
when memory is short. A 100 GB token file can be trained on with a few
megabytes of RAM.

Shapes: B batch size, T context length. A batch is x (B, T) and y (B, T) with
y[b, t] = the token after x[b, t].
"""

from __future__ import annotations

import hashlib
import json
import re
from array import array
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch

from research.llm_lab.data import locked

CHUNK_BYTES = 4096
INDEX = "index.json"
_SEPARATORS = (re.compile(r"(?<=\n\n)"), re.compile(r"(?<=\n)"), re.compile(r"(?<= )"))


# ------------------------------------------------------------------ chunks
def _nbytes(text: str) -> int:
    return len(text.encode("utf-8"))


def _units(text: str, limit: int, level: int = 0) -> Iterator[str]:
    """Pieces of at most `limit` bytes, cut at the coarsest border that works: paragraph, line, space, character."""
    if _nbytes(text) <= limit:
        yield text
    elif level == len(_SEPARATORS):
        step = max(1, limit // 4)                                # a UTF-8 character is at most 4 bytes
        for i in range(0, len(text), step):
            yield text[i:i + step]
    else:
        for part in _SEPARATORS[level].split(text):
            if part:
                yield from _units(part, limit, level + 1)


def chunk_text(text: str, target: int = CHUNK_BYTES) -> list[str]:
    """
    Cut a document into chunks of at most `target` BYTES. Nothing is added or
    dropped: "".join(chunk_text(t)) == t. Chunks are filled greedily, so all
    but the last are close to the target.
    """
    chunks, current, size = [], [], 0
    for unit in _units(text, target):
        n = _nbytes(unit)
        if n == 0:
            continue                                             # an empty document gives no chunks
        if current and size + n > target:
            chunks.append("".join(current))
            current, size = [], 0
        current.append(unit)
        size += n
    if current:
        chunks.append("".join(current))
    return chunks


# --------------------------------------------------------- external shuffle
def order_key(seed: str, record_id: str) -> int:
    """The chunk's place in the shuffled order: a 64-bit hash of (seed, id)."""
    return int.from_bytes(hashlib.blake2b(f"{seed}:{record_id}".encode("utf-8"), digest_size=8).digest(), "big")


class ExternalShuffle:
    """
    add() any number of records, then drain() them in key order.
    Memory: the write buffers (buffer_bytes) while adding, one bucket while draining.
    """

    def __init__(self, work_dir: str | Path, seed: str, n_buckets: int = 16, buffer_bytes: int = 32 * 1024 * 1024):
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.seed, self.n_buckets, self.buffer_bytes = seed, n_buckets, buffer_bytes
        self._buffers: list[list[str]] = [[] for _ in range(n_buckets)]
        self._buffered = 0
        self.records = 0
        for b in range(n_buckets):
            self._file(b).write_text("", encoding="utf-8")

    def _file(self, bucket: int) -> Path:
        return self.work_dir / f"bucket_{bucket:04d}.jsonl"

    def add(self, record: dict) -> None:
        key = order_key(self.seed, record["id"])
        line = json.dumps({"key": key, **record}, ensure_ascii=False) + "\n"
        self._buffers[key * self.n_buckets >> 64].append(line)   # top bits of the key: bucket order = key order
        self._buffered += len(line)
        self.records += 1
        if self._buffered >= self.buffer_bytes:
            self._flush()

    def _flush(self) -> None:
        for b, lines in enumerate(self._buffers):
            if lines:
                with open(self._file(b), "a", encoding="utf-8") as f:
                    f.writelines(lines)
        self._buffers = [[] for _ in range(self.n_buckets)]
        self._buffered = 0

    def drain(self) -> Iterator[dict]:
        self._flush()
        for b in range(self.n_buckets):
            path = self._file(b)
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(line) for line in f]
            rows.sort(key=lambda r: (r["key"], r["id"]))
            for row in rows:
                del row["key"]
                yield row
            path.unlink()
        if not any(self.work_dir.iterdir()):
            self.work_dir.rmdir()


# ------------------------------------------------------------- chunk files
def write_parts(records: Iterable[dict], out_dir: str | Path, part_bytes: int = 32 * 1024 * 1024) -> dict:
    """Write records, in the order given, to part_00000.jsonl, part_00001.jsonl, ... plus index.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts, f, companies = [], None, set()
    for record in records:
        if f is None or parts[-1]["bytes"] >= part_bytes:
            if f:
                f.close()
            parts.append({"file": f"part_{len(parts):05d}.jsonl", "chunks": 0, "bytes": 0})
            f = open(out_dir / parts[-1]["file"], "w", encoding="utf-8")
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        parts[-1]["chunks"] += 1
        parts[-1]["bytes"] += _nbytes(record["text"])
        companies.add(record.get("cik"))
    if f:
        f.close()
    index = {"chunks": sum(p["chunks"] for p in parts), "bytes": sum(p["bytes"] for p in parts),
             "companies": len(companies), "parts": parts}
    (out_dir / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


def read_index(directory: str | Path) -> dict:
    return json.loads((locked.guard(directory) / INDEX).read_text(encoding="utf-8"))


def iter_chunks(chunk_dir: str | Path, budget_bytes: int | None = None) -> Iterator[dict]:
    """
    Chunk records in their stored order, one at a time. With a budget, stop
    before the chunk that would take the total text past it (at least one
    chunk is always returned). Refuses to read a sealed test set.
    """
    chunk_dir = locked.guard(chunk_dir)
    used = 0
    for part in read_index(chunk_dir)["parts"]:
        with open(chunk_dir / part["file"], encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                n = _nbytes(record["text"])
                if budget_bytes is not None and used and used + n > budget_bytes:
                    return
                used += n
                yield record


# ------------------------------------------------------------- token files
def write_tokens(chunk_dir: str | Path, out_dir: str | Path, tokenizer, *, budget_bytes: int | None = None,
                 shard_tokens: int = 1 << 24) -> dict:
    """
    Encode chunks, in order, into uint16 files:  [EOT] chunk [EOT] chunk [EOT] ...
    A file ("shard") holds whole chunks and starts with EOT, so every shard is a
    complete stream by itself. chunks.npz keeps, for every chunk, its token
    count (with its closing EOT), its size in bytes, its company and its shard:
    that is what lets a loss in nats per token be turned into bits per BYTE,
    and what lets a byte budget be turned into a token position.
    """
    if tokenizer.vocab_size > 65536:
        raise ValueError("token ids are stored in 16 bits; this vocabulary does not fit")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eot = tokenizer.eot_id
    shards: list[dict] = []
    buffer = array("H", [eot])
    tokens, sizes, ciks, shard_of = [], [], [], []

    def flush() -> None:
        nonlocal buffer
        if len(buffer) > 1:
            name = f"tokens_{len(shards):05d}.bin"
            with open(out_dir / name, "wb") as f:
                buffer.tofile(f)
            shards.append({"file": name, "tokens": len(buffer)})
            buffer = array("H", [eot])

    for record in iter_chunks(chunk_dir, budget_bytes):
        ids = tokenizer.encode(record["text"])
        ids.append(eot)
        if len(buffer) > 1 and len(buffer) + len(ids) > shard_tokens:
            flush()
        buffer.extend(ids)
        tokens.append(len(ids))
        sizes.append(_nbytes(record["text"]))
        ciks.append(int(record["cik"]))
        shard_of.append(len(shards))
    flush()
    np.savez(out_dir / "chunks.npz", tokens=np.asarray(tokens, dtype=np.int64), bytes=np.asarray(sizes, dtype=np.int64),
             cik=np.asarray(ciks, dtype=np.int64), shard=np.asarray(shard_of, dtype=np.int64))
    index = {"vocab_size": tokenizer.vocab_size, "eot_id": eot, "dtype": "uint16", "chunks": len(tokens),
             "bytes": int(sum(sizes)), "tokens": int(sum(s["tokens"] for s in shards)), "shards": shards,
             "budget_bytes": budget_bytes}
    (out_dir / INDEX).write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    return index


class TokenStream:
    """
    Read-only view of a token directory, optionally limited to its first
    `budget_bytes` of text (whole chunks, at least one), and optionally
    without the chunks of some companies (`exclude_ciks`).

      batch(B, T, generator)        random training windows       x, y: (B, T)
      segments()                    each shard's usable tokens, for ordered evaluation
      array()                       all usable tokens as one array (small budgets; n-gram fitting)

    Per-chunk arrays (aligned with one another, length = chunks in the view):
      chunk_tokens, chunk_bytes, chunk_cik, chunk_shard

    Leaving chunks out (Phase 3.7). Two dev companies have text that also
    appears, word for word, in QuantMind Bench prompts, and some dev chunks
    mostly repeat training text. A dev loss that picks a checkpoint must not
    reward a model for predicting either, so the pretraining driver opens dev
    with exclude_ciks (every chunk of those companies) and exclude_chunks
    (chunk positions in the stored order: row k of chunks.npz, which is the
    k-th record of iter_chunks on the chunk files, because write_tokens
    encodes them in that order). The budget picks the prefix FIRST; then the
    chunks are removed from it, so the view is "the same prefix, minus those
    chunks". The kept chunks of each shard are copied into one array laid out
    like a shard, [EOT] chunk [EOT] chunk ... [EOT], so batch(), segments()
    and array() work unchanged and never see a removed token, not even as
    context for the next chunk. The copy costs 2 bytes per kept token (all of
    dev: about 9 MB). With neither argument nothing is copied and nothing
    changes. `excluded` says what was removed: in total, per company, and by
    position (a chunk named both ways is counted once in the total). Tokens
    include each chunk's closing EOT, as in chunk_tokens.
    """

    def __init__(self, directory: str | Path, budget_bytes: int | None = None,
                 exclude_ciks: Iterable[int] | None = None, exclude_chunks: Iterable[int] | None = None) -> None:
        self.directory = locked.guard(directory)                 # a sealed test set cannot be opened here
        self.index = read_index(self.directory)
        meta = np.load(self.directory / "chunks.npz")
        keep = len(meta["bytes"])
        if budget_bytes is not None:
            keep = max(1, int(np.searchsorted(np.cumsum(meta["bytes"]), budget_bytes, side="right")))
        self.chunk_tokens, self.chunk_bytes = meta["tokens"][:keep], meta["bytes"][:keep]
        self.chunk_cik, self.chunk_shard = meta["cik"][:keep], meta["shard"][:keep]
        self.vocab_size, self.eot_id = self.index["vocab_size"], self.index["eot_id"]
        self._maps, self._lengths = [], []
        for s, shard in enumerate(self.index["shards"]):
            used = int(self.chunk_tokens[self.chunk_shard == s].sum())
            if used:
                self._maps.append(np.memmap(self.directory / shard["file"], dtype=np.uint16, mode="r"))
                self._lengths.append(1 + used)                    # the leading EOT plus the chunks in the view
        self._lengths = np.asarray(self._lengths, dtype=np.int64)
        self.excluded = self._exclude(exclude_ciks, exclude_chunks, total=len(meta["bytes"]))

    def _exclude(self, ciks: Iterable[int] | None, chunks: Iterable[int] | None, total: int) -> dict:
        """Remove the chunks of the companies in `ciks` and at the positions in `chunks` (see the class notes). Returns what was removed."""
        wanted = sorted({int(c) for c in (() if ciks is None else ciks)})          # lists, tuples and numpy arrays alike
        positions = np.asarray(sorted({int(i) for i in (() if chunks is None else chunks)}), dtype=np.int64)
        if len(positions) and (positions[0] < 0 or positions[-1] >= total):
            raise ValueError(f"chunk positions must be between 0 and {total - 1} (the chunks of {self.directory})")
        by_cik = np.isin(self.chunk_cik, wanted)                 # (K,) True for a chunk of a listed company
        by_position = np.zeros(len(self.chunk_cik), dtype=bool)  # (K,) True for a listed position inside the view
        inside = positions[positions < len(by_position)]         # positions past the budget are not in the view
        by_position[inside] = True
        drop = by_cik | by_position                              # (K,) True for a chunk to remove
        size = lambda mask: {"chunks": int(mask.sum()), "tokens": int(self.chunk_tokens[mask].sum()),
                             "bytes": int(self.chunk_bytes[mask].sum())}
        report = {"ciks": {str(c): size(self.chunk_cik == c) for c in wanted},
                  "positions": {"requested": len(positions), "in_view": len(inside), **size(by_position),
                                "also_excluded_by_cik": int((by_position & by_cik).sum())},
                  **size(drop)}
        if not drop.any():
            return report                                        # nothing to remove: the memory maps stay as they are
        if drop.all():
            raise ValueError(f"every chunk of {self.directory} in the view is excluded; nothing would be left")
        maps, lengths = [], []
        for shard_map, s in zip(self._maps, np.unique(self.chunk_shard)):   # the shards in the view, in order
            in_shard = self.chunk_shard == s
            counts = self.chunk_tokens[in_shard]                 # (k,) tokens of each chunk, closing EOT included
            kept = ~drop[in_shard]                               # (k,)
            if not kept.any():
                continue                                         # every chunk of this shard is excluded
            tokens = np.asarray(shard_map[:1 + int(counts.sum())])          # [EOT] chunk [EOT] ... as stored
            mask = np.concatenate([[True], np.repeat(kept, counts)])         # keep the leading EOT, then whole chunks
            maps.append(tokens[mask])                            # a copy in memory, laid out like a shard
            lengths.append(int(mask.sum()))
        keep = ~drop
        self.chunk_tokens, self.chunk_bytes = self.chunk_tokens[keep], self.chunk_bytes[keep]
        self.chunk_cik, self.chunk_shard = self.chunk_cik[keep], self.chunk_shard[keep]
        self._maps, self._lengths = maps, np.asarray(lengths, dtype=np.int64)
        return report

    @property
    def n_tokens(self) -> int:
        return int(self._lengths.sum())

    @property
    def n_bytes(self) -> int:
        return int(self.chunk_bytes.sum())

    @property
    def n_chunks(self) -> int:
        return len(self.chunk_tokens)

    def segments(self) -> list[np.ndarray]:
        """One array view per shard: [EOT] chunk [EOT] chunk [EOT] ... Nothing is copied."""
        return [m[:n] for m, n in zip(self._maps, self._lengths)]

    def array(self) -> np.ndarray:
        """All tokens in the view as one int64 array (the leading EOT of later shards is dropped)."""
        parts = [np.asarray(seg if i == 0 else seg[1:], dtype=np.int64) for i, seg in enumerate(self.segments())]
        return np.concatenate(parts)

    def batch(self, batch_size: int, block_size: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """
        B random windows of T+1 tokens, drawn uniformly over all positions in
        the view. x is the first T tokens of each window and y the last T, so
        y[b, t] is the token that follows x[b, t].   x, y: (B, T) int64
        """
        usable = self._lengths - block_size - 1                  # number of valid window starts per shard
        if (usable <= 0).all():
            raise ValueError(f"no shard holds {block_size + 1} tokens; the view has {self.n_tokens}")
        weights = torch.from_numpy(np.clip(usable, 0, None).astype(np.float64))
        shard = torch.multinomial(weights, batch_size, replacement=True, generator=generator).numpy()
        u = torch.rand(batch_size, generator=generator, dtype=torch.float64).numpy()
        start = np.floor(u * usable[shard]).astype(np.int64)     # (B,)
        offsets = np.arange(block_size + 1)                      # (T+1,)
        out = np.empty((batch_size, block_size + 1), dtype=np.int64)
        for s in np.unique(shard):
            rows = np.nonzero(shard == s)[0]
            out[rows] = self._maps[s][start[rows, None] + offsets]   # (rows, T+1): only these pages are read
        window = torch.from_numpy(out)
        # Two separate tensors, each stored in one block of memory: the model flattens them with .view().
        return window[:, :-1].contiguous(), window[:, 1:].contiguous()
