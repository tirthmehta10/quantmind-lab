"""
Pipeline 1 of 4: financial language pretraining.

  10-K filings -> company/time splits -> shuffled 4 KB chunks -> tokenizers -> token files

    .venv-research/bin/python -m research.llm_lab.data.build_pretrain             # build
    .venv-research/bin/python -m research.llm_lab.data.build_pretrain --report    # what was built

Output (git-ignored), artifacts/datasets/pretrain/v1/:

  chunks/{train,dev,val,val_seen}/     part_*.jsonl + index.json
  chunks/test/                         the same, SEALED (LOCK.json; see data/locked.py)
  tokenizers/{bytes,bpe4096}.json
  tokens/<tokenizer>/<split>/          tokens_*.bin + chunks.npz + index.json
  RECEIPT.json                         inputs with their hashes, licence, split policy, real counts

What this pipeline is for: teaching a model the LANGUAGE of financial
reporting by next-token prediction. It carries no labels and no prices. The
other three pipelines (instruction tuning, return prediction, verifiable
rewards) have different objectives and their own directories; nothing here is
shared with them except the raw downloads and the company split rule.

Three decisions worth knowing:

1. The tokenizer is learned from TRAIN text only (its first 10 MB). A
   vocabulary learned from evaluation text would have "seen" that text: common
   strings of the evaluation companies would get their own tokens and look
   cheaper than they are.

2. The test set is written once and sealed in the same run. A rebuild leaves
   it alone. Nothing in the lab's training code can open it (the loaders call
   locked.guard).

3. A filing that falls outside the split table is set aside, and the receipt
   says how many: an honest count of what the clean split costs.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from research.llm_lab.data import locked, registry, splits, stream
from research.llm_lab.data.sources import edgar_corpus
from research.llm_lab.tokenizer.bpe import BPETokenizer, bytes_tokenizer

LAB = Path(__file__).resolve().parents[1]
VERSION = "v1"
OUT = LAB / "artifacts" / "datasets" / "pretrain" / VERSION
SOURCE = "edgar_corpus"
OPEN_SPLITS = ("train", "dev", "val", "val_seen")              # everything except the sealed test set
MIN_FILING_BYTES = 2000                                        # shorter "filings" are cover pages or parse failures


@dataclass
class BuildConfig:
    chunk_bytes: int = stream.CHUNK_BYTES
    seed: str = "pretrain-v1"
    tokenizer_bytes: int = 10_000_000              # train text the BPE vocabulary is learned from
    bpe_vocab: int = 4096
    train_token_bytes: int | None = 120_000_000    # how much of train to encode now (None = all of it)
    n_buckets: int = 16
    shard_tokens: int = 1 << 24


def build_chunks(raw_files: list[Path], out: Path, policy: splits.SplitPolicy, cfg: BuildConfig) -> dict:
    """Read every filing once; write each split's chunks in shuffled order; seal the test split."""
    test_dir = out / "chunks" / "test"
    writing = [s for s in splits.SPLITS if not (s == "test" and locked.is_sealed(test_dir))]
    shuffles = {s: stream.ExternalShuffle(out / "work" / s, seed=f"{cfg.seed}:{s}", n_buckets=cfg.n_buckets)
                for s in writing}
    rows: list[tuple[int, int, str]] = []
    set_aside: Counter = Counter()
    seen_files: set[str] = set()
    train_companies: set[int] = set()
    read = 0
    for path in sorted(raw_files):
        for filing in edgar_corpus.iter_filings(path):
            read += 1
            cik, year, name = int(filing["cik"]), int(filing["year"]), filing["filename"]
            if name in seen_files:
                set_aside["the same filing twice"] += 1
                continue
            seen_files.add(name)
            split = splits.assign(cik, year, policy)
            if split is None:
                set_aside["company or year outside the split table"] += 1
                continue
            text = edgar_corpus.filing_text(filing)
            if len(text.encode("utf-8")) < MIN_FILING_BYTES:
                set_aside["almost empty filing"] += 1
                continue
            if split == "train":
                train_companies.add(cik)
            rows.append((cik, year, split))
            if split in shuffles:
                for k, chunk in enumerate(stream.chunk_text(text, cfg.chunk_bytes)):
                    shuffles[split].add({"id": f"{name}#{k:05d}", "cik": cik, "year": year, "text": chunk})

    # val_seen keeps only companies that really have a training filing (known only now, after the full pass).
    unseen = sum(1 for cik, _, split in rows if split == "val_seen" and cik not in train_companies)
    if unseen:
        set_aside["train-side company with no training filing"] = unseen
    rows = [r for r in rows if not (r[2] == "val_seen" and r[0] not in train_companies)]

    indexes = {}
    for split in writing:
        records = shuffles[split].drain()
        if split == "val_seen":
            records = (r for r in records if r["cik"] in train_companies)
        indexes[split] = stream.write_parts(records, out / "chunks" / split)
    shutil.rmtree(out / "work", ignore_errors=True)
    if "test" in writing and indexes["test"]["chunks"]:
        locked.seal(test_dir, note=f"pretrain {VERSION} test split: {policy.test_years} filings of test-side companies")

    report = splits.audit(rows, policy)
    filings = Counter(split for _, _, split in rows)
    table = {}
    for split in splits.SPLITS:
        table[split] = {"filings": filings.get(split, 0), "companies": report["companies"][split],
                        "years": report["years"][split]}
        if split in indexes:
            table[split].update(chunks=indexes[split]["chunks"], bytes=indexes[split]["bytes"])
    return {"filings_read": read, "splits": table, "set_aside": dict(set_aside), "problems": report["problems"]}


def build_tokenizers(out: Path, cfg: BuildConfig) -> dict[str, BPETokenizer]:
    """The byte tokenizer (nothing to learn) and a BPE vocabulary learned from the start of TRAIN."""
    texts = (r["text"] for r in stream.iter_chunks(out / "chunks" / "train", cfg.tokenizer_bytes))
    tokenizers = {"bytes": bytes_tokenizer(), f"bpe{cfg.bpe_vocab}": BPETokenizer.train(texts, cfg.bpe_vocab)}
    for name, tok in tokenizers.items():
        tok.save(out / "tokenizers" / f"{name}.json")
    return tokenizers


def build_tokens(out: Path, tokenizers: dict[str, BPETokenizer], cfg: BuildConfig) -> dict:
    table: dict[str, dict] = {}
    for name, tok in tokenizers.items():
        table[name] = {}
        for split in OPEN_SPLITS:
            budget = cfg.train_token_bytes if split == "train" else None
            index = stream.write_tokens(out / "chunks" / split, out / "tokens" / name / split, tok,
                                        budget_bytes=budget, shard_tokens=cfg.shard_tokens)
            table[name][split] = {"tokens": index["tokens"], "bytes": index["bytes"], "chunks": index["chunks"],
                                  "bytes_per_token": round(index["bytes"] / max(1, index["tokens"]), 4)}
    return table


def build(raw_files: list[Path], out: Path = OUT, policy: splits.SplitPolicy = splits.DEFAULT_POLICY,
          cfg: BuildConfig | None = None, inputs: list[dict] | None = None, licence: dict | None = None,
          rebuild: bool = False) -> dict:
    """
    Build the whole pipeline and return the receipt. A finished build is left
    alone unless rebuild=True; a rebuild replaces everything EXCEPT a sealed
    test split, whose line in the receipt is carried over.
    """
    cfg = cfg or BuildConfig()
    out = Path(out)
    receipt_path = out / "RECEIPT.json"
    previous = json.loads(receipt_path.read_text(encoding="utf-8")) if receipt_path.exists() else None
    if previous and not rebuild:
        return previous
    for name in ("tokens", "tokenizers", "work", *(f"chunks/{s}" for s in OPEN_SPLITS)):
        shutil.rmtree(out / name, ignore_errors=True)
    started = time.time()
    chunks = build_chunks(raw_files, out, policy, cfg)
    if "chunks" not in chunks["splits"]["test"] and previous:
        chunks["splits"]["test"] = previous["splits"]["test"]              # sealed earlier: keep its recorded counts
    if chunks["problems"]:
        raise RuntimeError(f"the split is not clean: {chunks['problems']}")
    tokenizers = build_tokenizers(out, cfg)
    tokens = build_tokens(out, tokenizers, cfg)
    test_dir = out / "chunks" / "test"
    receipt = {
        "dataset": "pretrain", "version": VERSION, "objective": "next-token prediction on financial text",
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.time() - started, 1),
        "inputs": inputs or [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(raw_files)],
        "licence": licence, "policy": asdict(policy), "config": asdict(cfg),
        "filings_read": chunks["filings_read"], "splits": chunks["splits"], "set_aside": chunks["set_aside"],
        "test_set": {"sealed": locked.is_sealed(test_dir),
                     "accesses": len(locked.access_log(test_dir)) if locked.is_sealed(test_dir) else None},
        "tokenizers": {name: {"vocab_size": tok.vocab_size, "merges": len(tok.merges), "learned_from": tok.info or None}
                       for name, tok in tokenizers.items()},
        "tokens": tokens,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return json.loads(receipt_path.read_text(encoding="utf-8"))            # exactly what a later call will read


def report(receipt: dict) -> str:
    lines = [f"pretrain {receipt['version']}  built {receipt['built_at']} in {receipt['seconds']} s  "
             f"({receipt['filings_read']:,} filings read)", "",
             f"{'split':<10}{'filings':>9}{'companies':>11}{'chunks':>10}{'MB of text':>12}  years"]
    for split, row in receipt["splits"].items():
        lines.append(f"{split:<10}{row['filings']:>9,}{row['companies']:>11,}{row.get('chunks', 0):>10,}"
                     f"{row.get('bytes', 0) / 1e6:>12.1f}  {row['years']}" + ("   SEALED" if split == "test" else ""))
    lines.append("")
    for reason, n in receipt["set_aside"].items():
        lines.append(f"set aside: {n:,}  ({reason})")
    lines.append("")
    lines.append(f"{'tokenizer':<10}{'split':<10}{'tokens':>14}{'MB encoded':>12}{'bytes/token':>13}")
    for name, per_split in receipt["tokens"].items():
        for split, row in per_split.items():
            lines.append(f"{name:<10}{split:<10}{row['tokens']:>14,}{row['bytes'] / 1e6:>12.1f}{row['bytes_per_token']:>13.3f}")
    lines.append("")
    lines.append(f"test set sealed: {receipt['test_set']['sealed']}   times opened: {receipt['test_set']['accesses']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    from research.llm_lab.data.store import RawStore

    parser = argparse.ArgumentParser(description="Build the financial language pretraining dataset.")
    parser.add_argument("--report", action="store_true", help="print the receipt of the existing build and stop")
    parser.add_argument("--rebuild", action="store_true", help="replace an existing build (the sealed test set is kept)")
    parser.add_argument("--part", default="validate", help="which upstream file of each year to use")
    args = parser.parse_args(argv)
    if args.report:
        print(report(json.loads((OUT / "RECEIPT.json").read_text(encoding="utf-8"))))
        return 0
    registry.require(SOURCE, "pretraining")                                # the licence gate: refuses, or returns the entry
    store = RawStore()
    raw, inputs = [], []
    for (year, part), (size, sha) in sorted(edgar_corpus.FILES.items()):
        path = store.path(SOURCE, f"{year}_{part}.jsonl")
        if part == args.part and path.exists():
            raw.append(path)
            inputs.append({"source": SOURCE, "name": path.name, "bytes": size, "sha256": sha,
                           "revision": edgar_corpus.REVISION})
    if not raw:
        raise SystemExit("no EDGAR-CORPUS files downloaded yet; see data/sources/edgar_corpus.py")
    receipt = build(raw, OUT, inputs=inputs, licence=registry.licence_summary([SOURCE]), rebuild=args.rebuild)
    print(report(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
