"""
Phase 3.7, part 1: the dataset inventory.

    .venv-research/bin/python -m research.llm_lab.data.audit
        -> artifacts/eval/phase_3_7/audit/inventory.{json,md}

One row per data item the lab holds or has considered, with its place on a ladder that earlier reports
blurred together:

    proposed     in the licence registry, never downloaded
    downloaded   raw files on disk under data/downloads/<source>/, listed in that folder's manifest
    processed    turned into a dataset version under artifacts/datasets/<name>/<version>/ (with a RECEIPT.json)
    trained      a saved model, or a recorded training run, used it as training data
    evaluated    a recorded evaluation used it

Where every fact comes from (nothing is copied from a previous report):

    licence, status, uses       data/sources.json (the licence registry and its gate)
    files, bytes, fetch dates   each download folder's manifest.jsonl and the files themselves
    split counts                each dataset's RECEIPT.json
    sealed test sets            LOCK.json (when, why, which files), the file size from the file system, and the
                                access log. The audit never opens a sealed data file: a test makes the file
                                unreadable and the audit still runs.
    companies, years,           a scan of every NON-sealed split (pretraining chunks, SFT and RL records)
    duplicates, empty records
    trained                     the saved checkpoints (their vocabulary and window, matched against the corpus
                                that has that vocabulary) and the scaling-study result files

Raw downloads are never scanned for content: the raw QA files and the 2020 EDGAR-CORPUS file contain the
material the sealed test sets were cut from, so reading them would be opening the test set by another door.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from research.llm_lab.data import inventory, locked, registry
from research.llm_lab.data.stream import iter_chunks

LAB = Path(__file__).resolve().parents[1]
DATASETS = LAB / "artifacts" / "datasets"
DOWNLOADS = LAB / "data" / "downloads"
CHECKPOINTS = LAB / "artifacts" / "checkpoints"
EVAL = LAB / "artifacts" / "eval"
CORPUS = LAB / "data" / "finance_corpus.txt"
OUT = EVAL / "phase_3_7" / "audit"
LADDER = ("proposed", "downloaded", "processed", "trained", "evaluated")


# ---------------------------------------------------------------- sealed test sets: metadata only
def sealed_metadata(directory: Path) -> dict:
    """What can be said about a sealed test set without reading it: LOCK.json, file sizes, the access log."""
    lock = json.loads((directory / locked.LOCK).read_text(encoding="utf-8"))
    files = {name: (directory / name).stat().st_size for name in lock["files"]}
    return {"sealed_at": lock["sealed_at"], "note": lock["note"], "files": len(files), "bytes": sum(files.values()),
            "times_opened": len(locked.access_log(directory))}


# ---------------------------------------------------------------- scans of the non-sealed splits
def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def scan_chunks(chunk_dir: Path) -> dict:
    """Pretraining chunks {id, cik, year, text}: companies, years, exact duplicate texts, empty chunks."""
    seen, dup, cross, empty, n, nbytes = {}, 0, 0, 0, 0, 0
    ciks, years = set(), Counter()
    for r in iter_chunks(chunk_dir):                                        # refuses a sealed directory
        n += 1
        nbytes += len(r["text"].encode("utf-8"))
        ciks.add(r["cik"])
        years[r["year"]] += 1
        empty += not r["text"].strip()
        d = _digest(r["text"])
        if d in seen:
            dup += 1
            cross += seen[d] != r["cik"]                                      # the same text under another company
        seen.setdefault(d, r["cik"])
    return {"chunks": n, "bytes": nbytes, "companies": len(ciks), "years": dict(sorted(years.items())),
            "duplicate_chunks": dup, "duplicates_under_another_company": cross, "empty_chunks": empty}


def _assistant_text(record: dict) -> str:
    return "\n".join(m["content"] for m in record.get("messages", []) if m["role"] == "assistant")


def scan_records(path: Path, kind: str) -> dict:
    """SFT records (messages) or RL tasks (prompt, answer): mix, companies, years, duplicates, missing answers."""
    locked.guard(path)
    n, dup, cross, missing = 0, 0, 0, 0
    seen, companies, years, mix, no_company = {}, set(), Counter(), Counter(), 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n += 1
            mix[r["dataset"]] += 1
            if r.get("company"):
                companies.add(r["company"])
            else:
                no_company += 1
            if r.get("year"):
                years[str(r["year"])] += 1
            if kind == "sft":
                content, answer = json.dumps(r["messages"], sort_keys=True), _assistant_text(r)
            else:
                content, answer = json.dumps([r["prompt"], r["answer"]], sort_keys=True), r.get("answer")
            missing += answer is None or str(answer).strip() == ""                # an answer of 0 is an answer
            d = _digest(content)
            if d in seen:
                dup += 1
                cross += seen[d] != r["dataset"]
            seen.setdefault(d, r["dataset"])
    year_keys = sorted(years)
    return {"records": n, "by_dataset": dict(mix), "companies": len(companies), "records_without_company": no_company,
            "years": [year_keys[0], year_keys[-1]] if year_keys else None, "duplicate_records": dup,
            "duplicates_across_source_datasets": cross, "missing_answers": missing}


# ---------------------------------------------------------------- what trained on what
def char_vocabulary(path: Path = CORPUS) -> int:
    """The vocabulary size the Phase 1 character tokenizer gets from this corpus (its characters plus id 0)."""
    from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
    return CharTokenizer.train(path.read_text(encoding="utf-8")).vocab_size if path.exists() else 0


def trained_models(checkpoints: Path = CHECKPOINTS, corpus: Path = CORPUS) -> list[dict]:
    """Each saved checkpoint, its vocabulary and window, and which corpus has that vocabulary."""
    import torch
    rows, corpus_vocab = [], char_vocabulary(corpus)
    for path in sorted(checkpoints.glob("*/*.pt")):
        payload = torch.load(path, map_location="cpu", weights_only=False)     # our own files, written by the lab
        cfg = payload.get("model_config") or payload.get("config") or {}
        vocab = cfg.get("vocab_size") or payload.get("vocab_size")
        if vocab is None and "state_dict" not in payload:                     # a bare state dict: read the embedding
            emb = next((v for k, v in payload.items() if k.endswith("embedding.weight") or k.endswith("token_embedding.weight")), None)
            vocab = int(emb.shape[0]) if emb is not None else None
        rows.append({"checkpoint": f"{path.parent.name}/{path.name}", "vocab_size": vocab, "block_size": cfg.get("block_size"),
                     "step": payload.get("step"),
                     "trained_on": f"{corpus.name} (character vocabulary matches)" if vocab == corpus_vocab else "unknown",
                     "records_dataset_identity": "dataset" in payload or "dataset_identity" in payload})
    return rows


def scaling_runs(eval_root: Path = EVAL) -> dict:
    """The scaling-study result files: runs that trained on slices of pretrain v1 without saving weights."""
    runs = sorted(eval_root.glob("scaling_study*/*.json"))
    weights = sorted(eval_root.glob("scaling_study*/*.pt"))
    tokens = Counter()
    for path in runs:
        r = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(r, dict) and r.get("train_tokens"):
            tokens[path.parent.name] = max(tokens[path.parent.name], int(r["train_tokens"]))
    return {"result_files": len(runs), "weight_files": len(weights), "max_train_tokens_by_study": dict(tokens)}


# ---------------------------------------------------------------- the inventory
def dataset_rows(root: Path = DATASETS) -> list[dict]:
    """One row per dataset version: receipt counts, scans of non-sealed splits, sealed metadata."""
    rows = []
    for path in sorted(root.glob("*/*/RECEIPT.json")):
        folder, receipt = path.parent, json.loads(path.read_text(encoding="utf-8"))
        name, version = folder.parent.name, folder.name
        row = {"dataset": f"{name} {version}", "built_at": receipt.get("built_at"), "bytes": inventory.tree_bytes(folder),
               "objective": receipt.get("objective"), "licence": (receipt.get("licence") or {}).get("training"),
               "sealed": [], "splits": {}}
        for test in [folder / "test", *folder.glob("*/test")]:
            if locked.is_sealed(test):
                row["sealed"].append({"path": str(test.relative_to(root)), **sealed_metadata(test)})
        if name == "pretrain":
            for split in ("train", "dev", "val", "val_seen"):
                if (folder / "chunks" / split).exists():
                    row["splits"][split] = scan_chunks(folder / "chunks" / split)
            row["tokens"] = {t: {s: v.get("tokens") for s, v in splits.items()} for t, splits in receipt.get("tokens", {}).items()}
        elif name in ("sft", "rl"):
            for split, file in (("train", "train.jsonl"), ("dev", "dev.jsonl")):
                if (folder / file).exists():
                    row["splits"][split] = scan_records(folder / file, name)
            row["receipt_counts"] = receipt.get("records") or receipt.get("tasks")
        else:
            row["headline"] = inventory.headline(receipt)
        rows.append(row)
    return rows


def ladder(reg: dict, downloads: list[dict], datasets: list[dict], models: list[dict], scaling: dict) -> list[dict]:
    """The highest rung each registry source and each dataset has reached, with the evidence for it."""
    on_disk = {d["source"]: d for d in downloads}
    built_from = {"edgar_corpus": ["pretrain v1"], "finqa": ["sft v1", "rl v1"], "convfinqa": ["sft v1", "rl v1"],
                  "tatqa": ["sft v1", "rl v1"], "sec_edgar": ["reference v1", "quant v1", "graph v1", "corrections v1"],
                  "sp500_membership": ["reference v1"], "sp500_current": ["reference v1"], "frb_h15": ["reference v1", "quant v1"],
                  "bls_api": ["reference v1", "quant v1"]}
    built = {d["dataset"] for d in datasets}
    out = []
    for sid, e in sorted(reg["sources"].items()):
        if e["kind"] not in ("dataset", "service"):
            continue
        rungs = ["proposed"]
        evidence = {"registry": e["status"]}
        if sid in on_disk and on_disk[sid]["files"]:
            rungs.append("downloaded")
            evidence["downloaded"] = f"{on_disk[sid]['files']} files, {on_disk[sid]['bytes'] / 1e6:.1f} MB"
        made = [d for d in built_from.get(sid, []) if d in built]
        if made:
            rungs.append("processed")
            evidence["processed"] = made
        if sid == "edgar_corpus" and scaling["result_files"]:
            rungs.append("trained")
            evidence["trained"] = f"scaling study only: {scaling['result_files']} result files, {scaling['weight_files']} weight files"
        out.append({"item": sid, "status": e["status"], "training": e["training"], "highest": rungs[-1], "rungs": rungs,
                    "evidence": evidence, "intended_use": e.get("pipelines") or e.get("allowed_purposes") or []})
    corpus_models = [m["checkpoint"] for m in models if m["trained_on"].endswith("(character vocabulary matches)")]
    out.append({"item": "finance_corpus.txt", "status": "own text", "training": "allowed", "highest": "evaluated",
                "rungs": ["processed", "trained", "evaluated"],
                "evidence": {"trained": corpus_models, "evaluated": "Phase 1-2 metrics files in artifacts/eval"},
                "intended_use": ["teaching baselines"]})
    return out


def run(dataset_root: Path = DATASETS, download_root: Path = DOWNLOADS, checkpoints: Path = CHECKPOINTS,
        eval_root: Path = EVAL, corpus: Path = CORPUS) -> dict:
    reg = registry.load()
    downloads = inventory.downloads(download_root)
    datasets = dataset_rows(dataset_root)
    models = trained_models(checkpoints, corpus)
    scaling = scaling_runs(eval_root)
    return {"registry": {"entries": len(reg["sources"]), "by_status": dict(Counter(e["status"] for e in reg["sources"].values())),
                         "verified_on": reg["verified_on"]},
            "downloads": downloads, "downloads_bytes": sum(d["bytes"] for d in downloads), "datasets": datasets,
            "trained_models": models, "scaling_study": scaling, "ladder": ladder(reg, downloads, datasets, models, scaling)}


def markdown(r: dict) -> str:
    lines = ["# Dataset inventory (Phase 3.7)", "",
             f"Registry: {r['registry']['entries']} entries {r['registry']['by_status']}, verified {r['registry']['verified_on']}.",
             f"Downloads: {r['downloads_bytes'] / 1e9:.2f} GB.", "", "## Datasets", "",
             "| Dataset | MB | Split | Records | Companies | Years | Duplicates | Missing |", "|---|---|---|---|---|---|---|---|"]
    for d in r["datasets"]:
        if not d["splits"]:
            lines.append(f"| {d['dataset']} | {d['bytes'] / 1e6:.1f} | - | {d.get('headline', '')} | | | | |")
        for split, s in d["splits"].items():
            records = s.get("chunks", s.get("records"))
            years = s["years"] if isinstance(s["years"], list) else (f"{min(s['years'])}-{max(s['years'])}" if s["years"] else "")
            lines.append(f"| {d['dataset']} | {d['bytes'] / 1e6:.1f} | {split} | {records:,} | {s['companies']:,} | {years} | "
                         f"{s.get('duplicate_chunks', s.get('duplicate_records'))} | {s.get('empty_chunks', s.get('missing_answers'))} |")
        for t in d["sealed"]:
            lines.append(f"| {d['dataset']} | | {t['path']} (sealed {t['sealed_at'][:10]}) | {t['bytes'] / 1e6:.1f} MB, not opened by this audit "
                         f"| | | | opened {t['times_opened']}x |")
    lines += ["", "## Ladder", "", "| Item | Registry | Training | Highest rung | Evidence |", "|---|---|---|---|---|"]
    for row in r["ladder"]:
        lines.append(f"| {row['item']} | {row['status']} | {row['training']} | {row['highest']} | "
                     f"{'; '.join(f'{k}: {v}' for k, v in row['evidence'].items() if k != 'registry')} |")
    lines += ["", "## Saved models", ""]
    lines += [f"- {m['checkpoint']}: vocabulary {m['vocab_size']}, window {m['block_size']}, step {m['step']}: {m['trained_on']}"
              for m in r["trained_models"]]
    s = r["scaling_study"]
    lines += [f"- scaling study: {s['result_files']} result files, {s['weight_files']} weight files, largest training slice "
              f"{max(s['max_train_tokens_by_study'].values(), default=0):,} tokens"]
    return "\n".join(lines) + "\n"


def main() -> int:
    result = run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "inventory.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    (OUT / "inventory.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
