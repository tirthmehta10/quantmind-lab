"""
What is actually on disk: downloads, datasets and sealed test sets.

    .venv-research/bin/python -m research.llm_lab.data.inventory

A plan says what should exist. This command reads the folders and reports what
does: for every source the files and bytes downloaded (from the manifests, and
checked against the files present), for every dataset its size, when it was
built, its headline counts from the receipt, and for every sealed test split
how many times it has been opened. Numbers quoted in documents should come
from here or from a receipt, never from memory.
"""

from __future__ import annotations

import json
from pathlib import Path

from research.llm_lab.data import locked

LAB = Path(__file__).resolve().parents[1]
DOWNLOADS = LAB / "data" / "downloads"
DATASETS = LAB / "artifacts" / "datasets"


def tree_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in Path(directory).rglob("*") if p.is_file())


def downloads(root: Path = DOWNLOADS) -> list[dict]:
    """One row per source folder: files and bytes recorded in its manifest, and what is really there."""
    rows = []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir() and not p.name.startswith(".")) if Path(root).exists() else []:
        manifest = folder / "manifest.jsonl"
        entries = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()] if manifest.exists() else []
        newest = {e["name"]: e for e in entries}                              # a refreshed file appears twice; the last line wins
        present = [n for n in newest if (folder / n).exists()]
        rows.append({"source": folder.name, "files": len(present), "missing": len(newest) - len(present), "fetches": len(entries),
                     "bytes": sum((folder / n).stat().st_size for n in present),
                     "first": min((e["fetched_at"] for e in entries), default=None), "last": max((e["fetched_at"] for e in entries), default=None)})
    return rows


def headline(receipt: dict) -> str:
    """The counts a reader wants first, from whichever shape of receipt this dataset has."""
    if "tables" in receipt:
        return ", ".join(f"{name} {t['rows']:,}" for name, t in receipt["tables"].items())
    if "splits" in receipt:
        return ", ".join(f"{name} {s['chunks']:,} chunks / {s['bytes'] / 1e6:.1f} MB" for name, s in receipt["splits"].items())
    counted = receipt.get("records", receipt.get("tasks"))
    if isinstance(counted, int):                                   # one count for the whole dataset (the instruct pilot)
        return f"records {counted:,}"
    if isinstance(counted, dict):
        return ", ".join(f"{name} {v['total']:,}" for name, v in counted.items())
    if "stats" in receipt:                                         # a converted dataset: what survived validation
        return ", ".join(f"{name} {v['valid']:,} of {v['records']:,} valid" for name, v in receipt["stats"].items())
    if "revenue_groups" in receipt:                                # a corrections table next to a frozen dataset
        return f"revenue_groups {receipt['revenue_groups']:,}, fact flags {sum(receipt.get('fact_flags', {}).values()):,}"
    if "counts" in receipt:                                        # lists of ids, such as the selection exclusions
        return ", ".join(f"{name} {n:,}" for name, n in receipt["counts"].items())
    if "factor_values" in receipt:
        return f"factor_values {receipt['factor_values']['rows']:,} rows over {receipt['dates']['count']} dates"
    return "no counts in the receipt"


def datasets(root: Path = DATASETS) -> list[dict]:
    """One row per dataset version that has a receipt."""
    rows = []
    for path in sorted(Path(root).glob("*/*/RECEIPT.json")):
        receipt, folder = json.loads(path.read_text(encoding="utf-8")), path.parent
        sealed = [d for d in [folder / "test", *folder.glob("*/test")] if locked.is_sealed(d)]
        rows.append({"dataset": folder.parent.name, "version": folder.name, "built_at": receipt.get("built_at"),
                     "bytes": tree_bytes(folder), "headline": headline(receipt),
                     "sealed_test_sets": len(sealed), "times_opened": sum(len(locked.access_log(d)) for d in sealed),
                     "untouched": all(locked.verify(d) == [] for d in sealed)})
    return rows


def report(download_root: Path = DOWNLOADS, dataset_root: Path = DATASETS) -> str:
    got, built = downloads(download_root), datasets(dataset_root)
    lines = [f"DOWNLOADS  {sum(r['bytes'] for r in got) / 1e9:.2f} GB in {sum(r['files'] for r in got):,} files",
             f"  {'source':<20}{'files':>7}{'MB':>10}   first fetch            last fetch"]
    lines += [f"  {r['source']:<20}{r['files']:>7}{r['bytes'] / 1e6:>10.1f}   {r['first']}   {r['last']}"
              + (f"   ({r['missing']} recorded files are gone)" if r["missing"] else "") for r in got]
    lines += ["", f"DATASETS  {sum(r['bytes'] for r in built) / 1e9:.2f} GB",
              f"  {'dataset':<18}{'MB':>8}  built                 test split"]
    for r in built:
        seal = "none" if not r["sealed_test_sets"] else f"sealed, opened {r['times_opened']}x" + ("" if r["untouched"] else ", CHANGED SINCE SEALING")
        lines += [f"  {r['dataset'] + ' ' + r['version']:<18}{r['bytes'] / 1e6:>8.1f}  {r['built_at']}  {seal}", f"      {r['headline']}"]
    return "\n".join(lines)


if __name__ == "__main__":
    print(report())
