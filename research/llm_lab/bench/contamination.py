"""
Has the bench leaked into the data a model of ours could learn from? (Phase 3.6)

A benchmark score means something only if the model never saw the questions
or their answers while it was trained or selected. Three checks, over every
file a lab model can train on or be selected with: the pretraining chunks
(train and dev), and the SFT and RL sets (train and dev). Sealed test sets are
never opened (data.locked.guard), and they are not training data anyway.

  1. canary       does any file contain the bench canary GUID or a suite
                  name? (A bench file that slipped into a dataset would.)
  2. verbatim     does any training text share a run of 13 words with a
                  bench question or passage? 13 words is the threshold of
                  the GPT-3 contamination study (Brown et al., 2020): long
                  enough that a match is not a common phrase. Words here are
                  lower-case runs of letters and digits, with the separators
                  inside numbers kept ("1,181.3" is one word).
  3. answers      do filings of a bench company sit in a training split, and
                  does the figure a question asks for appear in that
                  company's training text? Pretraining chunks carry the
                  company's CIK; SFT and RL records carry its ticker. Each
                  number answer in USD is searched as people print it:
                  millions with one decimal and with none ("1,181.3",
                  "1,181"), thousands ("1,181,300"), and the raw figure.

Scanning reads answers from the keys, which is fine for an integrity check
that no solver sees; the report prints only scenario ids and counts.

    .venv-research/bin/python -m research.llm_lab.bench.contamination

Writes artifacts/eval/phase_3_6/contamination/contamination.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from research.llm_lab.bench import schema, supplement

LAB = Path(__file__).resolve().parents[1]
DATASETS = LAB / "artifacts" / "datasets"
OUT = LAB / "artifacts" / "eval" / "phase_3_6" / "contamination"
N = 13
WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
CANARY_GUID = schema.CANARY.split()[-1]
MARKERS = (CANARY_GUID, "quantmind-bench")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def grams(tokens: list[str], n: int = N):
    return zip(*(tokens[i:] for i in range(n)))


def answer_forms(value: float) -> list[str]:
    """How a USD figure is printed in filings: '1,181.3', '1,181' (millions), '1,181,300' (thousands), the raw number."""
    forms = {f"{value / 1e6:,.1f}", f"{value / 1e6:,.0f}", f"{value / 1e3:,.0f}", f"{value:,.0f}"}
    return sorted(f for f in forms if len(f.replace(",", "").replace(".", "")) >= 4)   # 3-digit strings match by chance


def training_files(root: Path = DATASETS) -> dict[str, list[Path]]:
    files = {f"pretrain {s}": sorted((root / "pretrain" / "v1" / "chunks" / s).glob("part_*.jsonl")) for s in ("train", "dev")}
    for name in ("sft", "rl"):
        for split in ("train", "dev"):
            files[f"{name} {split}"] = [root / name / "v1" / f"{split}.jsonl"]
    return files


def text_of(record: dict) -> str:
    if "text" in record:
        return record["text"]
    messages = record.get("messages") or record.get("prompt") or []
    return "\n".join([m["content"] for m in messages] + [record.get("reference_output", "")])


def scan(root: Path = DATASETS) -> dict:
    from research.llm_lab.data.locked import guard
    bench = []
    for scenarios, vault in (schema.load_suite(), supplement.load()):
        for s in scenarios:
            key = vault.get(s.id, "contamination scan")
            value = key.answer.get("value") if key.answer.get("kind") == "number" and s.answer.get("unit") == "usd_millions" else None
            bench.append({"id": s.id, "cik": s.company.get("cik"), "tickers": set(s.company.get("tickers") or []),
                          "text": " ".join([s.question] + [p["text"] for p in s.passages]),
                          "forms": answer_forms(value) if value else []})
    index: dict[tuple, set[str]] = defaultdict(set)
    for b in bench:
        for g in grams(words(b["text"])):
            index[g].add(b["id"])
    by_cik = defaultdict(list)
    by_ticker = defaultdict(list)
    for b in bench:
        if b["cik"]:
            by_cik[int(b["cik"])].append(b)
        for t in b["tickers"]:
            by_ticker[t].append(b)

    started = time.perf_counter()
    result = {"files": {}, "verbatim": defaultdict(list), "company_records": defaultdict(lambda: defaultdict(int)),
              "answer_hits": defaultdict(list), "markers": defaultdict(int)}
    for name, paths in training_files(root).items():
        records = 0
        for path in paths:
            with open(guard(path), encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    records += 1
                    text = text_of(record)
                    for marker in MARKERS:
                        if marker in text:
                            result["markers"][f"{name}: {marker}"] += 1
                    hit = {sid for g in grams(words(text)) for sid in index.get(g, ())}
                    for sid in sorted(hit):
                        result["verbatim"][sid].append(f"{name}: {record.get('id')}")
                    owners = by_cik.get(int(record["cik"]), []) if "cik" in record else by_ticker.get(record.get("company"), [])
                    for b in owners:
                        result["company_records"][b["id"]][name] += 1
                        for form in b["forms"]:
                            if re.search(rf"(?<![\d,.]){re.escape(form)}(?![\d,]|\.\d)", text):
                                result["answer_hits"][b["id"]].append(f"{name}: {record.get('id')} has {form}")
        result["files"][name] = {"files": len(paths), "records": records}
    result["seconds"] = round(time.perf_counter() - started, 1)
    result["bench"] = {"scenarios": len(bench), "with_usd_answer_forms": sum(1 for b in bench if b["forms"]), "grams": len(index)}
    return json.loads(json.dumps(result, default=list))


def markdown(r: dict) -> str:
    lines = ["# Contamination scan (Phase 3.6)", "",
             f"Bench: {r['bench']['scenarios']} scenarios (version 0.1 and the data-quality supplement), {r['bench']['grams']:,} distinct "
             f"{N}-word runs from questions and passages, {r['bench']['with_usd_answer_forms']} USD answers searched in their printed forms. "
             f"Scanned in {r['seconds']} s:", "",
             "| Data | Files | Records |", "|---|---|---|"]
    lines += [f"| {name} | {f['files']} | {f['records']:,} |" for name, f in r["files"].items()]
    lines += ["", "## 1. Canary and suite names", ""]
    lines += [f"- {k}: {v} record(s)" for k, v in r["markers"].items()] or ["- none found in any record"]
    lines += ["", f"## 2. Verbatim {N}-word overlap with a bench question or passage", ""]
    if r["verbatim"]:
        for sid, where in sorted(r["verbatim"].items()):
            lines.append(f"- {sid}: {len(where)} record(s), e.g. {', '.join(where[:3])}")
    else:
        lines.append("- none")
    lines += ["", "## 3. Bench companies in the data, and answer figures in their text", ""]
    if r["company_records"]:
        lines += ["| Scenario | Records of the same company | Answer figure found in |", "|---|---|---|"]
        for sid in sorted(r["company_records"]):
            counts = ", ".join(f"{k} {v}" for k, v in sorted(r["company_records"][sid].items()))
            hits = r["answer_hits"].get(sid, [])
            lines.append(f"| {sid} | {counts} | {len(hits)} record(s)" + (f": {'; '.join(hits[:2])}" if hits else "") + " |")
    else:
        lines.append("- no record of any bench company in these files")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Scan the lab's training data for the bench (Phase 3.6).")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    result = scan()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "contamination.json").write_text(json.dumps(result, indent=1) + "\n")
    (args.out / "contamination.md").write_text(markdown(result))
    print(markdown(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
