"""
Pipeline 2 of 4: supervised instruction fine-tuning (SFT).

    .venv-research/bin/python -m research.llm_lab.data.build_sft             # build
    .venv-research/bin/python -m research.llm_lab.data.build_sft --report

Objective: imitation. Each record is a conversation whose last message is a
reference answer written by people (dataset annotators), and the model is
trained to reproduce it:

    system     the fixed instruction (what to do and the output format)
    user       a report excerpt (text and a table), earlier turns if any, the question
    assistant  Program: subtract(206588, 181001), divide(#0, 181001)
               Answer: 0.14136

Sources (all checked in data/sources.json): FinQA, ConvFinQA (MIT), TAT-QA
(MIT code / CC BY 4.0 data). No target was written by a language model.

THREE THINGS THIS BUILDER DOES THAT THE RAW DATASETS DO NOT

1. One split by company, across datasets. ConvFinQA was built from FinQA's
   reports, so the two could in principle share pages across their train and
   test files. Measured here: they do not (the receipt counts 0 shared pages).
   What the official splits DO share is companies: they are split by page, so
   other pages and other years of a test company are in the training file
   (the receipt gives the share). A model can then score well on "test" by
   knowing the company. Here the side is decided by the COMPANY (the ticker
   in the page's file name) for both datasets at once.

2. A pool reserved for reinforcement learning. A fifth of the companies are
   never used for SFT: their questions become RL tasks (build_rl.py). A reward
   gain measured there cannot be recall of an SFT answer.

       hash of the ticker in [0, 1):  < 0.60 SFT train | < 0.80 RL train | < 0.90 dev | else test

   TAT-QA has no company names, so it keeps its official split (its train
   file is divided 75/25 between SFT and RL by table). That it shares no
   company with the others cannot be verified, and the receipt says so.

3. Checked targets. Every program is run by the lab's own executor
   (eval/verifiable.py) and compared with the dataset's answer. A record whose
   program does not reproduce its answer keeps its answer but loses its
   program line, and is counted.

The test split is sealed when it is written (data/locked.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from research.llm_lab.data import locked, registry, splits
from research.llm_lab.data.sources import qa
from research.llm_lab.data.store import RawStore
from research.llm_lab.eval import verifiable

LAB = Path(__file__).resolve().parents[1]
VERSION = "v1"
OUT = LAB / "artifacts" / "datasets" / "sft" / VERSION
SOURCES = ("finqa", "convfinqa", "tatqa")
SALT = "quantmind-qa-split-v1"
EDGES = (("sft_train", 0.60), ("rl_train", 0.80), ("dev", 0.90), ("test", 1.0))
INSTRUCTION = (
    "You are a careful financial analyst. Answer the question using only the report excerpt you are given.\n"
    "If the answer needs arithmetic, show it first on a line starting with 'Program:' (steps such as "
    "subtract(a, b), divide(#0, c), where #0 is the result of the first step) or 'Calculation:' (plain arithmetic).\n"
    "Finish with a line starting with 'Answer:'. If the figure has a unit such as percent or million, add a line "
    "starting with 'Scale:'. Use only numbers that appear in the excerpt.")


def render(pre: list[str], table: list[list], post: list[str]) -> str:
    """Text, then the table as rows of cells separated by ' | ', then the rest of the text."""
    parts = ["\n".join(s for s in pre if s.strip()), "\n".join(" | ".join(str(c) for c in row) for row in table),
             "\n".join(s for s in post if s.strip())]
    return "\n\n".join(p for p in parts if p)


def number_text(x) -> str:
    """How a number is written in a target: 25587 not 25587.0, at most 5 decimals."""
    if isinstance(x, str):
        return x
    return str(int(x)) if float(x).is_integer() and abs(x) < 1e15 else repr(round(float(x), 5))


def _company(filename: str) -> tuple[str | None, int | None]:
    parts = filename.split("/")
    year = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
    return (parts[0] or None), year


def _checked_program(program: str, table: list[list], answer) -> str | None:
    try:
        return program if verifiable.answers_match(verifiable.execute(program, table), answer) else None
    except verifiable.ProgramError:
        return None


def _checked_calculation(derivation: str, answer, scale: str) -> str | None:
    """TAT-QA's derivation, kept only if it reproduces the answer (as a ratio, or times 100 for a percent)."""
    try:
        value = verifiable.evaluate_expression(derivation)
    except verifiable.ProgramError:
        return None
    gold = verifiable.to_number(answer)
    if gold is None:
        return None
    near = lambda x: abs(x - gold) <= max(0.0051, 1e-3 * abs(gold))
    if near(value):
        return derivation
    return f"({derivation}) * 100" if scale == "percent" and near(value * 100) else None


def examples(store: RawStore) -> Iterator[dict]:
    """Every usable question of the three datasets in one shape. See the module text for the fields."""
    for split in qa.FINQA_FILES:
        for r in qa.finqa_records(store, split):
            company, year = _company(r["filename"])
            answer = r["qa"]["exe_ans"]
            yield {"id": f"finqa:{r['id']}", "dataset": "finqa", "official_split": split, "document": r["filename"],
                   "company": company, "year": year, "context": render(r["pre_text"], r["table"], r["post_text"]),
                   "table": r["table"], "history": [], "question": r["qa"]["question"],
                   "program": _checked_program(r["qa"]["program"], r["table"], answer), "calculation": None,
                   "had_work": True, "answer": answer, "scale": None, "decimals": None,
                   "answer_type": "yes_no" if isinstance(answer, str) else "number"}
    for member in qa.convfinqa_members(store):
        name = Path(member).name
        if not name.endswith(".json") or "turn" in name or "__MACOSX" in member or "private" in name:
            continue                                               # the per-turn files repeat these; the private test has no answers
        for r in qa.convfinqa_records(store, member):
            company, year = _company(r["filename"])
            note = r["annotation"]
            context = render(r["pre_text"], r["table"], r["post_text"])
            history: list[tuple[str, str]] = []
            for i, question in enumerate(note["dialogue_break"]):
                answer = note["exe_ans_list"][i]
                yield {"id": f"convfinqa:{r['id']}#{i}", "dataset": "convfinqa", "official_split": Path(member).stem,
                       "document": r["filename"], "company": company, "year": year, "context": context, "table": r["table"],
                       "history": list(history), "question": question,
                       "program": _checked_program(note["turn_program"][i], r["table"], answer), "calculation": None,
                       "had_work": True, "answer": answer, "scale": None, "decimals": None,
                       "answer_type": "yes_no" if isinstance(answer, str) else "number"}
                history.append((question, number_text(answer)))
    for split in qa.TATQA_FILES:
        for r in qa.tatqa_records(store, split):
            paragraphs = [p["text"] for p in sorted(r["paragraphs"], key=lambda p: p["order"])]
            context = render([], r["table"]["table"], paragraphs)
            for q in r["questions"]:
                kind, answer, scale = q["answer_type"], q["answer"], q.get("scale") or ""
                numeric = kind in ("arithmetic", "count") and verifiable.to_number(answer) is not None
                if isinstance(answer, list):
                    answer = "; ".join(str(a) for a in answer)
                text = str(q["answer"]) if numeric else ""
                yield {"id": f"tatqa:{q['uid']}", "dataset": "tatqa", "official_split": split, "document": r["table"]["uid"],
                       "company": None, "year": None, "context": context, "table": r["table"]["table"], "history": [],
                       "question": q["question"], "program": None,
                       "calculation": _checked_calculation(q["derivation"], answer, scale) if kind == "arithmetic" else None,
                       "had_work": kind == "arithmetic", "answer": verifiable.to_number(answer) if numeric else str(answer),
                       "scale": scale, "decimals": len(text.split(".")[1]) if "." in text else 0 if numeric else None,
                       "answer_type": {"arithmetic": "number", "multi-span": "multi_span"}.get(kind, kind)}


def bucket(example: dict) -> str:
    """sft_train, rl_train, dev or test. Decided by the company where one is known, otherwise by the document."""
    if example["company"]:
        u = splits.key_fraction(example["company"].upper(), SALT)
        return next(name for name, edge in EDGES if u < edge)
    if example["official_split"] != "train":
        return example["official_split"]
    return "sft_train" if splits.key_fraction(example["document"], SALT) < 0.75 else "rl_train"


def user_message(example: dict) -> str:
    earlier = "".join(f"Earlier question: {q}\nEarlier answer: {a}\n" for q, a in example["history"])
    return f"{example['context']}\n\n{earlier}Question: {example['question']}"


def target(example: dict) -> str:
    lines = []
    if example["program"]:
        lines.append(f"Program: {example['program']}")
    elif example["calculation"]:
        lines.append(f"Calculation: {example['calculation']}")
    lines.append(f"Answer: {number_text(example['answer'])}")
    if example["scale"]:
        lines.append(f"Scale: {example['scale']}")
    return "\n".join(lines)


def record(example: dict) -> dict:
    return {"id": example["id"], "dataset": example["dataset"], "official_split": example["official_split"],
            "company": example["company"], "year": example["year"], "answer_type": example["answer_type"],
            "messages": [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": user_message(example)},
                         {"role": "assistant", "content": target(example)}]}


def leak_report(items: list[dict]) -> dict:
    """What the datasets' OWN splits share, and what this builder's split shares (which must be nothing)."""
    pages: dict[tuple[str, str], set[str]] = {}
    for e in items:
        if e["company"]:
            pages.setdefault((e["dataset"], e["official_split"]), set()).add(e["document"])
    get = lambda d, s: pages.get((d, s), set())
    ours: dict[str, set[str]] = {}
    for e in items:
        if e["company"]:
            ours.setdefault(bucket(e), set()).add(e["company"].upper())
    names = sorted(ours)
    companies = lambda d, s: {page.split("/")[0].upper() for page in get(d, s)}
    test_companies = companies("finqa", "test")
    return {"official": {"finqa test companies": len(test_companies),
                         "finqa test companies that are also in finqa train": len(test_companies & companies("finqa", "train")),
                         "finqa test pages also in convfinqa train": len(get("finqa", "test") & get("convfinqa", "train")),
                         "finqa dev pages also in convfinqa train": len(get("finqa", "dev") & get("convfinqa", "train")),
                         "convfinqa dev pages also in finqa train": len(get("convfinqa", "dev") & get("finqa", "train")),
                         "finqa test pages": len(get("finqa", "test")), "convfinqa dev pages": len(get("convfinqa", "dev"))},
            "this_build_companies_shared_between_sides": sum(len(ours[a] & ours[b]) for i, a in enumerate(names) for b in names[i + 1:])}


def jsonl_bytes(rows: list[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = jsonl_bytes(rows)
    Path(path).write_bytes(data)
    return len(data)


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """The records of one split file. Refuses a sealed test split: that goes through data.locked.open_locked."""
    with open(locked.guard(path), encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def seal_once(test_dir: Path, name: str, rows: list[dict], note: str) -> dict:
    """
    Write and seal the test file the first time. After that it is never
    rewritten: a later build only reports whether today's code and inputs
    would still produce the same bytes (compared by hash, without reading the
    sealed file). "matches_this_build: false" means the sealed split belongs
    to an older rule and the counts in this receipt do not describe it.
    """
    test_dir = Path(test_dir)
    data = jsonl_bytes(rows)
    if not locked.is_sealed(test_dir):
        test_dir.mkdir(parents=True, exist_ok=True)
        (test_dir / name).write_bytes(data)
        locked.seal(test_dir, note=note)
    lock = json.loads((test_dir / locked.LOCK).read_text(encoding="utf-8"))
    return {"sealed": True, "sealed_at": lock["sealed_at"], "bytes": lock["files"][name]["bytes"],
            "matches_this_build": hashlib.sha256(data).hexdigest() == lock["files"][name]["sha256"],
            "accesses": len(locked.access_log(test_dir))}


def build(store: RawStore, out: Path = OUT, licence: dict | None = None) -> dict:
    started = time.time()
    out = Path(out)
    items = list(examples(store))
    sides: dict[str, list[dict]] = {"sft_train": [], "dev": [], "test": []}
    counts, checks = Counter(), Counter()
    for e in items:
        side = bucket(e)
        counts[(side, e["dataset"])] += 1
        if e["had_work"]:
            checks[(e["dataset"], "reproduced" if (e["program"] or e["calculation"]) else "not reproduced")] += 1
        if side in sides:
            sides[side].append(record(e))
    files = {"train.jsonl": write_jsonl(out / "train.jsonl", sides["sft_train"]), "dev.jsonl": write_jsonl(out / "dev.jsonl", sides["dev"])}
    test_set = seal_once(out / "test", "test.jsonl", sides["test"],
                         f"sft {VERSION} test split: held-out companies of FinQA and ConvFinQA, official test of TAT-QA")
    files["test/test.jsonl"] = test_set["bytes"]
    benchmark = Counter(r["dataset"] for r in sides["test"] if r["official_split"] == "test")
    receipt = {
        "dataset": "sft", "version": VERSION, "objective": "imitate a human-written reference answer",
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seconds": round(time.time() - started, 1),
        "instruction": INSTRUCTION, "licence": licence, "split_rule": {"salt": SALT, "edges": EDGES},
        "examples_read": len(items),
        "records": {side: {"total": len(rows), **dict(Counter(r["dataset"] for r in rows))} for side, rows in sides.items()},
        "reserved_for_rl": {d: n for (side, d), n in counts.items() if side == "rl_train"},
        "test_records_that_are_also_official_test": dict(benchmark),
        "programs_checked": {f"{d}: {state}": n for (d, state), n in sorted(checks.items())},
        "answer_types": dict(Counter(e["answer_type"] for e in items)),
        "leaks": leak_report(items), "bytes": files,
        "not_used": "ConvFinQA test_private (no answers published)",
        "limits": ["TAT-QA carries no company names: its official split is kept and cannot be checked against the others",
                   "FinQA and ConvFinQA are split by the ticker in the page name; one company under two tickers would be split"],
        "test_set": test_set,
    }
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return json.loads((out / "RECEIPT.json").read_text(encoding="utf-8"))


def report(receipt: dict) -> str:
    lines = [f"{receipt['dataset']} {receipt['version']}  built {receipt['built_at']} in {receipt['seconds']} s  "
             f"({receipt['examples_read']:,} questions read)", ""]
    for side, row in receipt["records"].items():
        lines.append(f"  {side:<10} {row['total']:>7,}   " + ", ".join(f"{k} {v:,}" for k, v in row.items() if k != "total")
                     + ("   SEALED" if side == "test" else ""))
    for key in ("reserved_for_rl", "test_records_that_are_also_official_test", "programs_checked", "answer_types"):
        if key in receipt:
            lines.append(f"  {key.replace('_', ' ')}: {receipt[key]}")
    lines.append(f"  official splits share pages: {receipt['leaks']['official']}")
    lines.append(f"  companies shared between this build's sides: {receipt['leaks']['this_build_companies_shared_between_sides']}")
    lines.append(test_line(receipt["test_set"]))
    return "\n".join(lines)


def test_line(test_set: dict) -> str:
    same = "yes" if test_set["matches_this_build"] else "NO: the sealed split was written by an older rule"
    return (f"  test set sealed {test_set['sealed_at']}   times opened: {test_set['accesses']}   "
            f"same as this build would write: {same}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the instruction fine-tuning dataset.")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    if args.report:
        print(report(json.loads((OUT / "RECEIPT.json").read_text(encoding="utf-8"))))
        return 0
    for source in SOURCES:
        registry.require(source, "sft")
    print(report(build(RawStore(), OUT, registry.licence_summary(list(SOURCES)))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
