"""
Phase 3.7, part 4: the contamination audit, and the list of records that must not be used to choose a checkpoint.

    .venv-research/bin/python -m research.llm_lab.data.leakage
        -> artifacts/eval/phase_3_7/leakage/leakage.{json,md}
        -> artifacts/datasets/exclusions/v1/selection_exclusions.json (+ RECEIPT.json)

Why this matters. A dev score is only a fair estimate of the score on unseen data if no dev item, and nothing
that gives its answer away, was in the training data. "Unseen" fails in more ways than an identical copy:

    exact duplicate       the same text in train and dev (one 10-K filed by two co-registrants under two CIKs)
    near duplicate        most of a dev text appears in train (a re-filed exhibit, a template with a new date)
    company overlap       the same company on both sides: its style, segments and figures repeat year to year
    QA overlap            the same question, or the same report page, on both sides
    parent overlap        a ConvFinQA conversation is built from FinQA questions on the same page: the
                          conversation and its parent must sit in the same split
    cross-dataset         a QA passage that also appears in the pretraining text: pretraining on it teaches the
                          passage the QA question is asked about
    benchmark             our own bench's questions, passages or answers inside training or dev text
    future leakage        a training row that uses information published after the moment it describes

How "near" is measured. Text is cut into words (lower-case runs of letters and digits; "1,181.3" is one word,
the definition of bench.contamination) and every run of 13 consecutive words is hashed. 13 words is the
threshold of the GPT-3 contamination study (Brown et al., 2020): long enough that a shared run is not a common
phrase. For each dev text we count the fraction of its 13-word runs that also occur on the training side:

    shared(d) = |grams(d) ∩ grams(train)| / |grams(d)|        exact copy: 1.0; near duplicate: >= 0.5

The hashing is a rolling polynomial over word ids in numpy (h <- h * P + id, 13 times, wrapping at 2^64), so the
369.6 MB training split is scanned once in about a minute rather than one Python tuple per position.

Sealed test sets are never opened (data.locked.guard). Their contamination is bounded instead by construction:
the QA split is a pure function of the ticker (build_sft.bucket), so every non-sealed record is re-assigned
here and must land in its own split, which also proves that no page has one question in train and another in
test.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np

from research.llm_lab.data import build_sft, locked, splits
from research.llm_lab.data.stream import iter_chunks

LAB = Path(__file__).resolve().parents[1]
DATASETS = LAB / "artifacts" / "datasets"
OUT = LAB / "artifacts" / "eval" / "phase_3_7" / "leakage"
EXCLUSIONS = DATASETS / "exclusions" / "v1"
N = 13
NEAR = 0.5
WORD = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")                 # the bench.contamination definition of a word
P = np.uint64(1_000_003)


# ---------------------------------------------------------------- hashing runs of 13 words
class Grams:
    """Word ids shared by every text of one audit, and the hashes of their 13-word runs."""

    def __init__(self, n: int = N) -> None:
        self.n, self.ids = n, {}

    def hashes(self, text: str) -> np.ndarray:
        """text -> uint64 array of shape (W - n + 1,), one hash per run of n words (empty if W < n)."""
        ids = self.ids
        w = np.fromiter((ids.setdefault(t, len(ids) + 1) for t in WORD.findall(text.lower())), dtype=np.uint64)
        m = len(w) - self.n + 1
        if m <= 0:
            return np.empty(0, dtype=np.uint64)
        h = np.zeros(m, dtype=np.uint64)
        with np.errstate(over="ignore"):                             # wrapping at 2^64 is the intended modulus
            for k in range(self.n):
                h = h * P + w[k:k + m]
        return h


def contains(sorted_set: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Boolean mask: which of h are in sorted_set (binary search; sorted_set must be sorted and unique)."""
    if len(sorted_set) == 0 or len(h) == 0:
        return np.zeros(len(h), dtype=bool)
    i = np.minimum(np.searchsorted(sorted_set, h), len(sorted_set) - 1)
    return sorted_set[i] == h


class Probe:
    """The small side of a comparison (dev texts), hashed once, then checked against a stream of training texts."""

    def __init__(self, grams: Grams) -> None:
        self.grams, self.docs, self.found = grams, {}, set()

    def add(self, key: str, text: str) -> None:
        self.docs[key] = np.unique(self.grams.hashes(text))

    def freeze(self) -> None:
        arrays = [a for a in self.docs.values() if len(a)]
        self.all = np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=np.uint64)
        self.hit = np.zeros(len(self.all), dtype=bool)

    def scan(self, text: str) -> None:
        h = self.grams.hashes(text)
        if len(h) and len(self.all):
            i = np.minimum(np.searchsorted(self.all, h), len(self.all) - 1)
            self.hit[i[self.all[i] == h]] = True

    def shared(self) -> dict[str, float]:
        """key -> fraction of its 13-word runs seen on the training side."""
        seen = self.all[self.hit]
        return {k: float(contains(seen, a).mean()) if len(a) else 0.0 for k, a in self.docs.items()}


def summarise(shared: dict[str, float], exact: set[str] | None = None) -> dict:
    values = list(shared.values())
    return {"texts": len(values), "any_shared_run": sum(v > 0 for v in values), f"near_duplicates_ge_{NEAR}": sum(v >= NEAR for v in values),
            "fully_contained": sum(v >= 0.999 for v in values), "exact_copies": len(exact or ()),
            "mean_shared_fraction": round(float(np.mean(values)), 4) if values else 0.0}


def _sha(text: str) -> str:
    return hashlib.sha1(" ".join(WORD.findall(text.lower())).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the QA records (non-sealed splits only)
QA_FILES = {"sft_train": ("sft", "train.jsonl"), "sft_dev": ("sft", "dev.jsonl"), "rl_train": ("rl", "train.jsonl"), "rl_dev": ("rl", "dev.jsonl")}
EXPECTED_BUCKET = {"sft_train": "sft_train", "sft_dev": "dev", "rl_train": "rl_train", "rl_dev": "dev"}


def qa_parts(record: dict) -> tuple[str, str]:
    """(evidence, question) of an SFT record or RL task: the user turn is the excerpt, the table, then 'Question:'."""
    if "messages" in record:
        user = [m["content"] for m in record["messages"] if m["role"] == "user"]
    else:
        user = [m.get("content", "") for m in _prompt_messages(record["prompt"]) if m.get("role") == "user"]
    first = user[0] if user else ""
    evidence, _, _ = first.rpartition("Question:")
    questions = [u.rpartition("Question:")[2].strip() for u in user]
    return (evidence or first), " || ".join(questions)


def _prompt_messages(prompt) -> list[dict]:
    if isinstance(prompt, list):
        return prompt
    import ast
    try:
        return ast.literal_eval(prompt)                         # stored as the repr of a message list
    except (ValueError, SyntaxError):
        return [{"role": "user", "content": str(prompt)}]


def _final_line(record: dict) -> str:
    """The last line of the reference answer ('Answer: 0.04598'), from an SFT record or an RL task."""
    text = record.get("reference_output") or "\n".join(m["content"] for m in record.get("messages", []) if m["role"] == "assistant")
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def page_of(record_id: str) -> str | None:
    """'finqa:JPM/2010/page_144.pdf-2' and 'convfinqa:Double_JPM/2010/page_144.pdf#1' -> 'JPM/2010/page_144.pdf'."""
    if not record_id.startswith(("finqa:", "convfinqa:")):
        return None
    body = record_id.split(":", 1)[1].split("#")[0]
    body = re.sub(r"^(Single|Double)_", "", body)
    return re.sub(r"-\d+$", "", body)


def load_qa(root: Path = DATASETS) -> dict[str, list[dict]]:
    out = {}
    for name, (dataset, file) in QA_FILES.items():
        path = locked.guard(root / dataset / "v1" / file)
        with open(path, encoding="utf-8") as f:
            out[name] = [json.loads(line) for line in f if line.strip()]
    return out


def qa_checks(qa: dict[str, list[dict]], grams: Grams) -> dict:
    """Company, question, page and evidence overlap between the training sides and dev; split re-assignment."""
    train_sides, dev_sides = ("sft_train", "rl_train"), ("sft_dev", "rl_dev")
    companies = {s: {r["company"] for r in qa[s] if r.get("company")} for s in qa}
    questions = {s: {_sha(qa_parts(r)[1]): r["id"] for r in qa[s]} for s in qa}
    evidence = {s: {_sha(qa_parts(r)[0]): r["id"] for r in qa[s]} for s in qa}
    pages = {s: {page_of(r["id"]) for r in qa[s]} - {None} for s in qa}

    misassigned = Counter()
    for s, records in qa.items():
        for r in records:
            if r.get("company"):
                u = splits.key_fraction(r["company"].upper(), build_sft.SALT)
                got = next(name for name, edge in build_sft.EDGES if u < edge)
                misassigned[s] += got != EXPECTED_BUCKET[s]

    train_e = set().union(*(evidence[s] for s in train_sides))
    dev_ids_e = {evidence[s][h] for s in dev_sides for h in evidence[s] if h in train_e}
    # The same question text on both sides is usually a generic turn ("what is the percent change?") about another
    # document: not a leak by itself. It is counted, with the subset whose final answer line is also the same.
    train_answers = defaultdict(set)
    for s in train_sides:
        for r in qa[s]:
            train_answers[_sha(qa_parts(r)[1])].add(_final_line(r))
    same_q = [r for r in qa["sft_dev"] if _sha(qa_parts(r)[1]) in train_answers]
    same_qa = [r for r in same_q if _final_line(r) in train_answers[_sha(qa_parts(r)[1])]]

    probe = Probe(grams)
    for r in qa["sft_dev"]:                                       # rl dev shares its ids with sft dev
        probe.add(r["id"], qa_parts(r)[0])
    probe.freeze()
    for s in train_sides:
        for r in qa[s]:
            probe.scan(qa_parts(r)[0])
    near = probe.shared()
    return {
        "company_overlap": {f"{a} & {b}": len(companies[a] & companies[b]) for a in qa for b in qa if a < b},
        "page_overlap": {f"{a} & {b}": len(pages[a] & pages[b]) for a in qa for b in qa if a < b and not (a.endswith("dev") and b.endswith("dev"))},
        "split_reassignment_mismatches": dict(misassigned),
        "dev_questions_also_in_train": len(same_q),
        "dev_questions_also_in_train_with_the_same_final_answer": len(same_qa),
        "dev_evidence_also_in_train": len(dev_ids_e),
        "dev_evidence_vs_train_evidence": summarise(near, {i for i in dev_ids_e}),
        "by_dataset": {d: summarise({k: v for k, v in near.items() if k.startswith(d + ":")}) for d in ("finqa", "convfinqa", "tatqa")},
        "_exclude": sorted(dev_ids_e | {k for k, v in near.items() if v >= NEAR}),
    }


def parent_checks(qa: dict[str, list[dict]]) -> dict:
    """ConvFinQA conversations and their FinQA parent questions (same page) must share one split."""
    where = defaultdict(set)
    for s, records in qa.items():
        for r in records:
            p = page_of(r["id"])
            if p:
                where[p].add(s.replace("rl_dev", "sft_dev"))           # sft dev and rl dev are the same records
    conv_pages = {page_of(r["id"]) for s in qa for r in qa[s] if r["dataset"] == "convfinqa"}
    both = {p for p in conv_pages if any(page_of(r["id"]) == p for s in qa for r in qa[s] if r["dataset"] == "finqa")}
    split_pages = {p: sorted(v) for p, v in where.items() if len(v) > 1}
    return {"pages": len(where), "convfinqa_pages": len(conv_pages), "convfinqa_pages_with_a_finqa_parent_in_these_splits": len(both),
            "pages_in_more_than_one_split": len(split_pages), "examples": dict(list(split_pages.items())[:5])}


# ---------------------------------------------------------------- pretraining text against dev, and against QA passages
def pretrain_checks(qa: dict[str, list[dict]], grams: Grams, root: Path = DATASETS) -> dict:
    chunks = root / "pretrain" / "v1" / "chunks"
    held = {s: list(iter_chunks(chunks / s)) for s in ("dev", "val", "val_seen")}
    train_sha = set()
    probe_held, probe_qa = Probe(grams), Probe(grams)
    for s, records in held.items():
        for r in records:
            probe_held.add(f"{s}:{r['id']}", r["text"])
    for s in ("sft_dev", "sft_train"):
        for r in qa[s]:
            probe_qa.add(f"{s}:{r['id']}", qa_parts(r)[0])
    probe_held.freeze()
    probe_qa.freeze()
    started, years, ciks = time.perf_counter(), Counter(), set()
    for r in iter_chunks(chunks / "train"):
        train_sha.add(_sha(r["text"]))
        years[r["year"]] += 1
        ciks.add(r["cik"])
        probe_held.scan(r["text"])
        probe_qa.scan(r["text"])
    seconds = round(time.perf_counter() - started, 1)
    held_shared, qa_shared = probe_held.shared(), probe_qa.shared()
    out = {"train_chunks_scanned": sum(years.values()), "train_years": dict(sorted(years.items())), "seconds": seconds}
    exclude = []
    for s, records in held.items():
        exact = {f"{s}:{r['id']}" for r in records if _sha(r["text"]) in train_sha}
        shared = {k: v for k, v in held_shared.items() if k.startswith(s + ":")}
        out[s] = {**summarise(shared, exact), "companies": len({r["cik"] for r in records}),
                  "companies_also_in_train": len({r["cik"] for r in records} & ciks),
                  "years": sorted({r["year"] for r in records})}
        if s == "dev":
            exclude = sorted(k.split(":", 1)[1] for k, v in shared.items() if v >= NEAR or k in exact)
            other = defaultdict(set)
            for r in records:
                if f"{s}:{r['id']}" in exact:
                    other[r["cik"]].add(r["id"].split("#")[0])
            out[s]["exact_copies_by_company"] = {str(k): len(v) for k, v in other.items()}
    for s in ("sft_dev", "sft_train"):
        shared = {k.split(":", 1)[1]: v for k, v in qa_shared.items() if k.startswith(s + ":")}
        out[f"qa_{s}_passages_in_pretrain_train"] = {**summarise(shared),
                                                     "by_dataset": {d: summarise({k: v for k, v in shared.items() if k.startswith(d + ":")})
                                                                    for d in ("finqa", "convfinqa", "tatqa")}}
    out["_exclude_dev_chunks"] = exclude
    out["_qa_dev_in_pretrain"] = sorted(k for k, v in {k.split(":", 1)[1]: v for k, v in qa_shared.items() if k.startswith("sft_dev:")}.items() if v >= NEAR)
    return out


# ---------------------------------------------------------------- benchmark and future leakage
def bench_checks() -> dict:
    """Phase 3.6's scan of our own bench against every training and dev file, rerun now."""
    from research.llm_lab.bench import contamination, schema, supplement
    result = contamination.scan()
    owners = {}
    for scenarios, _ in (schema.load_suite(), supplement.load()):
        for s in scenarios:
            owners[s.id] = {"cik": s.company.get("cik"), "tickers": sorted(s.company.get("tickers") or [])}
    touched = {sid: places for sid, places in result["company_records"].items() if places}
    return {"verbatim": result["verbatim"], "answer_hits": result["answer_hits"], "company_records": result["company_records"],
            "markers": result["markers"], "seconds": result["seconds"],
            "dev_ciks": sorted({int(owners[s]["cik"]) for s, p in touched.items() if "pretrain dev" in p and owners[s]["cik"]}),
            "dev_tickers": sorted({t for s, p in touched.items() if ("sft dev" in p or "rl dev" in p) for t in owners[s]["tickers"]}),
            "bench_companies": {"ciks": sorted({int(o["cik"]) for o in owners.values() if o["cik"]}),
                                "tickers": sorted({t for o in owners.values() for t in o["tickers"]})}}


def future_checks(root: Path = DATASETS) -> dict:
    con = duckdb.connect()
    quant = con.execute(f"""SELECT count(*), sum((known_at > CAST(date AS TIMESTAMP))::INT) FROM
                            read_parquet('{(root / 'quant' / 'v1' / 'factor_values.parquet').as_posix()}')""").fetchone()
    receipt = json.loads((root / "pretrain" / "v1" / "RECEIPT.json").read_text(encoding="utf-8"))
    return {"quant_rows": quant[0], "quant_rows_known_after_their_date": int(quant[1] or 0),
            "pretrain_policy": {k: receipt["policy"][k] for k in ("train_years", "select_years", "test_years")}}


# ---------------------------------------------------------------- the run
def run(root: Path = DATASETS) -> dict:
    started = time.perf_counter()
    grams = Grams()
    qa = load_qa(root)
    result = {"qa": qa_checks(qa, grams), "parents": parent_checks(qa), "pretrain": pretrain_checks(qa, grams, root),
              "bench": bench_checks(), "future": future_checks(root)}
    pre, qac, bench = result["pretrain"], result["qa"], result["bench"]
    sft_dev_ids = {r["id"]: r for r in qa["sft_dev"]}
    bench_dev = sorted(i for i, r in sft_dev_ids.items() if r.get("company") in set(bench["dev_tickers"]))
    result["exclusions"] = {
        "pretrain_dev_ciks": bench["dev_ciks"],
        "pretrain_dev_chunk_ids": pre.pop("_exclude_dev_chunks"),
        "qa_dev_ids_bench_company": bench_dev,
        "qa_dev_ids_overlapping_train": qac.pop("_exclude"),
        "qa_dev_ids_in_pretrain_train": pre.pop("_qa_dev_in_pretrain"),
    }
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


def write_exclusions(result: dict, out: Path = EXCLUSIONS) -> dict:
    ex = result["exclusions"]
    qa_ids = sorted(set(ex["qa_dev_ids_bench_company"]) | set(ex["qa_dev_ids_overlapping_train"]) | set(ex["qa_dev_ids_in_pretrain_train"]))
    doc = {"schema": "quantmind-selection-exclusions/1",
           "use": "never choose a checkpoint, a learning rate or a stopping step with these dev items; report dev scores with and without them",
           "pretrain_dev": {"ciks": ex["pretrain_dev_ciks"], "chunk_ids": ex["pretrain_dev_chunk_ids"]},
           "qa_dev": {"ids": qa_ids, "applies_to": ["sft v1 dev.jsonl", "rl v1 dev.jsonl"]},
           "reasons": {"pretrain_dev.ciks": "companies of our bench scenarios (verbatim passages and an answer figure in their dev chunks)",
                       "pretrain_dev.chunk_ids": f"dev chunks with >= {NEAR} of their 13-word runs (or the whole text) in pretrain train",
                       "qa_dev.ids": "records of a bench company, or whose evidence (or most of it) is on a QA training side, "
                                     f"or whose evidence has >= {NEAR} of its 13-word runs in pretrain train"}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection_exclusions.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    receipt = {"dataset": "exclusions", "version": "v1", "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "reads": ["pretrain v1 (train, dev, val, val_seen)", "sft v1 (train, dev)", "rl v1 (train, dev)", "bench suites"],
               "sealed_sets_opened": 0, "counts": {"pretrain_dev_ciks": len(doc["pretrain_dev"]["ciks"]),
                                                   "pretrain_dev_chunk_ids": len(doc["pretrain_dev"]["chunk_ids"]), "qa_dev_ids": len(qa_ids)}}
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return receipt


def markdown(r: dict) -> str:
    q, p, b = r["qa"], r["pretrain"], r["bench"]
    lines = ["# Contamination audit (Phase 3.7)", "", f"Run time {r['seconds']} s. Sealed test sets opened: 0.", "",
             "## Pretraining: held-out splits against train", "", "| Split | Chunks | Exact copies | Near duplicates | Any shared run | Companies also in train |",
             "|---|---|---|---|---|---|"]
    for s in ("dev", "val", "val_seen"):
        x = p[s]
        lines.append(f"| {s} | {x['texts']:,} | {x['exact_copies']} | {x[f'near_duplicates_ge_{NEAR}']} | {x['any_shared_run']} | {x['companies_also_in_train']} of {x['companies']} |")
    lines += ["", "## QA passages inside pretraining text", ""]
    for s in ("sft_dev", "sft_train"):
        x = p[f"qa_{s}_passages_in_pretrain_train"]
        lines.append(f"- {s}: {x['texts']:,} records; any shared 13-word run {x['any_shared_run']}; near duplicates {x[f'near_duplicates_ge_{NEAR}']}; "
                     f"mean shared fraction {x['mean_shared_fraction']}")
    lines += ["", "## QA splits", "", f"- company overlap: {q['company_overlap']}", f"- page overlap: {q['page_overlap']}",
              f"- split re-assignment mismatches: {q['split_reassignment_mismatches']}",
              f"- dev questions also on a training side: {q['dev_questions_also_in_train']} (same final answer: "
              f"{q['dev_questions_also_in_train_with_the_same_final_answer']}); dev evidence also on a training side: {q['dev_evidence_also_in_train']}",
              f"- dev evidence vs training evidence: {q['dev_evidence_vs_train_evidence']}",
              f"- parents: {r['parents']['pages_in_more_than_one_split']} pages in more than one split",
              "", "## Our bench", "", f"- verbatim: {b['verbatim']}", f"- answer hits: {b['answer_hits']}", f"- company records: {b['company_records']}",
              "", "## Future leakage", "", f"- {r['future']}", "", "## Selection exclusions", ""]
    lines += [f"- {k}: {len(v)}" for k, v in r["exclusions"].items()]
    return "\n".join(lines) + "\n"


def main() -> int:
    result = run()
    OUT.mkdir(parents=True, exist_ok=True)
    receipt = write_exclusions(result)
    (OUT / "leakage.json").write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    (OUT / "leakage.md").write_text(markdown(result), encoding="utf-8")
    print(markdown(result))
    print("exclusions:", receipt["counts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
