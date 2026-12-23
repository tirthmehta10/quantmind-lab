"""
Source registry and licence gate.

Every external thing the lab has looked at (datasets, data services,
frameworks, models) has one entry in sources.json: where it comes from, its
licence, whether training on it is permitted, whether it may be passed on, and
the decision taken. Nothing is downloaded unless its entry allows the intended
use: data/store.py calls require() before it opens a connection.

Why a gate in code instead of a note in a document: a note is read once and
forgotten. A gate fails loudly the day someone adds a fetcher for a source
whose terms forbid it. FRED is the worked example: its data are free to read,
but its terms of use (read 2026-12-13) forbid using FRED "in connection with
the development or training of any ... machine learning", so its entry is
"rejected" and require("fred", ...) raises.

status
    approved    may be fetched and used for the purposes its fields allow
    restricted  may be used only for the purposes listed in allowed_purposes
    needs_user  blocked until the user supplies a key, an identity or a decision
    rejected    terms, provenance or access rule it out; never fetched
    reference   a framework or model that was studied; not a data source

training        allowed | research_only | prohibited | unclear | not_applicable
redistribution  allowed | attribution | share_alike | prohibited | unclear | not_applicable

    .venv-research/bin/python -m research.llm_lab.data.registry          # print the table
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

REGISTRY_PATH = Path(__file__).with_name("sources.json")

TRAINING_PURPOSES = frozenset({"pretraining", "sft", "quant", "rl"})
PURPOSES = TRAINING_PURPOSES | {"evaluation", "lookup", "redistribution"}
STATUSES = ("approved", "restricted", "needs_user", "rejected", "reference")
TRAINING = ("allowed", "research_only", "prohibited", "unclear", "not_applicable")
REDISTRIBUTION = ("allowed", "attribution", "share_alike", "prohibited", "unclear", "not_applicable")
REQUIRED = ("title", "kind", "url", "licence", "provenance", "training", "redistribution", "status",
            "evidence", "decision")
KINDS = ("dataset", "service", "framework", "model")

# Most permissive first. A dataset built from several sources inherits the
# LAST (most restrictive) value among them.
_TRAINING_ORDER = ("allowed", "research_only", "unclear", "prohibited")
_REDISTRIBUTION_ORDER = ("allowed", "attribution", "share_alike", "unclear", "prohibited")


class LicenceError(PermissionError):
    """The registry does not allow this source to be used for this purpose."""


@lru_cache(maxsize=4)
def load(path: str | Path = REGISTRY_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate(reg: dict | None = None) -> list[str]:
    """Problems with the registry file itself. An empty list means it is well formed."""
    reg = reg or load()
    problems = []
    for sid, e in reg.get("sources", {}).items():
        for key in REQUIRED:
            if not str(e.get(key, "")).strip():
                problems.append(f"{sid}: missing '{key}'")
        if e.get("kind") not in KINDS:
            problems.append(f"{sid}: kind {e.get('kind')!r} is not one of {KINDS}")
        if e.get("status") not in STATUSES:
            problems.append(f"{sid}: status {e.get('status')!r} is not one of {STATUSES}")
        if e.get("training") not in TRAINING:
            problems.append(f"{sid}: training {e.get('training')!r} is not one of {TRAINING}")
        if e.get("redistribution") not in REDISTRIBUTION:
            problems.append(f"{sid}: redistribution {e.get('redistribution')!r} is not one of {REDISTRIBUTION}")
        if e.get("status") == "approved" and e.get("training") in ("prohibited", "unclear") \
                and TRAINING_PURPOSES & set(e.get("pipelines", [])):
            problems.append(f"{sid}: approved for a training pipeline but training is {e['training']!r}")
        if e.get("status") == "restricted" and not e.get("allowed_purposes"):
            problems.append(f"{sid}: restricted sources must list allowed_purposes")
        for p in list(e.get("pipelines", [])) + list(e.get("allowed_purposes", [])):
            if p not in PURPOSES:
                problems.append(f"{sid}: unknown purpose {p!r}")
    return problems


def require(source_id: str, purpose: str, *, reg: dict | None = None, research_only_ok: bool = True) -> dict:
    """
    Return the entry for source_id if it may be used for `purpose`; raise
    LicenceError otherwise.

    research_only_ok: this project is personal, non-commercial research, so
    sources whose licence allows research but not commercial use pass by
    default. Pass False to check what a commercial project could use.
    """
    reg = reg or load()
    if purpose not in PURPOSES:
        raise ValueError(f"unknown purpose {purpose!r}; use one of {sorted(PURPOSES)}")
    entry = reg.get("sources", {}).get(source_id)
    if entry is None:
        raise LicenceError(f"'{source_id}' is not in the source registry. Add an entry to sources.json "
                           "(licence, provenance, training and redistribution terms) before using it.")
    status = entry["status"]
    if status in ("rejected", "needs_user", "reference"):
        raise LicenceError(f"'{source_id}' is {status}: {entry['decision']}")
    if status == "restricted" and purpose not in entry.get("allowed_purposes", []):
        raise LicenceError(f"'{source_id}' is restricted to {entry.get('allowed_purposes')}, not '{purpose}': "
                           f"{entry['decision']}")
    if purpose in TRAINING_PURPOSES:
        training = entry["training"]
        if training in ("prohibited", "unclear", "not_applicable"):
            raise LicenceError(f"'{source_id}': training use is {training}. {entry['decision']}")
        if training == "research_only" and not research_only_ok:
            raise LicenceError(f"'{source_id}' may be used for non-commercial research only.")
    if purpose == "redistribution" and entry["redistribution"] not in ("allowed", "attribution", "share_alike"):
        raise LicenceError(f"'{source_id}': redistribution is {entry['redistribution']}.")
    return entry


def licence_summary(source_ids: list[str], *, reg: dict | None = None) -> dict:
    """
    What a dataset built from these sources inherits. Written into every
    dataset manifest, so a model trained on the dataset can be traced back to
    the terms of everything that went into it.
    """
    reg = reg or load()
    entries = {sid: reg["sources"][sid] for sid in source_ids}
    training = max((e["training"] for e in entries.values()), key=_TRAINING_ORDER.index, default="allowed")
    redistribution = max((e["redistribution"] for e in entries.values()),
                         key=_REDISTRIBUTION_ORDER.index, default="allowed")
    return {
        "sources": {sid: {"licence": e["licence"], "training": e["training"],
                          "redistribution": e["redistribution"], "url": e["url"]} for sid, e in entries.items()},
        "training": training,
        "redistribution": redistribution,
        "attribution": [f"{e['title']} ({e['licence']}), {e['url']}" for e in entries.values()],
    }


# The Phase 3.7 decision matrix: one class per entry, derived from its fields so the audit document cannot drift
# from the registry (tests/test_data_sources.py checks every row of docs/data/LICENSING_AUDIT.md against it).
DECISIONS = ("ALREADY_AVAILABLE", "APPROVED", "RESEARCH_ONLY", "DEFERRED", "REJECTED", "NOT_A_DATA_SOURCE")


def decision(entry: dict) -> str:
    """
    ALREADY_AVAILABLE   cleared, and already downloaded and processed (its training field still applies: TAT-QA
                        is here and research_only)
    APPROVED            cleared for the purposes its fields allow, not downloaded, nothing blocking
    RESEARCH_ONLY       non-commercial research or evaluation only (status restricted)
    DEFERRED            waiting on something: the user (a key, a payment, a decision: needs_user), or a reason in
                        the entry's 'deferred' field (a size over the ask-first line, terms that bind derived data)
    REJECTED            terms, provenance or access rule it out; never fetched
    NOT_A_DATA_SOURCE   a framework, model or upstream studied for its method (status reference)
    """
    status = entry["status"]
    if status == "reference":
        return "NOT_A_DATA_SOURCE"
    if status == "rejected":
        return "REJECTED"
    if status == "restricted":
        return "RESEARCH_ONLY"
    if status == "needs_user" or entry.get("deferred"):
        return "DEFERRED"
    return "ALREADY_AVAILABLE" if entry.get("ingested") else "APPROVED"


def table(reg: dict | None = None) -> str:
    reg = reg or load()
    rows = [("id", "status", "training", "redistribution", "licence")]
    for sid, e in sorted(reg["sources"].items(), key=lambda kv: (STATUSES.index(kv[1]["status"]), kv[0])):
        rows.append((sid, e["status"], e["training"], e["redistribution"], e["licence"][:38]))
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def main() -> int:
    reg = load()
    problems = validate(reg)
    print(f"source registry: {len(reg['sources'])} entries, checked on {reg['verified_on']}\n")
    print(table(reg))
    for p in problems:
        print("PROBLEM:", p)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
