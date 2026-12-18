"""
Pipeline 4 of 4: reinforcement learning with verifiable rewards.

    .venv-research/bin/python -m research.llm_lab.data.build_rl             # build
    .venv-research/bin/python -m research.llm_lab.data.build_rl --report

Objective: maximise a reward. A record here is a TASK, not an example to
copy. It has a prompt and everything a program needs to score any answer to
it (eval/verifiable.py); the reference solution is stored only to prove that
the task is solvable and to audit the reward.

    {"id", "dataset", "prompt": [system, user],
     "answer": 0.14136, "table": [...], "context_numbers": [...],     <- what the reward function reads
     "answer_decimals", "scale",                                      <- only where the source rounds or has units
     "reference_output": "Program: ...\\nAnswer: 0.14136"}

How it differs from the SFT pipeline, on purpose:

  only checkable tasks   a task is admitted only if the lab's executor, run on
                         the dataset's own program, reproduces the dataset's
                         answer. Text answers are left out: there is no
                         program that can score a paraphrase fairly.
  different companies    training tasks come from the companies reserved in
                         build_sft.py (20% of them), which SFT never sees.
  the reward is audited  before any training, trivial policies are scored on
                         every training task. The receipt records what "say
                         nothing", "always yes" and "tidy but wrong on
                         purpose" earn, next to the reference solution.

No RL training happens in this phase. The roadmap puts it after a supervised
model exists and its reward on these same tasks is known: without that
baseline an RL gain cannot be told apart from what SFT alone would give.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from research.llm_lab.data import build_sft, registry
from research.llm_lab.data.store import RawStore
from research.llm_lab.eval import verifiable

LAB = Path(__file__).resolve().parents[1]
VERSION = "v1"
OUT = LAB / "artifacts" / "datasets" / "rl" / VERSION
SIDES = {"rl_train": "train", "dev": "dev", "test": "test"}


def task(example: dict) -> dict | None:
    """The example as a scoreable task, or None if no program can check answers to it."""
    if not (example["program"] or example["calculation"]):
        return None
    user = build_sft.user_message(example)
    numbers = sorted(set(verifiable.numbers_in(user)))
    out = {"id": example["id"], "dataset": example["dataset"], "official_split": example["official_split"],
           "company": example["company"], "year": example["year"],
           "prompt": [{"role": "system", "content": build_sft.INSTRUCTION}, {"role": "user", "content": user}],
           "answer": example["answer"], "table": example["table"], "context_numbers": numbers,
           "reference_output": build_sft.target(example)}
    if example["decimals"] is not None:
        out["answer_decimals"] = example["decimals"]
    if example["scale"]:
        out["scale"] = example["scale"]
    return out


def build(store: RawStore, out: Path = OUT, licence: dict | None = None) -> dict:
    started = time.time()
    out = Path(out)
    sides: dict[str, list[dict]] = {name: [] for name in SIDES.values()}
    left_out, admitted, flawed = Counter(), Counter(), []
    for example in build_sft.examples(store):
        side = SIDES.get(build_sft.bucket(example))
        if side is None:
            continue                                               # an SFT company
        t = task(example)
        if t is None:
            why = ("program does not reproduce the answer" if example["had_work"] else
                   "count answer with no calculation to check" if example["answer_type"] == "count" else "text answer")
            left_out[(example["dataset"], why)] += 1
            continue
        if verifiable.reward(t["reference_output"], t)["correct"] != 1.0:
            flawed.append(t["id"])                                 # the reference must solve its own task
            left_out[(example["dataset"], "reference does not score as correct")] += 1
            continue
        admitted[(side, example["dataset"])] += 1
        sides[side].append(t)
    files = {f"{name}.jsonl": build_sft.write_jsonl(out / f"{name}.jsonl", sides[name]) for name in ("train", "dev")}
    test_set = build_sft.seal_once(out / "test", "test.jsonl", sides["test"],
                                   f"rl {VERSION} test tasks: held-out companies; scored only for a finished model")
    files["test/test.jsonl"] = test_set["bytes"]
    audit = {name: verifiable.audit(sides[name]) for name in ("train", "dev")}
    reference = [verifiable.reward(t["reference_output"], t) for t in sides["train"]]
    mean = lambda key: round(sum(r[key] for r in reference) / max(1, len(reference)), 4)
    receipt = {
        "dataset": "rl", "version": VERSION, "objective": "maximise a reward computed by a program",
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "seconds": round(time.time() - started, 1),
        "licence": licence, "reward": {"module": "research.llm_lab.eval.verifiable", "weights": verifiable.WEIGHTS},
        "tasks": {name: {"total": len(rows), **dict(Counter(t["dataset"] for t in rows))} for name, rows in sides.items()},
        "left_out": {f"{d}: {why}": n for (d, why), n in sorted(left_out.items())},
        "reference_solution_components_on_train": {k: mean(k) for k in (*verifiable.WEIGHTS, "total")},
        "trivial_policy_mean_reward": audit, "bytes": files,
        "training": "none in this phase: no RL run before a supervised baseline exists on these tasks",
        "test_set": test_set,
    }
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return json.loads((out / "RECEIPT.json").read_text(encoding="utf-8"))


def report(receipt: dict) -> str:
    lines = [f"rl {receipt['version']}  built {receipt['built_at']} in {receipt['seconds']} s", ""]
    for side, row in receipt["tasks"].items():
        lines.append(f"  {side:<6} {row['total']:>7,}   " + ", ".join(f"{k} {v:,}" for k, v in row.items() if k != "total")
                     + ("   SEALED" if side == "test" else ""))
    lines.append(f"  left out: {receipt['left_out']}")
    lines.append(f"  reference solutions on train: {receipt['reference_solution_components_on_train']}")
    lines.append("  mean reward of trivial policies on train:")
    lines += [f"    {score:>6.3f}  {name}" for name, score in receipt["trivial_policy_mean_reward"]["train"].items()]
    lines.append(build_sft.test_line(receipt["test_set"]))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the verifiable-reward task set.")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    if args.report:
        print(report(json.loads((OUT / "RECEIPT.json").read_text(encoding="utf-8"))))
        return 0
    for source in build_sft.SOURCES:
        registry.require(source, "rl")
    print(report(build(RawStore(), OUT, registry.licence_summary(list(build_sft.SOURCES)))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
