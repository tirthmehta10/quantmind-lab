"""
One command that says what works, what is broken, and what has never been tested (Phase 3.6).

    .venv-research/bin/python -m research.llm_lab.healthcheck
    .venv-research/bin/python -m research.llm_lab.healthcheck --json     # the same, as JSON on stdout

Every check ends in one of five statuses, and the difference matters:

  PASS        it was run here, now, and it held
  FAIL        it was run and it did not hold: something is broken
  WARNING     it was run and it holds, with a caveat worth reading
  BLOCKED     it cannot run, for a reason that is stated (for example, no
              model can read a whole prompt)
  NOT TESTED  nobody has run it: never counted as a pass

A capability that was skipped is never reported as PASS. The exit code is 1
if any check FAILs, 0 otherwise (BLOCKED and NOT TESTED are reported, not
hidden, but they are states of the project, not breakages).

What it never does: open a sealed test set (seals are checked by file size and
permissions, never by reading the files), download anything, train anything,
or call a paid service. The WhatsApp guards run in the production environment
(.venv), as the repository rules ask.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import stat
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
ARTIFACTS = LAB / "artifacts"
DATASETS = ARTIFACTS / "datasets"
EVAL = ARTIFACTS / "eval" / "phase_3_6"
STATUSES = ("PASS", "FAIL", "WARNING", "BLOCKED", "NOT TESTED")
ML_LIBRARIES = ("torch", "mlx", "transformers", "peft", "trl")   # the repository's own definition (test_guards.py, test_char_lm.py);
                                                                # numpy and pandas are production dependencies of yfinance


@dataclass
class Check:
    area: str
    name: str
    status: str
    detail: str
    data: dict = field(default_factory=dict)
    seconds: float = 0.0


def _run(area: str, name: str, fn) -> Check:
    started = time.perf_counter()
    try:
        status, detail, data = fn()
    except Exception as error:                                  # a crash in a check is itself a failure, with its reason
        status, detail, data = "FAIL", f"the check crashed: {type(error).__name__}: {error}", {}
    assert status in STATUSES, status
    return Check(area, name, status, detail, data, round(time.perf_counter() - started, 2))


# --------------------------------------------------------------------------- #
#  The checks
# --------------------------------------------------------------------------- #
def environment():
    import torch
    mps = torch.backends.mps.is_available()
    venv = Path(sys.prefix).name
    detail = f"Python {platform.python_version()}, torch {torch.__version__}, MPS {'available' if mps else 'NOT available'}, environment {venv}"
    return ("PASS" if venv == ".venv-research" else "WARNING"), detail, {"python": platform.python_version(), "torch": torch.__version__, "mps": mps}


def isolation():
    leaks = [p.name for p in ROOT.glob("*.py") if re.search(r"^\s*(from|import)\s+research\b", p.read_text(encoding="utf-8"), re.M)]
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    ml = [lib for lib in ML_LIBRARIES if lib in reqs]           # the same substring test as test_guards.py
    if leaks or ml:
        return "FAIL", f"production imports research: {leaks}; ML libraries in requirements.txt: {ml}", {}
    return "PASS", "no root module imports research; requirements.txt holds no ML library", {}


def datasets():
    found, problems = {}, []
    for name in ("pretrain", "sft", "rl", "quant", "reference"):
        receipt = DATASETS / name / "v1" / "RECEIPT.json"
        if not receipt.exists():
            problems.append(f"{name}: no RECEIPT.json")
            continue
        found[name] = json.loads(receipt.read_text())
    counts = {}
    for name in ("sft", "rl"):
        path = DATASETS / name / "v1" / "train.jsonl"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                counts[name] = sum(1 for line in f if line.strip())
    text = found.get("pretrain", {}).get("splits", {}).get("train", {}).get("bytes")
    detail = (f"receipts for {', '.join(found)}; pretraining train text {text / 1e6:.1f} MB; SFT train {counts.get('sft', 0):,} examples; "
              f"RL train {counts.get('rl', 0):,} examples")
    return ("FAIL" if problems else "PASS"), (detail + ("; " + "; ".join(problems) if problems else "")), {"counts": counts, "pretrain_bytes": text}


def seals():
    """Sealed test sets: LOCK.json present, files present, read-only and of the sealed size, and no read logged. Contents never read."""
    from research.llm_lab.data.locked import LOCK, LOG
    locks = sorted(DATASETS.rglob(LOCK))
    problems, reads = [], 0
    for lock in locks:
        record = json.loads(lock.read_text())
        for name, meta in record["files"].items():
            path = lock.parent / name
            if not path.exists():
                problems.append(f"{path.relative_to(DATASETS)} missing")
                continue
            if path.stat().st_size != meta["bytes"]:
                problems.append(f"{path.relative_to(DATASETS)} changed size")
            if path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
                problems.append(f"{path.relative_to(DATASETS)} is writable")
        log = lock.parent / LOG
        if log.exists():
            reads += sum(1 for line in log.read_text().splitlines() if line.strip())
    if not locks:
        return "NOT TESTED", "no sealed test set found", {}
    if problems:
        return "FAIL", "; ".join(problems), {}
    detail = f"{len(locks)} sealed test sets: files present, read-only, sizes as sealed; sanctioned reads logged: {reads} (contents not read)"
    return ("PASS" if reads == 0 else "WARNING"), detail, {"sealed": len(locks), "reads": reads}


def checkpoints():
    from research.llm_lab.bench import solvers
    paths = solvers.checkpoint_paths()
    if not paths:
        return "NOT TESTED", "no checkpoint on this machine", {}
    loaded = {}
    for name, (weights, tokenizer) in paths.items():
        model, tok, window = solvers.load_model(weights, tokenizer)        # weights_only=True
        loaded[name] = {"window": window, "parameters": sum(p.numel() for p in model.parameters()) if hasattr(model, "parameters") else None,
                        "vocab": getattr(tok, "vocab_size", None)}
    scaling = ARTIFACTS / "eval"
    bpe = list(ARTIFACTS.glob("eval/scaling_study*/**/checkpoints/*.pt"))
    detail = (f"{len(loaded)} character-level checkpoints load safely (weights_only); windows {sorted({v['window'] for v in loaded.values()})} tokens. "
              f"BPE checkpoints from the Phase 3 scaling study: {len(bpe)} (those runs kept no weights; persistence was added in Phase 3.6)")
    return ("WARNING" if not bpe else "PASS"), detail, {"checkpoints": loaded, "bpe_checkpoints": len(bpe)}


def tokenizers():
    from research.llm_lab.bench import solvers
    from research.llm_lab.tokenizer.bpe import BPETokenizer
    problems = []
    for name, (weights, tokenizer) in solvers.checkpoint_paths().items():
        import torch
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        model_vocab = ckpt.get("model_config", {}).get("vocab_size")
        tok_vocab = solvers.load_model(weights, tokenizer)[1].vocab_size
        if model_vocab is not None and model_vocab != tok_vocab:
            problems.append(f"{name}: model vocabulary {model_vocab} but tokenizer {tok_vocab}")
    bpe = BPETokenizer.load(DATASETS / "pretrain" / "v1" / "tokenizers" / "bpe4096.json")
    if bpe.vocab_size != 4096:
        problems.append(f"BPE vocabulary {bpe.vocab_size}, expected 4,096")
    if problems:
        return "FAIL", "; ".join(problems), {}
    return "PASS", f"every checkpoint's vocabulary matches its tokenizer; BPE-4096 tokenizer has {bpe.vocab_size:,} entries", {}


def context_limits():
    from research.llm_lab.bench import context, schema, solvers
    scenarios = schema.load_scenarios()
    fits = {}
    for name, (weights, tokenizer) in solvers.checkpoint_paths().items():
        _, tok, window = solvers.load_model(weights, tokenizer)
        fits[name] = sum(1 for s in scenarios if context.audit(s, tok, window, 160)[1] is not None)
    best = max(fits.values()) if fits else 0
    if not fits:
        return "NOT TESTED", "no checkpoint", {}
    detail = f"bench prompts that fit with the 160-character answer allowance: {fits}. A BPE model needs a window of 1,536 to fit all 28"
    return ("BLOCKED" if best == 0 else "WARNING" if best < len(scenarios) else "PASS"), detail, {"fits": fits}


def input_visibility():
    """The strict policy must refuse a prompt that does not fit, before the model is called."""
    from research.llm_lab.bench import runner, schema, solvers
    paths = solvers.checkpoint_paths()
    gpt = sorted(n for n in paths if n.startswith("nano_gpt"))
    if not gpt:
        return "NOT TESTED", "no GPT checkpoint", {}
    scenarios, vault = schema.load_suite()
    strict = runner.run(solvers.model_solver(gpt[0], *paths[gpt[0]], policy="strict"), scenarios, vault)
    historical = runner.run(solvers.model_solver(gpt[0], *paths[gpt[0]], policy="truncate"), scenarios, vault)
    distinct = len({c.get("input_sha") for c in historical.contexts.values()}) if historical.contexts else None
    if len(strict.blocked) != len(scenarios):
        return "FAIL", f"strict policy blocked {len(strict.blocked)} of {len(scenarios)}; every prompt is longer than the window", {}
    return "PASS", (f"strict policy blocks all {len(scenarios)} prompts before generation (context_overflow); the historical truncating "
                    f"policy, kept for reproduction, feeds {distinct} distinct input(s) to the model"), {"distinct_historical_inputs": distinct}


def inference():
    import torch
    from research.llm_lab.bench import solvers
    paths = solvers.checkpoint_paths()
    gpt = sorted(n for n in paths if n.startswith("nano_gpt"))
    if not gpt:
        return "NOT TESTED", "no GPT checkpoint", {}
    model, tok, window = solvers.load_model(*paths[gpt[0]])
    ids = torch.tensor([tok.encode("Revenue rose ")], dtype=torch.long)
    started = time.perf_counter()
    out = model.generate(ids, max_new_tokens=40, temperature=1.0, generator=torch.Generator().manual_seed(0))
    seconds = time.perf_counter() - started
    text = tok.decode(out[0, ids.shape[1]:].tolist())
    return "PASS", f"{gpt[0]} generates on CPU: 40 tokens in {seconds:.3f} s ({40 / seconds:,.0f} tokens/s); sample {text[:40]!r}", {"tokens_per_second": round(40 / seconds)}


def rules_accuracy():
    from research.llm_lab.bench import robustness, runner, schema, supplement
    from research.llm_lab.bench.solvers import RULES
    results = {}
    for label, (scenarios, vault) in (("v0.1", schema.load_suite()), ("data-quality 3.6", supplement.load()), ("robustness 3.6", robustness.load())):
        run = runner.run(RULES, scenarios, vault)
        results[label] = (run.strict_passed(), len(scenarios))
        if vault.reads("solve"):
            return "FAIL", f"{label}: keys read while solving", {}
    ok = all(p == n for p, n in results.values())
    detail = "rules solver, strict verifier: " + ", ".join(f"{k} {p}/{n}" for k, (p, n) in results.items())
    return ("PASS" if ok else "FAIL"), detail + ". (This is Python's arithmetic, not a model's.)", {k: list(v) for k, v in results.items()}


def neural_accuracy():
    return "BLOCKED", ("neural calculation and evidence accuracy cannot be measured: no checkpoint can read a whole bench prompt "
                       "(see context limits). Recorded as blocked, not as 0% and not as a pass"), {}


def benchmark():
    from research.llm_lab.bench import mutations, robustness, runner, schema, supplement, verify
    scenarios, vault = schema.load_suite()
    oracle = runner.run_oracle(scenarios, vault)
    loose = mutations.run_mutations(scenarios, vault)
    strict = mutations.run_mutations(scenarios, vault, strict=True)
    probe = "Answer: 67,161\nAnswer: 64,661\nUnit: USD millions\nEvidence: r2"
    pep = next(s for s in scenarios if s.id == "QMB-023")
    key = vault.get("QMB-023", "healthcheck")
    control = (verify.verify(probe, pep, key).passed, verify.verify_strict(probe, pep, key).passed)
    manifests_ok = all(json.loads((d / "MANIFEST.json").read_text())["canary"] == schema.CANARY
                       for d in (schema.SUITE_DIR, supplement.DIR, robustness.DIR))
    ok = (oracle.strict_passed() == len(scenarios) and not loose["misses"] and not strict["misses"] and control == (True, False) and manifests_ok)
    detail = (f"oracle {oracle.strict_passed()}/{len(scenarios)}; mutations v0.1 {loose['correct']}/{loose['cases']}, strict "
              f"{strict['correct']}/{strict['cases']}; negative control (the double-answer probe): v0.1 passed={control[0]}, "
              f"strict passed={control[1]}; canary in all three suites: {manifests_ok}")
    return ("PASS" if ok else "FAIL"), detail, {"mutations": [loose["correct"], loose["cases"]], "strict": [strict["correct"], strict["cases"]]}


def memory():
    import resource
    path = EVAL / "context_feasibility" / "feasibility.json"
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20             # bytes on macOS
    if not path.exists():
        return "NOT TESTED", f"no feasibility measurement saved (run training.long_context); this process peaked at {rss:,.0f} MB", {}
    rows = json.loads(path.read_text()).get("memory", {}).get("rows", [])
    fit = [r for r in rows if r["ok"] and r["T"] == 2048]
    oom = [f"{r['model']} {r['variant']}" for r in rows if not r["ok"]]
    return "WARNING", (f"saved measurement: {len(fit)} of {len([r for r in rows if r['T'] == 2048])} configurations train at T = 2,048 under the "
                       f"memory cap; out of memory: {', '.join(oom) or 'none'}. This process peaked at {rss:,.0f} MB"), {"oom": oom}


def latency():
    from research.llm_lab.bench import schema
    from research.llm_lab.bench.solvers import RULES
    scenarios = schema.load_scenarios()
    started = time.perf_counter()
    for s in scenarios:
        RULES.solve(s)
    per = (time.perf_counter() - started) / len(scenarios) * 1000
    return "PASS", f"rules solver {per:.2f} ms per scenario (neural latency: see inference)", {"rules_ms": round(per, 3)}


def integrity():
    path = EVAL / "contamination" / "contamination.json"
    if not path.exists():
        return "NOT TESTED", "no contamination scan saved (run bench.contamination)", {}
    r = json.loads(path.read_text())
    train_hits = [w for hits in r["verbatim"].values() for w in hits if " train:" in f" {w}"]
    train_company = {sid: c for sid, c in r["company_records"].items() if any(k.endswith("train") for k in c)}
    if r["markers"] or train_hits or train_company:
        return "FAIL", f"bench material in training data: markers {r['markers']}, verbatim {train_hits[:3]}, companies {list(train_company)}", {}
    dev = sorted(r["verbatim"])
    return ("WARNING" if dev else "PASS"), (f"no canary, no verbatim overlap and no bench company in any TRAIN split. Selection (dev) "
                                            f"splits: verbatim passages of {', '.join(dev) or 'none'}; company records of "
                                            f"{', '.join(sorted(r['company_records'])) or 'none'}"), {"dev_overlap": dev}


def whatsapp_guards():
    python = ROOT / ".venv" / "bin" / "python"
    if not python.exists():
        return "NOT TESTED", "the production environment .venv is missing", {}
    done = subprocess.run([str(python), "test_guards.py"], cwd=ROOT, capture_output=True, text=True, timeout=300,
                          env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    passes, fails = done.stdout.count("  PASS "), done.stdout.count("  FAIL ")
    ok = done.returncode == 0 and fails == 0 and "All security checks passed." in done.stdout
    return ("PASS" if ok else "FAIL"), f"test_guards.py in .venv: {passes} PASS, {fails} FAIL, exit {done.returncode}", {"pass": passes, "fail": fails}


def missing():
    return "NOT TESTED", ("not built or not run yet: a model trained with a window that fits the prompts; supervised fine-tuning; "
                          "reinforcement learning (deferred by instruction); earnings-surprise scenarios (no licensed analyst estimates); "
                          "a real-data scenario of negative operating cash flow despite a profit (data found, scenario not built)"), {}


CHECKS = [
    ("environment", "environment", environment), ("environment", "production isolation", isolation),
    ("data", "dataset integrity", datasets), ("data", "sealed test sets", seals),
    ("models", "checkpoints", checkpoints), ("models", "tokenizer compatibility", tokenizers),
    ("models", "context limits", context_limits), ("models", "input visibility", input_visibility), ("models", "inference", inference),
    ("answers", "calculation and evidence accuracy (rules)", rules_accuracy), ("answers", "calculation and evidence accuracy (neural)", neural_accuracy),
    ("evaluation", "benchmark", benchmark), ("evaluation", "evaluation integrity", integrity),
    ("resources", "memory", memory), ("resources", "latency", latency),
    ("production", "WhatsApp guards", whatsapp_guards), ("roadmap", "missing capabilities", missing),
]


def run_all() -> list[Check]:
    return [_run(area, name, fn) for area, name, fn in CHECKS]


def report(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = ["QuantMind Lab healthcheck (Phase 3.6)", ""]
    for c in checks:
        lines.append(f"  {c.status:10}  {c.name:{width}}  {c.detail}")
    counts = {s: sum(1 for c in checks if c.status == s) for s in STATUSES}
    lines += ["", "  " + ", ".join(f"{s} {n}" for s, n in counts.items())]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Report what works, what is broken and what has never been tested.")
    parser.add_argument("--json", action="store_true", help="print JSON instead of the table")
    parser.add_argument("--save", type=Path, default=EVAL / "healthcheck.json", help="where to save the JSON record")
    args = parser.parse_args(argv)
    checks = run_all()
    payload = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": [asdict(c) for c in checks]}
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(payload, indent=1, default=str) + "\n")
    print(json.dumps(payload, indent=1, default=str) if args.json else report(checks))
    return 1 if any(c.status == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
