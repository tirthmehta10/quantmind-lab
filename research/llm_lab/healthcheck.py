"""
One command that says what works, what is broken, and what has never been tested (Phase 3.6; Phase 3.7, 4A and 4B rows added).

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
EVAL37 = ARTIFACTS / "eval" / "phase_3_7"
EVAL4A = ARTIFACTS / "eval" / "phase_4a"
EVAL4B = ARTIFACTS / "eval" / "phase_4b"
EVAL4C = ARTIFACTS / "eval" / "phase_4c"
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
                        "vocab": getattr(tok, "vocab_size", None), "bpe": hasattr(tok, "token_bytes")}
    bpe = sorted(n for n, v in loaded.items() if v["bpe"])
    detail = (f"{len(loaded)} checkpoints load safely (weights_only): {len(loaded) - len(bpe)} character-level, {len(bpe)} BPE"
              f"{' (' + ', '.join(bpe) + ')' if bpe else ''}; windows {sorted({v['window'] for v in loaded.values()})} tokens")
    if not bpe:
        detail += ". No BPE checkpoint: the Phase 3 scaling study kept no weights (persistence was added in Phase 3.6)"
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
    window = solvers.load_model(*paths[gpt[0]])[2]
    strict = runner.run(solvers.model_solver(gpt[0], *paths[gpt[0]], policy="strict"), scenarios, vault)
    historical = runner.run(solvers.model_solver(gpt[0], *paths[gpt[0]], policy="truncate"), scenarios, vault)
    distinct = len({c.get("input_sha") for c in historical.contexts.values()}) if historical.contexts else None
    if len(strict.blocked) != len(scenarios):
        return "FAIL", f"strict policy blocked {len(strict.blocked)} of {len(scenarios)}; every prompt is longer than the window", {}
    return "PASS", (f"{gpt[0]} (window {window} characters): the strict policy blocks all {len(scenarios)} prompts before generation "
                    f"(context_overflow); the historical truncating policy, kept for reproduction, feeds {distinct} distinct input(s) "
                    f"to the model. A model whose window holds the prompts: see neural accuracy"), {"distinct_historical_inputs": distinct}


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
    """
    The first checkpoint whose window holds every bench prompt whole, on the scenarios under the strict verifier.
    BLOCKED while no checkpoint can read a whole prompt; once one can, its score is reported, however low.
    """
    from collections import Counter
    from research.llm_lab.bench import runner, schema, solvers
    scenarios, vault = schema.load_suite()
    for name, (weights, tokenizer) in sorted(solvers.checkpoint_paths().items()):
        solver = solvers.model_solver(name, weights, tokenizer)                    # strict: a prompt is never cut
        if not all(solver.inspect(s).fits for s in scenarios):
            continue
        run = runner.run(solver, scenarios, vault)
        passed, n = run.strict_passed(), len(scenarios)
        empty = sum(1 for s in scenarios if not run.outputs[s.id].strip())
        reasons = Counter(code for s in scenarios for code in run.strict[s.id].codes())
        detail = (f"{name} reads all {n} prompts whole; strict verifier: passed {passed} of {n}; empty answers {empty}; reasons: "
                  + (", ".join(f"{code} x{k}" for code, k in reasons.most_common(4)) or "none"))
        if name.startswith("pretrain_"):
            detail += ". A pretrained model with no instruction tuning: it is not expected to follow the answer format yet"
        return ("PASS" if passed == n else "WARNING"), detail, {"checkpoint": name, "passed": passed, "scenarios": n, "empty": empty}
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


def instruction_data():
    """Phase 3.7: the 100-record instruction pilot under the current rules, and the SFT records converted to that format."""
    from research.llm_lab.data import instruct
    path = DATASETS / "instruct" / "pilot_v1" / "pilot.jsonl"
    if not path.exists():
        return "NOT TESTED", "no instruction pilot built (run data.build_instruct_pilot)", {}
    records = [json.loads(line) for line in path.open(encoding="utf-8")]
    invalid = [r["id"] for r in records if instruct.validate(r)]
    synthetic = sum(1 for r in records if r["synthetic"])
    detail = (f"pilot {len(records)} records ({len(records) - synthetic} from SEC filings, {synthetic} synthetic and labelled), "
              f"{len(invalid)} fail validation under the current rules")
    receipt = DATASETS / "instruct" / "sft_converted_v1" / "RECEIPT.json"
    if receipt.exists():
        c = json.loads(receipt.read_text())["stats"]
        detail += f"; SFT converted: train {c['train']['valid']:,} of {c['train']['records']:,}, dev {c['dev']['valid']:,} of {c['dev']['records']:,} valid"
    return ("FAIL" if invalid else "PASS" if receipt.exists() else "WARNING"), detail, {"invalid": invalid[:5]}


def _split(place: str) -> str:
    """The split a place names: 'pretrain dev' -> 'dev', 'sft_train' -> 'train'. Never a substring test: 'pretrain' contains 'train'."""
    return place.split()[-1].split("_")[-1]


def audits():
    """Phase 3.7: the quality and contamination audits were run and saved, and no training split leaks."""
    files = {k: EVAL37 / k / f"{k}.json" for k in ("quality", "leakage")}
    absent = [k for k, f in files.items() if not f.exists()]
    if absent:
        return "NOT TESTED", f"no {' or '.join(absent)} audit saved (run data.quality / data.leakage)", {}
    leak = json.loads(files["leakage"].read_text())
    crossed = {k: v for k, v in leak["qa"]["company_overlap"].items() if v and "train" in {_split(part) for part in k.split(" & ")}}
    late = leak["future"]["quant_rows_known_after_their_date"]
    bench_train = {sid: c for sid, c in leak["bench"]["company_records"].items() if any(_split(k) == "train" for k in c)}
    bad = crossed or late or bench_train
    return ("FAIL" if bad else "PASS"), (f"quality and leakage audits saved; companies shared by a train split and another split: "
                                         f"{crossed or 'none'}; rows known after their date: {late}; bench companies in train splits: "
                                         f"{list(bench_train) or 'none'}"), {}


# the classes, in the archived first_pass_rejections.json (classified by hand, one record at a time), that count
# as the verifier's error; 'correct' and 'ambiguous' rejections do not
FALSE_REJECTION = ("verifier defect fixed", "verifier limitation", "kept strict")


def validator():
    """Phase 3.7: the anti-hallucination layer on the synthetic briefings, and its measured false rejection."""
    from research.llm_lab import briefing
    failures = [n for n in briefing.FIXTURES if briefing.validate(briefing.render(briefing.fixture(n)), universe=briefing.UNIVERSE)[0]]
    detail = f"{len(briefing.FIXTURES) - len(failures)} of {len(briefing.FIXTURES)} synthetic briefings pass structure and grounding"
    status = "FAIL" if failures else "PASS"
    first = EVAL37 / "convert" / "first_pass_rejections.json"
    if first.exists():
        saved = json.loads(first.read_text())
        held = saved["summary"]["held out"]
        detail += (f"; on {held['records']:,} held-out FinQA/ConvFinQA/TAT-QA references the first pass falsely rejected "
                   f"{held['verifier false rejection']:,} ({held['verifier_false_rejection_rate']:.2%})")
        # each row names its class and its verdict after the fixes, stored when the file was written ("now": None = accepted)
        false = [r for r in saved.get("rows", []) if not r.get("tuning_sample") and r["class"].split(":")[0] in FALSE_REJECTION]
        if false:
            remaining = [r["class"].split(":")[0] for r in false if r.get("now")]
            detail += (f"; {len(false) - len(remaining)} fixed since, {len(remaining)} remain{'s' if len(remaining) == 1 else ''}"
                       f"{' (' + ', '.join(remaining) + ')' if remaining else ''}; the after-fix figure is no longer held out")
            if len(false) != held["verifier false rejection"]:
                status = "FAIL" if failures else "WARNING"
                detail += f"; the rows hold {len(false)} false rejections, the summary {held['verifier false rejection']}"
    return status, detail, {"failures": failures}


def _reward_counts(summary: dict) -> dict | None:
    """
    Wrong answers accepted and right answers refused, counted from the per-case tallies. The summaries round
    their rates to 4 decimals (28 of 80,974 is stored as 0.0003), which is too coarse to print as a rate.
    """
    cases = summary.get("cases")
    if not cases:
        return None
    bad = [c for c in cases.values() if c["kind"] == "corruption"]
    good = [c for c in cases.values() if c["kind"] != "corruption"]
    return {"corrupted": sum(c["n"] for c in bad), "correct": sum(c["n"] for c in good),
            "accepted": {v: sum(c[f"{v}_accepted"] for c in bad) for v in ("v1", "v2")},
            "refused": {v: sum(c["n"] - c[f"{v}_accepted"] for c in good) for v in ("v1", "v2")}}


def reward_v2():
    """The last held-out measurement (RL train, first pass) decides; the figures after its one fix are shown beside it."""
    held = EVAL37 / "reward" / "first_pass_train" / "rl_train_held_out.json"
    if not held.exists():
        return "NOT TESTED", "reward v2 not measured on held-out tasks (run eval.reward_v2)", {}
    r = json.loads(held.read_text())["summary"]
    far, frr, k = r["false_acceptance"], r["false_rejection"], _reward_counts(r)
    if k:
        far = {v: k["accepted"][v] / k["corrupted"] for v in ("v1", "v2")}
        frr = {v: k["refused"][v] / k["correct"] for v in ("v1", "v2")}
        detail = (f"held-out RL train, first pass: wrong answers accepted, v1 {k['accepted']['v1']:,} of {k['corrupted']:,} "
                  f"({far['v1']:.2%}), v2 {k['accepted']['v2']:,} ({far['v2']:.4%}); right answers refused, v1 "
                  f"{k['refused']['v1']:,} of {k['correct']:,}, v2 {k['refused']['v2']:,} ({frr['v2']:.2%})")
    else:
        detail = (f"held-out RL train, first pass, {r['outputs']:,} outputs: false acceptance v1 {far['v1']:.1%}, v2 {far['v2']:.2%}; "
                  f"false rejection v1 {frr['v1']:.1%}, v2 {frr['v2']:.2%}")
    now = EVAL37 / "reward" / "report.json"
    seen = json.loads(now.read_text())["sets"].get("rl_train_seen") if now.exists() else None
    if seen:
        s, ks = seen["summary"], _reward_counts(seen["summary"])
        detail += (f"; after one fix (no longer held out): v2 accepts {ks['accepted']['v2']:,} of {ks['corrupted']:,} wrong answers "
                   f"and refuses {ks['refused']['v2']:,} of {ks['correct']:,} right ones" if ks else
                   f"; after one fix (no longer held out): v2 {s['false_acceptance']['v2']:.2%} false acceptance, "
                   f"{s['false_rejection']['v2']:.2%} false rejection")
    detail += " (no RL run)"
    return ("PASS" if far["v2"] <= 0.01 and frr["v2"] <= 0.02 else "WARNING"), detail, {"false_acceptance": far, "false_rejection": frr}


def scenarios_check():
    from research.llm_lab.eval import scenarios
    results = scenarios.run()
    failed = [r["scenario"] for r in results if not r["passed"]]
    checks = sum(len(r["checks"]) for r in results)
    return ("FAIL" if failed else "PASS"), (f"{len(results)} real-world scenarios, {checks} checks against the code, failed: "
                                            f"{failed or 'none'}; how a model behaves on them is not testable yet (no fine-tuned model)"), {}


def smoke_test():
    path = EVAL37 / "smoke" / "smoke.json"
    if not path.exists():
        return "NOT TESTED", "no Phase 4 smoke test saved", {}
    s = json.loads(path.read_text())
    failed = [k for k, v in s["checks"].items() if not v["pass"]]
    detail = (f"{s['steps_taken']['total']} steps (limit {s['steps_taken']['limit']}), {s['model']['parameters']:,} parameters, window "
              f"{s['model']['config']['block_size']}: step-0 loss {s['step0']['train_loss']:.4f} (ln V {s['step0']['ln_v']:.4f}), reload "
              f"logit difference {s['reload']['max_abs_logit_diff_same_device']}, resume ok {s['resume']['ok']}, CPU ok {s['cpu']['ok']}; "
              f"failed checks: {failed or 'none'}. Mechanics only: no real training")
    return ("PASS" if s["passed"] and not failed else "FAIL"), detail, {}


def training_throughput():
    """Phase 4A: the speed re-timed awake on mains power, and the share of it a long run keeps on this fanless laptop."""
    path = EVAL4A / "throughput.json"
    if not path.exists():
        return "NOT TESTED", "no Phase 4A throughput measurement saved (run training.throughput)", {}
    r = json.loads(path.read_text())
    real, sustained, c = r.get("real"), r.get("sustained", {}), r.get("conditions_start", {})
    if not real or not sustained.get("ok"):
        return "NOT TESTED", "the Phase 4A measurement lacks its real-text or its sustained part (run training.throughput)", {}
    s = sustained["summary"]
    on_mains, awake, low_power = "'AC Power'" in (c.get("power") or ""), bool(c.get("sleep_prevented")), c.get("low_power_mode") == "1"
    states = sorted({t for _, t in sustained.get("thermal", []) if t is not None})
    budget = r.get("budget", {})
    hot = budget.get("at the late (hot) sustained speed", {}).get("total_minutes")
    curve = budget.get("along the sustained curve, from a cool start", {}).get("total_minutes")
    run = (f"the full run: {curve} min from a cool start, {hot} min at the hot speed" if curve is not None
           else f"the full run at the hot speed: {hot} min")
    detail = (f"measured {c.get('time', '?')}: {real['tokens_per_second']:,} tokens/s on the real text ({real['updates']} updates); "
              f"sustained {s['early_tokens_per_second']:,} -> {s['late_tokens_per_second']:,} tokens/s over {s['seconds'] / 60:.0f} min "
              f"({100 * s['late_over_early']:.1f}%), thermal states {states}; mains power {on_mains}, sleep prevented {awake}, "
              f"Low Power Mode {low_power}; {run}")
    data = {"tokens_per_second": real["tokens_per_second"], "late_over_early": s["late_over_early"],
            "full_run_minutes": curve if curve is not None else hot}
    if not real.get("losses_finite", False):
        return "FAIL", "a real-text update gave a non-finite loss. " + detail, data
    degraded = not on_mains or not awake or low_power
    return ("WARNING" if degraded or s["late_over_early"] < 0.9 else "PASS"), detail, data


def pretraining_run():
    """Phase 4B: the first pretraining run finished as approved, its checkpoints load, and how it scored against the n-gram."""
    return _pretraining(EVAL4B, "Phase 4B")


def _pretraining(folder: Path, phase: str):
    """A pretraining run's row from what it and its evaluation left in `folder`: run_report, checkpoints, score."""
    import math
    path = folder / "run_report.json"
    if not path.exists():
        return "NOT TESTED", f"no {phase} pretraining run saved (training.pretrain --approved --report ...)", {}
    r = json.loads(path.read_text())
    steps, stop = r["run_config"]["steps"], r["stop_step"]
    tokens = stop * r["run_config"]["batch_size"] * r["model_config"]["block_size"]
    best = r["best"]
    detail = (f"{stop:,} of {steps:,} updates, {tokens:,} tokens, {r['wall_seconds'] / 60:.1f} min; best dev "
              f"{best['dev_bits_per_byte']:.4f} bits per byte at update {best['step']:,}")
    data = {"updates": stop, "tokens": tokens, "best_step": best["step"]}
    problems, unsaved = [], []
    if not all(math.isfinite(x["loss"]) and math.isfinite(x["grad_norm"]) for x in r["steps"]):
        problems.append("a non-finite loss or gradient norm in the run")
    checks = folder / "checkpoints.json"
    if checks.exists():
        c = json.loads(checks.read_text())
        bad = sorted(n for n, f in c["files"].items() if not f.get("logits_finite"))
        resume = c.get("resume", {})
        # Phase 4B checked the next batch after a resume; Phase 4C retrains a resumed leg and compares its windows and weights
        resumed = resume.get("next_batch_matches_replay", resume.get("fingerprint_matches"))
        detail += (f"; {len(c['files'])} checkpoints load safely, {len(c['files']) - len(bad)} give finite logits; "
                   f"the resumed data position matches the replay: {resumed}")
        if "largest_weight_difference" in resume:
            detail += (f" (resumed weights within {resume['largest_weight_difference']:.1e} of the run's own: "
                       "the Apple GPU is not bit-reproducible)")
        if bad:
            problems.append(f"non-finite logits from {', '.join(bad)}")
        if resumed is False:
            problems.append("the resumed data position does not match the replay")
    else:
        unsaved.append("checkpoint checks")
    score = folder / "score.json"
    if score.exists():
        s = json.loads(score.read_text())
        gpt, ngram = s["models"]["final"]["val"]["bits_per_byte"], s["models"]["ngram_120MB"]["val"]["bits_per_byte"]
        d = s["paired"]["val"]["final minus ngram_120MB"]
        verdict = "the GPT is better" if d["a_better"] else "the n-gram is better" if d["b_better"] else "no clear difference"
        detail += (f"; val {gpt:.3f} bits per byte against the 120 MB n-gram's {ngram:.3f}, paired {d['difference']:+.3f} "
                   f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]: {verdict}")
        data.update(val_bits_per_byte=gpt, ngram_val_bits_per_byte=ngram)
    else:
        unsaved.append("evaluation")
    if problems:
        return "FAIL", detail + "; " + "; ".join(problems), data
    if stop != steps or unsaved:
        detail += ("; stopped before the planned end" if stop != steps else "") + (f"; not saved yet: {', '.join(unsaved)}" if unsaved else "")
        return "WARNING", detail, data
    return "PASS", detail, data


def second_pretraining_run():
    """Phase 4C: the run with one sequence per update finished, read Phase 4B's windows in order, its checkpoints load."""
    if not (EVAL4C / "run_report.json").exists():
        return "NOT TESTED", ("no Phase 4C pretraining run saved (configs/pretrain_nano_2048_b1.json, training.pretrain "
                              "--approved --report ...)"), {}
    status, detail, data = _pretraining(EVAL4C, "Phase 4C")
    windows = json.loads((EVAL4C / "run_report.json").read_text()).get("windows") or {}
    got, want = windows.get("fingerprint"), None
    if (EVAL4C / "integrity.json").exists():
        same = json.loads((EVAL4C / "integrity.json").read_text())["same"]
        want = next((v["a"] for k, v in same.items() if k.startswith("training windows: fingerprint")), None)
    if got is None or want is None:
        detail += "; the run's window fingerprint could not be compared with Phase 4B's"
        status = "WARNING" if status == "PASS" else status
    elif got != want:
        return "FAIL", detail + f"; the run did not read Phase 4B's windows (fingerprint {got[:8]} against {want[:8]})", data
    else:
        detail += f"; it read Phase 4B's {windows.get('windows', 0):,} windows in order (fingerprint {got[:8]})"
    if (EVAL4C / "compare.json").exists():
        d = json.loads((EVAL4C / "compare.json").read_text()).get("val_best_4c_minus_4b")
        if d:
            detail += f"; val, Phase 4C minus Phase 4B: {d['difference']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"
            data["val_4c_minus_4b"] = d["difference"]
    return status, detail, data


def missing():
    return "NOT TESTED", ("not built or not run yet: pretraining beyond the same 120 MB of the 369.6 MB train split (Phase 4B: 3,355 "
                          "updates of 4 windows; Phase 4C: 13,420 updates of 1 window, one seed each); a 512-token or multi-seed run; supervised fine-tuning, LoRA and reinforcement learning (not started, by instruction); "
                          "a model that follows the benchmark's answer format; licensed market prices, news and analyst estimates "
                          "(synthetic fixtures only); 10-Q, 8-K and earnings-release text (approved and deferred; its size is not estimated yet)"), {}


CHECKS = [
    ("environment", "environment", environment), ("environment", "production isolation", isolation),
    ("data", "dataset integrity", datasets), ("data", "sealed test sets", seals),
    ("models", "checkpoints", checkpoints), ("models", "tokenizer compatibility", tokenizers),
    ("models", "context limits", context_limits), ("models", "input visibility", input_visibility), ("models", "inference", inference),
    ("answers", "calculation and evidence accuracy (rules)", rules_accuracy), ("answers", "calculation and evidence accuracy (neural)", neural_accuracy),
    ("evaluation", "benchmark", benchmark), ("evaluation", "evaluation integrity", integrity),
    ("resources", "memory", memory), ("resources", "latency", latency),
    ("data", "instruction data (3.7)", instruction_data), ("data", "quality and contamination audits (3.7)", audits),
    ("answers", "anti-hallucination validator (3.7)", validator), ("answers", "reward v2 (3.7)", reward_v2),
    ("evaluation", "real-world scenarios (3.7)", scenarios_check), ("models", "Phase 4 smoke test (3.7)", smoke_test),
    ("resources", "training throughput (4A)", training_throughput), ("models", "first pretraining run (4B)", pretraining_run),
    ("models", "second pretraining run (4C)", second_pretraining_run),
    ("production", "WhatsApp guards", whatsapp_guards), ("roadmap", "missing capabilities", missing),
]


def run_all() -> list[Check]:
    return [_run(area, name, fn) for area, name, fn in CHECKS]


def report(checks: list[Check]) -> str:
    width = max(len(c.name) for c in checks)
    lines = ["QuantMind Lab healthcheck (Phase 4C)", ""]
    for c in checks:
        lines.append(f"  {c.status:10}  {c.name:{width}}  {c.detail}")
    counts = {s: sum(1 for c in checks if c.status == s) for s in STATUSES}
    lines += ["", "  " + ", ".join(f"{s} {n}" for s, n in counts.items())]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Report what works, what is broken and what has never been tested.")
    parser.add_argument("--json", action="store_true", help="print JSON instead of the table")
    parser.add_argument("--save", type=Path, default=EVAL37 / "healthcheck.json", help="where to save the JSON record")
    args = parser.parse_args(argv)
    checks = run_all()
    payload = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": [asdict(c) for c in checks]}
    args.save.parent.mkdir(parents=True, exist_ok=True)
    args.save.write_text(json.dumps(payload, indent=1, default=str) + "\n")
    print(json.dumps(payload, indent=1, default=str) if args.json else report(checks))
    return 1 if any(c.status == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    raise SystemExit(main())
