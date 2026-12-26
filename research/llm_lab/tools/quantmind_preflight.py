#!/usr/bin/env python3
"""QuantMind Phase 3.5 diagnostic. Run from the trusted repository root.

    .venv-research/bin/python -B ~/Downloads/quantmind_preflight.py --trace

Default: review public benchmark prompts, the existing report, tokenizer budget,
checkpoint inventory, and the rule engine on one filing example. --trace also
uses the locally trained nano_gpt:best to observe the first forward pass.
--log FILE instead checks a saved terminal transcript with the standard library.

No training, code changes, production calls, or benchmark key requests.
Exit 0 = diagnostics complete with no observed blocker (not certification).
Exit 1 = incomplete diagnostic. Exit 2 = a specific blocker was found.
"""
import argparse
import json
import os
from datetime import date
from decimal import Decimal
from pathlib import Path
import re
import sys

ART = Path("research/llm_lab/artifacts")
REPORT = ART / "eval/bench/report.json"
TOKENIZER = ART / "datasets/pretrain/v1/tokenizers/bpe4096.json"
STATUS = {0: "Completed. Review any untested items.", 1: "Incomplete. See above.",
          2: "Blocker found. Keep the raw score and diagnose before training."}


def strict_fields(output):
    """Optional narrow format guard. Check financial correctness separately."""
    fields = {}
    aliases = {"scale": "unit", "program": "calculation"}
    for line in output.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*(answer|unit|scale|evidence|calculation|program)\s*:\s*(.+?)\s*", line, re.I)
        if not match or not match[2].strip():
            raise ValueError("unrecognized or empty field")
        name = aliases.get(match[1].lower(), match[1].lower())
        if name in fields:
            raise ValueError("duplicate " + name)
        if re.search(r"(?i)(answer|unit|scale|evidence|calculation|program)\s*:", match[2]):
            raise ValueError("two fields on a single line")
        fields[name] = match[2].strip()
    if "answer" not in fields:
        raise ValueError("missing answer")
    return fields


def budgeted_prompt(tokenizer, prompt, capacity, new_tokens):
    """Return the entire encoded input or reject the example before decoding.
    Include any special tokens or prefix in the supplied input and capacity.
    """
    if not isinstance(capacity, int) or not isinstance(new_tokens, int) or new_tokens <= 0:
        raise ValueError("Invalid context or reply allowance")
    ids = tokenizer.encode(prompt)
    if len(ids) + new_tokens > capacity:
        raise ValueError(f"context_overflow: {len(ids)} input + {new_tokens} reserved > {capacity}")
    return ids


def filing_answer(rows, cutoff):
    """One issuer, annual USD 10-K revenue rows. Uses filing dates, not intraday times."""
    day = date.fromisoformat(cutoff)
    eligible = []
    for row in rows:
        if (row["form"], row["concept"], row["unit"]) != ("10-K", "revenue", "USD"):
            continue
        filed = date.fromisoformat(row["filed"])
        end = date.fromisoformat(row["period_end"])
        if filed <= day and end <= filed:
            eligible.append(((end, filed), Decimal(str(row["value"])), row["id"]))
    if not eligible:
        return "Answer: cannot be determined"
    latest = max(key for key, _, _ in eligible)
    winners = [(value, eid) for key, value, eid in eligible if key == latest]
    evidence = ", ".join(sorted({eid for _, eid in winners}))
    if len({value for value, _ in winners}) != 1:
        return f"Answer: conflict\nEvidence: {evidence}"
    millions = winners[0][0] / Decimal(1_000_000)
    return f"Answer: {millions:,.0f}\nUnit: USD millions\nEvidence: {evidence}"


def financial_check(rows, rule_output=None):
    """Independent regression checks on the public QMB-023 example only."""
    cases = [("2018-01-01", "cannot be determined", None),
             ("2020-02-03", "64,661", "r2"), ("2020-02-14", "67,161", "r3")]
    for cutoff, amount, eid in cases:
        text = filing_answer(rows, cutoff)
        fields = strict_fields(text)
        if (fields.get("answer"), fields.get("evidence")) != (amount, eid):
            raise ValueError(f"Unexpected filing result on {cutoff}. Check data and schema.")
        if text != filing_answer(list(reversed(rows)), cutoff):
            raise ValueError("Row order changed the result")
        print("  As of", cutoff, " | ".join(text.splitlines()))
    if rule_output is not None:
        theirs = strict_fields(rule_output)
        ours = strict_fields(filing_answer(rows, "2020-02-03"))
        if theirs != ours:
            raise ValueError("The rules result differs. Inspect formatting and submitted values.")
        print("  Local rules agree on the original February 3 scenario.")


def transcript(path):
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    # Never execute any transcript text or print raw shell commands.
    captured = re.findall(r"bench> why nano_gpt:best (\d+)\n.*?\n    output   (.*?)\n    because  (\w+)", text, re.S)
    if not captured:
        raise ValueError("No printed nano_gpt:best examples found")
    # Since Phase 3.6 a prompt that does not fit is blocked before generation (reason context_overflow):
    # such a question has no response, so it is counted apart and never compared as an identical one.
    blocked = {cid for cid, _, code in captured if code == "context_overflow"}
    generated = [(cid, response) for cid, response, code in captured if code != "context_overflow"]
    cases = {cid for cid, _ in generated}
    distinct = len({response for _, response in generated})
    print(f"Transcript only. {len(cases | blocked)} displayed questions: {len(blocked)} blocked before generation, "
          f"{distinct} distinct output(s) among the {len(cases)} generated.")
    compared = re.findall(r"^  QMB-(\d+)\s+\S+\s+pass\s+fail 0\.00\s*$", text, re.M)
    print("Scenarios showing rules pass and GPT fail with 0.00:", len(set(compared)))
    table = re.search(r"quantmind-bench [^\n]+ \| QMB-023\n(.*?)How to answer", text, re.S)
    if not table:
        raise ValueError("QMB-023 table not present")
    entries = re.findall(r"^\s*(r\d+)\s+revenue\s+\S+\s+(\S+)\s+([\d,]+)\s+USD\s+10-K\s+(\S+)", table[1], re.M)
    rows = [dict(id=i, concept="revenue", form="10-K", unit="USD", period_end=end,
                 filed=day, value=value.replace(",", "")) for i, end, value, day in entries]
    financial_check(rows)
    if "Evidence: r2key" in text:
        print("  Mixed input detected. The citation was typed as r2key.")
    print("Model input IDs cannot be observed in this transcript.")
    if len(cases) > 1 and distinct == 1:
        print("BLOCKED  Identical responses on different displayed questions.")
        return 2
    if blocked and not cases:
        print("NOT RUN  Every displayed question was blocked before generation (context_overflow): no response to compare.")
        return 1
    return 0


def trace(solvers, scenarios, paths):
    """Capture the first batch of integer token IDs without changing the forward pass."""
    if "nano_gpt:best" not in paths:
        raise ValueError("nano_gpt:best is unavailable in the benchmark registry")
    import torch
    weights, tokenizer = paths["nano_gpt:best"]
    solver = solvers.model_solver("nano_gpt:best", weights, tokenizer, new_chars=1)
    captured = []

    def observe(module, inputs):
        if captured or not inputs:
            return
        x = inputs[0]
        if (torch.is_tensor(x) and x.ndim == 2 and x.shape[0] == 1 and x.shape[1] > 0
                and x.dtype in (torch.int32, torch.int64)):
            captured.append(tuple(x[0].detach().cpu().tolist()))

    samples = []
    hook = torch.nn.modules.module.register_module_forward_pre_hook(observe)
    try:
        with torch.inference_mode():
            for item in scenarios:
                captured.clear()
                solver.solve(item)
                if not captured:
                    raise ValueError("Could not capture the first integer input. Check model adapter.")
                samples.append(captured[0])
    finally:
        hook.remove()
    lengths = sorted({len(x) for x in samples})
    print(f"First integer input, nano_gpt:best. {len(set(samples))}/{len(samples)} distinct. Lengths {lengths}")
    if len(set(samples)) < len(samples):
        print("BLOCKED  Different scenarios share an identical first input. Inspect truncation.")
        return 2
    print("Distinct inputs alone do not prove the evidence and question survived.")
    return 0


def local(do_trace):
    if not Path("research/llm_lab/bench").is_dir():
        raise ValueError("Run from the whatsapp-market-bot project root.")
    sys.path.insert(0, str(Path.cwd()))
    sys.dont_write_bytecode = True
    if do_trace:
        os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
    from research.llm_lab.bench import schema, solvers
    from research.llm_lab.bench.verify import parse_output
    scenarios, _ = schema.load_suite()
    scenarios = list(scenarios)
    by_id = {s.id: s for s in scenarios}
    if len(by_id) != len(scenarios) or "QMB-023" not in by_id:
        raise ValueError("Unexpected scenario set")
    prompts = [schema.render_prompt(s) for s in scenarios]
    tails = {p[-64:] for p in prompts}
    print(f"Public prompts: {len(prompts)}. Distinct full texts: {len(set(prompts))}. Distinct final 64 characters: {len(tails)}.")
    status = 0
    if len(tails) == 1 and len(set(prompts)) > 1:
        print("LIMIT  The last 64 characters alone cannot distinguish these questions.")
        if not do_trace:
            status = 2
    if TOKENIZER.is_file():
        from research.llm_lab.tokenizer.bpe import BPETokenizer
        tok = BPETokenizer.load(TOKENIZER)
        sizes = [len(tok.encode(p + "\n\nAnswer: ")) for p in prompts]
        print(f"BPE prompt budget, including answer prefix: {min(sizes)} to {max(sizes)} tokens.")
        for capacity in [256, 512, 1024, 1536, 2048]:
            fit = sum(n + 128 <= capacity for n in sizes)
            print(f"  {capacity} tokens would fit {fit}/{len(sizes)} prompts with an illustrative 128-token reply allowance.")
    else:
        print("UNTESTED  BPE tokenizer missing at its Phase 3 path.")
    paths = solvers.checkpoint_paths()
    print("Registered checkpoints:", ", ".join(sorted(paths)) or "none")
    registered = {Path(p[0]).resolve() for p in paths.values()}
    candidates = sorted(p for p in ART.rglob("*") if p.suffix.lower() in {".pt", ".pth", ".bin", ".ckpt", ".safetensors"}
                        and p.is_file() and p.resolve() not in registered)
    print(f"Other potential model or data files: {len(candidates)}. File names alone do not establish compatibility.")
    for p in candidates[:15]:
        print(" ", p)
    print("Scaling-study .npz files are not assumed to be deployable weights.")
    if REPORT.is_file():
        saved = json.loads(REPORT.read_text(encoding="utf-8"))
        print("Saved results only, may be stale:", saved.get("written", "timestamp unknown"))
        for r in saved["summaries"]:
            if r["kind"] == "model" and r["mode"] == "answer":
                print(f"  {r['solver']} {r['passed']}/{r['n']} passed, {r.get('distinct_outputs','unknown')} distinct output(s)")
    else:
        print("UNTESTED  No saved report found.")
    target = by_id["QMB-023"]
    rows = next(t["rows"] for t in target.tables if t["name"] == "facts")
    print("Independent filing check, QMB-023. Other dates are controlled variations.")
    financial_check(rows, solvers.solve_rules(target))
    probe = "Answer: 67,161\nAnswer: 64,661\nUnit: USD millions\nEvidence: r2"
    try:
        parsed = parse_output(probe)
    except ValueError:
        print("Local parser rejected the duplicate-field probe.")
    else:
        if parsed.get("answer") == "64,661":
            print("REVIEW  Local parser selected the final answer from two conflicting fields. Parser check only.")
    try:
        strict_fields(probe)
    except ValueError as exc:
        print("Independent strict guard rejected this probe:", exc)
    else:
        raise ValueError("Strict duplicate guard failed")
    if do_trace:
        status = max(status, trace(solvers, scenarios, paths))
    else:
        print("UNTESTED  First model input. Use --trace with your own trusted local checkpoint.")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--trace", action="store_true", help="observe locally trained nano_gpt:best in the live lab process")
    options.add_argument("--log", type=Path, help="inspect a saved terminal transcript only")
    args = parser.parse_args()
    try:
        result = transcript(args.log) if args.log else local(args.trace)
    except Exception as exc:
        print("CHECK", type(exc).__name__, str(exc)[:280])
        result = 1
    print(STATUS[result])
    sys.exit(result)
