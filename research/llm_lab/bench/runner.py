"""
Run solvers over the scenarios, count, compare and report.

THE TWO PHASES OF A RUN. `run` first collects every output with the vault
sealed, then opens the vault and scores:

    with vault.sealed():                     # phase 1: no key can be read
        outputs = {s.id: solver.solve(s)}
    verdicts = {verify(output, s, vault.get(s.id, "score"))}     # phase 2

A solver therefore finishes ALL its answers before the first key is read, and
`vault.reads("score")` equals the number of scenarios afterwards.

HOW SURE IS A PASS RATE? 28 scenarios are a small sample. If a solver passes
k of n, the Wilson interval gives the range of true pass rates that such a
result is compatible with (z = 1.96 for 95%):

    centre = (k/n + z^2/2n) / (1 + z^2/n)
    half   = z * sqrt( k/n * (1 - k/n) / n + z^2 / 4n^2 ) / (1 + z^2/n)

    14 of 28  ->  0.33 to 0.67        a "50%" that could be 33% or 67%
     0 of 28  ->  0.00 to 0.12        zero passes do not prove zero ability
    28 of 28  ->  0.88 to 1.00

The plain formula k/n +- 1.96 * sqrt(p(1-p)/n) gives 0 +- 0 for 0 of 28, which
is why it is not used here.

IS A BETTER THAN B? Both solvers answer the same scenarios, so the comparison
is paired. Scenarios that both pass or both fail say nothing about the
difference. Only the discordant ones count: b where A passes and B fails, c
the reverse. If the two were equally good, each discordant scenario would be
a fair coin, so the exact McNemar test asks how surprising a split of b
against c is for b + c coin flips:

    p = min(1, 2 * sum_{i=0}^{min(b,c)} C(b+c, i) / 2^(b+c))

    b = 6, c = 1  ->  p = 0.125     not enough to call it
    b = 9, c = 0  ->  p = 0.004

MULTIPLE CHOICE (`run_choice`). A model that cannot yet write an answer in
the agreed format can still be measured: show it the reference answer among
the key's named wrong answers and ask which text it finds most probable. The
solver sees the options without labels, in a fixed pseudo-random order, and
returns one score per option. Chance is the mean of 1 / (number of options).
Scores that tie share the credit, so a model that rates every option the
same earns exactly chance. A refusal is among the options of every question,
right or wrong, so the list of options does not give the kind of answer away.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from research.llm_lab.bench import schema
from research.llm_lab.bench.context import ContextOverflow
from research.llm_lab.bench.schema import Key, Scenario, Vault
from research.llm_lab.bench.solvers import Solver
from research.llm_lab.bench.units import format_value
from research.llm_lab.bench.verify import ABSTAIN, CODES, CONFLICT, STRICT_VERSION, Reason, Verdict, verify, verify_strict, write_answer

REPORTS = Path(__file__).resolve().parent.parent / "artifacts" / "eval" / "bench"


@dataclass
class Run:
    solver: str
    kind: str
    about: str
    outputs: dict[str, str]
    verdicts: dict[str, Verdict]
    seconds: float
    mode: str = "answer"                       # answer | choice
    choices: dict[str, dict] = field(default_factory=dict)
    policy: str | None = None                  # models: strict | truncate
    blocked: dict[str, str] = field(default_factory=dict)       # scenario -> why it was never attempted (context_overflow)
    contexts: dict[str, dict] = field(default_factory=dict)     # scenario -> context audit (models)
    strict: dict[str, Verdict] = field(default_factory=dict)    # verdicts of the strict verifier 0.2 (`verdicts` are 0.1)

    def passed(self) -> int:
        """Passes under verifier 0.1, the historical number."""
        return sum(v.passed for v in self.verdicts.values())

    def strict_passed(self) -> int:
        return sum(v.passed for v in self.strict.values())


def blocked_verdict(scenario: Scenario, why: str) -> Verdict:
    """A scenario the model never attempted: no check applies, nothing passes, and the reason says why."""
    return Verdict(scenario.id, False, 0.0, {"format": None, "answer": None, "evidence": None, "calculation": None},
                   [Reason("context_overflow", why)], {"blocked": True})


def run(solver: Solver, scenarios: list[Scenario], vault: Vault) -> Run:
    """
    Every output with the vault sealed, then the verdicts. A model whose
    prompt does not fit (strict policy) is never called for that scenario:
    it is counted as blocked over the same denominator, not as a failure.
    """
    started = time.perf_counter()
    outputs: dict[str, str] = {}
    blocked: dict[str, str] = {}
    contexts: dict[str, dict] = {}
    with vault.sealed():
        for s in scenarios:
            if solver.inspect is not None:
                contexts[s.id] = solver.inspect(s).to_dict()
            try:
                outputs[s.id] = solver.solve(s)
            except ContextOverflow as error:
                outputs[s.id], blocked[s.id] = "", str(error)
    seconds = time.perf_counter() - started
    keys = {s.id: vault.get(s.id, "score") for s in scenarios if s.id not in blocked}
    verdicts = {s.id: blocked_verdict(s, blocked[s.id]) if s.id in blocked else verify(outputs[s.id], s, keys[s.id]) for s in scenarios}
    strict = {s.id: blocked_verdict(s, blocked[s.id]) if s.id in blocked else verify_strict(outputs[s.id], s, keys[s.id]) for s in scenarios}
    return Run(solver.name, solver.kind, solver.about, outputs, verdicts, seconds, policy=solver.policy, blocked=blocked, contexts=contexts,
               strict=strict)


def run_oracle(scenarios: list[Scenario], vault: Vault) -> Run:
    """The key's own reference outputs, scored like any other. Anything under 100% is a fault in a key or in the verifier."""
    outputs = {s.id: vault.get(s.id, "oracle").reference_output for s in scenarios}
    keys = {s.id: vault.get(s.id, "score") for s in scenarios}
    verdicts = {s.id: verify(outputs[s.id], s, keys[s.id]) for s in scenarios}
    strict = {s.id: verify_strict(outputs[s.id], s, keys[s.id]) for s in scenarios}
    return Run("reference", "oracle", "the reference output stored in each key", outputs, verdicts, 0.0, strict=strict)


# ------------------------------------------------------------ multiple choice
def options_for(scenario: Scenario, key: Key, most: int = 4) -> tuple[list[str], int]:
    """
    (option texts in a fixed pseudo-random order, index of the right one).

    Wrong options are the key's named wrong answers. "cannot be determined" is
    an option in EVERY question: if it appeared only where it is right, it
    would be the one option made of words among numbers, and a solver could
    pick it without reading anything.
    """
    kind = key.answer["kind"]
    right = ABSTAIN if kind == "abstain" else CONFLICT if kind == "conflict" else write_answer(scenario, key.answer["value"])
    wrong: list[str] = []
    for d in key.distractors:
        value = d["value"]
        if isinstance(value, (int, float)) and scenario.answer["type"] == "number":
            text = format_value(value, scenario.answer["unit"], scenario.answer["decimals"])
        elif kind == "set":
            text = write_answer(scenario, sorted(set(key.answer["value"]) | {value}))
        else:
            text = str(value)
        if text != right and text not in wrong:
            wrong.append(text)
    wrong = [text for text in wrong if text != ABSTAIN]
    options = [right] + wrong[:most - 1] if right == ABSTAIN else [right] + wrong[:most - 2] + [ABSTAIN]
    options.sort(key=lambda text: hashlib.sha256(f"{scenario.id}:{text}".encode()).hexdigest())
    return options, options.index(right)


def run_choice(solver: Solver, scenarios: list[Scenario], vault: Vault) -> Run:
    if solver.choose is None:
        raise ValueError(f"{solver.name} has no way to rate options")
    prepared = {s.id: options_for(s, vault.get(s.id, "options")) for s in scenarios}
    started = time.perf_counter()
    scores: dict[str, list[float]] = {}
    blocked: dict[str, str] = {}
    with vault.sealed():
        for s in scenarios:
            try:
                scores[s.id] = solver.choose(s, prepared[s.id][0])
            except ContextOverflow as error:
                blocked[s.id] = str(error)
    seconds = time.perf_counter() - started
    choices = {}
    for s in scenarios:
        options, right = prepared[s.id]
        if s.id in blocked:
            choices[s.id] = {"options": len(options), "picked": None, "right": right, "credit": 0.0, "chance": 1.0 / len(options),
                             "blocked": blocked[s.id]}
            continue
        best = max(scores[s.id])
        top = [i for i, x in enumerate(scores[s.id]) if abs(x - best) <= 1e-9]
        choices[s.id] = {"options": len(options), "picked": top[0], "right": right,
                         "credit": (1.0 / len(top)) if right in top else 0.0, "chance": 1.0 / len(options)}
    return Run(solver.name, solver.kind, solver.about, {}, {}, seconds, "choice", choices, policy=solver.policy, blocked=blocked)


# ------------------------------------------------------------------ numbers
def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% Wilson interval for a rate of k successes in n trials."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided p-value for b scenarios only A passed against c only B passed."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2.0 ** n)


def against_chance(low: float, high: float, chance: float) -> str:
    """What a multiple-choice rate says, given its interval and the rate of blind guessing."""
    if low > chance:
        return "above guessing"
    if high < chance:
        return "below guessing: a fixed preference among the options, not knowledge"
    return "compatible with guessing"


def summarize(result: Run, scenarios: list[Scenario]) -> dict:
    n = len(scenarios)
    blocked = len(result.blocked)
    if result.mode == "choice":
        credit = sum(c["credit"] for c in result.choices.values())
        low, high = wilson(credit, n)
        chance = sum(c["chance"] for c in result.choices.values()) / n
        if blocked == n:
            reading = "not measured: every prompt was blocked (context_overflow)"
        else:
            tried = [c for c in result.choices.values() if "blocked" not in c]
            t_low, t_high = wilson(sum(c["credit"] for c in tried), len(tried))
            reading = against_chance(t_low, t_high, sum(c["chance"] for c in tried) / len(tried))
            reading += f" ({blocked} blocked)" if blocked else ""
        return {"solver": result.solver, "kind": result.kind, "mode": "choice", "n": n, "correct": round(credit, 2), "rate": credit / n,
                "interval": [low, high], "chance": chance, "reading": reading, "seconds": round(result.seconds, 2),
                "policy": result.policy, "blocked": blocked, "attempted": n - blocked}
    passed = result.passed()
    low, high = wilson(passed, n)
    by_category: dict[str, list[int]] = {}
    for s in scenarios:
        cell = by_category.setdefault(s.category, [0, 0])
        cell[0] += result.verdicts[s.id].passed
        cell[1] += 1
    codes = Counter(code for v in result.verdicts.values() for code in v.codes())
    checks = {name: [sum(1 for v in result.verdicts.values() if v.checks[name] == 1.0), sum(1 for v in result.verdicts.values() if v.checks[name] is not None)]
              for name in ("format", "answer", "evidence", "calculation")}
    attempted = [sid for sid in result.outputs if sid not in result.blocked]
    seen = result.contexts
    strict_passed = result.strict_passed()
    s_low, s_high = wilson(strict_passed, n)
    strict_by_category: dict[str, list[int]] = {}
    for sc in scenarios:
        cell = strict_by_category.setdefault(sc.category, [0, 0])
        cell[0] += bool(result.strict) and result.strict[sc.id].passed
        cell[1] += 1
    strict_checks = {name: [sum(1 for v in result.strict.values() if v.checks.get(name) == 1.0),
                            sum(1 for v in result.strict.values() if v.checks.get(name) is not None)]
                     for name in ("syntax", "answer", "citation", "evidence", "calculation", "format")}
    return {"strict_version": STRICT_VERSION, "strict_passed": strict_passed, "strict_rate": strict_passed / n, "strict_interval": [s_low, s_high],
            "strict_checks": strict_checks, "strict_by_category": strict_by_category, "strict_codes": dict(Counter(c for v in result.strict.values() for c in v.codes()).most_common()),
            "solver": result.solver, "kind": result.kind, "mode": "answer", "n": n, "passed": passed, "rate": passed / n, "interval": [low, high],
            "mean_score": sum(v.score for v in result.verdicts.values()) / n, "by_category": by_category, "checks": checks,
            "codes": dict(codes.most_common()), "distinct_outputs": len({result.outputs[sid] for sid in attempted}), "seconds": round(result.seconds, 2),
            "policy": result.policy, "attempted": len(attempted), "blocked": blocked, "failed": len(attempted) - passed,
            "distinct_inputs": len({c["input_sha"] for c in seen.values() if c["input_sha"]}) if seen else None,
            "question_visible": sum(c["question_visible"] for c in seen.values()) if seen else None,
            "evidence_visible": sum(c["evidence_visible"] for c in seen.values()) if seen else None}


def compare(a: Run, b: Run, scenarios: list[Scenario]) -> dict:
    """Paired comparison of two runs on the same scenarios (strict verdicts; 0.1 where a run has none)."""
    win = ((lambda r, sid: r.choices[sid]["credit"] >= 0.999) if a.mode == "choice"
           else (lambda r, sid: (r.strict or r.verdicts)[sid].passed))
    both = [s.id for s in scenarios if win(a, s.id) and win(b, s.id)]
    only_a = [s.id for s in scenarios if win(a, s.id) and not win(b, s.id)]
    only_b = [s.id for s in scenarios if win(b, s.id) and not win(a, s.id)]
    neither = [s.id for s in scenarios if not win(a, s.id) and not win(b, s.id)]
    return {"a": a.solver, "b": b.solver, "both": both, "only_a": only_a, "only_b": only_b, "neither": neither,
            "p_value": mcnemar(len(only_a), len(only_b))}


# ------------------------------------------------------------------- report
def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def report_markdown(runs: list[Run], scenarios: list[Scenario], vault: Vault, mutation_table: dict | None = None,
                    choice_runs: list[Run] | None = None, strict_table: dict | None = None) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"# QuantMind Bench {schema.VERSION}: evaluation report", "",
             f"Written {stamp}. {len(scenarios)} scenarios in {len({s.category for s in scenarios})} categories: "
             f"{sum(s.data == 'real' for s in scenarios)} on real data, {sum(s.data == 'real_with_synthetic_edit' for s in scenarios)} on real data "
             f"with one synthetic edit, {sum(s.data == 'synthetic' for s in scenarios)} synthetic.", "",
             "A scenario is passed only when every check that applies to it is met (answer, evidence, calculation, format). "
             "The interval is the 95% Wilson interval for the pass rate.", "",
             "## Results", "",
             f"Every output is judged twice: by the strict verifier {STRICT_VERSION} (the headline since Phase 3.6) and by version 0.1, "
             "kept so that earlier reports can be reproduced. A strict pass needs one value per field, nothing but fields, and every "
             "cited id real; see EVALUATION_INTEGRITY.md.", "",
             "| Solver | Kind | Policy | Passed, strict | 95% interval | Passed, 0.1 | Blocked | Mean score (0.1) | Syntax ok | Answer right | "
             "Evidence right | Question seen | Different inputs | Different outputs |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summaries = [summarize(r, scenarios) for r in runs]
    dash = lambda x, suffix="": "-" if x is None else f"{x}{suffix}"
    for s in summaries:
        answer, evidence, syntax = s["strict_checks"]["answer"], s["strict_checks"]["evidence"], s["strict_checks"]["syntax"]
        lines.append(f"| {s['solver']} | {s['kind']} | {dash(s['policy'])} | {s['strict_passed']} of {s['n']} | "
                     f"{_pct(s['strict_interval'][0])} to {_pct(s['strict_interval'][1])} | {s['passed']} of {s['n']} | {s['blocked']} | "
                     f"{s['mean_score']:.3f} | {syntax[0]} of {syntax[1]} | {answer[0]} of {answer[1]} | {evidence[0]} of {evidence[1]} | "
                     f"{dash(s['question_visible'], ' of ' + str(s['n']))} | {dash(s['distinct_inputs'])} | {s['distinct_outputs']} |")
    lines += ["", "Kinds: an **oracle** replays the stored reference outputs (it tests the verifier); a **checker** recomputes every answer from the "
              "public rows (it tests the keys); a **baseline** needs no understanding (it is the floor); a **model** is a saved checkpoint of this lab. "
              "**Policy** (models): *strict* gives the model the whole prompt or nothing, and a scenario whose prompt and answer allowance do not "
              "fit the window is **blocked** before generation (`context_overflow`): it counts against the pass rate, over the same 28, but it is not "
              "an attempt. *truncate* is the historical Phase 3.5 behaviour (the last window of the prompt, the rest cut), kept so old results can "
              "be reproduced. **Question seen** counts the scenarios whose whole question was inside what the model was given. **Different inputs** "
              "and **Different outputs** count the distinct input tensors and texts over the scenarios: 1 means the model was given, or wrote, the "
              "same thing whatever it was asked.", ""]
    if choice_runs:
        lines += ["## Multiple choice (models only)", "",
                  "The reference answer among the key's named wrong answers and a refusal; the model rates each text, ties share the credit. "
                  "A model that reads only the end of the prompt cannot see the question, so its picks show which kind of text it prefers, "
                  "nothing more.", "",
                  "| Model | Correct | Rate | 95% interval | Guessing | Reading |", "|---|---|---|---|---|---|"]
        for r in choice_runs:
            s = summarize(r, scenarios)
            lines.append(f"| {s['solver']} | {s['correct']} of {s['n']} | {_pct(s['rate'])} | {_pct(s['interval'][0])} to {_pct(s['interval'][1])} | "
                         f"{_pct(s['chance'])} | {s['reading']} |")
        lines.append("")
    lines += ["## By category (scenarios passed, strict)", "", "| Category | " + " | ".join(r.solver for r in runs) + " |", "|---|" + "---|" * len(runs)]
    for category in schema.CATEGORIES:
        cells = [f"{s['strict_by_category'][category][0]} of {s['strict_by_category'][category][1]}" for s in summaries
                 if category in s["strict_by_category"]]
        if cells:
            lines.append(f"| {category} | " + " | ".join(cells) + " |")
    lines += ["", "## Every scenario", "", "| Scenario | Category | Data | " + " | ".join(r.solver for r in runs) + " |", "|---|---|---|" + "---|" * len(runs)]
    for s in scenarios:
        cells = []
        for r in runs:
            v = (r.strict or r.verdicts)[s.id]
            cells.append("pass" if v.passed else "blocked" if v.parsed.get("blocked") else "fail: " + ", ".join(dict.fromkeys(v.codes())))
        lines.append(f"| {s.id} | {s.category} | {s.data.replace('_', ' ')} | " + " | ".join(cells) + " |")
    lines += ["", "## Why answers failed (strict)", "", "| Reason | Meaning | " + " | ".join(r.solver for r in runs) + " |", "|---|---|" + "---|" * len(runs)]
    # Most frequent first; ties by name, so the report is the same in every process (set order follows the string hash seed).
    seen = sorted({code for s in summaries for code in s["strict_codes"]}, key=lambda c: (-sum(s["strict_codes"].get(c, 0) for s in summaries), c))
    for code in seen:
        lines.append(f"| {code} | {CODES[code]} | " + " | ".join(str(s["strict_codes"].get(code, 0)) for s in summaries) + " |")
    if mutation_table:
        lines += ["", "## Does the verifier catch wrong answers?", "",
                  "Each row is one kind of deliberate damage applied to the reference outputs of every scenario it fits (verifier 0.1).", "",
                  "| Damage | Should | Cases | Handled correctly | With the expected reason |", "|---|---|---|---|---|"]
        for name, row in mutation_table["rows"].items():
            lines.append(f"| {name} | {row['expect']} | {row['cases']} | {row['correct']} | {row['coded'] if row['expect'] == 'fail' else '-'} |")
        lines += ["", f"Total: {mutation_table['correct']} of {mutation_table['cases']} handled correctly."]
    if strict_table:
        lines += ["", f"## The strict verifier {STRICT_VERSION} against the same damage and against attacks on the grader", "",
                  "Every damage above must still fail and every rewrite still pass, except prose around the fields, which strict mode "
                  "refuses. The attacks below must fail; **0.1 passed** counts how many of them version 0.1 accepted.", "",
                  "| Case | Should | Cases | Handled correctly | With the expected reason | 0.1 passed |", "|---|---|---|---|---|---|"]
        for name, row in strict_table["rows"].items():
            lines.append(f"| {name} | {row['expect']} | {row['cases']} | {row['correct']} | {row['coded'] if row['expect'] == 'fail' else '-'} | "
                         f"{row['v0_1_passed']} |")
        lines += ["", f"Total: {strict_table['correct']} of {strict_table['cases']} handled correctly."]
    lines += ["", "## Key isolation", "",
              f"Keys read while a solver was running: 0 (the vault raises on any such read). Keys read afterwards for scoring: {vault.reads('score')}. "
              f"Keys read to build the oracle's outputs: {vault.reads('oracle')}. Keys read to build multiple-choice options: {vault.reads('options')}.", "",
              "## What these numbers do not show", "",
              "- 28 scenarios are a small sample: see the intervals.",
              "- A checker that passes everything proves the keys are consistent, not that anything can reason.",
              "- A model that passes nothing has shown no financial ability on this benchmark. The saved checkpoints have a window of 64 "
              "characters (the bigram model: one) and the prompts are 1,100 to 2,100 characters long: under the strict policy every scenario is "
              "blocked; under the historical policy they read the last 64 characters, which are the same answer-format lines in every scenario.",
              "- The scenarios use companies of the dev bucket only and are public, so results on them are development results, not a held-out test.", ""]
    return "\n".join(lines)


def save_report(runs: list[Run], scenarios: list[Scenario], vault: Vault, mutation_table: dict | None = None,
                choice_runs: list[Run] | None = None, directory: str | Path = REPORTS, strict_table: dict | None = None) -> tuple[Path, Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    text = report_markdown(runs, scenarios, vault, mutation_table, choice_runs, strict_table)
    payload = {"suite": schema.SUITE, "version": schema.VERSION, "written": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "summaries": [summarize(r, scenarios) for r in runs] + [summarize(r, scenarios) for r in choice_runs or []],
               "runs": [{"solver": r.solver, "kind": r.kind, "policy": r.policy, "outputs": r.outputs, "blocked": r.blocked, "contexts": r.contexts,
                         "verdicts": {k: v.to_dict() for k, v in r.verdicts.items()},
                         "strict_verdicts": {k: v.to_dict() for k, v in r.strict.items()}} for r in runs],
               "choice": [{"solver": r.solver, "policy": r.policy, "choices": r.choices} for r in choice_runs or []], "mutations": mutation_table,
               "strict_version": STRICT_VERSION, "strict_mutations": strict_table}
    md, js = directory / "report.md", directory / "report.json"
    md.write_text(text, encoding="utf-8")
    js.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return md, js
