"""
QuantMind Bench in a terminal.

    .venv-research/bin/python -m research.llm_lab.bench               # interactive
    .venv-research/bin/python -m research.llm_lab.bench list          # one command, then exit
    .venv-research/bin/python -m research.llm_lab.bench open QMB-023
    .venv-research/bin/python -m research.llm_lab.bench run rules
    .venv-research/bin/python -m research.llm_lab.bench report

Eight things can be done, by number or by name:

    1  list [category]     choose a scenario: list them, then `open QMB-023` (or `open 23`)
    2  show                the open scenario: its question and its input data
    3  key                 the expected answer, the rows it needs, the named wrong answers
    4  run NAME [ID]       run a solver or a saved model on every scenario, or on one
    5  compare A B         two solvers or two checkpoints, scenario by scenario
    6  scores [NAME]       every scenario's score for a run
    7  why [NAME] [ID]     why an answer failed: what was read, which check, which reason
    8  report              run everything and write the full report (Markdown and JSON)

and four more:

    try                    type your own answer to the open scenario and have it scored
    choice NAME [NAME]     multiple choice for models: the right answer among the named wrong ones
    check                  the verifier's own test: hundreds of deliberately damaged or rewritten answers
    context NAME [ID]      what a model can see of a prompt: window, tokens, what is cut, the decoded input

MODELS AND THEIR CONTEXT (bench/context.py). A checkpoint runs under the strict
policy: a prompt that does not fit its window with room for the answer is
blocked before generation and shown as BLOCKED (context_overflow). The
historical Phase 3.5 behaviour, which cut the prompt to its last window, is
offered as `NAME@truncate` so its results can be reproduced.

WHO SEES WHAT. `show` prints, between two rules, exactly the text a solver is
given; the category, the title and the note around it are for the reader
only. `key` reads the other file, on request, and the read is logged as
"inspect". `run` never
passes a key to a solver: the vault is sealed while a solver works, and
`report` prints the count of reads.

Reading and writing go through two parameters (`read`, `write`), as in
demos/playground.py, so a test can drive the whole session without a
terminal.
"""

from __future__ import annotations

import sys
from typing import Callable

from research.llm_lab.bench import context, mutations, runner, schema, solvers
from research.llm_lab.bench.schema import Scenario, Vault
from research.llm_lab.bench.units import UNITS, format_value
from research.llm_lab.bench.verify import CODES, STRICT_VERSION, Verdict, verify, verify_strict

MENU = """\
  1  list [category]     choose a scenario, then: open QMB-023
  2  show                its question and input data (what a solver is given)
  3  key                 the expected answer and why
  4  run NAME [ID]       run a solver or a saved model (solvers lists them)
  5  compare A B         two solvers or two checkpoints side by side
  6  scores [NAME]       every scenario's score for a run
  7  why [NAME] [ID]     why an answer failed
  8  report              run everything and write the full report
     try                 answer the open scenario yourself
     choice NAME [NAME]  multiple choice for models
     check               test the verifier with damaged answers
     context NAME [ID]   what a model can see of a prompt
     help, quit"""
NUMBERS = {"1": "list", "2": "show", "3": "key", "4": "run", "5": "compare", "6": "scores", "7": "why", "8": "report"}


class Desk:
    def __init__(self, scenarios: list[Scenario], vault: Vault, factories: dict[str, Callable[[], solvers.Solver]],
                 read: Callable[[str], str] = input, write: Callable[[str], None] = print, reports=runner.REPORTS) -> None:
        self.scenarios, self.vault, self.factories = scenarios, vault, factories
        self.read, self.write, self.reports = read, write, reports
        self.by_id = {s.id: s for s in scenarios}
        self.current: Scenario | None = None
        self.loaded: dict[str, solvers.Solver] = {}
        self.runs: dict[str, runner.Run] = {}
        self.choice_runs: dict[str, runner.Run] = {}
        self.table: dict | None = None
        self.strict_table: dict | None = None
        self.last: str | None = None

    # ------------------------------------------------------------ helpers
    def find(self, text: str) -> Scenario:
        text = text.strip().upper()
        if text.isdigit():
            text = f"QMB-{int(text):03d}"
        if text not in self.by_id:
            raise ValueError(f"no scenario {text}; `list` shows them")
        return self.by_id[text]

    def need_open(self) -> Scenario:
        if self.current is None:
            raise ValueError("no scenario is open; use: open QMB-001")
        return self.current

    def solver(self, name: str) -> solvers.Solver:
        if name not in self.factories:
            raise ValueError(f"no solver {name!r}; `solvers` lists them")
        if name not in self.loaded:
            self.loaded[name] = self.factories[name]()
        return self.loaded[name]

    def run_all(self, name: str) -> runner.Run:
        if name not in self.runs:
            self.runs[name] = (runner.run_oracle(self.scenarios, self.vault) if name == "reference"
                               else runner.run(self.solver(name), self.scenarios, self.vault))
        self.last = name
        return self.runs[name]

    def models(self) -> list[str]:
        """Checkpoints under the strict policy."""
        return [n for n in self.factories if ":" in n and "@" not in n]

    def historical(self) -> list[str]:
        """Checkpoints under the historical truncating policy (`NAME@truncate`)."""
        return [n for n in self.factories if n.endswith("@truncate")]

    @staticmethod
    def state(verdict: Verdict) -> str:
        """PASS, FAIL, or BLOCKED: a scenario the model was never called on has no answer to fail."""
        return "BLOCKED" if verdict.parsed.get("blocked") else "PASS" if verdict.passed else "FAIL"

    def verdict_lines(self, verdict: Verdict, output: str) -> list[str]:
        mark = lambda x: "-" if x is None else f"{x:g}"
        names = [n for n in ("syntax", "answer", "citation", "evidence", "calculation", "format") if n in verdict.checks]
        blocked = verdict.parsed.get("blocked", False)
        written = "(not generated: the model was not called)" if blocked else output.strip().replace("\n", "\n             ") or "(nothing)"
        lines = [f"  {verdict.scenario_id}  {self.state(verdict)}  " + ("not scored" if blocked else f"score {verdict.score:.3f}"),
                 "    checks   " + "   ".join(f"{name} {mark(verdict.checks[name])}" for name in names),
                 "    output   " + written]
        read = verdict.parsed.get("read", {})
        if "base" in read:
            lines.append(f"    read     {read['value']:,.6g} in {UNITS[read['unit']].words}; cited: {', '.join(verdict.parsed['cited']) or 'nothing'}")
        for n, reason in enumerate(verdict.reasons):
            detail = reason.detail.removeprefix(f"{reason.code}: ")             # a blocked reason's detail repeats its code
            lines.append(f"    {'because' if n == 0 else '       '}  {reason.code}: {detail}")
        return lines

    # ----------------------------------------------------------- commands
    def do_list(self, args: list[str]) -> None:
        chosen = [s for s in self.scenarios if not args or args[0].lower() in s.category]
        if not chosen:
            raise ValueError(f"no category contains {args[0]!r}: " + ", ".join(schema.CATEGORIES))
        self.write(f"  {len(chosen)} of {len(self.scenarios)} scenarios  ({schema.SUITE} {schema.VERSION})")
        for s in chosen:
            flag = ">" if self.current is s else " "
            kind = {"real": "real", "synthetic": "SYNTHETIC", "real_with_synthetic_edit": "real+edit"}[s.data]
            self.write(f" {flag}{s.id}  {s.category:26} {kind:10} {s.title}")
        self.write("  open one with: open QMB-001   (or: open 1)")

    def do_open(self, args: list[str]) -> None:
        if not args:
            raise ValueError("which one? for example: open QMB-023")
        self.current = self.find(args[0])
        self.do_show([])

    def do_show(self, args: list[str]) -> None:
        scenario = self.find(args[0]) if args else self.need_open()
        self.current = scenario
        self.write(f"  [{schema.describe(scenario)}]")
        self.write("  [the lines between the rules are exactly what a solver is given]")
        self.write("-" * 78)
        self.write(schema.render_prompt(scenario))
        self.write("-" * 78)
        if scenario.notes:
            self.write(f"  note: {scenario.notes}")

    def do_key(self, args: list[str]) -> None:
        scenario = self.find(args[0]) if args else self.need_open()
        key = self.vault.get(scenario.id, "inspect")
        spec, answer = scenario.answer, key.answer
        self.write(f"  KEY of {scenario.id} (never shown to a solver)")
        if answer["kind"] == "number":
            self.write(f"    answer      {format_value(answer['value'], spec['unit'], spec['decimals'])} {UNITS[spec['unit']].words}"
                       f"   (exactly: {answer['value']:,.6f} in base units)")
            self.write(f"    tolerance   {format_value(key.tolerance, spec['unit'], spec['decimals'] + 2)} {UNITS[spec['unit']].words} either way")
        else:
            value = {"abstain": "cannot be determined", "conflict": "conflict"}.get(answer["kind"]) or answer["value"]
            self.write(f"    answer      {', '.join(value) if isinstance(value, list) else value}")
        evidence = key.evidence
        self.write(f"    must cite   {', '.join(evidence['required']) or 'nothing'}")
        if evidence["forbidden"]:
            self.write("    must not    " + ", ".join(f"{row} ({code})" for row, code in evidence["forbidden"].items()))
        self.write(f"    reasoning   {key.explanation}")
        for d in key.distractors:
            shown = format_value(d["value"], spec["unit"], spec["decimals"]) if isinstance(d["value"], (int, float)) and spec["type"] == "number" else d["value"]
            self.write(f"    wrong       {shown}  ->  {d['code']}: {d['why']}")
        if key.provenance.get("cross_check"):
            self.write(f"    checked by  {key.provenance['cross_check']}")
        self.write("    full marks  " + key.reference_output.replace("\n", "\n                "))

    def do_solvers(self, args: list[str]) -> None:
        self.write("  reference        oracle     the stored reference outputs (tests the verifier)")
        for name in self.factories:
            if name.endswith("@truncate"):
                self.write(f"  {name:16} model      the same checkpoint, historical policy: the prompt is cut to the last window")
            elif ":" in name:
                self.write(f"  {name:16} model      a saved checkpoint of this lab (strict: a prompt that does not fit is blocked)")
            else:
                s = self.solver(name)
                self.write(f"  {name:16} {s.kind:10} {s.about}")

    def do_run(self, args: list[str]) -> None:
        if not args:
            args = [self.read("  solver name (see `solvers`): ").strip()]
        name = args[0]
        if len(args) > 1 and args[1].lower() != "all":
            scenario = self.find(args[1])
            self.current = scenario
            if name == "reference":
                output = self.vault.get(scenario.id, "oracle").reference_output
            else:
                solver = self.solver(name)
                try:
                    with self.vault.sealed():
                        output = solver.solve(scenario)
                except context.ContextOverflow as error:
                    self.write(f"  {scenario.id}  BLOCKED  {error}")
                    self.write(f"    the model was not called; `context {name}` shows what fits")
                    return
            self.judge(output, scenario)
            return
        result = self.run_all(name)
        s = runner.summarize(result, self.scenarios)
        self.write(f"  {name} ({result.kind}): {result.about}")
        self.write(f"  passed {s['strict_passed']} of {s['n']} under the strict verifier {STRICT_VERSION}  ({100 * s['strict_rate']:.0f}%, 95% interval "
                   f"{100 * s['strict_interval'][0]:.0f}% to {100 * s['strict_interval'][1]:.0f}%);  version 0.1: passed {s['passed']} of {s['n']}"
                   f"   mean score {s['mean_score']:.3f}   {result.seconds:.2f} s")
        if s["policy"]:
            self.write(f"  policy {s['policy']}: attempted {s['attempted']}, blocked {s['blocked']}, failed {s['failed']}, passed {s['passed']} "
                       f"(of {s['n']});  question seen in {s['question_visible']} of {s['n']};  {s['distinct_inputs']} different input(s), "
                       f"{s['distinct_outputs']} different output(s)")
        self.write("  checks met: " + ", ".join(f"{name_} {a} of {b}" for name_, (a, b) in s["checks"].items()))
        if s["strict_codes"]:
            self.write("  reasons: " + ", ".join(f"{code} x{n}" for code, n in list(s["strict_codes"].items())[:8]))
        self.write(f"  details: scores {name}   |   why {name} QMB-001")

    def do_compare(self, args: list[str]) -> None:
        if len(args) < 2:
            args = self.read("  two solver names: ").split()
        if len(args) < 2:
            raise ValueError("compare needs two names, for example: compare nano_gpt:best nano_gpt_small:best")
        a, b = self.run_all(args[0]), self.run_all(args[1])
        self.write(f"  {'scenario':9} {'category':26} {a.solver:>18} {b.solver:>18}")
        for s in self.scenarios:
            cell = lambda r: ("blocked" if r.verdicts[s.id].parsed.get("blocked") else
                              "pass" if r.verdicts[s.id].passed else f"fail {r.verdicts[s.id].score:.2f}")
            self.write(f"  {s.id:9} {s.category:26} {cell(a):>18} {cell(b):>18}")
        c = runner.compare(a, b, self.scenarios)
        self.write(f"  both pass {len(c['both'])}, only {a.solver} {len(c['only_a'])}, only {b.solver} {len(c['only_b'])}, neither {len(c['neither'])}")
        if c["only_a"] or c["only_b"]:
            verdict = "a difference this large is unlikely to be chance" if c["p_value"] < 0.05 else "this is compatible with no real difference"
            self.write(f"  exact McNemar test on the {len(c['only_a']) + len(c['only_b'])} scenarios where they differ: p = {c['p_value']:.3f} ({verdict})")
        else:
            self.write("  they pass and fail exactly the same scenarios: nothing separates them on this benchmark")

    def do_scores(self, args: list[str]) -> None:
        name = args[0] if args else self.last
        if not name:
            raise ValueError("no run yet; use: run rules")
        result = self.run_all(name)
        mark = lambda x: "-" if x is None else f"{x:g}"
        self.write(f"  {name}: answer / evidence / calculation / format, then the reasons")
        for s in self.scenarios:
            v = (result.strict or result.verdicts)[s.id]
            old = result.verdicts[s.id]
            checks = " ".join(mark(v.checks[c]) for c in ("answer", "evidence", "calculation", "format"))
            note = f"   (0.1: {'PASS' if old.passed else 'FAIL'})" if old.passed != v.passed else ""
            score = "  -  " if v.parsed.get("blocked") else f"{v.score:.3f}"                # never scored: no answer was written
            self.write(f"  {s.id}  {self.state(v)}  {score}  [{checks}]  {', '.join(dict.fromkeys(v.codes()))}{note}")
        blocked = f"; blocked {len(result.blocked)} (the model was not called)" if result.blocked else ""
        self.write(f"  passed {result.strict_passed() if result.strict else result.passed()} of {len(self.scenarios)} (strict); "
                   f"{result.passed()} under version 0.1{blocked}")

    def do_why(self, args: list[str]) -> None:
        names = [a for a in args if a in self.factories or a == "reference"]
        ids = [a for a in args if a not in names]
        name = names[0] if names else self.last
        if not name:
            raise ValueError("no run yet; use: run rules")
        scenario = self.find(ids[0]) if ids else self.need_open()
        result = self.run_all(name)
        self.write(f"  {name} on {scenario.id}: {scenario.title}")
        verdict = (result.strict or result.verdicts)[scenario.id]
        for line in self.verdict_lines(verdict, result.outputs[scenario.id]):
            self.write(line)
        if verdict.passed:
            self.write("    every check that applies was met")
        if result.verdicts[scenario.id].passed != verdict.passed:
            self.write(f"    version 0.1 says {'PASS' if result.verdicts[scenario.id].passed else 'FAIL'}: see EVALUATION_INTEGRITY.md")

    def do_try(self, args: list[str]) -> None:
        scenario = self.need_open()
        self.write(f"  Your answer to {scenario.id}. One item per line (Answer:, Unit:, Evidence:, Calculation:), then an empty line.")
        lines = []
        while True:
            line = self.read("  | ")
            if not line.strip():
                break
            lines.append(line)
        self.judge("\n".join(lines), scenario)

    def judge(self, output: str, scenario: Scenario) -> None:
        """The strict verdict in full, then one line for version 0.1 (kept to reproduce earlier results)."""
        key = self.vault.get(scenario.id, "score")
        strict, old = verify_strict(output, scenario, key), verify(output, scenario, key)
        self.write(f"  strict verifier {STRICT_VERSION}:")
        for line in self.verdict_lines(strict, output):
            self.write(line)
        same = " (the same)" if old.passed == strict.passed else "  <- differs from strict"
        self.write(f"  version 0.1 (historical): {'PASS' if old.passed else 'FAIL'}  score {old.score:.3f}{same}")

    def do_choice(self, args: list[str]) -> None:
        names = args or self.models()
        if not names:
            raise ValueError("no saved checkpoint found under artifacts/checkpoints")
        for name in names:
            if name not in self.choice_runs:
                self.choice_runs[name] = runner.run_choice(self.solver(name), self.scenarios, self.vault)
            s = runner.summarize(self.choice_runs[name], self.scenarios)
            self.write(f"  {name:20} {s['correct']:5} of {s['n']} right  ({100 * s['rate']:.0f}%, 95% interval {100 * s['interval'][0]:.0f}% to "
                       f"{100 * s['interval'][1]:.0f}%)   chance {100 * s['chance']:.0f}%   {s['reading']}")
        if len(names) == 2:
            c = runner.compare(self.choice_runs[names[0]], self.choice_runs[names[1]], self.scenarios)
            self.write(f"  only {names[0]} right: {len(c['only_a'])}, only {names[1]} right: {len(c['only_b'])}, exact McNemar p = {c['p_value']:.3f}")
        self.write("  only a rate whose whole interval lies above chance is evidence of skill")

    def do_check(self, args: list[str]) -> None:
        self.table = self.table or mutations.run_mutations(self.scenarios, self.vault)
        self.write(f"  {'change':26} {'must':5} {'cases':>5} {'right':>5} {'reason named':>13}")
        for name, row in self.table["rows"].items():
            named = str(row["coded"]) if row["expect"] == "fail" else "-"
            self.write(f"  {name:26} {row['expect']:5} {row['cases']:5} {row['correct']:5} {named:>13}")
        self.write(f"  {self.table['correct']} of {self.table['cases']} verdicts right; {len(self.table['misses'])} wrong")
        for miss in self.table["misses"]:
            self.write(f"    WRONG: {miss['mutation']} on {miss['scenario']}: passed={miss['passed']} {miss['codes']}")
        self.strict_table = self.strict_table or mutations.run_mutations(self.scenarios, self.vault, strict=True)
        t = self.strict_table
        self.write(f"  strict verifier {STRICT_VERSION}: the same damage, and attacks on the grader (0.1 passed = accepted by version 0.1)")
        for name, row in t["rows"].items():
            if name in mutations.ATTACKS or name == "extra_text":
                self.write(f"  {name:26} {row['expect']:5} {row['cases']:5} {row['correct']:5} {row['coded']:13}   0.1 passed {row['v0_1_passed']}")
        self.write(f"  strict: {t['correct']} of {t['cases']} verdicts right; {len(t['misses'])} wrong")
        for miss in t["misses"]:
            self.write(f"    WRONG (strict): {miss['mutation']} on {miss['scenario']}: passed={miss['passed']} {miss['codes']}")

    def do_context(self, args: list[str]) -> None:
        names = [a for a in args if a in self.factories]
        ids = [a for a in args if a not in names]
        if not names:
            names = (self.models() or [""])[:1]
        if not names[0]:
            raise ValueError("no saved checkpoint found under artifacts/checkpoints")
        scenario = self.find(ids[0]) if ids else self.need_open()
        solver = self.solver(names[0])
        if solver.inspect is None:
            raise ValueError(f"{names[0]} is not a model: it reads the scenario as data, not through a window")
        a = solver.inspect(scenario)
        self.write(f"  {names[0]} on {scenario.id} ({a.policy} policy): {a.characters:,} characters -> {a.tokens:,} tokens; window {a.capacity:,}, "
                   f"{a.reserve:,} kept for the answer")
        self.write(f"    fits          {'yes' if a.fits else 'no'}  ({a.tokens:,} + {a.reserve:,} {'<=' if a.fits else '>'} {a.capacity:,})")
        self.write(f"    given         {a.visible:,} tokens ({100 * a.retained:.1f}% of the prompt){'  BLOCKED: the model is not called' if a.status == 'context_overflow' else ''}")
        self.write(f"    question      {'visible' if a.question_visible else 'NOT visible'}"
                   + ("" if a.as_of_visible is None else f";  as-of day {'visible' if a.as_of_visible else 'NOT visible'}"))
        self.write(f"    evidence      {a.rows_visible} of {a.rows_total} rows, {a.passages_visible} of {a.passages_total} passages;  "
                   f"answer format {'visible' if a.contract_visible else 'NOT visible'};  unknown characters {a.unknown}")
        if a.status != "context_overflow":
            self.write("    the model reads, decoded (unknown characters shown as ?):")
            self.write("      | " + solver.shown(scenario).replace("\n", "\n      | "))

    def do_report(self, args: list[str]) -> None:
        names = ["reference", *[n for n in self.factories if ":" not in n], *self.models(), *self.historical()]
        models = [*self.models(), *self.historical()]
        self.write(f"  running {len(names)} solvers on {len(self.scenarios)} scenarios, multiple choice for {len(models)} model run(s), and the verifier's own test ...")
        runs = [self.run_all(n) for n in names]
        for name in models:
            if name not in self.choice_runs:
                self.choice_runs[name] = runner.run_choice(self.solver(name), self.scenarios, self.vault)
        self.table = self.table or mutations.run_mutations(self.scenarios, self.vault)
        self.strict_table = self.strict_table or mutations.run_mutations(self.scenarios, self.vault, strict=True)
        md, js = runner.save_report(runs, self.scenarios, self.vault, self.table, [self.choice_runs[n] for n in models], self.reports,
                                    self.strict_table)
        for r in runs:
            s = runner.summarize(r, self.scenarios)
            blocked = f"   blocked {s['blocked']}" if s["policy"] else ""
            self.write(f"  {r.solver:26} {r.kind:9} passed {s['strict_passed']:2} of {s['n']} strict, {s['passed']:2} under 0.1   "
                       f"mean score {s['mean_score']:.3f}{blocked}")
        self.write(f"  verifier's own test: {self.table['correct']} of {self.table['cases']} right")
        self.write(f"  strict verifier's own test: {self.strict_table['correct']} of {self.strict_table['cases']} right")
        self.write(f"  report: {md}")
        self.write(f"  data:   {js}")

    # ------------------------------------------------------------- driver
    def execute(self, line: str) -> bool:
        """Run one command line. Returns False when the session should end."""
        words = line.split()
        if not words:
            return True
        command, args = NUMBERS.get(words[0], words[0].lower()), words[1:]
        if command in ("quit", "exit", "q"):
            return False
        if command.upper().startswith("QMB-"):
            command, args = "open", [command]
        try:
            if command == "help":
                self.write(MENU)
            elif hasattr(self, f"do_{command}"):
                getattr(self, f"do_{command}")(args)
            else:
                self.write(f"  unknown command {words[0]!r}; `help` lists them")
        except (ValueError, FileNotFoundError) as error:
            self.write(f"  {error}")
        return True

    def repl(self) -> None:
        self.write(f"QuantMind Bench {schema.VERSION}: {len(self.scenarios)} scenarios in {len({s.category for s in self.scenarios})} categories. "
                   "Nothing is trained here and no key is shown unless you ask.")
        self.write(MENU)
        while True:
            try:
                line = self.read("\nbench> ")
            except (EOFError, KeyboardInterrupt):
                self.write("")
                return
            if not self.execute(line):
                return


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    scenarios, vault = schema.load_suite()
    desk = Desk(scenarios, vault, solvers.available(historical=True))
    if argv:
        desk.execute(" ".join(argv))
        return 0
    desk.repl()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
