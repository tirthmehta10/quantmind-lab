"""
Can the model see the question? A context preflight for every prompt.

THE DEFECT THIS EXISTS FOR (found in Phase 3.6). The Phase 3.5 model solver
encoded the whole prompt and gave the model `ids[-context:]`, the last 64
characters. Every QuantMind Bench prompt ends with the same answer-format
lines, so all 28 scenarios gave the model the same 64 characters, and a
deterministic model (eval mode, greedy decoding) wrote the same text 28
times. Nothing recorded that the question had been cut away, so the run
reported "0 of 28" as if the model had read the questions and failed them.

THE RULE. A causal language model with learned position embeddings reads at
most `capacity` tokens (its block size): position `capacity` has no
embedding. To answer without losing any of its prompt, the prompt and the
answer must fit together:

    prefix + prompt + reserve <= capacity                                  (1)

`reserve` is the declared output allowance: the tokens the model may write.
When (1) fails, a STRICT run blocks the scenario before generation and
records `context_overflow`; it never cuts the prompt. A TRUNCATING run (the
historical Phase 3.5 behaviour, kept so its results stay reproducible) still
cuts, but the audit records what it cut.

    window 64 characters, reserve 160:  no prompt fits, because even an empty
                                        prompt needs 0 + 160 > 64
    window 2,048 BPE tokens, reserve 128, the longest prompt (1,144 tokens
    with its answer prefix):            1,144 + 128 = 1,272 <= 2,048, fits

WHAT IS CHECKED. The prompt is split into the parts render_prompt joins
(header, as-of day, question, each table's title, column line and rows,
passages, answer format), each with its byte span. A token covers a byte
span too (one character for the character tokenizer; its bytes for the BPE
tokenizer), so for any window the audit can say which parts survived whole.
A part counts as visible only if all of it is inside the window.

WHY "DIFFERENT INPUTS" IS NOT ENOUGH. Appending the scenario id at the end
would make every input different, and a model would still not see the
question. So the strict rule is about what is visible (the question, the
as-of day, every row id and value, the answer format), never about the inputs
merely differing.

Shapes: ids are a flat list of T token ids; the model gets a (1, T) tensor.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from research.llm_lab.bench import schema
from research.llm_lab.bench.schema import Scenario

POLICIES = ("strict", "truncate")          # strict blocks what does not fit; truncate is the historical behaviour
OUT = Path(__file__).resolve().parent.parent / "artifacts" / "eval" / "phase_3_6"
FIRST = ("QMB-001", "QMB-010", "QMB-023", "QMB-028")


@dataclass(frozen=True)
class Span:
    kind: str                  # header | as_of | question | table | columns | row | passage | contract
    start: int                 # byte offsets in the UTF-8 prompt, [start, end)
    end: int
    ref: str | None = None     # the row or passage id, or the table name


def spans(view: Scenario) -> list[Span]:
    """Every part of render_prompt(view), with its byte span in the prompt."""
    out: list[Span] = []
    tables = iter(view.tables)
    pos = 0
    for i, (kind, text) in enumerate(schema.prompt_parts(view)):
        if i:
            pos += 2                                             # the blank line render_prompt puts between parts
        if kind.startswith("table:"):
            table = next(tables)
            lines = text.split("\n")
            if len(lines) != 2 + len(table["rows"]):
                raise ValueError(f"{view.id}: table {table['name']} does not render one line per row")
            p = pos
            for j, line in enumerate(lines):
                size = len(line.encode("utf-8"))
                name = "table" if j == 0 else "columns" if j == 1 else "row"
                out.append(Span(name, p, p + size, table["name"] if j < 2 else table["rows"][j - 2]["id"]))
                p += size + 1
        elif kind.startswith("passage:"):
            out.append(Span("passage", pos, pos + len(text.encode("utf-8")), kind.split(":", 1)[1]))
        else:
            out.append(Span(kind, pos, pos + len(text.encode("utf-8"))))
        pos += len(text.encode("utf-8"))
    return out


def token_starts(tokenizer, text: str, ids: list[int]) -> list[int]:
    """
    The byte offset in `text` where each token starts (len(ids) numbers).
    Character tokenizer: one token per character, unknown ones included.
    BPE tokenizer: each token is a run of bytes; the offsets add up.
    """
    starts, b = [], 0
    if hasattr(tokenizer, "token_bytes"):                        # byte-level BPE
        n = len(tokenizer.token_bytes)
        for i in ids:
            starts.append(b)
            b += len(tokenizer.token_bytes[i]) if i < n else 0  # special tokens carry no text bytes
    else:
        if len(ids) != len(text):
            raise ValueError("a character tokenizer must give one token per character")
        for ch in text:
            starts.append(b)
            b += len(ch.encode("utf-8"))
    if b != len(text.encode("utf-8")):
        raise ValueError("the tokens do not cover the text exactly")
    return starts


def unknown_count(tokenizer, text: str) -> int:
    """Characters the tokenizer cannot represent (they become <unk>). Byte-level BPE represents everything."""
    stoi = getattr(tokenizer, "stoi", None)
    return 0 if stoi is None else sum(1 for ch in text if ch not in stoi)


@dataclass
class Audit:
    scenario: str
    policy: str
    characters: int            # length of the prompt text the model is given, in characters
    tokens: int                # encoded length, prefix included
    capacity: int              # the model's window (block size)
    reserve: int               # declared output allowance
    fits: bool                 # tokens + reserve <= capacity
    visible: int               # tokens the model is given at its first step (0 when blocked)
    retained: float            # visible / tokens
    question_visible: bool
    as_of_visible: bool | None  # None: the scenario has no as-of day
    rows_visible: int
    rows_total: int
    passages_visible: int
    passages_total: int
    contract_visible: bool
    unknown: int               # characters outside the tokenizer's vocabulary
    input_sha: str | None      # digest of the ids the model is given; equal digests = identical input tensors
    status: str                # ok | truncated | context_overflow

    @property
    def evidence_visible(self) -> bool:
        return self.rows_visible == self.rows_total and self.passages_visible == self.passages_total

    def reason(self) -> str:
        return (f"context_overflow: {self.tokens:,} prompt tokens + {self.reserve:,} reserved for the answer "
                f"> window of {self.capacity:,}")

    def to_dict(self) -> dict:
        return {**asdict(self), "evidence_visible": self.evidence_visible}


class ContextOverflow(ValueError):
    """The prompt and its answer allowance do not fit the window. Raised before any generation."""

    def __init__(self, audit: Audit) -> None:
        super().__init__(audit.reason())
        self.audit = audit


def digest(ids: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:16]


def audit(view: Scenario, tokenizer, capacity: int, reserve: int, policy: str = "strict",
          prefix: tuple[int, ...] = (), suffix: str = "\n\n") -> tuple[Audit, list[int] | None]:
    """
    (what the model would see, the ids it would be given or None when blocked).

    The text is render_prompt(view) + suffix, exactly what the model solver
    encodes. `prefix` holds token ids put before the text (an end-of-text id,
    for instance); they count against the window like any other token.
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    text = schema.render_prompt(view) + suffix
    body = tokenizer.encode(text)
    ids = list(prefix) + body
    n = len(ids)
    fits = n + reserve <= capacity
    if policy == "strict":
        window = ids if fits else None
    else:
        window = ids[-capacity:]                                 # the historical cut: the last `capacity` tokens
    starts = [0] * len(prefix) + token_starts(tokenizer, text, body)
    if window is None:
        cut = len(text.encode("utf-8")) + 1                      # nothing is visible
    else:
        first = n - len(window)
        cut = starts[first] if first < n else len(text.encode("utf-8"))
    parts = spans(view)
    seen = lambda s: s.start >= cut
    kinds = lambda k: [s for s in parts if s.kind == k]
    as_of = kinds("as_of")
    result = Audit(
        scenario=view.id, policy=policy, characters=len(text), tokens=n, capacity=capacity, reserve=reserve, fits=fits,
        visible=0 if window is None else len(window), retained=0.0 if window is None else len(window) / max(1, n),
        question_visible=all(seen(s) for s in kinds("question")),
        as_of_visible=(all(seen(s) for s in as_of) if as_of else None),
        rows_visible=sum(seen(s) for s in kinds("row")), rows_total=len(kinds("row")),
        passages_visible=sum(seen(s) for s in kinds("passage")), passages_total=len(kinds("passage")),
        contract_visible=all(seen(s) for s in kinds("contract")),
        unknown=unknown_count(tokenizer, text),
        input_sha=None if window is None else digest(window),
        status="context_overflow" if window is None else "ok" if len(window) == n else "truncated")
    return result, window


def require_fit(view: Scenario, tokenizer, capacity: int, reserve: int, prefix: tuple[int, ...] = (),
                suffix: str = "\n\n") -> list[int]:
    """The ids to give the model, whole, or ContextOverflow. Never cuts anything."""
    result, window = audit(view, tokenizer, capacity, reserve, "strict", prefix, suffix)
    if window is None:
        raise ContextOverflow(result)
    return window


# ---------------------------------------------------------------- diagnosis
def checkpoint_table(scenarios: list[Scenario], factories: dict, names: list[str]) -> dict:
    """
    For each checkpoint: what the historical (truncating) run gave the model,
    what the model wrote, and what a strict run does. Runs the models: about a
    minute on CPU for the five checkpoints of this lab.
    """
    from research.llm_lab.bench import runner
    from research.llm_lab.bench.schema import Vault
    vault = Vault()
    table = {}
    for name in names:
        historical = factories[name](policy="truncate")
        strict = factories[name](policy="strict")
        rows = {s.id: historical.inspect(s).to_dict() for s in scenarios}
        run = runner.run(historical, scenarios, vault)
        blocked = sum(1 for s in scenarios if strict.inspect(s).status == "context_overflow")
        table[name] = {
            "about": historical.about, "capacity": next(iter(rows.values()))["capacity"], "reserve": next(iter(rows.values()))["reserve"],
            "rows": rows, "outputs": run.outputs,
            "distinct_inputs": len({r["input_sha"] for r in rows.values()}),
            "distinct_outputs": len(set(run.outputs.values())),
            "question_visible": sum(r["question_visible"] for r in rows.values()),
            "evidence_visible": sum(r["evidence_visible"] for r in rows.values()),
            "passed_historical": run.passed(), "strict_blocked": blocked, "n": len(scenarios),
        }
    return table


def bpe_budget(scenarios: list[Scenario], tokenizer, capacities=(256, 512, 1024, 1536, 2048), reserve: int = 128) -> dict:
    """How many prompts (with the answer prefix) would fit a BPE model of each window, keeping `reserve` for the answer."""
    lengths = {s.id: len(tokenizer.encode(schema.render_prompt(s) + "\n\nAnswer: ")) for s in scenarios}
    return {"reserve": reserve, "lengths": lengths, "min": min(lengths.values()), "max": max(lengths.values()),
            "fits": {c: sum(1 for n in lengths.values() if n + reserve <= c) for c in capacities}}


def show_input(view: Scenario, tokenizer, window: list[int]) -> str:
    """The model's input decoded back to text: what it really reads."""
    return tokenizer.decode(window)


def markdown(table: dict, budget: dict | None, scenarios: list[Scenario], sample: tuple[str, str, str] | None) -> str:
    order = [s.id for s in scenarios if s.id in FIRST] + [s.id for s in scenarios if s.id not in FIRST]
    lines = ["# Context audit: what each checkpoint can see", "",
             "Historical policy = the Phase 3.5 solver: the last `capacity` tokens of the prompt, the rest cut silently. "
             "Strict policy = prompt + answer allowance must fit the window, otherwise the scenario is blocked before generation.", ""]
    for name, t in table.items():
        lines += [f"## {name}", "", f"{t['about']}", "",
                  f"Window {t['capacity']} tokens, answer allowance {t['reserve']}. Over {t['n']} scenarios: distinct input tensors "
                  f"{t['distinct_inputs']}, distinct responses {t['distinct_outputs']}, question visible {t['question_visible']} of {t['n']}, "
                  f"all evidence visible {t['evidence_visible']} of {t['n']}, passed (historical) {t['passed_historical']} of {t['n']}, "
                  f"blocked under the strict policy {t['strict_blocked']} of {t['n']}.", "",
                  "| Scenario | Prompt chars | Encoded tokens | Visible tokens | Retained | Question visible | Evidence visible | Unknown chars | Input digest |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for sid in order:
            r = t["rows"][sid]
            lines.append(f"| {sid} | {r['characters']:,} | {r['tokens']:,} | {r['visible']:,} | {100 * r['retained']:.1f}% | "
                         f"{'yes' if r['question_visible'] else 'no'} | {r['rows_visible'] + r['passages_visible']} of "
                         f"{r['rows_total'] + r['passages_total']} | {r['unknown']} | `{r['input_sha']}` |")
        lines.append("")
    if sample:
        name, sid, text = sample
        lines += [f"## The decoded input of {name} for {sid}", "", "```", text, "```", ""]
    if budget:
        lines += ["## The same prompts under the BPE-4096 tokenizer", "",
                  f"Prompt + answer prefix: {budget['min']:,} to {budget['max']:,} tokens. With {budget['reserve']} tokens kept for the answer:", "",
                  "| Window | Prompts that fit |", "|---|---|"]
        lines += [f"| {c:,} | {k} of {len(budget['lengths'])} |" for c, k in budget["fits"].items()]
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    import argparse
    from research.llm_lab.bench import solvers
    from research.llm_lab.tokenizer.bpe import BPETokenizer
    parser = argparse.ArgumentParser(description="What each checkpoint can see of each QuantMind Bench prompt.")
    parser.add_argument("--out", default=str(OUT / "context_audit"), help="folder for context_audit.md and .json")
    args = parser.parse_args(argv)
    scenarios = schema.load_scenarios()
    paths = solvers.checkpoint_paths()
    factories = {name: (lambda policy, w=w, t=t, name=name: solvers.model_solver(name, w, t, policy=policy)) for name, (w, t) in paths.items()}
    table = checkpoint_table(scenarios, factories, list(paths))
    bpe_path = Path(__file__).resolve().parent.parent / "artifacts" / "datasets" / "pretrain" / "v1" / "tokenizers" / "bpe4096.json"
    budget = bpe_budget(scenarios, BPETokenizer.load(bpe_path)) if bpe_path.exists() else None
    sample = None
    if "nano_gpt:best" in paths:
        from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
        tok = CharTokenizer.load(paths["nano_gpt:best"][1])
        view = next(s for s in scenarios if s.id == "QMB-023")
        _, window = audit(view, tok, table["nano_gpt:best"]["capacity"], 160, "truncate")
        sample = ("nano_gpt:best", "QMB-023", show_input(view, tok, window))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = markdown(table, budget, scenarios, sample)
    (out / "context_audit.md").write_text(text, encoding="utf-8")
    (out / "context_audit.json").write_text(json.dumps({"checkpoints": table, "bpe_budget": budget}, indent=1) + "\n", encoding="utf-8")
    print(text)
    print(f"written: {out / 'context_audit.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
