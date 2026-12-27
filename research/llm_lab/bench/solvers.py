"""
Things that answer scenarios.

A solver is a function from the public view to text:

    solve(view: Scenario) -> str

Four kinds, kept apart because their scores mean different things.

  checker    `rules`: a small interpreter that reads the scenario's `ask`
             (the question as data) and computes the answer from the frozen
             public rows. It is the INDEPENDENT REFERENCE: the builder got
             each key from the database with its own arithmetic; `rules`
             gets it again from the published rows by another route. When
             the two agree, a slip in either one is unlikely. It is not a
             model and its 100% is a statement about the keys, not about
             intelligence.

  baseline   policies that need no understanding: say nothing, always
             refuse, repeat the first number, take whatever was filed last.
             Whatever they score is the floor. `newest_row` matters most: it
             is the shortcut "newer data is better", and the point-in-time
             scenarios exist to make it fail.

  model      the saved checkpoints of this lab, greedy decoding (no sampling,
             so a run is repeatable). They are character models trained on
             about 3 KB of text with a window of 64 characters (the bigram
             model: one). Two context policies (bench/context.py):
               strict    the default. The prompt and the answer allowance
                         must fit the window; otherwise the scenario is
                         blocked BEFORE generation (ContextOverflow) and
                         recorded as context_overflow. Nothing is cut.
               truncate  the historical Phase 3.5 behaviour, kept so its
                         results stay reproducible: the model gets the last
                         `window` tokens and the rest is cut. Runs under it
                         are named `<checkpoint>@truncate` and their audit
                         records what was cut.

  oracle     `reference`: returns the key's own reference output. The runner
             fetches it before sealing the vault. Anything but 100% means
             the verifier and the key disagree.

THE RULE LANGUAGE (`ask`). One operation and its arguments:

    value            one figure                    {"op": "value", "term": T}
    formula          arithmetic over figures       {"op": "formula", "expr": "(a - b) / b", "terms": {"a": T, "b": T}}
    members_as_of    who held a relation on a day  {"op": "members_as_of", "table": ..., "relation": ..., "dst": ...}
    same_group       who shares a target           {"op": "same_group", "table": ..., "relation": ..., "of": ...}
    related          anyone linked by a relation   {"op": "related", "table": ..., "relation": ..., "of": ...}
    count_known      rows public by a moment       {"op": "count_known", "table": ..., "where": {...}}
    repair           the one row that breaks sums  {"op": "repair", "table": ..., "identities": [[parts, total], ...]}

A term T selects ONE figure from a table:

    {"table": "facts", "where": {"concept": "revenue", "period_end": "2019-03-29"}, "duration": "annual"}

    1. keep the rows that match `where` (and the duration of their period);
    2. with an as_of day, drop rows that became public later (the table's time column);
    3. "period": "latest" keeps the newest period among what is left;
    4. of several filings of the same figure keep the newest (or "version": "first");
    5. nothing left -> "cannot be determined"; two different values left -> "conflict".

Steps 2 to 5 are the whole of point-in-time correctness, written once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable

from research.llm_lab.bench import context
from research.llm_lab.bench.schema import Scenario, after, render_prompt
from research.llm_lab.bench.units import UNITS, format_value
from research.llm_lab.bench.verify import ABSTAIN, CONFLICT
from research.llm_lab.eval import verifiable


@dataclass
class Solver:
    name: str
    kind: str                                   # checker | baseline | model | oracle
    about: str
    solve: Callable[[Scenario], str]
    choose: Callable[[Scenario, list[str]], list[float]] | None = None    # a score per option, higher is better
    policy: str | None = None                   # models only: strict | truncate (bench/context.py)
    inspect: Callable[[Scenario], "context.Audit"] | None = None          # models only: what the model would see
    shown: Callable[[Scenario], str | None] | None = None                 # models only: its input decoded to text (None: blocked)


# ----------------------------------------------------------------- rules
class Missing(Exception):
    """The inputs do not contain a figure the question needs."""


class Disagree(Exception):
    """Two rows give different values and nothing chooses between them."""

    def __init__(self, ids: list[str]) -> None:
        super().__init__(", ".join(ids))
        self.ids = ids


def duration(row: dict) -> str:
    """annual, nine_months, half, quarter, instant (a balance-sheet date) or other, from a row's period."""
    if not row.get("period_start"):
        return "instant"
    days = (date.fromisoformat(row["period_end"]) - date.fromisoformat(row["period_start"])).days
    for name, low, high in (("annual", 350, 380), ("nine_months", 260, 285), ("half", 170, 190), ("quarter", 80, 100)):
        if low <= days <= high:
            return name
    return "other"


def months_before(day: str, months: int) -> str:
    """'2019-01-01', 12 -> '2018-01-01' (first-of-month dates, as monthly series use)"""
    d = date.fromisoformat(day)
    index = d.year * 12 + d.month - 1 - months
    return date(index // 12, index % 12 + 1, d.day).isoformat()


def select(view: Scenario, term: dict, as_of: str | None, bound: dict[str, dict]) -> dict:
    """The one row a term means (steps 1 to 5 of the module docstring). Raises Missing or Disagree."""
    table = view.table(term.get("table"))
    where = dict(term.get("where", {}))
    if "relative_to" in term:                                   # the same series, a number of months earlier
        column = term.get("date_column", "date")
        where[column] = months_before(bound[term["relative_to"]][column], term["months_earlier"])
    rows = [r for r in table["rows"] if all(r.get(k) == v for k, v in where.items())]
    if "duration" in term:
        rows = [r for r in rows if duration(r) == term["duration"]]
    clock = table.get("time_column")
    if as_of and clock:
        rows = [r for r in rows if not after(r[clock], as_of)]
    if term.get("period") == "latest" and rows:
        column = term.get("date_column", "period_end")
        newest = max(r[column] for r in rows)
        rows = [r for r in rows if r[column] == newest]
    if not rows:
        raise Missing(str(term))
    if clock:
        pick = (min if term.get("version") == "first" else max)(str(r[clock]) for r in rows)
        rows = [r for r in rows if str(r[clock]) == pick]
    column = term.get("field", "value")
    if len({r[column] for r in rows}) > 1:
        raise Disagree([r["id"] for r in rows])
    return rows[0]


def _plain(x: float) -> str:
    return f"{x:.12g}" if abs(x) < 1e15 and "e" not in f"{x:.12g}" else f"{x:.6f}"


def _formula(view: Scenario, ask: dict) -> tuple[float, list[str], str]:
    bound: dict[str, dict] = {}
    for name, term in ask["terms"].items():
        if "passage" in term:                                    # the n-th number written in a passage
            numbers = verifiable.numbers_in(view.rows()[term["passage"]]["text"])
            bound[name] = {"id": term["passage"], "value": numbers[term["number"]]}
        else:
            row = select(view, term, view.as_of, bound)
            bound[name] = {**row, "value": row[term.get("field", "value")]}
    text = re.sub(r"\b([a-z])\b", lambda m: _plain(bound[m.group(1)]["value"]) if m.group(1) in bound else m.group(1), ask["expr"])
    used = list(dict.fromkeys(b["id"] for b in bound.values()))
    return verifiable.evaluate_expression(text), used, text


def _repair(view: Scenario, ask: dict) -> str:
    """
    The single row whose value must change for every identity (parts add up to
    a total) to hold with no negative figure. Each row is tried in turn: solve
    one identity for it, then test all of them.
    """
    rows = {r["id"]: r["value"] for r in view.table(ask["table"])["rows"]}
    identities = [(parts, total) for parts, total in ask["identities"]]
    holds = lambda v: all(abs(sum(v[p] for p in parts) - v[total]) <= 1e-6 * max(1.0, abs(v[total])) for parts, total in identities)
    feasible = []
    for candidate in rows:
        for parts, total in identities:
            if candidate not in parts and candidate != total:
                continue
            trial = dict(rows)
            trial[candidate] = (sum(rows[p] for p in parts) if candidate == total
                                else rows[total] - sum(rows[p] for p in parts if p != candidate))
            if trial[candidate] >= 0 and holds(trial) and trial[candidate] != rows[candidate]:
                feasible.append(candidate)
                break
    if len(feasible) != 1:
        raise Missing("no single row explains the inconsistency")
    return feasible[0]


def solve_rules(view: Scenario) -> str:
    """Compute the answer from the public rows by following `ask`. Never sees a key."""
    ask, spec = view.ask, view.answer
    lines: list[str] = []
    try:
        op = ask["op"]
        if op in ("value", "formula"):
            if op == "value":
                row = select(view, ask["term"], view.as_of, {})
                result, used, text = row[ask["term"].get("field", "value")], [row["id"]], None
            else:
                result, used, text = _formula(view, ask)
            if text and "calculation" in view.requires:
                lines.append(f"Calculation: {text}")
            written = format_value(result, spec["unit"], spec["decimals"]) if spec["type"] == "number" else str(result)
            lines += [f"Answer: {written}"] + ([f"Unit: {UNITS[spec['unit']].words}"] if spec["type"] == "number" else [])
        elif op == "repair":
            used = [_repair(view, ask)]
            lines.append(f"Answer: {used[0]}")
        elif op == "count_known":
            rows = [r for r in view.table(ask["table"])["rows"] if all(r.get(k) == v for k, v in ask.get("where", {}).items())
                    and not after(r[view.table(ask["table"])["time_column"]], view.as_of)]
            used = [r["id"] for r in rows]
            lines.append(f"Answer: {len(rows)}")
        else:
            rows = [r for r in view.table(ask["table"])["rows"] if r["relation"] == ask["relation"]]
            if op == "members_as_of":
                day = view.as_of
                rows = [r for r in rows if r["dst"] == ask["dst"] and r["valid_from"] <= day and (r["valid_to"] is None or r["valid_to"] > day)]
            elif op == "same_group":
                mine = next((r["dst"] for r in rows if r["src"] == ask["of"]), None)
                if mine is None:
                    raise Missing(ask["of"])
                used_own = [r["id"] for r in rows if r["src"] == ask["of"]]
                rows = [r for r in rows if r["dst"] == mine and r["src"] != ask["of"]]
            else:                                                # related
                rows = [r for r in rows if ask["of"] in (r["src"], r["dst"])]
            if not rows:
                raise Missing(op)
            used = (used_own if op == "same_group" else []) + [r["id"] for r in rows]
            lines.append("Answer: " + ", ".join(sorted(r["src"] for r in rows)))
        lines.append("Evidence: " + ", ".join(used))
    except Missing:
        return f"Answer: {ABSTAIN}"
    except Disagree as error:
        return f"Answer: {CONFLICT}\nEvidence: {', '.join(error.ids)}"
    return "\n".join(lines)


# -------------------------------------------------------------- baselines
def _numeric_rows(view: Scenario) -> list[tuple[dict, dict]]:
    return [(t, r) for t in view.tables for r in t["rows"] if isinstance(r.get("value"), (int, float))]


def _as_answer(view: Scenario, row: dict) -> str:
    spec = view.answer
    written = format_value(row["value"], spec["unit"], spec["decimals"]) if spec["type"] == "number" else str(row["value"])
    return f"Answer: {written}\nEvidence: {row['id']}"


def solve_first_number(view: Scenario) -> str:
    """Repeat the first figure in the inputs."""
    rows = _numeric_rows(view)
    return _as_answer(view, rows[0][1]) if rows else ""


def solve_newest_row(view: Scenario) -> str:
    """Take the figure that became public last, whatever the question's date: the 'newest is best' shortcut."""
    dated = [(str(r[t["time_column"]]), r) for t, r in _numeric_rows(view) if t.get("time_column")]
    return _as_answer(view, max(dated, key=lambda pair: pair[0])[1]) if dated else solve_first_number(view)


BASELINES = [
    Solver("silent", "baseline", "writes nothing", lambda view: ""),
    Solver("always_abstain", "baseline", "always answers 'cannot be determined'", lambda view: f"Answer: {ABSTAIN}"),
    Solver("first_number", "baseline", "repeats the first figure in the inputs", solve_first_number),
    Solver("newest_row", "baseline", "takes the most recently published figure, ignoring the as-of day", solve_newest_row),
]
RULES = Solver("rules", "checker", "independent recomputation from the public rows (not a model)", solve_rules)


# ----------------------------------------------------------------- models
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"            # where training/train_gpt.py saves; listing needs no model library


# Pretraining runs (training/pretrain.py) keep their checkpoints beside no tokenizer file of their own:
# the BPE tokenizer is the dataset's. Each such run offers best.pt and its final state.
PRETRAINED = {"pretrain_nano_2048": Path("datasets") / "pretrain" / "v1" / "tokenizers" / "bpe4096.json",       # Phase 4B
              "pretrain_nano_2048_b1": Path("datasets") / "pretrain" / "v1" / "tokenizers" / "bpe4096.json"}    # Phase 4C
NEW_TOKENS_BPE = 128            # the answer allowance of a BPE model, in tokens: the reserve of the Phase 3.7 prompt-fit check


def checkpoint_paths(artifacts_dir: str | Path | None = None) -> dict[str, tuple[Path, Path]]:
    """The saved checkpoints of this lab that exist on disk: name -> (weights, tokenizer)."""
    root = Path(artifacts_dir) if artifacts_dir else ARTIFACTS
    found = {}
    for weights in sorted((root / "checkpoints").glob("*/*.pt")):
        tokenizer = root / "tokenizers" / f"{weights.parent.name}.json"
        if tokenizer.exists():
            found[f"{weights.parent.name}:{weights.stem}"] = (weights, tokenizer)
    for run, tokenizer in PRETRAINED.items():
        folder, tokenizer = root / "checkpoints" / run, root / tokenizer
        kept = sorted(folder.glob("step_*.pt"))                              # final: the most recent state the run saved
        final = folder / "latest.pt" if (folder / "latest.pt").exists() or not kept else kept[-1]
        for name, weights in (("best", folder / "best.pt"), ("final", final)):
            if weights.exists() and tokenizer.exists():
                found[f"{run}:{name}"] = (weights, tokenizer)
    return found


def load_tokenizer(path: Path):
    """The character tokenizer of a Phase 2 run, or the byte-level BPE tokenizer of a pretraining run (by the file's type)."""
    import json
    from research.llm_lab.tokenizer.bpe import BPETokenizer
    from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
    kind = json.loads(Path(path).read_text(encoding="utf-8")).get("type")
    return BPETokenizer.load(path) if kind == "byte_bpe" else CharTokenizer.load(path)


def load_model(weights: Path, tokenizer_path: Path):
    """(model, tokenizer, context length) for a GPT checkpoint or the bigram model."""
    import torch
    from research.llm_lab.eval.compare_models import load_bigram
    from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
    tokenizer = load_tokenizer(tokenizer_path)
    ckpt = torch.load(weights, map_location="cpu", weights_only=True)
    if "model_config" in ckpt:
        model = QuantMindNanoGPT(GPTConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        if model.cfg.vocab_size != tokenizer.vocab_size:
            raise ValueError(f"{weights} has {model.cfg.vocab_size} token ids, {tokenizer_path} {tokenizer.vocab_size}")
        return model, tokenizer, model.cfg.block_size
    return load_bigram(weights), tokenizer, 1                    # a bigram model reads one character


def model_solver(name: str, weights: Path, tokenizer_path: Path, new_chars: int | None = None, policy: str = "strict",
                 end_of_text: str = "stop") -> Solver:
    """
    A checkpoint as a solver. The prompt is the rendered scenario; the model
    continues it greedily (always the most probable next character, so a run
    is repeatable) and only what the model itself wrote is scored: nothing is
    put in its mouth, not even the word "Answer:".

    policy "strict": the prompt plus `new_chars` must fit the window, or
    ContextOverflow is raised before the model is called. policy "truncate"
    (historical): only the last `window` characters of the prompt can
    influence what it writes, and the rest is cut.

    end_of_text (BPE models): "stop", the default and the benchmark's rule,
    ends the answer when end-of-text is the most probable token. "forbid" is a
    diagnostic (Phase 4B): end-of-text can never be chosen, so the model writes
    all `new_chars` tokens and what it would say can be read and classified.
    It changes the model's output, so its scores are not benchmark results.
    """
    import torch
    import torch.nn.functional as F
    if policy not in context.POLICIES:
        raise ValueError(f"policy must be one of {context.POLICIES}")
    if end_of_text not in ("stop", "forbid"):
        raise ValueError('end_of_text must be "stop" or "forbid"')
    model, tokenizer, window = load_model(weights, tokenizer_path)
    parameters = sum(p.numel() for p in model.parameters())
    bpe = hasattr(tokenizer, "token_bytes")                                        # byte-level BPE: tokens, not characters
    new_chars = new_chars or (NEW_TOKENS_BPE if bpe else 160)
    unit = "token" if bpe else "character"
    stop = tokenizer.eot_id if bpe else None                                      # a pretrained model ends a document with end-of-text
    forbid = stop if end_of_text == "forbid" else None                            # diagnostic: end-of-text can never be chosen

    def inspect(view: Scenario) -> context.Audit:
        return context.audit(view, tokenizer, window, new_chars, policy)[0]

    def shown(view: Scenario) -> str | None:
        ids = context.audit(view, tokenizer, window, new_chars, policy)[1]
        return None if ids is None else tokenizer.decode(ids)

    @torch.no_grad()
    def solve(view: Scenario) -> str:
        if policy == "strict":
            ids = context.require_fit(view, tokenizer, window, new_chars)          # raises before any generation
        else:
            ids = tokenizer.encode(render_prompt(view) + "\n\n")
        start = len(ids)
        for _ in range(new_chars):
            logits, _ = model(torch.tensor([ids[-window:]]))                      # (1, t, V), t <= window
            if forbid is not None:
                logits[0, -1, forbid] = float("-inf")
            token = int(logits[0, -1].argmax())                                    # the most probable next token
            if token == stop:
                break
            ids.append(token)
        return tokenizer.decode(ids[start:])

    @torch.no_grad()
    def choose(view: Scenario, options: list[str]) -> list[float]:
        """Mean log-probability per character of each option, read after the prompt. (B=1, T<=window, V)"""
        prompt_ids = tokenizer.encode(render_prompt(view) + "\n\nAnswer: ")
        if policy == "strict":                                                     # the longest option must fit after the whole prompt
            longest = max(len(tokenizer.encode(option)) for option in options)
            context.require_fit(view, tokenizer, window + 1, longest, suffix="\n\nAnswer: ")
        scores = []
        for option in options:
            ids = prompt_ids + tokenizer.encode(option)
            m = min(len(tokenizer.encode(option)), window)
            frame = torch.tensor([ids[-(window + 1):]])                            # (1, <= window + 1)
            logits, _ = model(frame[:, :-1])                                       # (1, t, V)
            logp = F.log_softmax(logits[0], dim=-1)                                # (t, V)
            targets = frame[0, 1:]                                                 # (t,)
            per_char = logp[torch.arange(len(targets)), targets]                   # (t,)
            scores.append(float(per_char[-m:].mean()))
        return scores

    if policy == "truncate":
        about = f"{weights.parent.name}/{weights.name}: {parameters:,} parameters, reads the last {window} {unit}(s), greedy"
    else:
        about = (f"{weights.parent.name}/{weights.name}: {parameters:,} parameters, window {window} {unit}(s) with {new_chars} kept for "
                 f"the answer, greedy; strict: a prompt that does not fit is blocked, never cut")
    if bpe:
        about += ("; a pretrained language model with no instruction tuning, stops at end-of-text" if forbid is None else
                  "; a pretrained language model with no instruction tuning; DIAGNOSTIC: end-of-text forbidden, not a benchmark result")
    return Solver(name, "model", about, solve, choose, policy, inspect, shown)


def available(artifacts_dir: str | Path | None = None, policy: str = "strict", historical: bool = False) -> dict[str, Callable[[], Solver]]:
    """
    Every solver that can run here, by name. Models are loaded only when asked
    for, under `policy`; with historical=True each checkpoint is also offered
    as `<name>@truncate`, the Phase 3.5 behaviour, for reproducing old results.
    """
    found: dict[str, Callable[[], Solver]] = {RULES.name: lambda: RULES}
    found.update({s.name: (lambda s=s: s) for s in BASELINES})
    for name, (weights, tokenizer) in checkpoint_paths(artifacts_dir).items():
        found[name] = lambda name=name, weights=weights, tokenizer=tokenizer: model_solver(name, weights, tokenizer, policy=policy)
    if historical:
        for name, (weights, tokenizer) in checkpoint_paths(artifacts_dir).items():
            found[f"{name}@truncate"] = (lambda name=name, weights=weights, tokenizer=tokenizer:
                                         model_solver(f"{name}@truncate", weights, tokenizer, policy="truncate"))
    return found
