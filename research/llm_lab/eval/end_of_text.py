"""
Why does the pretrained GPT answer every benchmark prompt with end-of-text? (Phase 4C, step 5.) DIAGNOSTICS
ONLY: the official benchmark (bench/solvers.py: render_prompt + "\\n\\n", greedy, stop at end-of-text) is not
changed, and nothing here is a benchmark score. Nothing suppresses end-of-text.

    .venv-research/bin/python -m research.llm_lab.eval.end_of_text \\
        --checkpoint research/llm_lab/artifacts/checkpoints/pretrain_nano_2048/best.pt \\
        --out research/llm_lab/artifacts/eval/phase_4c/end_of_text_4b.json

THE PARTS
    tokenizer     the end-of-text id and the special tokens; the literal text "<|endoftext|>" encodes to
                  ordinary tokens, so no text can produce the id
    training      end-of-text in the training view: count and share, chunk lengths (the training "documents"
                  are 4 KB chunks, each closed by an end-of-text), the token before each end-of-text,
                  P(next is end-of-text | this token), and the most common last lines
    prompts       how a prompt is serialized for the model: its suffix and last tokens, its length in tokens
    first token   after each whole official prompt (vault sealed, nothing cut): p(end-of-text), its rank, the
                  10 most probable tokens; p at the prompt's own blank lines; how p relates to the length
    variants      the same prompts with other endings, with an end-of-text in front (a document start), and
                  with only their last 256 tokens: p(end-of-text) and what greedy decoding writes first
    temperature   p(end-of-text) of the first token at temperature tau, exactly: softmax(z / tau)[eot]; and
                  sampled continuations at a few temperatures, sorted by what they start with
    calibration   on validation text: the model's mean p(end-of-text) against how often it really comes
                  next, by the current token, by the distance since the last end-of-text in view, and by the
                  position when no end-of-text is in view (the benchmark prompt's situation); and how often
                  greedy decoding would stop at a true chunk end and anywhere else

Shapes: t prompt tokens, V the vocabulary, b windows of T validation tokens.
"""

from __future__ import annotations

import argparse
import collections
import re
from pathlib import Path

import numpy as np
import torch

from research.llm_lab.training import pretrain as pt

OFFICIAL = "official: blank line"
VARIANTS = {                                        # label: (what goes before, the ending); the official one first
    OFFICIAL: ("", "\n\n"),
    "one newline": ("", "\n"),
    "nothing after the format": ("", ""),
    "blank line + 'Answer:'": ("", "\n\nAnswer:"),
    "blank line + 'Answer: '": ("", "\n\nAnswer: "),
    "end-of-text first (a document start)": ("eot", "\n\n"),
    "only the last 256 tokens": ("tail:256", "\n\n"),
}
TEMPERATURES = (0.5, 0.8, 1.0, 1.3, 2.0)
SAMPLE_TEMPERATURES = (0.7, 1.0, 1.3)
SAMPLE_SEEDS = 4
SAMPLE_TOKENS = 40
GREEDY_TOKENS = 32
TOP = 10
EDGES = (256, 512, 768, 1024, 1536)                 # buckets [0,256) [256,512) ... [1536, inf) of a distance in tokens
NUMBER = re.compile(r"\d")


def bucket_names(edges=EDGES) -> list[str]:
    lows = (0,) + tuple(edges)
    return [f"{a}-{b - 1}" for a, b in zip(lows, edges)] + [f"{edges[-1]}+"]


def name_of(tokenizer, i: int) -> str:
    return "<end of text>" if i == tokenizer.eot_id else tokenizer.decode([i])


def start_kind(text: str, ids: list[int], eot: int) -> str:
    """
    What a continuation (its ids, and their text without end-of-text) starts with: nothing (end-of-text
    first), only whitespace before end-of-text, only whitespace, an answer line, a heading, a number, other.
    The three empty kinds all leave the benchmark an empty answer; they differ in what the model did.
    """
    if ids and ids[0] == eot:
        return "empty: end-of-text first"
    if not text.strip():
        return "empty: whitespace, then end-of-text" if eot in ids else "empty: only whitespace, no end-of-text"
    head = text.lstrip()
    if head.lower().startswith("answer"):
        return "an 'Answer' line"
    if head[:4].lower() == "item" or head[:4] == "PART":
        return "a 10-K heading (Item, PART)"
    if NUMBER.match(head) or head[:1] in "$(-":
        return "a number"
    return "other text"


def p_at_temperature(z: torch.Tensor, tau: float, i: int) -> float:
    """softmax(z / tau)[i] for one logit vector z (V,), in float64. tau < 1 sharpens, tau > 1 flattens."""
    return float(torch.softmax(z.double() / tau, dim=-1)[i])


def device_of(model) -> torch.device:
    return next(model.parameters(), torch.empty(0)).device


@torch.no_grad()
def logits_of(model, ids: list[int]) -> torch.Tensor:
    """(t, V) logits after each of ids, in float64 on the CPU."""
    out, _ = model(torch.tensor([ids], device=device_of(model)))                     # (1, t, V)
    return out[0].cpu().double()


@torch.no_grad()
def greedy(model, ids: list[int], n: int, eot: int) -> list[int]:
    """At most n greedy tokens; stops at end-of-text, which is kept (the solver's rule)."""
    out = list(ids)
    for _ in range(n):
        token = int(logits_of(model, out[-model.cfg.block_size:])[-1].argmax())
        out.append(token)
        if token == eot:
            break
    return out[len(ids):]


@torch.no_grad()
def sample(model, ids: list[int], n: int, temperature: float, seeds: int, eot: int, seed: int = 0) -> list[list[int]]:
    """`seeds` continuations of at most n tokens at `temperature`, drawn on the CPU from one seeded generator; each cut after end-of-text."""
    g = torch.Generator().manual_seed(seed)
    x = torch.tensor([ids] * seeds, device=device_of(model))                          # (s, t)
    done = torch.zeros(seeds, dtype=torch.bool)
    for _ in range(n):
        logits, _ = model(x[:, -model.cfg.block_size:])                               # (s, t, V)
        probs = torch.softmax(logits[:, -1].cpu().double() / temperature, dim=-1)       # (s, V)
        nxt = torch.multinomial(probs, 1, generator=g)                                 # (s, 1)
        x = torch.cat([x, nxt.to(x.device)], dim=1)
        done |= nxt[:, 0] == eot
        if bool(done.all()):
            break
    rows = x[:, len(ids):].cpu().tolist()
    return [row[:row.index(eot) + 1] if eot in row else row for row in rows]


# --------------------------------------------------------------------------- #
#  The training view
# --------------------------------------------------------------------------- #
def training_stats(view, tokenizer, top: int = TOP, lookback: int = 24) -> dict:
    """End-of-text in a TokenStream view: count and share, chunk lengths, what precedes it, the commonest last lines."""
    eot, V = tokenizer.eot_id, tokenizer.vocab_size
    counts = np.zeros(V, dtype=np.int64)
    before = np.zeros(V, dtype=np.int64)
    n_eot, lines = 0, collections.Counter()
    for segment in view.segments():
        a = np.asarray(segment, dtype=np.int64)                                       # (n,)
        n_eot += int((a == eot).sum())
        counts += np.bincount(a[:-1], minlength=V)
        before += np.bincount(a[:-1][a[1:] == eot], minlength=V)
        for i in np.flatnonzero(a == eot):
            if i == 0:
                continue                                                               # a shard opens with end-of-text
            tail = a[max(0, i - lookback):i]                                           # the chunk's last tokens ...
            opened = np.flatnonzero(tail == eot)
            tail = tail[opened[-1] + 1:] if len(opened) else tail                      # ... never reaching into the chunk before
            text = tokenizer.decode([int(t) for t in tail]).rstrip()
            lines[text.rsplit("\n", 1)[-1].strip()[:60]] += 1
    order = [int(i) for i in np.argsort(-before, kind="stable")[:top] if before[i]]
    lengths = view.chunk_tokens.astype(np.int64)                                       # closing end-of-text included
    ends = sum(lines.values())
    return {"tokens": view.n_tokens, "end_of_text": n_eot, "share": n_eot / view.n_tokens, "chunks": view.n_chunks,
            "shards": len(view.segments()),
            "chunk_tokens": {f"p{q}": int(np.percentile(lengths, q)) for q in (1, 5, 25, 50, 75, 95, 99)}
                            | {"mean": float(lengths.mean()), "max": int(lengths.max())},
            "chunk_bytes_median": int(np.median(view.chunk_bytes)),
            "positions_at_least_k_after_end_of_text": {str(k): float(np.clip(lengths - 1 - k, 0, None).sum() / lengths.sum())
                                                       for k in (512, 768, 1024, 1536)},
            "token_before_end_of_text": [{"token": name_of(tokenizer, i), "share": float(before[i] / before.sum()),
                                          "p_next_is_end_of_text": float(before[i] / counts[i]), "occurrences": int(counts[i])}
                                         for i in order],
            "base_rate_p_end_of_text": float(before.sum() / counts.sum()),
            "commonest_last_lines": [{"line": k, "share": v / ends} for k, v in lines.most_common(top)]}


# --------------------------------------------------------------------------- #
#  The benchmark prompts
# --------------------------------------------------------------------------- #
def prompt_ids(scenario, tokenizer, window: int, reserve: int, before: str, suffix: str) -> list[int] | None:
    """
    The ids a solver with this ending would give the model (context.require_fit), or None when blocked.
    before: "" nothing; "eot" one end-of-text id first; "tail:n" only the last n ids of that prompt.
    """
    from research.llm_lab.bench import context
    prefix = (tokenizer.eot_id,) if before == "eot" else ()
    try:
        ids = context.require_fit(scenario, tokenizer, window, reserve, prefix=prefix, suffix=suffix)
    except context.ContextOverflow:
        return None
    return ids[-int(before.split(":")[1]):] if before.startswith("tail:") else ids


def first_tokens(model, tokenizer, scenarios, vault, reserve: int) -> dict:
    """The official prompts: p(end-of-text) and the top tokens after each, and at the prompt's own blank lines."""
    window, eot = model.cfg.block_size, tokenizer.eot_id
    blank = tokenizer.encode("\n\n")
    rows = []
    with vault.sealed():
        for s in scenarios:
            ids = prompt_ids(s, tokenizer, window, reserve, *VARIANTS[OFFICIAL])
            if ids is None:
                rows.append({"scenario": s.id, "blocked": True})
                continue
            p = torch.softmax(logits_of(model, ids), dim=-1)                          # (t, V)
            last = p[-1]
            top = torch.topk(last, TOP)
            inside = [i for i in range(len(ids) - 1) if len(blank) == 1 and ids[i] == blank[0]]
            rows.append({"scenario": s.id, "prompt_tokens": len(ids), "p_end_of_text": float(last[eot]),
                         "rank_of_end_of_text": int((last > last[eot]).sum()) + 1,
                         "top": [[name_of(tokenizer, int(i)), round(float(v), 4)] for v, i in zip(top.values, top.indices)],
                         "blank_lines_inside": [[i, round(float(p[i, eot]), 4)] for i in inside]})
    read = [r for r in rows if not r.get("blocked")]
    p = np.asarray([r["p_end_of_text"] for r in read])
    n = np.asarray([r["prompt_tokens"] for r in read])
    inside = [v for r in read for v in r["blank_lines_inside"]]
    early = [v for i, v in inside if i < 256]
    late = [v for i, v in inside if i >= 512]
    rank = lambda v: np.argsort(np.argsort(v))
    return {"rows": rows, "read": len(read), "blocked": len(rows) - len(read),
            "end_of_text_most_probable": int(sum(r["rank_of_end_of_text"] == 1 for r in read)),
            "p_end_of_text": {"min": float(p.min()), "median": float(np.median(p)), "max": float(p.max())} if len(p) else None,
            "prompt_tokens": {"min": int(n.min()), "median": float(np.median(n)), "max": int(n.max())} if len(n) else None,
            "spearman_p_against_prompt_tokens": float(np.corrcoef(rank(p), rank(n))[0, 1]) if len(p) > 2 else None,
            "blank_lines_inside": {"count": len(inside),
                                   "median_p": float(np.median([v for _, v in inside])) if inside else None,
                                   "median_p_before_token_256": float(np.median(early)) if early else None,
                                   "median_p_from_token_512": float(np.median(late)) if late else None}}


def variants(model, tokenizer, scenarios, vault, reserve: int, table=VARIANTS) -> dict:
    window, eot = model.cfg.block_size, tokenizer.eot_id
    out = {}
    with vault.sealed():
        for label, (before, suffix) in table.items():
            ps, kinds, examples = [], collections.Counter(), []
            for s in scenarios:
                ids = prompt_ids(s, tokenizer, window, reserve, before, suffix)
                if ids is None:
                    kinds["blocked"] += 1
                    continue
                ps.append(float(torch.softmax(logits_of(model, ids)[-1], dim=-1)[eot]))
                new = greedy(model, ids, GREEDY_TOKENS, eot)
                text = tokenizer.decode([i for i in new if i != eot])
                kinds[start_kind(text, new, eot)] += 1
                if len(examples) < 3 and text.strip():
                    examples.append({"scenario": s.id, "greedy": text[:160]})
            ps = np.asarray(ps)
            out[label] = {"before": before or None, "suffix": suffix, "prompts": int(len(ps)),
                          "p_end_of_text_median": float(np.median(ps)) if len(ps) else None,
                          "p_end_of_text_min": float(ps.min()) if len(ps) else None,
                          "p_end_of_text_max": float(ps.max()) if len(ps) else None,
                          "greedy_starts": dict(kinds), "examples": examples}
    return out


def temperature_part(model, tokenizer, scenarios, vault, reserve: int) -> dict:
    window, eot = model.cfg.block_size, tokenizer.eot_id
    exact = {str(t): [] for t in TEMPERATURES}
    sampled = {str(t): collections.Counter() for t in SAMPLE_TEMPERATURES}
    examples = {str(t): [] for t in SAMPLE_TEMPERATURES}
    with vault.sealed():
        for k, s in enumerate(scenarios):
            ids = prompt_ids(s, tokenizer, window, reserve, *VARIANTS[OFFICIAL])
            if ids is None:
                continue
            z = logits_of(model, ids)[-1]                                              # (V,)
            for t in TEMPERATURES:
                exact[str(t)].append(p_at_temperature(z, t, eot))
            for t in SAMPLE_TEMPERATURES:
                for row in sample(model, ids, SAMPLE_TOKENS, t, SAMPLE_SEEDS, eot, seed=1000 * k + int(100 * t)):
                    text = tokenizer.decode([i for i in row if i != eot])
                    sampled[str(t)][start_kind(text, row, eot)] += 1
                    if len(examples[str(t)]) < 4 and text.strip():
                        examples[str(t)].append({"scenario": s.id, "text": text[:160]})
    return {"exact_first_token": {t: {"median": float(np.median(v)), "min": float(min(v)), "max": float(max(v))}
                                  for t, v in exact.items() if v},
            "sampled": {"seeds_per_prompt": SAMPLE_SEEDS, "tokens": SAMPLE_TOKENS,
                        "starts": {t: dict(c) for t, c in sampled.items()}, "examples": examples}}


# --------------------------------------------------------------------------- #
#  Calibration on validation text
# --------------------------------------------------------------------------- #
@torch.no_grad()
def calibration(model, view, eot: int, kinds: dict[str, int], n_windows: int | None = None, batch: int = 8,
                edges=EDGES) -> dict:
    """
    Non-overlapping windows of T + 1 tokens laid end to end over each shard. At every position: the predicted
    p(next is end-of-text), whether it is, and whether end-of-text is the most probable token (where greedy
    decoding would stop). Tables of mean predicted against observed:
      by_current_token        kinds maps a label to a token id ("blank line": id of "\\n\\n"); the rest is "other"
      by_distance             tokens since the last end-of-text in the window (positions with one before them)
      by_position_no_eot      the position in the window when no end-of-text is in view yet: the benchmark
                              prompt's situation, a long text with no document start
    """
    T = model.cfg.block_size
    pos = np.arange(T)                                                                  # (T,)
    names = bucket_names(edges)
    tables = {k: collections.defaultdict(lambda: np.zeros(3)) for k in ("by_current_token", "by_distance", "by_position_no_eot")}
    stops = {"true_ends": 0, "greedy_stops_at_true_ends": 0, "other_positions": 0, "greedy_stops_elsewhere": 0}
    windows = 0

    def add(table, keys, mask, p, hit):
        for key in np.unique(keys[mask]):
            sel = mask & (keys == key)
            table[key if isinstance(key, str) else names[int(key)]] += (p[sel].sum(), hit[sel].sum(), sel.sum())

    for segment in view.segments():
        starts = np.arange(0, len(segment) - T, T)
        for i in range(0, len(starts), batch):
            if n_windows is not None and windows >= n_windows:
                break
            take = starts[i:i + batch] if n_windows is None else starts[i:i + min(batch, n_windows - windows)]
            w = np.asarray(segment[take[:, None] + np.arange(T + 1)], dtype=np.int64)  # (b, T + 1)
            logits, _ = model(torch.from_numpy(w[:, :-1]).to(device_of(model)))       # (b, T, V)
            p = torch.softmax(logits.float(), dim=-1)[..., eot].cpu().numpy().astype(np.float64)   # (b, T)
            argmax_eot = (logits.argmax(-1) == eot).cpu().numpy()                       # (b, T)
            cur, hit = w[:, :-1], w[:, 1:] == eot                                       # (b, T)
            last = np.maximum.accumulate(np.where(cur == eot, pos, -1), axis=1)        # (b, T) last end-of-text at or before t
            seen = last >= 0
            kind = np.full(cur.shape, "other", dtype=object)
            for label, token in kinds.items():
                kind[cur == token] = label
            add(tables["by_current_token"], kind, np.ones_like(seen), p, hit)
            add(tables["by_distance"], np.digitize(pos - last, edges), seen, p, hit)
            add(tables["by_position_no_eot"], np.digitize(np.broadcast_to(pos, cur.shape), edges), ~seen, p, hit)
            stops["true_ends"] += int(hit.sum())
            stops["greedy_stops_at_true_ends"] += int((argmax_eot & hit).sum())
            stops["other_positions"] += int((~hit).sum())
            stops["greedy_stops_elsewhere"] += int((argmax_eot & ~hit).sum())
            windows += len(w)
    order = {name: i for i, name in enumerate(names)}
    table = lambda d: {k: {"positions": int(c[2]), "mean_predicted": float(c[0] / c[2]), "observed": float(c[1] / c[2])}
                       for k, c in sorted(d.items(), key=lambda kv: order.get(kv[0], -1)) if c[2]}
    return {"windows": windows, **{k: table(v) for k, v in tables.items()}, "greedy": stops,
            "greedy_stop_rate_at_true_ends": stops["greedy_stops_at_true_ends"] / max(1, stops["true_ends"]),
            "greedy_stop_rate_elsewhere": stops["greedy_stops_elsewhere"] / max(1, stops["other_positions"])}


# --------------------------------------------------------------------------- #
#  The command
# --------------------------------------------------------------------------- #
def run(checkpoint: Path, device: torch.device, config: Path = pt.DEFAULT_CONFIG) -> dict:
    from research.llm_lab.bench import schema, solvers
    from research.llm_lab.training import scaling_study as ss
    cfg = pt.load_config(config)[1]
    root = pt.lab_path(cfg.dataset)
    tok = pt.BPETokenizer.load(root / "tokenizers" / f"{cfg.tokenizer}.json")
    model = pt.load_model(checkpoint, device)
    scenarios, vault = schema.load_suite()
    blank, newline = tok.encode("\n\n"), tok.encode("\n")
    assert len(blank) == 1 and len(newline) == 1, "this tokenizer splits a blank line; the tables expect one token"
    literal = tok.encode(tok.special_tokens[0])
    train = pt.TokenStream(root / "tokens" / cfg.tokenizer / "train", cfg.train_bytes)     # the run's training view
    with vault.sealed():
        example = schema.render_prompt(scenarios[0]) + "\n\n"
    out = {"checkpoint": checkpoint.name, "run": checkpoint.parent.name,
           "note": "diagnostics only; the official benchmark is unchanged, nothing suppresses end-of-text, and these are not scores",
           "tokenizer": {"vocab_size": tok.vocab_size, "end_of_text_id": tok.eot_id, "special_tokens": list(tok.special_tokens),
                         "literal_special_text_encodes_to": [name_of(tok, i) for i in literal],
                         "literal_text_can_produce_the_id": tok.eot_id in literal,
                         "blank_line_id": blank[0], "newline_id": newline[0]},
           "training": training_stats(train, tok),
           "serialization": {"suffix": "\\n\\n", "before": None, "example_scenario": scenarios[0].id,
                             "example_last_tokens": [name_of(tok, i) for i in tok.encode(example)[-8:]],
                             "note": "bench/solvers.py encodes render_prompt(view) + '\\n\\n' with no end-of-text before it"}}
    out["first_token"] = first_tokens(model, tok, scenarios, vault, solvers.NEW_TOKENS_BPE)
    out["variants"] = variants(model, tok, scenarios, vault, solvers.NEW_TOKENS_BPE)
    out["temperature"] = temperature_part(model, tok, scenarios, vault, solvers.NEW_TOKENS_BPE)
    study = ss.load_config(pt.LAB / "configs" / "scaling_study_100mb.json")
    val = ss.views(study, cfg.tokenizer, train.n_bytes)["val"]                       # the val view depends on eval_bytes only
    out["calibration"] = calibration(model, val, tok.eot_id, {"blank line": blank[0], "newline": newline[0]})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="End-of-text diagnostics for a pretrained BPE checkpoint (not benchmark scores).")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=pt.DEFAULT_CONFIG, help="the run's config: dataset, tokenizer, training view")
    ap.add_argument("--device", default="mps", choices=("mps", "cpu", "auto"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    device = pt.pick_device(args.device, "cpu")[0]
    r = run(args.checkpoint, device, args.config)
    pt.write_json(args.out, r)
    f = r["first_token"]
    print(f"first token: end-of-text most probable after {f['end_of_text_most_probable']} of {f['read']} prompts; "
          f"p {f['p_end_of_text']['min']:.3f} to {f['p_end_of_text']['max']:.3f} (median {f['p_end_of_text']['median']:.3f}); "
          f"Spearman with prompt length {f['spearman_p_against_prompt_tokens']:+.2f}")
    b = f["blank_lines_inside"]
    print(f"  at the prompts' own {b['count']} blank lines: median p {b['median_p']}; before token 256 "
          f"{b['median_p_before_token_256']}; from token 512 {b['median_p_from_token_512']}")
    for label, v in r["variants"].items():
        print(f"  {label:40s} median p {v['p_end_of_text_median']:.3f}  greedy starts {v['greedy_starts']}")
    for t, v in r["temperature"]["exact_first_token"].items():
        print(f"  temperature {t}: p(end-of-text first) median {v['median']:.3f}")
    c = r["calibration"]
    print(f"  validation: greedy stops at {c['greedy_stop_rate_at_true_ends']:.1%} of true chunk ends and at "
          f"{c['greedy_stop_rate_elsewhere']:.3%} of other positions")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
