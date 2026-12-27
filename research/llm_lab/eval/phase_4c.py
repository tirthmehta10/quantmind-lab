"""
Phase 4C: Phase 4B (4 sequences per update) against Phase 4C (1 sequence per update), and the reconciliation
of Phase 4B's two scores.

    .venv-research/bin/python -m research.llm_lab.eval.phase_4c --only checkpoints determinism reconcile compare samples figures

THE PARTS (each writes artifacts/eval/phase_4c/<part>.json)
    checkpoints every Phase 4C file read with the safe loader and run once; a resume from step 250 to 500,
                compared with the run's step 500 (its windows, dev loss and weights); Phase 4B's files
                against the hashes recorded in Phase 4B
    determinism one update twice from the same state and window, on the Apple GPU and on the CPU, and the
                resumed leg 250 -> 500 twice: whether a resume's small weight difference is the resume's or
                the device's (the Apple GPU does not repeat an update bit for bit)
    reconcile   why one checkpoint scored 1.2550 and 1.2474 bits per byte. The two numbers differ in the
                text (the dev selection view against the val view) and in the scoring (32 random windows,
                every position, against every token once with at least 1,024 tokens of context). The part
                fills the four cells of text x scoring, splits the in-training score by position in the
                window (positions 1,024 and later have E09's context), and gives the sampling error of
                32 windows
    reconcile_4c  the same five cells for Phase 4C's best.pt
    compare     Phase 4C minus Phase 4B: the dev loss at equal tokens and at equal updates; validation bits
                per byte at matched kept checkpoints, paired by company with 95% intervals; the four E09
                views and the repetition groups at best and final; clipping; predictions P1 to P5 read by
                the rules of PHASE_4C_RESULTS.md section 1.5. Needs pretrain_eval's parts for Phase 4C first
    samples     8 prompts x 8 seeds from each run's best.pt (the playground's sampler, CPU): numbers,
                malformed numbers and repetition per 100 tokens, paired by prompt
    figures     the six phase_4c_*.svg charts of docs/guides/batch_size_and_optimization.md, and their tables

Shapes: n windows of T tokens, V the vocabulary.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.llm_lab.eval import corpus_eval as ce
from research.llm_lab.eval import pretrain_eval as pe
from research.llm_lab.training import pretrain as pt
from research.llm_lab.training import scaling_study as ss

LAB = pe.LAB
OUT = LAB / "artifacts" / "eval" / "phase_4c"
RUN_4B = LAB / "artifacts" / "checkpoints" / "pretrain_nano_2048"
RUN_4C = LAB / "artifacts" / "checkpoints" / "pretrain_nano_2048_b1"
CONFIG_4C = LAB / "configs" / "pretrain_nano_2048_b1.json"
SPLIT = 1024                                   # positions >= SPLIT have at least SPLIT tokens of context, as E09's
PARTS = ("checkpoints", "determinism", "reconcile", "reconcile_4c", "compare", "samples", "figures")


@torch.no_grad()
def window_scores(model, view, cfg, device, byte_lengths: torch.Tensor, split: int = SPLIT) -> dict:
    """
    The driver's in-training score (pretrain.dev_loss: eval_batches x eval_batch_size windows from eval_seed,
    every position), window by window, and split at position `split`. The totals equal dev_loss's.
    """
    generator = torch.Generator().manual_seed(cfg.eval_seed)
    T = model.cfg.block_size
    rows = []                                                                    # per window: nats, bytes, tokens, by half
    for _ in range(cfg.eval_batches):
        x, y = view.batch(cfg.eval_batch_size, T, generator)                     # (b, T) each
        logits, _ = model(x.to(device))                                          # (b, T, V)
        nll = F.cross_entropy(logits.transpose(1, 2), y.to(device), reduction="none").cpu().double()   # (b, T)
        nb = byte_lengths[y].double()                                            # (b, T) bytes each target stands for
        for r in range(x.shape[0]):
            rows.append([float(nll[r, :split].sum()), float(nb[r, :split].sum()), split,
                         float(nll[r, split:].sum()), float(nb[r, split:].sum()), T - split])
    a = np.asarray(rows)                                                         # (n, 6)
    bpb = lambda nats, n_bytes: float(nats.sum() / (math.log(2) * n_bytes.sum()))
    per_window = (a[:, 0] + a[:, 3]) / (math.log(2) * (a[:, 1] + a[:, 4]))       # (n,)
    return {"windows": len(a), "tokens": int(a[:, 2].sum() + a[:, 5].sum()),
            "loss_per_token": float((a[:, 0].sum() + a[:, 3].sum()) / (a[:, 2].sum() + a[:, 5].sum())),
            "bits_per_byte": bpb(a[:, 0] + a[:, 3], a[:, 1] + a[:, 4]),
            "bits_per_byte_positions_before_split": bpb(a[:, 0], a[:, 1]),
            "bits_per_byte_positions_from_split": bpb(a[:, 3], a[:, 4]), "split": split,
            "per_window_bits_per_byte_sd": float(per_window.std(ddof=1)),
            "standard_error_of_the_mean": float(per_window.std(ddof=1) / math.sqrt(len(a)))}


def e09(model, view, device) -> dict:
    """Every token of the view once, with at least T/2 tokens of context (pretrain_eval.gpt_scorer, stride T/2)."""
    return pe.summary(ce.score_stream(view, pe.gpt_scorer(model, device)))


def run_reconcile(device, run: Path = RUN_4B, config: Path = pt.DEFAULT_CONFIG) -> dict:
    model_cfg, cfg = pt.load_config(config)
    data = pt.open_data(model_cfg, cfg)
    views = ss.views(pe.study(), pe.TOKENIZER, pe.TRAIN_BYTES)
    model = pe.load(run / "best.pt", device)[0]
    t0 = time.perf_counter()
    cells = {
        "dev selection view, in-training scoring": window_scores(model, data.dev, cfg, device, data.byte_lengths),
        "val view, in-training scoring": window_scores(model, views["val"], cfg, device, data.byte_lengths),
        "dev selection view, E09 scoring": e09(model, data.dev, device),
        "val view, E09 scoring": e09(model, views["val"], device),
        "dev prefix (2 MB), E09 scoring": e09(model, views["dev"], device),
    }
    return {"checkpoint": f"{run.name}/best.pt", "config": config.name, "cells": cells,
            "views": {"dev selection view": pt.view_summary(data.dev), "val view": pt.view_summary(views["val"]),
                      "dev prefix (2 MB)": pt.view_summary(views["dev"])},
            "seconds": round(time.perf_counter() - t0, 1)}


# --------------------------------------------------------------------------- #
#  Phase 4B against Phase 4C
# --------------------------------------------------------------------------- #
OUT_4B = LAB / "artifacts" / "eval" / "phase_4b"


def history(report: dict) -> dict[int, dict]:
    """step -> the run's dev evaluation at that step (the same 32 windows in both runs)."""
    return {int(h["step"]): h for h in report["history"] if h.get("dev_loss") is not None}


def tokens_per_update(report: dict) -> int:
    return report["run_config"]["batch_size"] * report["model_config"]["block_size"]


def dev_pairs(a: dict, b: dict) -> dict:
    """The dev loss of run b minus run a, at equal tokens and at equal updates (steps both evaluated)."""
    ha, hb, ta, tb = history(a), history(b), tokens_per_update(a), tokens_per_update(b)
    row = lambda sa, sb: {"step_a": sa, "step_b": sb, "tokens_a": sa * ta, "tokens_b": sb * tb,
                          "dev_a": ha[sa]["dev_loss"], "dev_b": hb[sb]["dev_loss"],
                          "b_minus_a": hb[sb]["dev_loss"] - ha[sa]["dev_loss"],
                          "bits_per_byte_b_minus_a": hb[sb]["dev_bits_per_byte"] - ha[sa]["dev_bits_per_byte"]}
    tokens = [row(s, s * ta // tb) for s in sorted(ha) if s and (s * ta) % tb == 0 and s * ta // tb in hb]
    updates = [row(s, s) for s in sorted(ha) if s and s in hb]
    return {"equal_tokens": tokens, "equal_updates": updates}


def kept(run: Path) -> dict[int, Path]:
    return {int(p.stem.split("_")[1]): p for p in sorted(run.glob("step_*.pt"))}


def matched_steps(a: dict, b: dict, kept_a: dict, kept_b: dict) -> dict:
    """Pairs of kept checkpoints (step in a, step in b) at equal tokens and at equal updates."""
    ta, tb = tokens_per_update(a), tokens_per_update(b)
    tokens = [(s, s * ta // tb) for s in sorted(kept_a) if (s * ta) % tb == 0 and s * ta // tb in kept_b]
    updates = [(s, s) for s in sorted(kept_a) if s in kept_b]
    return {"equal_tokens": tokens, "equal_updates": updates}


def phase_4c_minus_4b(score_4c: "ce.Score", score_4b: "ce.Score") -> dict:
    """
    Phase 4C minus Phase 4B on the same chunks, with corpus_eval.paired_difference's 95% interval, and the lower
    run named. paired_difference calls its first argument a, here Phase 4C; in this file "a" is Phase 4B, so its
    a_better / b_better flags are renamed rather than passed on.
    """
    d = ce.paired_difference(score_4c, score_4b)
    return {"difference": d["difference"], "ci95": d["ci95"], "phase_4c_lower": d["a_better"], "phase_4b_lower": d["b_better"]}


def paired_rows(pairs: list[tuple[int, int]], scores_a: dict, scores_b: dict, ta: int, tb: int) -> list[dict]:
    """val bits per byte of b minus a at each pair: per company, with the 95% interval of corpus_eval.paired_difference."""
    rows = []
    for sa, sb in pairs:
        d = phase_4c_minus_4b(scores_b[sb], scores_a[sa])
        rows.append({"step_a": sa, "step_b": sb, "tokens_a": sa * ta, "tokens_b": sb * tb,
                     "val_a": round(scores_a[sa].bits_per_byte, 4), "val_b": round(scores_b[sb].bits_per_byte, 4),
                     "b_minus_a": d})
    return rows


def repetition_masks(view_name: str) -> dict[str, np.ndarray]:
    """The E11 groups of a view's chunks (scaling_study.run_repetition), defined by the 120 MB of training text."""
    from research.llm_lab.data import stream
    cfg = pe.study()
    table = ss.train_hash_table(cfg, pe.TRAIN_BYTES)
    view = stream.TokenStream(ss.dataset_dir(cfg) / "tokens" / "bytes" / view_name, cfg["eval_bytes"])
    windows, hits = ce.chunk_window_hits(view, table, cfg["memorisation"]["window_bytes"])   # (K,), (K,)
    share = hits / np.maximum(windows, 1)
    return {group: (share >= low) & (share < high) for group, low, high in ss.REPETITION_GROUPS}



def clipping(report: dict) -> dict:
    """Clipped shares by the two definitions this phase uses, and the run record of eval/gradient_probe.py."""
    from research.llm_lab.eval import gradient_probe as gp
    norms = np.asarray([r["grad_norm"] for r in report["steps"]])
    clip, warm = report["run_config"]["grad_clip"], report["run_config"]["warmup_steps"]
    after = norms[warm:]
    thirds = np.array_split(after, 3)                                            # the thirds of the updates after warm-up
    return {"clipped_share_all": float((norms > clip).mean()), "clipped_updates": int((norms > clip).sum()),
            "clipped_share_by_third_after_warmup": [float((t > clip).mean()) for t in thirds],
            "median_norm_by_third_after_warmup": [float(np.median(t)) for t in thirds],
            "record": gp.run_record(report, stretches=min(gp.STRETCHES, len(norms)))}


def verdict_p1(d: dict, band: float = 0.03) -> str:
    """The pre-registered reading of the val interval of Phase 4C minus Phase 4B (section 1.5)."""
    low, high = d["ci95"]
    if high < -band:
        return "supports H-updates"
    if -band <= low and high <= band:
        return "supports H-tokens"
    if low > band:
        return "one sequence per update is worse"
    return "inconclusive"


def run_compare(device) -> dict:
    r4b = json.loads((OUT_4B / "run_report.json").read_text(encoding="utf-8"))
    r4c = json.loads((OUT / "run_report.json").read_text(encoding="utf-8"))
    ta, tb = tokens_per_update(r4b), tokens_per_update(r4c)
    result = {"a": "Phase 4B", "b": "Phase 4C", "dev": dev_pairs(r4b, r4c)}
    kept_a, kept_b = kept(RUN_4B), kept(RUN_4C)
    pairs = matched_steps(r4b, r4c, kept_a, kept_b)
    val = ss.views(pe.study(), pe.TOKENIZER, pe.TRAIN_BYTES)["val"]
    need_a = sorted({sa for rows in pairs.values() for sa, _ in rows})
    need_b = sorted({sb for rows in pairs.values() for _, sb in rows})
    score = lambda path: ce.score_stream(val, pe.gpt_scorer(pe.load(path, device)[0], device))
    t0 = time.perf_counter()
    scores_a = {s: score(kept_a[s]) for s in need_a}
    scores_b = {s: score(kept_b[s]) for s in need_b}
    result["val_at_matched_checkpoints"] = {k: paired_rows(v, scores_a, scores_b, ta, tb) for k, v in pairs.items()}
    result["val_scoring_seconds"] = round(time.perf_counter() - t0, 1)
    arms = {}
    for run, folder in (("a", OUT_4B), ("b", OUT)):
        for which in ("best", "final"):
            arms[run, which] = {v: ss.load_score(folder / f"arm_{pe.TOKENIZER}_{pe.LABEL}_{which}.npz", v) for v in ss.EVAL_VIEWS}
    result["views"] = {f"{which}: Phase 4C minus Phase 4B": {v: phase_4c_minus_4b(arms["b", which][v], arms["a", which][v])
                                                           for v in ss.EVAL_VIEWS} for which in ("best", "final")}
    result["val_best_4c_minus_4b"] = result["views"]["best: Phase 4C minus Phase 4B"]["val"]
    groups = {}
    for name in ("val", "val_seen"):
        sb_, sa_ = (ss.load_score(f / f"arm_{pe.TOKENIZER}_{pe.LABEL}_best.npz", name) for f in (OUT, OUT_4B))
        groups[name] = {g: {"chunks": int(m.sum()), "companies": int(len(np.unique(sb_.chunk_cik[m]))),
                            "bits_per_byte_4b": round(sa_.subset(m).bits_per_byte, 4),
                            "bits_per_byte_4c": round(sb_.subset(m).bits_per_byte, 4),
                            "4c_minus_4b": phase_4c_minus_4b(sb_.subset(m), sa_.subset(m))}
                        for g, m in repetition_masks(name).items() if m.any()}
    result["repetition_groups_best"] = groups
    result["clipping"] = {"Phase 4B": clipping(r4b), "Phase 4C": clipping(r4c)}
    result["predictions"] = predictions(result, r4c)
    return result


def predictions(result: dict, r4c: dict) -> dict:
    """P1 to P5 of section 1.5, read by the rules fixed there."""
    tokens = [r for r in result["dev"]["equal_tokens"] if r["tokens_a"] > 4_000_000]
    updates = result["dev"]["equal_updates"]
    at_1000 = next((r["dev_b"] for r in updates if r["step_a"] == 1000), None)
    clip = result["clipping"]["Phase 4C"]
    norms = np.asarray([r["grad_norm"] for r in r4c["steps"]])
    last_third = norms[2 * len(norms) // 3:]
    score_c = json.loads((OUT / "score.json").read_text(encoding="utf-8"))["models"]
    best_val = score_c["best"]["val"]["bits_per_byte"]
    return {
        "P1": {"interval": result["val_best_4c_minus_4b"]["ci95"], "difference": result["val_best_4c_minus_4b"]["difference"],
               "reading": verdict_p1(result["val_best_4c_minus_4b"])},
        "P2": {"largest_abs_difference_after_4M": max(abs(r["b_minus_a"]) for r in tokens),
               "last_three": [r["b_minus_a"] for r in tokens[-3:]],
               "held": all(abs(r["b_minus_a"]) <= 0.1 for r in tokens) and all(abs(r["b_minus_a"]) <= 0.05 for r in tokens[-3:]),
               "h_updates_sign": sum(r["b_minus_a"] < -0.2 for r in tokens) > len(tokens) / 2},
        "P3": {"higher_at_every_pair_from_500": all(r["b_minus_a"] > 0 for r in updates if r["step_a"] >= 500),
               "dev_4c_at_update_1000": at_1000, "held": bool(at_1000 is not None and at_1000 > 4.6 and
                                                              all(r["b_minus_a"] > 0 for r in updates if r["step_a"] >= 500))},
        "P4": {"clipped_share_all": clip["clipped_share_all"], "clipped_share_last_third": float((last_third > 1.0).mean()),
               "held": clip["clipped_share_all"] >= 0.70 and float((last_third > 1.0).mean()) >= 0.95},
        "P5": {"val_best_4c": best_val, "ngram_120MB": 0.9404, "phase3_nano": 1.0012,
               "held": best_val > 0.9404 and best_val > 1.0012},
    }



# --------------------------------------------------------------------------- #
#  Samples: coherence and invented figures
# --------------------------------------------------------------------------- #
PROMPTS = ("The company's total revenue increased", "The primary risk factors affecting the company",
           "Net income decreased because", "Operating cash flow for the fiscal year", "The stock market experienced",
           "The company's long-term debt", "Management expects future revenue", "The company's gross profit margin")
SEEDS = tuple(range(8))                         # seed 0 is the playground sample of Phase 4B's section 5
MALFORMED = re.compile(r"\d+\.\d+\.\d+"          # two decimal points: 2.5.5
                       r"|\d{4,},\d"              # a first group of four or more digits before a comma: 1653,134
                       r"|\d,\d{1,2}(?!\d)"        # a comma group of one or two digits: 1,23
                       r"|\d,\d{4,}")              # a comma group of four or more digits: 1,2345
WORD = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|\$?\d[\d,.]*%?")


def text_metrics(text: str, new_tokens: int) -> dict:
    """Invented figures and repetition in one continuation: counts, so that runs can be summed and paired."""
    from research.llm_lab.demos import playground_bpe as pg
    words = WORD.findall(text)
    grams = lambda n: [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    four = grams(4)
    repeated = sum(c for c in collections.Counter(four).values() if c > 1)
    return {"tokens": new_tokens, "numbers": len(pg.numbers_in(text)), "malformed": len(MALFORMED.findall(text)),
            "bigrams": len(grams(2)), "distinct_bigrams": len(set(grams(2))), "fourgrams": len(four), "repeated_fourgrams": repeated}


def rates(rows: list[dict]) -> dict:
    tot = {k: sum(r[k] for r in rows) for k in rows[0]}
    return {"numbers_per_100_tokens": 100 * tot["numbers"] / max(1, tot["tokens"]),
            "malformed_per_100_tokens": 100 * tot["malformed"] / max(1, tot["tokens"]),
            "malformed_per_number": tot["malformed"] / max(1, tot["numbers"]),
            "distinct_bigram_share": tot["distinct_bigrams"] / max(1, tot["bigrams"]),
            "repeated_fourgram_share": tot["repeated_fourgrams"] / max(1, tot["fourgrams"]), **tot}


def paired_by_prompt(a: dict[str, list[dict]], b: dict[str, list[dict]], key: str, draws: int = 2000, seed: int = 0) -> dict:
    """b minus a of one rate, prompt by prompt (both runs sampled with the same seeds), with a bootstrap over prompts."""
    prompts = sorted(a)
    diff = np.asarray([rates(b[p])[key] - rates(a[p])[key] for p in prompts])            # (P,)
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(draws, len(diff)))
    low, high = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return {"difference": float(diff.mean()), "ci95": [float(low), float(high)], "prompts": len(diff)}


def run_samples(device=None) -> dict:
    from research.llm_lab.demos import playground_bpe as pg
    runs = {"Phase 4B": RUN_4B / "best.pt", "Phase 4C": RUN_4C / "best.pt"}
    out = {"settings": {"tokens": 60, "temperature": 0.8, "top_k": 40, "seeds": list(SEEDS), "device": "cpu"},
           "runs": {}, "texts_seed_0": {}}
    per = {}
    for name, path in runs.items():
        session = pg.load_session({name: path})
        session.tokens, session.temperature, session.top_k = 60, 0.8, 40
        per[name] = {}
        for prompt in PROMPTS:
            rows = []
            for seed in SEEDS:
                session.seed = seed
                c = pg.complete(session, prompt)
                rows.append(text_metrics(c["text"], c["new_tokens"]))
                if seed == 0:
                    out["texts_seed_0"].setdefault(prompt, {})[name] = c["text"]
            per[name][prompt] = rows
        out["runs"][name] = rates([r for rows in per[name].values() for r in rows])
    out["Phase 4C minus Phase 4B"] = {k: paired_by_prompt(per["Phase 4B"], per["Phase 4C"], k)
                                      for k in ("numbers_per_100_tokens", "malformed_per_100_tokens", "distinct_bigram_share",
                                                "repeated_fourgram_share")}
    return out



# --------------------------------------------------------------------------- #
#  Figures for the guide (docs/guides/figures/phase_4c_*.svg) and their tables
# --------------------------------------------------------------------------- #
FIGURES = LAB / "docs" / "guides" / "figures"


def coverage_curve(points: int = 10) -> list[dict]:
    """Share of the training view's positions that were a target at least once, after each tenth of the run."""
    from research.llm_lab.training import coverage as cv
    model_cfg, cfg = pt.load_config(CONFIG_4C)
    data = pt.open_data(model_cfg, cfg)
    windows = pe.replay(data.train, model_cfg, cfg, cfg.steps)
    return coverage_rows(cv.shard_lengths(data.train), windows, model_cfg.block_size, data.train.n_tokens, points)


def coverage_rows(lengths, windows: list[tuple[int, int]], block_size: int, n_tokens: int, points: int = 10) -> list[dict]:
    """After each 1/points of the windows: the share of positions ever a target, measured, against e^-x and one pass."""
    from research.llm_lab.training import coverage as cv
    rows = []
    for k in range(1, points + 1):
        part = windows[:round(k * len(windows) / points)]
        covered = sum(int((c > 0).sum()) for c in cv.target_counts(lengths, part, block_size))
        x = len(part) * block_size / n_tokens                                    # passes over the view, by count
        rows.append({"tokens": len(part) * block_size, "passes_by_count": round(x, 4),
                     "with_replacement_measured": round(covered / n_tokens, 4), "poisson_expectation": round(1 - math.exp(-x), 4),
                     "without_replacement": round(min(x, 1.0), 4)})
    return rows


def run_figures(device=None) -> dict:
    from research.llm_lab.eval import svg_charts as sc
    r4b = json.loads((OUT_4B / "run_report.json").read_text(encoding="utf-8"))
    r4c = json.loads((OUT / "run_report.json").read_text(encoding="utf-8"))
    curves = {k: json.loads((f / "curve.json").read_text(encoding="utf-8"))["rows"] for k, f in (("4B", OUT_4B), ("4C", OUT))}
    m = lambda t: f"{t / 1e6:,.0f} M" if t >= 1e6 else f"{t / 1e3:,.0f} k" if t else "0"
    dev = lambda r, x: [(x(h), h["dev_loss"]) for h in r["history"] if h.get("dev_loss") is not None and h["step"] * tokens_per_update(r) >= 2_000_000]
    tok = lambda r: (lambda h: h["step"] * tokens_per_update(r))
    upd = lambda h: h["step"]
    rec = {k: clipping(r)["record"]["stretches"] for k, r in (("4B", r4b), ("4C", r4c))}
    cov = coverage_curve()
    made = {
        "phase_4c_loss_vs_text_read.svg": sc.line_chart(            # not "..._tokens": the root .gitignore keeps *_token* out
            [sc.Series("Phase 4B: 4 sequences per update", dev(r4b, tok(r4b)), label="4B"),
             sc.Series("Phase 4C: 1 sequence per update", dev(r4c, tok(r4c)), slot=2, label="4C")],
            title="At equal tokens", subtitle="dev loss on the same 32 windows, from 2 M tokens on", x_label="tokens processed",
            y_label="nats per token", x_format=m, y_format=lambda v: f"{v:.2f}"),
        "phase_4c_loss_vs_updates.svg": sc.line_chart(
            [sc.Series("Phase 4B", [(h["step"], h["dev_loss"]) for h in r4b["history"] if h["step"] >= 250 and h.get("dev_loss")], label="4B"),
             sc.Series("Phase 4C", [(h["step"], h["dev_loss"]) for h in r4c["history"] if h["step"] >= 250 and h.get("dev_loss")], slot=2, label="4C")],
            title="At equal optimizer updates", subtitle="dev loss on the same 32 windows, from update 250 on",
            x_label="optimizer update", y_label="nats per token", y_format=lambda v: f"{v:.2f}"),
        "phase_4c_grad_norm.svg": sc.line_chart(
            [sc.Series("Phase 4B, median of each stretch", [(t["tokens_end"], t["median_norm_before_clip"]) for t in rec["4B"]], label="4B"),
             sc.Series("Phase 4C, median of each stretch", [(t["tokens_end"], t["median_norm_before_clip"]) for t in rec["4C"]], slot=2, label="4C")],
            title="Gradient norm before clipping", subtitle="median over each fiftieth of the run, against tokens processed",
            x_label="tokens processed", y_label="L2 norm", refs=[sc.Ref("clip at 1.0", 1.0)], x_format=m, y_format=lambda v: f"{v:.1f}"),
        "phase_4c_clipping.svg": sc.line_chart(
            [sc.Series("Phase 4B", [(t["tokens_end"], 100 * t["clipped_share"]) for t in rec["4B"]], label="4B"),
             sc.Series("Phase 4C", [(t["tokens_end"], 100 * t["clipped_share"]) for t in rec["4C"]], slot=2, label="4C")],
            title="How often the gradient was clipped", subtitle="share of the updates in each fiftieth of the run with a norm above 1.0",
            x_label="tokens processed", y_label="% of updates clipped", x_format=m, y_format=lambda v: f"{v:.0f}%", y_range=(0, 100)),
        "phase_4c_coverage.svg": sc.line_chart(
            [sc.Series("random windows, with replacement (measured)", [(0, 0.0)] + [(r["tokens"], 100 * r["with_replacement_measured"]) for r in cov], label="with replacement"),
             sc.Series("one pass in order, without replacement", [(0, 0.0)] + [(r["tokens"], 100 * r["without_replacement"]) for r in cov], slot=2, label="without")],
            title="How much of the training text was ever a target", subtitle="share of the 120 MB view's positions, against tokens processed",
            x_label="tokens processed", y_label="% of positions", x_format=m, y_format=lambda v: f"{v:.0f}%", y_range=(0, 100)),
        "phase_4c_val_bpb.svg": sc.line_chart(
            [sc.Series("Phase 4B", [(r["tokens_processed"], r["bits_per_byte"]) for r in curves["4B"] if r["tokens_processed"] >= 2_000_000], label="4B"),
             sc.Series("Phase 4C", [(r["tokens_processed"], r["bits_per_byte"]) for r in curves["4C"] if r["tokens_processed"] >= 2_000_000], slot=2, label="4C")],
            title="Against the baselines, on companies never seen", subtitle="validation bits per byte at every kept checkpoint (E09 scoring)",
            x_label="tokens processed", y_label="bits per byte", refs=[sc.Ref("120 MB n-gram 0.940", 0.9404), sc.Ref("Phase 3 nano 1.001", 1.0012)],
            x_format=m, y_format=lambda v: f"{v:.2f}"),
    }
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, svg in made.items():
        (FIGURES / name).write_text(svg, encoding="utf-8")
    return {"figures": sorted(made), "coverage": cov,
            "stretches": {k: [{"tokens_end": t["tokens_end"], "median_norm_before_clip": round(t["median_norm_before_clip"], 3),
                               "clipped_share": round(t["clipped_share"], 3)} for t in v] for k, v in rec.items()}}



# --------------------------------------------------------------------------- #
#  The checkpoints: safe loading, inference, resuming
# --------------------------------------------------------------------------- #
PROBE_PROMPT = "Net sales increased"


def sha256_of(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@torch.no_grad()
def file_record(path: Path, tokenizer, device) -> dict:
    """One checkpoint read with the safe loader (tensors and plain values only), then used for inference."""
    from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
    from research.llm_lab.training import checkpointing as ck
    payload = ck.load(path)
    model = QuantMindNanoGPT(GPTConfig(**payload["model_config"]))
    model.load_state_dict(payload["state_dict"])
    model = model.to(device).eval()
    logits, _ = model(torch.tensor([tokenizer.encode(PROBE_PROMPT)], device=device))      # (1, t, V)
    metrics = payload.get("metrics") or {}
    return {"bytes": path.stat().st_size, "sha256": sha256_of(path), "step": int(payload["step"]), "keys": sorted(payload),
            "logits_finite": bool(torch.isfinite(logits).all()), "optimizer_states": len((payload.get("optimizer") or {}).get("state", {})),
            "rng": sorted(payload.get("rng") or {}), "windows": metrics.get("windows"),
            "tokenizer": payload["tokenizer"]["sha256"], "dataset_receipt": payload["dataset"]["receipt_sha256"],
            "code": payload.get("code"), "greedy_12": pt.generate_text(model, tokenizer, PROBE_PROMPT, 12, device)["text"]}


def largest_difference(a: dict, b: dict) -> float:
    """The largest absolute difference between two state dicts with the same keys, compared on the CPU."""
    return max(float((a[k].float().cpu() - b[k].float().cpu()).abs().max()) for k in b)


def resumed_leg(start: int = 250, stop: int = 500) -> tuple[dict, dict, float]:
    """Train Phase 4C from step_<start>.pt to `stop` in a scratch folder. Returns (the resumed latest.pt, its run report, seconds)."""
    import shutil
    import subprocess
    import sys
    import tempfile
    from research.llm_lab.training import checkpointing as ck
    scratch = Path(tempfile.mkdtemp(prefix="resume_check_", dir=OUT))
    cmd = [sys.executable, "-m", "research.llm_lab.training.pretrain", "--config", str(CONFIG_4C), "--approved",
           "--resume-from", str(RUN_4C / f"step_{start:06d}.pt"), "--checkpoint-dir", str(scratch / "checkpoints"),
           "--steps", str(stop), "--report", str(scratch / "report.json")]
    t0 = time.perf_counter()
    try:
        done = subprocess.run(cmd, cwd=LAB.parents[1], capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"the resumed leg failed:\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}")
        resumed = ck.load(scratch / "checkpoints" / "latest.pt")
        report = json.loads((scratch / "report.json").read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return resumed, report, round(time.perf_counter() - t0, 1)


def resume_check(start: int = 250, stop: int = 500) -> dict:
    """Resume the run from step_<start>.pt in a scratch folder, train to `stop`, compare with the run's own step_<stop>.pt."""
    from research.llm_lab.training import checkpointing as ck
    resumed, report, seconds = resumed_leg(start, stop)
    original = ck.load(RUN_4C / f"step_{stop:06d}.pt")
    largest = largest_difference(resumed["state_dict"], original["state_dict"])
    dev_resumed = history(report)[stop]["dev_loss"]
    dev_original = history(json.loads((OUT / "run_report.json").read_text(encoding="utf-8")))[stop]["dev_loss"]
    start_windows = ck.load(RUN_4C / f"step_{start:06d}.pt")["metrics"]["windows"]
    return {"from": f"step_{start:06d}.pt", "to": stop, "used_in_draw_at_start": start_windows["used_in_draw"],
            "windows_resumed": resumed["metrics"]["windows"], "windows_original": original["metrics"]["windows"],
            "fingerprint_matches": resumed["metrics"]["windows"]["fingerprint"] == original["metrics"]["windows"]["fingerprint"],
            "largest_weight_difference": largest, "weights_identical": largest == 0.0,
            "dev_loss_resumed": dev_resumed, "dev_loss_original": dev_original, "seconds": seconds}


# --------------------------------------------------------------------------- #
#  Determinism: is a resume's small difference the resume, or the GPU?
# --------------------------------------------------------------------------- #
def update_twice(path: Path, model_cfg, cfg, x: torch.Tensor, y: torch.Tensor, device: torch.device) -> dict:
    """
    From the checkpoint at `path`, one update on the window x, y (1, T), twice. Each repetition loads its own
    copy of the file: restoring one loaded copy twice could let the two share Adam's state tensors on the CPU.
    Identical weights afterwards mean that this device repeats an update exactly.
    """
    from research.llm_lab.training import checkpointing as ck
    from research.llm_lab.training.train_gpt import lr_at
    runs = []
    for _ in range(2):
        model = pt.build_model(model_cfg, cfg.seed, device)
        optimizer = pt.make_optimizer(model, pt.train_config(cfg))
        step = ck.restore(ck.load(path), model, optimizer)
        loss, norm = pt.update(model, optimizer, x.to(device), y.to(device), lr_at(step, pt.train_config(cfg)), cfg)
        runs.append(({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, loss, norm))
    (w1, l1, n1), (w2, l2, n2) = runs
    return {"largest_weight_difference": largest_difference(w1, w2), "loss": [l1, l2], "grad_norm": [n1, n2]}


def run_determinism(device) -> dict:
    """
    Section 2.3. The resumed leg 250 -> 500 matched the run's windows but not its weights bit for bit. Two
    tests separate the resume from the arithmetic: one update twice on each device, from the same state and
    window; then the resumed leg twice. If the two resumed legs differ from each other as much as from the
    run, the difference is the device's, not the resume's.
    """
    from research.llm_lab.training import checkpointing as ck
    model_cfg, cfg = pt.load_config(CONFIG_4C)
    data = pt.open_data(model_cfg, cfg)
    x, y = data.train.batch(1, model_cfg.block_size, torch.Generator().manual_seed(7))      # (1, T) each: one fixed window
    start = RUN_4C / "step_000250.pt"
    result = {"what": " ".join(run_determinism.__doc__.split())}
    for name in ("mps", "cpu"):
        if name == "mps" and not torch.backends.mps.is_available():
            continue
        result[f"one update twice on {name}"] = update_twice(start, model_cfg, cfg, x, y, torch.device(name))
        print(f"[determinism] one update twice on {name}: {result[f'one update twice on {name}']['largest_weight_difference']:.3g}", flush=True)
    (a, report_a, _), (b, report_b, _) = resumed_leg(), resumed_leg()
    original = ck.load(RUN_4C / "step_000500.pt")["state_dict"]
    norms = lambda r: [s["grad_norm"] for s in r["steps"]]
    first = next((report_a["steps"][i]["step"] for i, (u, v) in enumerate(zip(norms(report_a), norms(report_b))) if u != v), None)
    result[f"resumed leg twice on {cfg.device} (250 -> 500)"] = {
        "resumed a vs resumed b": largest_difference(a["state_dict"], b["state_dict"]),
        "resumed a vs original": largest_difference(a["state_dict"], original),
        "resumed b vs original": largest_difference(b["state_dict"], original),
        "fingerprints_match": a["metrics"]["windows"]["fingerprint"] == b["metrics"]["windows"]["fingerprint"],
        "dev_loss": {"a": history(report_a)[500]["dev_loss"], "b": history(report_b)[500]["dev_loss"]},
        "first update whose norm differs between a and b": first}
    return result


def run_checkpoints(device) -> dict:
    model_cfg, cfg = pt.load_config(CONFIG_4C)
    tok = pt.BPETokenizer.load(pt.lab_path(cfg.dataset) / "tokenizers" / f"{cfg.tokenizer}.json")
    files = {p.name: file_record(p, tok, device) for p in sorted(RUN_4C.glob("*.pt"))}
    recorded = json.loads((OUT_4B / "checkpoints.json").read_text(encoding="utf-8"))["files"]
    unchanged = {name: sha256_of(RUN_4B / name) == f["sha256"] for name, f in recorded.items() if (RUN_4B / name).exists()}
    return {"files": files, "resume": resume_check(), "phase_4b_checkpoints_unchanged": unchanged,
            "all_phase_4b_unchanged": all(unchanged.values()) and len(unchanged) == len(recorded)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4C comparisons and the reconciliation of Phase 4B's two scores.")
    ap.add_argument("--only", nargs="+", choices=PARTS, required=True)
    ap.add_argument("--device", default="mps", choices=("mps", "cpu", "auto"))
    args = ap.parse_args(argv)
    device = pt.pick_device(args.device, "cpu")[0]
    OUT.mkdir(parents=True, exist_ok=True)
    for part in args.only:
        t0 = time.perf_counter()
        result = {"checkpoints": run_checkpoints, "reconcile": run_reconcile, "reconcile_4c": lambda d: run_reconcile(d, RUN_4C, CONFIG_4C),
                  "compare": run_compare, "samples": run_samples, "figures": run_figures,
                  "determinism": run_determinism}[part](device)
        pt.write_json(OUT / f"{part}.json", {**result, "device": str(device)})
        print(f"[{part}] done in {time.perf_counter() - t0:.0f} s; wrote {OUT / (part + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
