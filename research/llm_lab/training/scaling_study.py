"""
Phase 3 scaling study: how much text, which tokenizer, which model?

    .venv-research/bin/python -m research.llm_lab.training.scaling_study --plan        # what would run
    .venv-research/bin/python -m research.llm_lab.training.scaling_study --benchmark   # steps per second, per device
    .venv-research/bin/python -m research.llm_lab.training.scaling_study --all         # run what is missing
    .venv-research/bin/python -m research.llm_lab.training.scaling_study --summary     # tables from finished parts
    .venv-research/bin/python -m research.llm_lab.training.scaling_study --repetition bpe4096:10000000   # who wins on repeated text

The design, and why each piece is there:

  One thing changes at a time. Three axes: training text (nested prefixes of
  the same shuffled stream, so 100 KB is the start of 1 MB is the start of
  10 MB), tokenizer (bytes or BPE-4096, both fixed before any run), model
  (nano or small). Seed, learning-rate schedule, dropout and step budget are
  fixed per model.

  Every model is scored on the same text. Final numbers are bits per byte on
  the first 2 MB of three views that no run trains on:
      dev       unseen companies, 2019  (also used to pick the checkpoint)
      val       unseen companies, 2019  (never used for any choice: the headline)
      val_seen  companies in the training set, one year later
  The sealed 2020 test set is not touched. The loaders refuse to open it.

  The checkpoint is chosen on dev, never on val. Phase 2 showed that a number
  measured on the text that picked the checkpoint is optimistic.

  Baselines get the same text and the same care: Kneser-Ney n-grams fitted on
  exactly the training prefix, with order and discount chosen on dev.

  Step budget, not epochs. Every run of a model gets the same number of
  updates. Small sets are seen many times (and stop early when dev stops
  improving); large sets are seen less than once. That is the honest
  constraint on a laptop, and "still improving when the budget ran out" is
  recorded as a result.

  One process per run, so peak memory is that run's alone and the study can
  be stopped and resumed: a finished part is a JSON file and is skipped.

  Weights are kept (since Phase 3.6; training/checkpointing.py). Before, the
  best weights lived only in memory and were gone when the run ended: no
  Phase 3 model can be loaded today. Each run now writes, at every
  evaluation, <out>/checkpoints/<run>/latest.pt (weights, optimizer, every
  random state, step, history) and best.pt (the weights dev liked best), with
  the tokenizer's and the dataset's hashes. An interrupted run continues
  from latest.pt (--resume, and --all does it by itself) and ends exactly as
  an uninterrupted one would.

Each run prints, at step 0, a loss close to ln V (the model starts out
knowing nothing: every token about equally likely). A step-0 loss far from
ln V means the data or the model is wired wrongly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from dataclasses import asdict

from research.llm_lab.data import locked, stream
from research.llm_lab.eval import corpus_eval as ce
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.models.ngram_sparse import HashedNGram, choose
from research.llm_lab.tokenizer.bpe import BPETokenizer
from research.llm_lab.training import checkpointing
from research.llm_lab.training.train_gpt import TrainConfig, lr_at, make_optimizer, resolve_device, training_step

LAB = Path(__file__).resolve().parents[1]
CONFIG = LAB / "configs" / "scaling_study.json"
EVAL_VIEWS = ("train_eval", "dev", "val", "val_seen")
MODEL_KEYS = ("block_size", "n_embd", "n_head", "n_layer", "ff_dim", "dropout")


def load_config(path: str | Path = CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dataset_dir(cfg: dict) -> Path:
    return Path(cfg["dataset"]) if Path(cfg["dataset"]).is_absolute() else LAB / cfg["dataset"]


def out_dir(cfg: dict) -> Path:
    out = LAB / "artifacts" / "eval" / cfg["name"]
    if cfg.get("out"):                                       # like "dataset": a relative path is inside the lab
        out = Path(cfg["out"]) if Path(cfg["out"]).is_absolute() else LAB / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    return out


def checkpoint_dir(cfg: dict) -> Path:
    """Where a study keeps its weights: cfg["checkpoint_dir"] (a relative path is inside the lab), else <out>/checkpoints."""
    if cfg.get("checkpoint_dir"):
        return Path(cfg["checkpoint_dir"]) if Path(cfg["checkpoint_dir"]).is_absolute() else LAB / cfg["checkpoint_dir"]
    return out_dir(cfg) / "checkpoints"


def size_label(n_bytes: int) -> str:
    return f"{n_bytes // 1_000_000}MB" if n_bytes >= 1_000_000 else f"{n_bytes // 1000}KB"


def views(cfg: dict, tokenizer: str, train_bytes: int) -> dict[str, stream.TokenStream]:
    """The training prefix and the fixed evaluation views for one tokenizer."""
    tokens = dataset_dir(cfg) / "tokens" / tokenizer
    return {
        "train": stream.TokenStream(tokens / "train", train_bytes),
        "train_eval": stream.TokenStream(tokens / "train", min(train_bytes, cfg["eval_bytes"])),
        "dev_stop": stream.TokenStream(tokens / "dev", cfg["early_stop_bytes"]),
        "dev": stream.TokenStream(tokens / "dev", cfg["eval_bytes"]),
        "val": stream.TokenStream(tokens / "val", cfg["eval_bytes"]),
        "val_seen": stream.TokenStream(tokens / "val_seen", cfg["eval_bytes"]),
    }


def save_scores(path: Path, scores: dict[str, ce.Score]) -> None:
    arrays = {}
    for name, s in scores.items():
        arrays.update({f"{name}_nll": s.chunk_nll, f"{name}_tokens": s.chunk_tokens, f"{name}_bytes": s.chunk_bytes,
                       f"{name}_cik": s.chunk_cik})
    np.savez(path, **arrays)


def load_score(path: Path, name: str) -> ce.Score:
    z = np.load(path)
    return ce.Score(z[f"{name}_nll"], z[f"{name}_tokens"], z[f"{name}_bytes"], z[f"{name}_cik"])


def train_hash_table(cfg: dict, train_bytes: int) -> np.ndarray:
    """Sorted hashes of every 50-byte window of the training prefix (from the byte view, whatever the run's tokenizer)."""
    symbols = stream.TokenStream(dataset_dir(cfg) / "tokens" / "bytes" / "train", train_bytes).array()
    return np.sort(ce.window_hashes(symbols, cfg["memorisation"]["window_bytes"]))


# ------------------------------------------------------------------ one run
def run_arm(cfg: dict, tokenizer: str, train_bytes: int, model_name: str, resume: bool = False) -> dict:
    started = time.time()
    m = cfg["models"][model_name]
    out = out_dir(cfg)
    stem = f"arm_{tokenizer}_{size_label(train_bytes)}_{model_name}"
    tok_path = dataset_dir(cfg) / "tokenizers" / f"{tokenizer}.json"
    tok = BPETokenizer.load(tok_path)
    v = views(cfg, tokenizer, train_bytes)
    device = resolve_device(m["device"])
    torch.manual_seed(cfg["seed"])
    model_cfg = GPTConfig(vocab_size=tok.vocab_size, **{k: m[k] for k in MODEL_KEYS})
    model = QuantMindNanoGPT(model_cfg).to(device)
    tcfg = TrainConfig(seed=cfg["seed"], batch_size=m["batch_size"], steps=m["steps"], learning_rate=m["learning_rate"],
                       min_lr=m["min_lr"], warmup_steps=m["warmup_steps"], weight_decay=m["weight_decay"],
                       grad_clip=m["grad_clip"], eval_interval=m["eval_interval"], device=str(device), run_name=stem)
    optimizer = make_optimizer(model, tcfg)
    batches = torch.Generator().manual_seed(cfg["seed"])           # its own generator: evaluation never shifts the data stream
    B, T = m["batch_size"], m["block_size"]

    def score(view) -> ce.Score:
        return ce.score_stream(view, lambda seg: ce.gpt_token_nll(model, seg, T, T // 2, m["eval_batch"], device))

    x, y = v["train"].batch(B, T, torch.Generator().manual_seed(0))
    print(f"[{stem}] {model.num_parameters():,} parameters on {device}; x {tuple(x.shape)} y {tuple(y.shape)}; "
          f"train view {v['train'].n_tokens:,} tokens = {v['train'].n_bytes:,} bytes; ln V = {math.log(tok.vocab_size):.3f}",
          flush=True)

    ckpt = checkpoint_dir(cfg) / stem
    identity = {"tokenizer": checkpointing.tokenizer_identity(tok_path, tok.vocab_size),
                "dataset": {**checkpointing.dataset_identity(dataset_dir(cfg)), "train_bytes": train_bytes}}
    schedule = {"learning_rate": tcfg.learning_rate, "min_lr": tcfg.min_lr, "warmup_steps": tcfg.warmup_steps, "steps": tcfg.steps,
                "rule": "linear warm-up, then cosine to min_lr (train_gpt.lr_at)"}
    history, recent = [], []
    best = {"bits_per_byte": float("inf"), "step": -1, "state": None}
    stale, stopped_by, step, train_seconds = 0, "budget", 0, 0.0
    resumed_at, resumed_from, finished = None, None, None
    if resume and (ckpt / "latest.pt").exists():
        latest = checkpointing.load(ckpt / "latest.pt")
        checkpointing.check_tokenizer(latest, tok_path)
        if latest["model_config"] != asdict(model_cfg):
            raise checkpointing.CheckpointError(f"{ckpt / 'latest.pt'} was made for another model: {latest['model_config']}")
        step = checkpointing.restore(latest, model, optimizer, {"batches": batches})
        meta = latest["metrics"]
        history, stale, train_seconds, finished = meta["history"], meta["stale"], meta["train_seconds"], meta["stopped_by"]
        best = {"bits_per_byte": meta["best_bits_per_byte"], "step": meta["best_step"],
                "state": checkpointing.load(ckpt / "best.pt")["state_dict"]}
        resumed_at = resumed_from = step
        print(f"[{stem}] resumed at step {step} from {ckpt / 'latest.pt'}", flush=True)
    cpu_before = sum(os.times()[:2])
    while finished is None:
        if step == resumed_at:                                     # this evaluation is already in the history
            resumed_at = None
            model.train()
        elif step % m["eval_interval"] == 0 or step == m["steps"]:
            dev = score(v["dev_stop"])
            history.append({"step": step, "dev_bits_per_byte": round(dev.bits_per_byte, 4),
                            "dev_loss_per_token": round(dev.loss_per_token, 4),
                            "train_loss_per_token": round(float(np.mean(recent)), 4) if recent else None,
                            "train_seconds": round(train_seconds, 1)})
            print(f"[{stem}] step {step:>5}  dev {dev.bits_per_byte:.4f} bits/byte ({dev.loss_per_token:.3f} nats/token)"
                  f"  train {history[-1]['train_loss_per_token']}  {train_seconds:.0f} s", flush=True)
            recent = []
            if dev.bits_per_byte < best["bits_per_byte"] - 1e-4:
                best = {"bits_per_byte": dev.bits_per_byte, "step": step,
                        "state": {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}}
                stale = 0
                checkpointing.save(ckpt / "best.pt", model=model, model_config=asdict(model_cfg), step=step, schedule=schedule,
                                   metrics={"dev_bits_per_byte": dev.bits_per_byte}, **identity)
            else:
                stale += 1
            ending = "patience" if stale >= m["patience"] else "budget" if step == m["steps"] else None
            checkpointing.save(ckpt / "latest.pt", model=model, model_config=asdict(model_cfg), step=step, optimizer=optimizer,
                               schedule=schedule, rng=checkpointing.capture_rng({"batches": batches}),
                               metrics={"history": history, "stale": stale, "train_seconds": train_seconds, "stopped_by": ending,
                                        "best_bits_per_byte": best["bits_per_byte"], "best_step": best["step"]}, **identity)
            if ending:
                stopped_by = ending
                break
            model.train()
        t0 = time.perf_counter()
        x, y = v["train"].batch(B, T, batches)                     # (B, T) each
        loss, _, _ = training_step(model, optimizer, x.to(device), y.to(device), lr_at(step, tcfg), tcfg.grad_clip)
        train_seconds += time.perf_counter() - t0
        recent.append(loss)
        step += 1
    if finished is not None:                                       # resumed after the last evaluation: nothing left to train
        stopped_by = finished
    cpu_seconds = sum(os.times()[:2]) - cpu_before
    wall_loop = time.time() - started

    model.load_state_dict(best["state"])                           # the checkpoint dev liked best
    scores = {name: score(v[name]) for name in EVAL_VIEWS}
    save_scores(out / f"{stem}.npz", scores)
    final = {name: s.summary() for name, s in scores.items()}

    mem = cfg["memorisation"]
    table = train_hash_table(cfg, train_bytes)
    n_new = math.ceil(mem["sample_bytes"] * v["train"].n_tokens / max(1, v["train"].n_bytes))
    start = torch.full((mem["samples"], 1), tok.eot_id, dtype=torch.long, device=device)
    samples = ce.sample(model, start, n_new, torch.Generator().manual_seed(cfg["seed"] + 1)).cpu().numpy()
    sample_hashes = np.concatenate([ce.window_hashes(ce.to_symbols(tok, row), mem["window_bytes"]) for row in samples])
    byte_val = stream.TokenStream(dataset_dir(cfg) / "tokens" / "bytes" / "val", cfg["eval_bytes"]).array()
    memorisation = {
        "window_bytes": mem["window_bytes"],
        "sample_copy_rate": round(ce.copy_rate(sample_hashes, table), 4),
        "sample_windows": int(len(sample_hashes)),
        "natural_copy_rate_val": round(ce.copy_rate(ce.window_hashes(byte_val, mem["window_bytes"]), table), 4),
        "recall_train": ce.recall_probe(model, v["train"], T // 2, T // 2, mem["recall_chunks"], device),
        "recall_val": ce.recall_probe(model, v["val"], T // 2, T // 2, mem["recall_chunks"], device),
    }
    steps_run = step
    result = {
        "arm": {"tokenizer": tokenizer, "train_bytes": train_bytes, "model": model_name},
        "model": {**{k: m[k] for k in MODEL_KEYS}, "vocab_size": tok.vocab_size, "parameters": model.num_parameters()},
        "training": {k: m[k] for k in ("batch_size", "steps", "learning_rate", "min_lr", "warmup_steps", "weight_decay",
                                         "grad_clip", "eval_interval", "patience")},
        "seed": cfg["seed"], "device": str(device), "torch": torch.__version__,
        "train_tokens": v["train"].n_tokens, "train_chunks": v["train"].n_chunks,
        "train_companies": int(len(np.unique(v["train"].chunk_cik))),
        "passes_over_train": round(steps_run * B * T / v["train"].n_tokens, 2),
        "steps_run": steps_run, "best_step": best["step"], "stopped_by": stopped_by,
        "checkpoints": {"best": str(ckpt / "best.pt"), "latest": str(ckpt / "latest.pt"), "resumed_from_step": resumed_from},
        "initial": {"dev_loss_per_token": history[0]["dev_loss_per_token"], "ln_vocab": round(math.log(tok.vocab_size), 4)},
        "history": history, "final": final,
        "gap_val_minus_train": round(final["val"]["bits_per_byte"] - final["train_eval"]["bits_per_byte"], 4),
        "gap_val_minus_val_seen": round(final["val"]["bits_per_byte"] - final["val_seen"]["bits_per_byte"], 4),
        "memorisation": memorisation,
        "sample": tok.decode(samples[0].tolist())[:400],
        "hardware": {
            "train_seconds": round(train_seconds, 1), "steps_per_second": round(steps_run / max(train_seconds, 1e-9), 2),
            "tokens_per_second": round(steps_run * B * T / max(train_seconds, 1e-9)),
            "cpu_cores_used_in_loop": round(cpu_seconds / max(wall_loop, 1e-9), 2),
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
            "mps_driver_mb": round(torch.mps.driver_allocated_memory() / 1e6, 1) if device.type == "mps" else None,
            "total_seconds": round(time.time() - started, 1),
        },
    }
    (out / f"{stem}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"[{stem}] done: val {final['val']['bits_per_byte']:.4f} bits/byte, best step {best['step']}, "
          f"stopped by {stopped_by}, {result['hardware']['total_seconds']} s", flush=True)
    return result


# ---------------------------------------------------------------- baselines
def run_baseline(cfg: dict, tokenizer: str, train_bytes: int) -> dict:
    started = time.time()
    out = out_dir(cfg)
    stem = f"baseline_{tokenizer}_{size_label(train_bytes)}"
    v = views(cfg, tokenizer, train_bytes)
    vocab = v["train"].vocab_size
    t0 = time.perf_counter()
    model = HashedNGram(cfg["ngram"]["max_order"][tokenizer], vocab).fit(v["train"].array())
    fit_seconds = time.perf_counter() - t0
    picked = choose(model, v["dev"].array(), discounts=tuple(cfg["ngram"]["discounts"]))     # order and discount: on dev
    settings = {"unigram": picked["per_order"][1], "bigram": picked["per_order"].get(2, picked["per_order"][1]),
                "ngram": picked["best"]}
    rows: dict[str, dict] = {"uniform": {name: ce.score_stream(v[name], ce.uniform_token_nll(vocab)).summary(draws=200)
                                         for name in EVAL_VIEWS}}
    for label, setting in settings.items():
        scores = {name: ce.score_stream(v[name], lambda seg: ce.ngram_token_nll(model, seg, setting["order"],
                                                                                setting["discount"]))
                  for name in EVAL_VIEWS}
        rows[label] = {name: s.summary() for name, s in scores.items()}
        rows[label]["order"], rows[label]["discount"] = setting["order"], setting["discount"]
        if label == "ngram":
            save_scores(out / f"{stem}.npz", scores)
    result = {"baseline": {"tokenizer": tokenizer, "train_bytes": train_bytes}, "vocab_size": vocab,
              "train_tokens": v["train"].n_tokens, "max_order": model.order,
              "dev_loss_by_order": {str(k): round(r["dev_loss"], 4) for k, r in picked["per_order"].items()},
              "rows": rows, "table_size": model.size(), "fit_seconds": round(fit_seconds, 1),
              "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),
              "total_seconds": round(time.time() - started, 1)}
    (out / f"{stem}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"[{stem}] done: val {rows['ngram']['val']['bits_per_byte']:.4f} bits/byte at order {rows['ngram']['order']}, "
          f"{result['total_seconds']} s", flush=True)
    return result


def run_data(cfg: dict, train_bytes: int) -> dict:
    """What the evaluation text shares with this training prefix before any model exists."""
    out = out_dir(cfg)
    data = dataset_dir(cfg)
    table = train_hash_table(cfg, train_bytes)
    digest = lambda text: hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    train_chunks = {digest(r["text"]) for r in stream.iter_chunks(data / "chunks" / "train", train_bytes)}
    result = {"train_bytes": train_bytes, "train_chunks": len(train_chunks), "window_bytes": cfg["memorisation"]["window_bytes"],
              "distinct_train_windows": int(len(np.unique(table))), "views": {}}
    for name in ("dev", "val", "val_seen"):
        view = stream.TokenStream(data / "tokens" / "bytes" / name, cfg["eval_bytes"])
        chunks = list(stream.iter_chunks(data / "chunks" / name, cfg["eval_bytes"]))
        copies = [r for r in chunks if digest(r["text"]) in train_chunks]
        result["views"][name] = {
            "chunks": len(chunks), "companies": len({r["cik"] for r in chunks}),
            "natural_copy_rate": round(ce.copy_rate(ce.window_hashes(view.array(), cfg["memorisation"]["window_bytes"]), table), 4),
            "chunks_identical_to_a_training_chunk": len(copies),
            "bytes_identical_share": round(sum(len(r["text"].encode()) for r in copies) / max(1, view.n_bytes), 5)}
    (out / f"data_{size_label(train_bytes)}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"[data_{size_label(train_bytes)}] natural copy rate on val: {result['views']['val']['natural_copy_rate']}", flush=True)
    return result


# --------------------------------------------------------------- repetition
REPETITION_GROUPS = (("under 5%", 0.0, 0.05), ("5% to 50%", 0.05, 0.5), ("50% or more", 0.5, 1.01))
MIN_COMPANIES_FOR_AN_INTERVAL = 5


def run_repetition(cfg: dict, tokenizer: str, train_bytes: int, group_bytes: int | None = None) -> dict:
    """
    Where does each model win? Filings repeat one another, and a count model
    with a long context predicts a repeated sentence almost for free, while a
    small network cannot store the training text. So one average over all of
    val can hide two different results.

    Every chunk of val and val_seen is put into one of three groups by the share
    of its 50-byte windows that also occur in the training text (the groups were
    fixed before looking at any model). Every finished model of this tokenizer
    and training size found in the output folder is scored inside each group, on
    the same chunks, and each GPT is compared with the n-gram as a paired
    difference. A group with fewer than five companies gets no interval.

    group_bytes: "the training text" that defines the groups is its first
    group_bytes (default: the text these models were trained on). Giving the
    LARGER prefix of another training size puts the models of both sizes on
    identical groups of chunks, so they can be compared on text that none of
    them could have copied (prefixes are nested: new to 100 MB is new to 10 MB).

    Reads finished results only: nothing is trained and nothing is re-scored.
    """
    out = out_dir(cfg)
    label, width = size_label(train_bytes), cfg["memorisation"]["window_bytes"]
    group_bytes = group_bytes or train_bytes
    baseline = f"baseline_{tokenizer}_{label}"
    if not (out / f"{baseline}.npz").exists():
        raise SystemExit(f"{baseline} has not been run yet")
    stems = [baseline] + sorted(path.stem for path in out.glob(f"arm_{tokenizer}_{label}_*.npz"))
    table = train_hash_table(cfg, group_bytes)
    result = {"tokenizer": tokenizer, "train_bytes": train_bytes, "groups_defined_by_bytes": group_bytes,
              "window_bytes": width, "models": stems, "views": {}}
    for name in ("val", "val_seen"):
        view = stream.TokenStream(dataset_dir(cfg) / "tokens" / "bytes" / name, cfg["eval_bytes"])
        windows, hits = ce.chunk_window_hits(view, table, width)                 # (K,), (K,)
        share = hits / np.maximum(windows, 1)                                    # (K,) a chunk without windows counts as new
        scores = {stem: load_score(out / f"{stem}.npz", name) for stem in stems}
        for stem, score in scores.items():
            if not (np.array_equal(score.chunk_bytes, view.chunk_bytes) and np.array_equal(score.chunk_cik, view.chunk_cik)):
                raise ValueError(f"{stem} was not scored on the chunks of the {name} view")
        groups = []
        for group, low, high in REPETITION_GROUPS:
            keep = (share >= low) & (share < high)
            row = {"group": group, "chunks": int(keep.sum()), "companies": len(np.unique(view.chunk_cik[keep])),
                   "bytes": int(view.chunk_bytes[keep].sum()),
                   "share_of_bytes": round(float(view.chunk_bytes[keep].sum() / view.n_bytes), 4),
                   "copy_rate": round(float(hits[keep].sum() / max(1, windows[keep].sum())), 4),
                   "bits_per_byte": {}, "gpt_minus_ngram": {}}
            if keep.any():
                for stem in stems:
                    part = scores[stem].subset(keep)
                    row["bits_per_byte"][stem] = round(part.bits_per_byte, 4)
                    if stem != baseline:
                        paired = ce.paired_difference(part, scores[baseline].subset(keep))
                        if row["companies"] < MIN_COMPANIES_FOR_AN_INTERVAL:
                            paired = {"difference": paired["difference"], "ci95": None, "a_better": False, "b_better": False}
                        row["gpt_minus_ngram"][stem] = paired
            groups.append(row)
        result["views"][name] = {"chunks": view.n_chunks, "copy_rate": round(float(hits.sum() / max(1, windows.sum())), 4),
                                 "groups": groups}
    name = f"repetition_{tokenizer}_{label}" + ("" if group_bytes == train_bytes else f"_by_{size_label(group_bytes)}")
    (out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(repetition_markdown(result), flush=True)
    return result


def repetition_markdown(result: dict) -> str:
    short = lambda stem: stem.split("_", 3)[-1] if stem.startswith("arm_") else "n-gram"
    lines = []
    for name, view in result["views"].items():
        trained_on = ("" if result["groups_defined_by_bytes"] == result["train_bytes"]
                      else f" Models trained on its first {size_label(result['train_bytes'])}.")
        lines += ["", f"{name}: {view['copy_rate']:.1%} of its {result['window_bytes']}-byte windows also occur in the "
                      f"{size_label(result['groups_defined_by_bytes'])} of training text.{trained_on} Bits per byte by group:", "",
                  "| windows also in training | chunks | companies | share of bytes | "
                  + " | ".join(short(s) for s in result["models"]) + " | "
                  + " | ".join(f"{short(s)} minus n-gram [95%]" for s in result["models"][1:]) + " |",
                  "|---|---:|---:|---:|" + "---:|" * (2 * len(result["models"]) - 1)]
        for g in view["groups"]:
            cells = [f"{g['bits_per_byte'][s]:.3f}" if s in g["bits_per_byte"] else "" for s in result["models"]]
            for s in result["models"][1:]:
                d = g["gpt_minus_ngram"].get(s)
                cells.append("" if d is None else f"{d['difference']:+.3f}" if d["ci95"] is None
                             else f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")
            lines.append(f"| {g['group']} | {g['chunks']} | {g['companies']} | {g['share_of_bytes']:.1%} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------- orchestration
def parts(cfg: dict) -> list[tuple[str, list[str]]]:
    """Every part of the study as (result file stem, command-line arguments), smallest data first."""
    todo = []
    for n in cfg["train_bytes"]:
        todo.append((f"data_{size_label(n)}", ["--data", str(n)]))
        for tok in cfg["tokenizers"]:
            todo.append((f"baseline_{tok}_{size_label(n)}", ["--baseline", f"{tok}:{n}"]))
        for name in cfg["models"]:
            for tok in cfg["tokenizers"]:
                todo.append((f"arm_{tok}_{size_label(n)}_{name}", ["--arm", f"{tok}:{n}:{name}"]))
    return todo


def run_all(cfg: dict, config_path: Path, in_process: bool = False) -> list[str]:
    out = out_dir(cfg)
    ran = []
    for stem, args in parts(cfg):
        if (out / f"{stem}.json").exists():
            continue
        if in_process:
            main(["--config", str(config_path), *args, "--resume"])
        else:
            code = subprocess.call([sys.executable, "-m", "research.llm_lab.training.scaling_study",
                                    "--config", str(config_path), *args, "--resume"])
            if code != 0:
                print(f"[{stem}] FAILED with exit code {code}; continuing with the next part", flush=True)
                continue
        ran.append(stem)
    return ran


def memory_estimate(params: int, m: dict, vocab: int) -> int:
    """
    Bytes needed to train, in 32-bit floats (4 bytes each). Four parts:
      weights + gradients + Adam's two running averages    16 bytes per parameter
      the vectors flowing through the blocks               B*T*D per tensor, about 12 kept per block
      the attention tables                                 B*H*T*T per block, about 3 kept (the T-squared term)
      the scores over the vocabulary                       B*T*V, about 3 copies (the V term)
    The last two are easy to forget and dominate once T or V is large.
    """
    B, T, D, L, H = m["batch_size"], m["block_size"], m["n_embd"], m["n_layer"], m["n_head"]
    return params * 16 + 4 * (B * T * D * L * 12 + B * H * T * T * L * 3 + B * T * vocab * 3)


def plan(cfg: dict) -> str:
    lines = [cfg["question"], "",
             f"{'run':<28}{'parameters':>12}{'train tokens':>14}{'passes':>8}{'memory est.':>13}  device"]
    data = dataset_dir(cfg)
    for n in cfg["train_bytes"]:
        for name, m in cfg["models"].items():
            for tok in cfg["tokenizers"]:
                view = stream.TokenStream(data / "tokens" / tok / "train", n)
                model = QuantMindNanoGPT(GPTConfig(vocab_size=view.vocab_size, **{k: m[k] for k in MODEL_KEYS}))
                params = model.num_parameters()
                memory = memory_estimate(params, m, view.vocab_size)
                passes = m["steps"] * m["batch_size"] * m["block_size"] / view.n_tokens
                lines.append(f"{tok + ' ' + size_label(n) + ' ' + name:<28}{params:>12,}{view.n_tokens:>14,}{passes:>8.1f}"
                             f"{memory / 1e6:>10.0f} MB  {m['device']}")
    return "\n".join(lines)


def benchmark(cfg: dict, steps: int = 30) -> dict:
    """Measured steps per second for every model and tokenizer on each device (a few warm-up steps are not timed)."""
    data = dataset_dir(cfg)
    rows = {}
    for name, m in cfg["models"].items():
        for tok in cfg["tokenizers"]:
            view = stream.TokenStream(data / "tokens" / tok / "train", 1_000_000)
            for device_name in ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",):
                device = torch.device(device_name)
                torch.manual_seed(0)
                model = QuantMindNanoGPT(GPTConfig(vocab_size=view.vocab_size, **{k: m[k] for k in MODEL_KEYS})).to(device)
                tcfg = TrainConfig(batch_size=m["batch_size"], steps=steps, learning_rate=m["learning_rate"])
                optimizer = make_optimizer(model, tcfg)
                g = torch.Generator().manual_seed(0)
                for i in range(steps + 5):
                    if i == 5:
                        t0 = time.perf_counter()
                    x, y = view.batch(m["batch_size"], m["block_size"], g)
                    training_step(model, optimizer, x.to(device), y.to(device), 1e-4, 1.0)
                rate = steps / (time.perf_counter() - t0)
                rows[f"{name} {tok} {device_name}"] = round(rate, 2)
                print(f"{name:<6} {tok:<8} {device_name:<4} {rate:>7.2f} steps/s  "
                      f"{rate * m['batch_size'] * m['block_size']:>10,.0f} tokens/s", flush=True)
    (out_dir(cfg) / "benchmark.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    return rows


# ------------------------------------------------------------------ summary
def summarise(cfg: dict) -> dict:
    """
    Collect whatever parts are finished into summary.json and summary.md. A config that
    writes into another study's folder (its "out") gets summary_<its name>.*, so that
    two configs sharing a folder never replace each other's tables.
    """
    out = out_dir(cfg)
    read = lambda stem: json.loads((out / f"{stem}.json").read_text()) if (out / f"{stem}.json").exists() else None
    table, comparisons, missing = [], [], []
    for n in cfg["train_bytes"]:
        label = size_label(n)
        best_ngram = None
        for tok in cfg["tokenizers"]:
            base = read(f"baseline_{tok}_{label}")
            if base is None:
                missing.append(f"baseline_{tok}_{label}")
                continue
            for kind in ("uniform", "unigram", "bigram", "ngram"):
                row = base["rows"][kind]
                name = {"ngram": f"Kneser-Ney order {row.get('order')}"}.get(kind, kind)
                table.append({"train": label, "tokenizer": tok, "model": name, "parameters": None,
                              **{f"{v}_bpb": row[v]["bits_per_byte"] for v in EVAL_VIEWS}, "val_ci95": row["val"]["ci95"],
                              "seconds": base["fit_seconds"] if kind == "ngram" else None})
            score = load_score(out / f"baseline_{tok}_{label}.npz", "val")
            if best_ngram is None or score.bits_per_byte < best_ngram[1].bits_per_byte:
                best_ngram = (f"{tok} Kneser-Ney", score)
        for tok in cfg["tokenizers"]:
            for name in cfg["models"]:
                stem = f"arm_{tok}_{label}_{name}"
                arm = read(stem)
                if arm is None:
                    missing.append(stem)
                    continue
                f = arm["final"]
                table.append({"train": label, "tokenizer": tok, "model": f"GPT {name}", "parameters": arm["model"]["parameters"],
                              **{f"{v}_bpb": f[v]["bits_per_byte"] for v in EVAL_VIEWS}, "val_ci95": f["val"]["ci95"],
                              "seconds": arm["hardware"]["train_seconds"], "steps_per_second": arm["hardware"]["steps_per_second"],
                              "steps_run": arm["steps_run"], "best_step": arm["best_step"], "stopped_by": arm["stopped_by"],
                              "passes": arm["passes_over_train"], "device": arm["device"],
                              "peak_rss_mb": arm["hardware"]["peak_rss_mb"], "mps_driver_mb": arm["hardware"]["mps_driver_mb"],
                              "sample_copy_rate": arm["memorisation"]["sample_copy_rate"],
                              "natural_copy_rate": arm["memorisation"]["natural_copy_rate_val"],
                              "recall_train": arm["memorisation"]["recall_train"].get("token_match"),
                              "recall_val": arm["memorisation"]["recall_val"].get("token_match")})
                if best_ngram is not None:
                    paired = ce.paired_difference(load_score(out / f"{stem}.npz", "val"), best_ngram[1])
                    comparisons.append({"train": label, "a": f"{tok} GPT {name}", "b": best_ngram[0], **paired})
    summary = {"question": cfg["question"], "rows": table, "gpt_minus_best_ngram_on_val": comparisons, "missing": missing}
    stem = "summary" if out.name == cfg["name"] else f"summary_{cfg['name']}"
    (out / f"{stem}.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out / f"{stem}.md").write_text(markdown(summary) + "\n", encoding="utf-8")
    return summary


def markdown(summary: dict) -> str:
    fmt = lambda x, spec=".3f": "" if x is None else format(x, spec)
    lines = ["Bits per byte (lower is better). val = unseen companies, later year; val_seen = training companies, later year.",
             "", "| train | tokenizer | model | parameters | train | dev | val [95%] | val_seen | steps (best) | stop | passes | s |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in summary["rows"]:
        steps = f"{r['steps_run']} ({r['best_step']})" if r.get("steps_run") is not None else ""
        lines.append(f"| {r['train']} | {r['tokenizer']} | {r['model']} | {fmt(r['parameters'], ',')} | {fmt(r['train_eval_bpb'])} | "
                     f"{fmt(r['dev_bpb'])} | {fmt(r['val_bpb'])} [{fmt(r['val_ci95'][0])}, {fmt(r['val_ci95'][1])}] | "
                     f"{fmt(r['val_seen_bpb'])} | {steps} | {r.get('stopped_by', '')} | {fmt(r.get('passes'), '.1f')} | "
                     f"{fmt(r.get('seconds'), '.0f')} |")
    lines += ["", "GPT minus the best n-gram of the same training size, on val (negative = the GPT is better):", "",
              "| train | GPT | n-gram | difference | 95% interval | clear? |", "|---|---|---|---:|---|---|"]
    for c in summary["gpt_minus_best_ngram_on_val"]:
        verdict = "GPT better" if c["a_better"] else "n-gram better" if c["b_better"] else "not separable"
        lines.append(f"| {c['train']} | {c['a']} | {c['b']} | {c['difference']:+.3f} | [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}] | {verdict} |")
    if summary["missing"]:
        lines += ["", "Not finished yet: " + ", ".join(summary["missing"])]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3 scaling study.")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--all", action="store_true", help="run every part that has no result file yet")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--arm", help="tokenizer:train_bytes:model")
    parser.add_argument("--baseline", help="tokenizer:train_bytes")
    parser.add_argument("--data", type=int, help="train_bytes")
    parser.add_argument("--resume", action="store_true", help="an --arm run continues from its latest.pt if there is one")
    parser.add_argument("--repetition", help="tokenizer:train_bytes[:group_bytes]; splits val by how much of it repeats "
                                             "the training text (group_bytes: define the groups by a larger training prefix)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    test_dir = dataset_dir(cfg) / "chunks" / "test"
    opened_before = len(locked.access_log(test_dir)) if locked.is_sealed(test_dir) else 0
    if args.plan:
        print(plan(cfg))
    if args.benchmark:
        benchmark(cfg)
    if args.data is not None:
        run_data(cfg, args.data)
    if args.baseline:
        tok, n = args.baseline.split(":")
        run_baseline(cfg, tok, int(n))
    if args.arm:
        tok, n, name = args.arm.split(":")
        run_arm(cfg, tok, int(n), name, resume=args.resume)
    if args.all:
        run_all(cfg, Path(args.config))
    if args.summary or args.all:
        print(markdown(summarise(cfg)))
    if args.repetition:
        tok, n, *group = args.repetition.split(":")
        run_repetition(cfg, tok, int(n), int(group[0]) if group else None)
    if locked.is_sealed(test_dir) and len(locked.access_log(test_dir)) != opened_before:
        raise SystemExit("the sealed test set was opened during this run; that must never happen here")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
