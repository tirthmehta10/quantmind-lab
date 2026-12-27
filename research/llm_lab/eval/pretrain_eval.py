"""
Phase 4B evaluation: the pretrained GPT against its baselines, on the Phase 3 evaluation text.

    .venv-research/bin/python -m research.llm_lab.eval.pretrain_eval --all
    .venv-research/bin/python -m research.llm_lab.eval.pretrain_eval --only score curve report

THE SAME TEXT AND SCORING AS PHASE 3 (E09). The views are those of
training/scaling_study.views with the 100 MB study's settings: the first 2 MB
of train (train_eval), of dev, of val (59 companies, none of them in the
training text, 2019) and of val_seen (2019 text of companies that are in the
training text). Every token is scored exactly once with at least T/2 tokens of
context (corpus_eval.gpt_token_nll, stride T/2), in bits per byte, with
company bootstrap intervals and paired differences (corpus_eval). The views
are identical to E09's, so the per-chunk scores Phase 3 saved compare with
these chunk for chunk; paired_difference refuses any pair that is not.

THE PARTS (each writes into artifacts/eval/phase_4b/)
    ngram         Kneser-Ney, order 8, fitted to the same 120 MB the GPT read: scaling_study.run_baseline,
                  unchanged (order and discount chosen on the dev view). Measured for these 120 MB: 140 s,
                  5.27 GB resident at most, 8.32 GB peak memory footprint (E09: 5.5 GB at peak for 100 MB)
    score         the untrained model (the run's step-0 weights, rebuilt from seed 1337), best.pt and the
                  final checkpoint on the four views, and the paired differences
    curve         val bits per byte at every kept checkpoint: the learning curve on unseen companies
    repetition    scaling_study.run_repetition: the E11 groups, defined by the 120 MB of training text
    memorisation  copy rate of free samples; recall probes on train and val; recall on training chunks
                  the run predicted in full against training chunks it never reached (training/coverage.py)
    context       loss by position in the window (different tokens at each position, so not paired), and
                  val bits per byte with the context cut to 64, 256 and 1,024 tokens, same weights, each
                  paired with the full window on the same tokens
    inside        the token embedding before and after training: rows never read as an input (replayed with
                  training/coverage.py) against the decay product of the schedule, how far the other rows
                  moved, nearest neighbours of probe words; and where each attention head looks on val
                  (distance, previous token, first token, entropy), untrained against final
    bench         the benchmark's 28 development scenarios (bench/runner.py), answer mode and multiple
                  choice, each verdict sorted into one kind (kind_of): context overflow, formatting,
                  unsupported claim, numerical reasoning, evidence, correct. Then what the model would
                  write first after each whole prompt (first_token: p(end-of-text) and the top tokens),
                  and one DIAGNOSTIC that is not a benchmark result: the scenarios again with
                  end-of-text forbidden
    report        evaluation.md from the parts' JSON files

Shapes: T the window, V the vocabulary, K chunks of a view, S probed chunks, b windows per batch.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from research.llm_lab.data import stream
from research.llm_lab.eval import corpus_eval as ce
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.bpe import BPETokenizer
from research.llm_lab.training import checkpointing as ck
from research.llm_lab.training import coverage as cv
from research.llm_lab.training import pretrain as pt
from research.llm_lab.training import scaling_study as ss

LAB = Path(__file__).resolve().parents[1]
TOKENIZER = "bpe4096"
TRAIN_BYTES = 120_000_000           # the token files' budget: all 32,942 chunks (119,999,482 bytes), the GPT's train view
LABEL = ss.size_label(TRAIN_BYTES)  # "120MB"
OUT = LAB / "artifacts" / "eval" / "phase_4b"
RUN = LAB / "artifacts" / "checkpoints" / "pretrain_nano_2048"
CONFIG = pt.DEFAULT_CONFIG          # the run's config (--config): Phase 4C passes configs/pretrain_nano_2048_b1.json
NGRAM_DIR: Path | None = None       # where the 120 MB n-gram's scores are (--ngram-dir); None: OUT. Phase 4C reuses Phase 4B's
PHASE3 = LAB / "artifacts" / "eval" / "scaling_study_100mb"
PHASE3_STEMS = {"ngram_100MB": "baseline_bpe4096_100MB", "phase3_nano_100MB": "arm_bpe4096_100MB_nano_long"}
MODELS = ("untrained", "best", "final")
SCORE_BATCH = 8                     # windows of 2,048 per forward pass when scoring: logits (8, 2048, 4096) fp32 = 268 MB
CONTEXTS = (64, 256, 1024, 2048)
POSITION_BUCKETS = ((0, 1), (1, 4), (4, 16), (16, 64), (64, 256), (256, 1024), (1024, 2048))
RECALL = ((32, 32), (256, 64))      # (prompt tokens, new tokens); the first is E09's setting
RECALL_CHUNKS = 32
BENCH_LIMIT: int | None = None      # --bench-limit: only the first N scenarios (a dry run), else all of them
PARTS = ("ngram", "score", "curve", "repetition", "memorisation", "context", "inside", "bench", "figures", "report")


# --------------------------------------------------------------------------- #
#  Settings, models, scores
# --------------------------------------------------------------------------- #
def study() -> dict:
    """The 100 MB study's settings (views, n-gram, memorisation), writing into OUT."""
    # absolute: scaling_study.out_dir reads a relative "out" as inside the lab, not the working directory
    return {**ss.load_config(LAB / "configs" / "scaling_study_100mb.json"), "name": OUT.name, "out": str(Path(OUT).resolve())}


def run_config():
    return pt.load_config(CONFIG)


def ngram_dir() -> Path:
    return NGRAM_DIR or OUT


def replay(view, model_cfg, cfg, updates: int) -> list[tuple[int, int]]:
    """The (shard, start) of every window the run read in its first `updates` updates, in order (its draw size included)."""
    return cv.run_windows(view, cfg.batch_size, model_cfg.block_size, updates, cfg.data_seed, cfg.draw_size)


def final_path(steps: int, run: Path | None = None) -> Path:
    """The final state: step_<steps>.pt when it was kept (--keep-every), else latest.pt."""
    run = run or RUN
    kept = run / f"step_{steps:06d}.pt"
    return kept if kept.exists() else run / "latest.pt"


def load(path: Path, device: torch.device) -> tuple[QuantMindNanoGPT, dict]:
    """A model and its checkpoint, read with the safe loader (weights only), in eval mode."""
    payload = ck.load(path)
    model = QuantMindNanoGPT(GPTConfig(**payload["model_config"]))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(), payload


def load_models(device: torch.device, run: Path | None = None) -> dict:
    run = run or RUN
    model_cfg, cfg = run_config()
    return {"untrained": pt.build_model(model_cfg, cfg.seed, device).eval(),          # the run's own step-0 weights
            "best": load(run / "best.pt", device)[0], "final": load(final_path(cfg.steps, run), device)[0]}


def gpt_scorer(model, device, block_size: int | None = None, batch_size: int | None = None):
    """token_nll(segment) for corpus_eval.score_stream: windows of block_size (default the model's), stride half of it."""
    T = block_size or model.cfg.block_size
    b = batch_size or max(SCORE_BATCH, SCORE_BATCH * model.cfg.block_size // T)       # about the same memory per batch
    return lambda segment: ce.gpt_token_nll(model, segment, T, T // 2, b, device)


def summary(score: ce.Score) -> dict:
    return {**score.summary(), "perplexity": round(math.exp(score.loss_per_token), 2)}


def same_weights(a, b) -> bool:
    """True when two models hold identical parameters (best.pt is the final state when dev improved to the end)."""
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


def selection_mask(view, ciks, positions: np.ndarray) -> np.ndarray:
    """(K,) True for the chunks of a dev PREFIX view that may choose a checkpoint: not a listed company, not a listed position."""
    keep = ~np.isin(view.chunk_cik, list(ciks))
    keep[positions[positions < view.n_chunks]] = False
    return keep


def dev_exclusions() -> tuple[list[int], np.ndarray]:
    """The run's dev exclusions: companies and chunk positions (pretrain.read_exclusions, pretrain.chunk_positions)."""
    _, cfg = run_config()
    ex = pt.read_exclusions(cfg)
    root = pt.lab_path(cfg.dataset)
    positions, _ = pt.chunk_positions(root / "chunks" / "dev", root / "tokens" / cfg.tokenizer / "dev", ex["chunk_ids"])
    return ex["ciks"], positions


# --------------------------------------------------------------------------- #
#  Parts
# --------------------------------------------------------------------------- #
def run_ngram(device=None) -> dict:
    return ss.run_baseline(study(), TOKENIZER, TRAIN_BYTES)


def run_score(device) -> dict:
    views = ss.views(study(), TOKENIZER, TRAIN_BYTES)
    scores, result = {}, {"models": {}, "model_seconds": {}}
    for name, model in load_models(device).items():
        t0 = time.perf_counter()
        scores[name] = {view: ce.score_stream(views[view], gpt_scorer(model, device)) for view in ss.EVAL_VIEWS}
        ss.save_scores(OUT / f"arm_{TOKENIZER}_{LABEL}_{name}.npz", scores[name])
        result["models"][name] = {view: summary(s) for view, s in scores[name].items()}
        result["model_seconds"][name] = round(time.perf_counter() - t0, 1)
    scores["ngram_120MB"] = {view: ss.load_score(ngram_dir() / f"baseline_{TOKENIZER}_{LABEL}.npz", view) for view in ss.EVAL_VIEWS}
    for key, stem in PHASE3_STEMS.items():
        scores[key] = {view: ss.load_score(PHASE3 / f"{stem}.npz", view) for view in ss.EVAL_VIEWS}
    for key in ("ngram_120MB", *PHASE3_STEMS):
        result["models"][key] = {view: summary(s) for view, s in scores[key].items()}
    pairs = (("final", "ngram_120MB"), ("best", "ngram_120MB"), ("final", "untrained"), ("best", "final"),
             ("final", "ngram_100MB"), ("final", "phase3_nano_100MB"), ("ngram_120MB", "ngram_100MB"))
    result["paired"] = {view: {f"{a} minus {b}": ce.paired_difference(scores[a][view], scores[b][view]) for a, b in pairs}
                        for view in ss.EVAL_VIEWS}
    ciks, positions = dev_exclusions()
    keep = selection_mask(views["dev"], ciks, positions)
    result["dev_selection_chunks"] = {"chunks": int(keep.sum()), "of": int(len(keep)),
                                      "models": {k: summary(scores[k]["dev"].subset(keep)) for k in scores},
                                      "final minus ngram_120MB": ce.paired_difference(scores["final"]["dev"].subset(keep),
                                                                                      scores["ngram_120MB"]["dev"].subset(keep))}
    return result


def run_curve(device) -> dict:
    """val bits per byte of the untrained model and of every kept checkpoint, in step order."""
    model_cfg, cfg = run_config()
    val = ss.views(study(), TOKENIZER, TRAIN_BYTES)["val"]
    per_update = cfg.batch_size * model_cfg.block_size
    rows = [{"step": 0, "checkpoint": "rebuilt from seed", **summary(ce.score_stream(
        val, gpt_scorer(pt.build_model(model_cfg, cfg.seed, device).eval(), device)))}]
    for path in sorted(RUN.glob("step_*.pt")):
        model, payload = load(path, device)
        rows.append({"step": int(payload["step"]), "checkpoint": path.name, **summary(ce.score_stream(val, gpt_scorer(model, device)))})
    for row in rows:
        row["tokens_processed"] = row["step"] * per_update
    return {"view": "val", "rows": rows}


def run_repetition(device=None) -> dict:
    """ss.run_repetition reads the n-gram's scores from OUT: a run that reuses another folder's n-gram gets a copy first."""
    import shutil
    for suffix in (".npz", ".json"):
        name = f"baseline_{TOKENIZER}_{LABEL}{suffix}"
        if ngram_dir() != OUT and not (OUT / name).exists():
            shutil.copy2(ngram_dir() / name, OUT / name)
    return ss.run_repetition(study(), TOKENIZER, TRAIN_BYTES)


def chunk_starts(view) -> np.ndarray:
    """(K,) position of each chunk's first token inside its shard's segment, in view order."""
    out = np.empty(view.n_chunks, dtype=np.int64)
    for s in np.unique(view.chunk_shard):
        rows = np.nonzero(view.chunk_shard == s)[0]
        counts = view.chunk_tokens[rows].astype(np.int64)
        out[rows] = 1 + np.concatenate([[0], np.cumsum(counts)[:-1]])          # after the shard's leading EOT
    return out


def recall_on_chunks(model, view, chunks: np.ndarray, prompt_tokens: int, new_tokens: int, device) -> dict:
    """
    corpus_eval.recall_probe on CHOSEN chunks (indices into the view's chunk
    arrays) instead of the first ones: give the model the first prompt_tokens
    of each chunk and compare its greedy continuation with the real one.
    Chunks shorter than prompt + new tokens are skipped.
    """
    need = prompt_tokens + new_tokens
    segments, shards = view.segments(), list(np.unique(view.chunk_shard))
    starts = chunk_starts(view)
    prompts, truths, used = [], [], []
    for i in chunks:
        if view.chunk_tokens[i] - 1 < need:                                     # chunk_tokens counts the closing EOT
            continue
        segment = segments[shards.index(view.chunk_shard[i])]
        piece = np.asarray(segment[starts[i]:starts[i] + need], dtype=np.int64)
        prompts.append(piece[:prompt_tokens])
        truths.append(piece[prompt_tokens:])
        used.append(int(i))
    if not prompts:
        return {"chunks": 0}
    out = ce.greedy_continue(model, torch.from_numpy(np.stack(prompts)).to(device), new_tokens).cpu().numpy()   # (S, new)
    same = out == np.stack(truths)
    run = np.where(same.all(axis=1), new_tokens, same.argmin(axis=1))
    return {"chunks": len(prompts), "prompt_tokens": prompt_tokens, "new_tokens": new_tokens,
            "token_match": round(float(same.mean()), 4), "mean_run_before_first_error": round(float(run.mean()), 2),
            "fully_reproduced": int(same.all(axis=1).sum()), "chunk_indices": used}


def run_memorisation(device) -> dict:
    cfg_s, (model_cfg, cfg) = study(), run_config()
    mem = cfg_s["memorisation"]
    root = pt.lab_path(cfg.dataset)
    tok = BPETokenizer.load(root / "tokenizers" / f"{cfg.tokenizer}.json")
    views = ss.views(cfg_s, TOKENIZER, TRAIN_BYTES)
    table = ss.train_hash_table(cfg_s, TRAIN_BYTES)                            # every 50-byte window of the 120 MB
    byte_val = stream.TokenStream(root / "tokens" / "bytes" / "val", cfg_s["eval_bytes"]).array()
    train = views["train"]
    windows = replay(train, model_cfg, cfg, cfg.steps)
    share = cv.chunk_shares(train, cv.target_counts(cv.shard_lengths(train), windows, model_cfg.block_size))   # (K,)
    result = {"window_bytes": mem["window_bytes"], "samples": mem["samples"],
              "natural_copy_rate_val": round(ce.copy_rate(ce.window_hashes(byte_val, mem["window_bytes"]), table), 4),
              "models": {}}
    models = load_models(device)
    same = same_weights(models["best"], models["final"])
    for name in ("final", "best", "untrained"):
        if name == "best" and same:
            result["models"]["best"] = {"same_weights_as": "final"}
            continue
        model = models[name]
        n_new = math.ceil(mem["sample_bytes"] * train.n_tokens / max(1, train.n_bytes))
        start = torch.full((mem["samples"], 1), tok.eot_id, dtype=torch.long, device=device)
        samples = ce.sample(model, start, n_new, torch.Generator().manual_seed(cfg_s["seed"] + 1)).cpu().numpy()
        hashes = np.concatenate([ce.window_hashes(ce.to_symbols(tok, row), mem["window_bytes"]) for row in samples])
        row = {"sample_copy_rate": round(ce.copy_rate(hashes, table), 4), "sample_windows": int(len(hashes)),
               "sample_tokens": n_new, "first_sample": tok.decode(samples[0].tolist())[:400]}
        for prompt, new in RECALL:
            row[f"recall_train_{prompt}_{new}"] = ce.recall_probe(model, train, prompt, new, RECALL_CHUNKS, device)
            row[f"recall_val_{prompt}_{new}"] = ce.recall_probe(model, views["val"], prompt, new, RECALL_CHUNKS, device)
            for label, mask in (("predicted_in_full", share == 1), ("never_predicted", share == 0)):
                long_enough = (train.chunk_tokens - 1) >= prompt + new
                chosen = np.nonzero(mask & long_enough)[0][:RECALL_CHUNKS]
                row[f"recall_train_{label}_{prompt}_{new}"] = recall_on_chunks(model, train, chosen, prompt, new, device)
        result["models"][name] = row
    result["coverage"] = {"chunks": int(len(share)), "predicted_in_full": int((share == 1).sum()), "never_predicted": int((share == 0).sum())}
    return result


@torch.no_grad()
def loss_by_position(model, view, device, byte_lengths: np.ndarray, batch_size: int = SCORE_BATCH) -> dict:
    """
    Mean loss at each position 0 .. T-1 of non-overlapping windows of T + 1
    tokens laid end to end over the view (as training windows are read: across
    chunk borders). Position t is predicted from t + 1 tokens of context.
    Returns per-position nats (T,), the target bytes per position (T,) and the windows used.
    """
    model.eval()
    T, V = model.cfg.block_size, model.cfg.vocab_size
    nats, size, windows = np.zeros(T), np.zeros(T), 0
    for segment in view.segments():
        starts = np.arange(0, len(segment) - T, T)                              # window s .. s+T needs s + T <= n - 1
        for i in range(0, len(starts), batch_size):
            idx = starts[i:i + batch_size, None] + np.arange(T)                 # (b, T)
            x = torch.from_numpy(np.asarray(segment[idx], dtype=np.int64)).to(device)
            y = np.asarray(segment[idx + 1], dtype=np.int64)                     # (b, T)
            logits, _ = model(x)                                                 # (b, T, V)
            loss = F.cross_entropy(logits.reshape(-1, V), torch.from_numpy(y).to(device).reshape(-1), reduction="none")
            nats += loss.reshape(idx.shape).sum(dim=0).cpu().numpy()
            size += byte_lengths[y].sum(axis=0)
            windows += len(idx)
    return {"nats": nats / max(1, windows), "bytes": size / max(1, windows), "windows": windows}


def buckets(per_position: dict, edges=POSITION_BUCKETS) -> list[dict]:
    """Mean nats per token and bits per byte over each range [low, high) of positions."""
    out = []
    for low, high in edges:
        n, b = per_position["nats"][low:high], per_position["bytes"][low:high]
        if len(n):
            out.append({"positions": [low, high - 1], "nats_per_token": round(float(n.mean()), 4),
                        "bits_per_byte": round(float(n.sum() / (math.log(2) * b.sum())), 4) if b.sum() else None})
    return out


def run_context(device) -> dict:
    model_cfg, cfg = run_config()
    root = pt.lab_path(cfg.dataset)
    tok = BPETokenizer.load(root / "tokenizers" / f"{cfg.tokenizer}.json")
    byte_lengths = np.asarray([len(b) for b in tok.token_bytes] + [0] * len(tok.special_tokens))
    val = ss.views(study(), TOKENIZER, TRAIN_BYTES)["val"]
    models = load_models(device)
    result = {"view": "val", "by_position": {}, "context_cut": {}}
    for name in ("final", "untrained"):
        per = loss_by_position(models[name], val, device, byte_lengths)
        result["by_position"][name] = {"windows": per["windows"], "buckets": buckets(per),
                                       "nats_by_position": [round(float(v), 4) for v in per["nats"]]}
    scores = {T: ce.score_stream(val, gpt_scorer(models["final"], device, block_size=T)) for T in CONTEXTS}
    full = max(CONTEXTS)                                                         # the window the model was trained with
    for T, s in scores.items():
        row = {"context_at_least": T // 2, **summary(s)}
        if T != full:
            row["minus_full_window"] = ce.paired_difference(s, scores[full])     # same tokens, same company draws
        result["context_cut"][str(T)] = row
    return result


# --------------------------------------------------------------------------- #
#  Inside the trained model: token embeddings and attention
# --------------------------------------------------------------------------- #
PROBES = (" revenue", " income", " increased", " decreased", " million", " fiscal", " debt", " cash", " quarter",
          " risk", " customers", " 2019")
ATTENTION_WINDOWS = 4
FREQUENCY_BANDS = ((1, 100), (100, 10_000), (10_000, 1_000_000), (1_000_000, None))


def input_counts(view, windows: list[tuple[int, int]], block_size: int, vocab_size: int) -> np.ndarray:
    """
    (V,) how many times each token id was an INPUT of the training windows.
    Input position i of a shard is read by the windows that start in i - T + 1 .. i: the same windows whose
    targets cover position i + 1 (coverage.target_counts). So the input count of i is times[i + 1].
    """
    times = cv.target_counts(cv.shard_lengths(view), windows, block_size)       # per shard, (n_s,)
    counts = np.zeros(vocab_size, dtype=np.int64)
    for segment, t in zip(view.segments(), times):
        ids = np.asarray(segment[:-1], dtype=np.int64)                          # (n_s - 1,)
        counts += np.bincount(ids, weights=t[1:], minlength=vocab_size).astype(np.int64)
    return counts


def decay_factor(cfg, updates: int) -> float:
    """What decoupled weight decay alone leaves of a weight after `updates` updates: prod_s (1 - lr(s) x wd)."""
    tc = pt.train_config(cfg)
    return math.prod(1 - pt.lr_at(s, tc) * cfg.weight_decay for s in range(updates))


def quantiles(values: np.ndarray, qs=(0.1, 0.5, 0.9)) -> dict:
    return {f"p{round(100 * q)}": round(float(np.quantile(values, q)), 4) for q in qs} if len(values) else {}


def embedding_change(e0: torch.Tensor, e1: torch.Tensor, counts: np.ndarray, factor: float) -> dict:
    """
    e0, e1: (V, D) a token embedding before and after training; counts: (V,) times each id was an input.

    A row whose token was never an input gets no gradient, so Adam's averages for it stay 0 and its Adam step
    is 0 / (0 + eps) = 0: only the decay acts, and e1 = factor x e0, up to float32 rounding. Every other row
    also moved by its gradient steps: how far (relative to its start) and how much its direction kept
    (cosine with its start), overall and by how often the token was read.
    """
    e0, e1 = e0.detach().double().cpu(), e1.detach().double().cpu()
    never, used = np.flatnonzero(counts == 0), np.flatnonzero(counts > 0)
    out = {"ids_never_input": int(len(never)), "ids_input": int(len(used)), "predicted_factor": round(factor, 6)}
    if len(never):
        r0, r1 = e0[never], e1[never]                                           # (n, D)
        fit = (r1 * r0).sum(1) / (r0 * r0).sum(1)                               # least-squares factor of each row
        residual = (r1 - factor * r0).abs().max() / r0.abs().max()
        out["never_input"] = {"factor_min": round(fit.min().item(), 6), "factor_max": round(fit.max().item(), 6),
                              "largest_residual_relative": float(f"{residual.item():.2e}")}
    if len(used):
        change = ((e1[used] - e0[used]).norm(dim=1) / e0[used].norm(dim=1)).numpy()
        keep = F.cosine_similarity(e0[used], e1[used], dim=1).numpy()
        bands = []
        for low, high in FREQUENCY_BANDS:
            sel = (counts[used] >= low) & ((counts[used] < high) if high else True)
            if sel.any():
                bands.append({"reads": [low, high], "ids": int(sel.sum()),
                              "relative_change_median": round(float(np.median(change[sel])), 4),
                              "cosine_with_start_median": round(float(np.median(keep[sel])), 4)})
        out["input"] = {"relative_change": quantiles(change), "cosine_with_start": quantiles(keep), "by_reads": bands}
    return out


def neighbours(e: torch.Tensor, tokenizer, words=PROBES, k: int = 5) -> dict:
    """For each probe word that is a single token: its k nearest tokens by cosine of their embedding rows."""
    unit = F.normalize(e.detach().double().cpu(), dim=1)                        # (V, D), rows of length 1
    out = {}
    for word in words:
        ids = tokenizer.encode(word)
        if len(ids) != 1:
            continue
        sims = unit @ unit[ids[0]]                                              # (V,)
        sims[ids[0]] = -math.inf
        top = torch.topk(sims, k)
        out[word] = [[tokenizer.decode([i]), round(s, 3)] for s, i in zip(top.values.tolist(), top.indices.tolist())]
    return out


def manual_twin(model) -> QuantMindNanoGPT:
    """The same weights in the hand-written attention, whose heads keep their weights (Head.last_weights), on the CPU."""
    twin = QuantMindNanoGPT(GPTConfig(**{**model.config_dict(), "attention": "manual"}))
    twin.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()})   # _compatible_state supplies the masks
    return twin.eval()


@torch.no_grad()
def attention_profile(model, x: torch.Tensor) -> list[dict]:
    """
    Where each head looks, on windows x (b, T), for the queries t >= 1 (position 0 can only see itself):
    distance = sum_j a_tj (t - j); the weight on the token itself (j = t), on the previous token (j = t - 1),
    on the window's first token (j = 0); the weight within 16 tokens back and 256 or more back; the entropy
    of the row in bits. Means over queries and windows, one row per (layer, head).
    """
    twin = manual_twin(model)
    twin(x.cpu())
    T = x.shape[1]
    t = torch.arange(T, dtype=torch.float64)
    back = (t[:, None] - t[None, :]).clamp(min=0)                               # (T, T): t - j where j <= t
    rows = []
    for layer, block in enumerate(twin.blocks):
        for head, h in enumerate(block.attn.heads):
            a = h.last_weights.double()[:, 1:]                                  # (b, T - 1, T): queries 1 .. T-1
            d = back[1:]
            entropy = -(a * torch.log2(a.clamp(min=1e-30))).sum(-1)
            rows.append({"layer": layer, "head": head,
                         "mean_distance": round((a * d).sum(-1).mean().item(), 1),
                         "self": round(torch.diagonal(a, offset=1, dim1=1, dim2=2).mean().item(), 4),
                         "previous": round(torch.diagonal(a, offset=0, dim1=1, dim2=2).mean().item(), 4),
                         "first": round(a[..., 0].mean().item(), 4),
                         "within_16": round((a * (d < 16)).sum(-1).mean().item(), 4),
                         "beyond_256": round((a * (d >= 256)).sum(-1).mean().item(), 4),
                         "entropy_bits": round(entropy.mean().item(), 2)})
    return rows


def first_windows(view, T: int, n: int) -> torch.Tensor:
    """(n, T) the first n non-overlapping windows of the view, laid end to end as loss_by_position reads them."""
    out = []
    for segment in view.segments():
        for s in range(0, len(segment) - T, T):
            out.append(np.asarray(segment[s:s + T], dtype=np.int64))
            if len(out) == n:
                return torch.from_numpy(np.stack(out))
    return torch.from_numpy(np.stack(out))


def run_inside(device=None) -> dict:
    """On the CPU: the embedding check of each checkpoint uses the windows of its own updates (its saved step)."""
    model_cfg, cfg = run_config()
    cpu = torch.device("cpu")
    root = pt.lab_path(cfg.dataset)
    tok = BPETokenizer.load(root / "tokenizers" / f"{cfg.tokenizer}.json")
    train = pt.TokenStream(root / "tokens" / cfg.tokenizer / "train", cfg.train_bytes)    # the view open_data trains on

    def reads(updates):
        windows = replay(train, model_cfg, cfg, updates)
        return input_counts(train, windows, model_cfg.block_size, model_cfg.vocab_size)

    untrained = pt.build_model(model_cfg, cfg.seed, cpu).eval()                 # the run's step-0 weights
    trained = {"final": load(final_path(cfg.steps, RUN), cpu), "best": load(RUN / "best.pt", cpu)}
    if same_weights(trained["best"][0], trained["final"][0]):
        del trained["best"]
    counts = reads(int(trained["final"][1]["step"]))
    result = {"input_reads": {"updates": int(trained["final"][1]["step"]), "ids_read": int((counts > 0).sum()),
                              "reads_total": int(counts.sum())},
              "never_read": [tok.decode([i]) for i in np.flatnonzero(counts == 0)][:40], "token_embedding": {}}
    for name, (model, payload) in trained.items():
        step = int(payload["step"])
        result["token_embedding"][name] = {"step": step, **embedding_change(
            untrained.token_embedding.weight, model.token_embedding.weight, reads(step), decay_factor(cfg, step))}
    result["neighbours"] = {"untrained": neighbours(untrained.token_embedding.weight, tok),
                            "final": neighbours(trained["final"][0].token_embedding.weight, tok)}
    val = ss.views(study(), TOKENIZER, TRAIN_BYTES)["val"]
    x = first_windows(val, model_cfg.block_size, ATTENTION_WINDOWS)
    result["attention"] = {"windows": int(x.shape[0]), "view": "val", "untrained": attention_profile(untrained, x),
                           "final": attention_profile(trained["final"][0], x)}
    return result


# --------------------------------------------------------------------------- #
#  The benchmark's development scenarios
# --------------------------------------------------------------------------- #
FAILURE_KINDS = {
    "formatting error": ("no_answer_line", "unreadable_answer", "no_evidence_line", "missing_calculation", "unrecognised_line",
                         "repeated_field", "combined_fields", "empty_field", "ambiguous_answer", "malformed_evidence", "unit_conflict"),
    "unsupported claim": ("hallucinated_answer", "ungrounded_number", "future_leak", "ignored_conflict"),
    "numerical reasoning error": ("wrong_value", "outside_tolerance", "scale_error", "percent_fraction_confusion", "sign_error",
                                  "unit_error", "wrong_period", "wrong_concept", "wrong_formula", "split_mismatch",
                                  "missing_dividend", "stale_value", "superseded_value", "calculation_error",
                                  "inconsistent_calculation", "wrong_label", "wrong_date", "wrong_row", "missing_member",
                                  "extra_member", "unnecessary_abstention"),
    "evidence error": ("missing_evidence", "fabricated_evidence", "irrelevant_evidence", "future_evidence",
                       "wrong_period_evidence", "superseded_evidence", "corrupted_evidence"),
}
KINDS = ("context overflow", *FAILURE_KINDS, "correct", "other")


def kind_of(verdict) -> str:
    """
    One kind per scenario. Blocked first (the model never saw the question),
    then a pass, then the first failing group in the order of FAILURE_KINDS:
    without a readable answer line nothing else can be checked, an answer
    the inputs cannot give is a claim before it is a calculation, and an
    evidence fault alone comes last.
    """
    codes = verdict.codes()
    if "context_overflow" in codes:
        return "context overflow"
    if verdict.passed:
        return "correct"
    for kind, members in FAILURE_KINDS.items():
        if any(code in members for code in codes):
            return kind
    return "other"


@torch.no_grad()
def first_token(model, tokenizer, window: int, scenarios, vault, reserve: int, k: int = 3) -> list[dict]:
    """
    What the model would write first after each whole prompt: p(end-of-text) and its k most probable tokens,
    read from the same ids model_solver gives it (context.require_fit, so nothing is cut), with the vault
    sealed. A prompt that does not fit is reported as blocked. One forward pass per scenario: (1, t) -> (1, t, V).
    """
    from research.llm_lab.bench import context
    model.eval()
    rows = []
    with vault.sealed():
        for s in scenarios:
            try:
                ids = context.require_fit(s, tokenizer, window, reserve)
            except context.ContextOverflow:
                rows.append({"scenario": s.id, "blocked": True})
                continue
            logits, _ = model(torch.tensor([ids]))                                  # (1, t, V)
            p = torch.softmax(logits[0, -1].double(), dim=-1)                       # (V,)
            top = torch.topk(p, k)
            name = lambda i: "<end of text>" if i == tokenizer.eot_id else tokenizer.decode([i])
            rows.append({"scenario": s.id, "prompt_tokens": len(ids), "p_end_of_text": round(float(p[tokenizer.eot_id]), 4),
                         "top": [[name(int(i)), round(float(v), 4)] for v, i in zip(top.values, top.indices)]})
    return rows


def answer_rows(answer, scenarios) -> list[dict]:
    rows = []
    for s in scenarios:
        v, strict = answer.verdicts[s.id], answer.strict[s.id]
        rows.append({"scenario": s.id, "category": s.category, "kind": kind_of(v), "kind_strict": kind_of(strict),
                     "codes": v.codes(), "codes_strict": strict.codes(), "score": v.score, "output": answer.outputs[s.id][:300],
                     "context": answer.contexts.get(s.id)})
    return rows


def run_bench(device=None) -> dict:
    """
    Every development scenario, answer mode and multiple choice, for best.pt and (when it differs) the final
    state. Then one DIAGNOSTIC, never a benchmark result: the same scenarios with end-of-text forbidden
    (model_solver end_of_text="forbid"), so a model that would stop at once has to write, and what it writes
    can be sorted into kinds of error.
    """
    from research.llm_lab.bench import runner, schema, solvers

    scenarios, vault = schema.load_suite()
    scenarios = scenarios[:BENCH_LIMIT] if BENCH_LIMIT else scenarios
    _, cfg = run_config()
    tokenizer = pt.lab_path(cfg.dataset) / "tokenizers" / f"{cfg.tokenizer}.json"
    paths = {f"{RUN.name}:best": RUN / "best.pt", f"{RUN.name}:final": final_path(cfg.steps, RUN)}
    models = load_models(torch.device("cpu"))
    names = list(paths)[:1] if same_weights(models["best"], models["final"]) else list(paths)   # identical: run once
    result = {"scenarios": len(scenarios), "runs": {}}
    for name in names:
        solver = solvers.model_solver(name, paths[name], tokenizer)            # strict: a prompt that does not fit is blocked
        answer = runner.run(solver, scenarios, vault)
        choice = runner.run_choice(solver, scenarios, vault)
        audits = list(answer.contexts.values())
        rows = answer_rows(answer, scenarios)
        result["runs"][name] = {
            "about": solver.about, "seconds": round(answer.seconds, 1), "blocked": len(answer.blocked),
            "prompts_fit": sum(1 for a in audits if a.get("fits")), "audits": len(audits),
            "largest_prompt_tokens": max((a.get("tokens") or 0) for a in audits) if audits else None,
            "passed": answer.passed(), "strict_passed": answer.strict_passed(),
            "kinds": {k: sum(r["kind"] == k for r in rows) for k in KINDS},
            "kinds_strict": {k: sum(r["kind_strict"] == k for r in rows) for k in KINDS},
            "choice": runner.summarize(choice, scenarios), "rows": rows}
    model, tok, window = solvers.load_model(paths[names[0]], tokenizer)
    first = first_token(model, tok, window, scenarios, vault, solvers.NEW_TOKENS_BPE)
    read_rows = [r for r in first if not r.get("blocked")]
    p = sorted(r["p_end_of_text"] for r in read_rows)
    result["first_token"] = {
        "checkpoint": names[0], "scenarios": len(first), "read": len(read_rows),
        "end_of_text_most_probable": sum(r["top"][0][0] == "<end of text>" for r in read_rows),
        "p_end_of_text": {"min": p[0], "median": float(np.median(p)), "max": p[-1]} if p else None, "rows": first}
    name = names[-1]
    solver = solvers.model_solver(name, paths[name], tokenizer, end_of_text="forbid")
    answer = runner.run(solver, scenarios, vault)
    rows = answer_rows(answer, scenarios)
    result["diagnostic_end_of_text_forbidden"] = {
        "checkpoint": name, "about": solver.about, "seconds": round(answer.seconds, 1), "passed": answer.passed(),
        "kinds": {k: sum(r["kind"] == k for r in rows) for k in KINDS},
        "codes": {c: sum(c in r["codes"] for r in rows) for c in sorted({c for r in rows for c in r["codes"]})},
        "rows": rows}
    return result


# --------------------------------------------------------------------------- #
#  Figures for the learning guide
# --------------------------------------------------------------------------- #
FIGURES = LAB / "docs" / "guides" / "figures"
PHASE4A = LAB / "artifacts" / "eval" / "phase_4a" / "throughput.json"


def moving_mean(values: list[float], n: int) -> list[float]:
    """Mean of each value and the n - 1 before it (fewer at the start): one batch is noise."""
    out, total = [], 0.0
    for i, v in enumerate(values):
        total += v - (values[i - n] if i >= n else 0.0)
        out.append(total / min(i + 1, n))
    return out


def figures(report: dict, curve: dict | None, ngram_val: float | None, phase4a: dict | None, out: Path) -> list[Path]:
    """The guide's charts from the run report: loss, learning rate, gradient norm, throughput, val bits per byte."""
    from research.llm_lab.eval import svg_charts as sc

    rows, hist = report["steps"], report["history"]
    per_update = report["run_config"]["batch_size"] * report["model_config"]["block_size"]
    m = lambda tokens: f"{tokens / 1e6:,.0f} M" if tokens >= 1e6 else f"{tokens / 1e3:,.0f} k" if tokens else "0"
    tokens = [(r["step"] + 1) * per_update for r in rows]
    window = report["run_config"]["log_interval"]
    made = {}
    made["phase_4b_loss.svg"] = sc.line_chart(
        [sc.Series(f"training loss, mean of {window} updates", list(zip(tokens, moving_mean([r["loss"] for r in rows], window))),
                   label="training"),
         sc.Series("dev loss, 32 fixed windows", [(h["step"] * per_update, h["dev_loss"]) for h in hist], slot=2, label="dev")],
        title="Loss falls from ln 4,096 as the model reads 10-K text",
        subtitle="Phase 4B run: nats per token against tokens processed", x_label="tokens processed",
        y_label="nats per token", refs=[sc.Ref("ln 4,096", math.log(4096))], x_format=m, y_format=lambda v: f"{v:.1f}")
    made["phase_4b_lr.svg"] = sc.line_chart(
        [sc.Series("learning rate", [(r["step"], r["lr"]) for r in rows])],
        title="Warm-up for 100 updates, then cosine decay", subtitle="the rate AdamW used at each update (log scale)",
        x_label="optimizer update", y_label="learning rate", log_y=True, y_format=lambda v: f"{v:.0e}".replace("e-0", "e-"))
    made["phase_4b_grad_norm.svg"] = sc.line_chart(
        [sc.Series(f"gradient norm before clipping, mean of {window}", list(zip([r["step"] for r in rows],
                   moving_mean([r["grad_norm"] for r in rows], window))), label="gradient norm")],
        title="Gradient norm before clipping", subtitle="norms above 1.0 are scaled down to 1.0 before the AdamW step",
        x_label="optimizer update", y_label="L2 norm of the gradient", refs=[sc.Ref("clip at 1.0", 1.0)],
        y_format=lambda v: f"{v:.1f}")
    speed = [(sum(rr["seconds"] for rr in rows[:i + 1]) / 60, per_update / s)
             for i, s in enumerate(moving_mean([r["seconds"] for r in rows], window))]
    series = [sc.Series("this run", speed[1:], label="Phase 4B run")]
    if phase4a and (phase4a.get("sustained") or {}).get("rows"):
        sustained = phase4a["sustained"]["rows"]                                # per update: [seconds since start, its seconds]
        tokens_4a = phase4a["sustained"].get("tokens_per_update") or per_update
        mean = moving_mean([row[1] for row in sustained], window)
        pts = [(sustained[i][0] / 60, tokens_4a / mean[i]) for i in range(1, len(sustained), window)]
        if pts:
            series.append(sc.Series("Phase 4A sustained test", pts, slot=2, label="Phase 4A"))
    made["phase_4b_throughput.svg"] = sc.line_chart(
        series, title="Training speed on the fanless laptop", subtitle=f"tokens per second, mean of {window} updates, "
        "against minutes of training", x_label="minutes of training (evaluations excluded)", y_label="tokens per second",
        y_format=lambda v: f"{v:,.0f}")
    if curve:
        refs = [sc.Ref(f"n-gram: {ngram_val:.3f}", ngram_val)] if ngram_val else []
        made["phase_4b_val_bpb.svg"] = sc.line_chart(
            [sc.Series("GPT on val (unseen companies)", [(r["tokens_processed"], r["bits_per_byte"]) for r in curve["rows"]],
                       label="GPT")],
            title="Bits per byte on companies the model never saw",
            subtitle="every kept checkpoint, Phase 3 validation text; dashed: the n-gram fitted to the same 120 MB",
            x_label="tokens processed", y_label="bits per byte", refs=refs, x_format=m, y_format=lambda v: f"{v:.2f}")
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, svg in made.items():
        (out / name).write_text(svg, encoding="utf-8")
        paths.append(out / name)
    return paths


def run_figures(device=None) -> dict:
    if CONFIG != pt.DEFAULT_CONFIG:
        raise SystemExit("the figures part draws Phase 4B's figures (phase_4b_*.svg); another run has its own (eval/phase_4c.py)")
    report = json.loads((OUT / "run_report.json").read_text(encoding="utf-8"))
    ngram = read(f"baseline_{TOKENIZER}_{LABEL}.json")
    phase4a = json.loads(PHASE4A.read_text(encoding="utf-8")) if PHASE4A.exists() else None
    paths = figures(report, read("curve.json"), ngram["rows"]["ngram"]["val"]["bits_per_byte"] if ngram else None, phase4a,
                    FIGURES)
    return {"figures": [str(p) for p in paths]}


# --------------------------------------------------------------------------- #
#  Report
# --------------------------------------------------------------------------- #
def read(name: str) -> dict | None:
    path = OUT / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def interval(d: dict) -> str:
    return f"{d['difference']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]"


def markdown() -> str:
    score, curve, context, memo = read("score.json"), read("curve.json"), read("context.json"), read("memorisation.json")
    lines = ["# Phase 4B evaluation", ""]
    if score:
        names = [("untrained", "untrained GPT"), ("best", "GPT best.pt"), ("final", "GPT final"), ("ngram_120MB", "n-gram, 120 MB"),
                 ("ngram_100MB", "n-gram, 100 MB (E09)"), ("phase3_nano_100MB", "Phase 3 nano, T 64 (E09)")]
        lines += ["Bits per byte [95% company interval]:", "",
                  "| model | " + " | ".join(ss.EVAL_VIEWS) + " |", "|---|" + "---:|" * len(ss.EVAL_VIEWS)]
        for key, label in names:
            m = score["models"][key]
            lines.append(f"| {label} | " + " | ".join(f"{m[v]['bits_per_byte']:.3f} [{m[v]['ci95'][0]:.3f}, {m[v]['ci95'][1]:.3f}]"
                                                    for v in ss.EVAL_VIEWS) + " |")
        lines += ["", "Paired differences, bits per byte [95%]:", "", "| pair | " + " | ".join(ss.EVAL_VIEWS) + " |",
                  "|---|" + "---:|" * len(ss.EVAL_VIEWS)]
        for pair in score["paired"]["val"]:
            lines.append(f"| {pair} | " + " | ".join(interval(score["paired"][v][pair]) for v in ss.EVAL_VIEWS) + " |")
    if curve:
        lines += ["", "val bits per byte along the run:", "", "| step | tokens processed | bits per byte |", "|---:|---:|---:|"]
        lines += [f"| {r['step']} | {r['tokens_processed']:,} | {r['bits_per_byte']:.4f} |" for r in curve["rows"]]
    if context:
        lines += ["", "Context: val bits per byte with the window cut, same weights:", "",
                  "| window | bits per byte | minus the full window [95%] |", "|---:|---:|---:|"]
        lines += [f"| {T} | {r['bits_per_byte']:.4f} | {interval(r['minus_full_window']) if 'minus_full_window' in r else ''} |"
                  for T, r in context["context_cut"].items()]
        lines += ["", "Loss by position (final model):", "", "| positions | nats per token | bits per byte |", "|---|---:|---:|"]
        lines += [f"| {b['positions'][0]}-{b['positions'][1]} | {b['nats_per_token']:.3f} | {b['bits_per_byte']:.3f} |"
                  for b in context["by_position"]["final"]["buckets"]]
    if memo:
        final = memo["models"]["final"]
        lines += ["", f"Copying: free samples {final['sample_copy_rate']:.1%} of 50-byte windows in the 120 MB; real val text "
                      f"{memo['natural_copy_rate_val']:.1%}.", ""]
        lines += ["| recall probe | chunks | token match | run before first error | fully reproduced |", "|---|---:|---:|---:|---:|"]
        lines += [f"| {k.removeprefix('recall_')} | {v['chunks']} | {v['token_match']:.3f} | {v['mean_run_before_first_error']:.2f} | "
                  f"{v['fully_reproduced']} |" for k, v in final.items() if k.startswith("recall_") and v.get("chunks")]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    global RUN, OUT, BENCH_LIMIT, CONFIG, NGRAM_DIR
    ap = argparse.ArgumentParser(description="Phase 4B evaluation of the pretrained GPT.")
    ap.add_argument("--all", action="store_true", help="every part, in order")
    ap.add_argument("--only", nargs="+", choices=PARTS)
    ap.add_argument("--device", default="mps", choices=("mps", "cpu", "auto"))
    ap.add_argument("--run-dir", type=Path, help=f"the run's checkpoint folder (default {RUN})")
    ap.add_argument("--out", type=Path, help=f"where the results go (default {OUT})")
    ap.add_argument("--bench-limit", type=int, help="bench part: only the first N scenarios (for a dry run)")
    ap.add_argument("--config", type=Path, help=f"the run's config (default {CONFIG.name})")
    ap.add_argument("--ngram-dir", type=Path, help="the folder holding the 120 MB n-gram's scores (default --out)")
    args = ap.parse_args(argv)
    resolve = lambda path: None if path is None else Path(path).resolve()          # relative to the working directory
    RUN, OUT, BENCH_LIMIT = resolve(args.run_dir or RUN), resolve(args.out or OUT), args.bench_limit
    CONFIG, NGRAM_DIR = resolve(args.config or CONFIG), resolve(args.ngram_dir)
    parts = PARTS if args.all else (args.only or ())
    if not parts:
        ap.error("give --all or --only PART ...")
    device = pt.pick_device(args.device, "cpu")[0]
    OUT.mkdir(parents=True, exist_ok=True)
    runners = {"ngram": run_ngram, "score": run_score, "curve": run_curve, "repetition": run_repetition,
               "memorisation": run_memorisation, "context": run_context, "inside": run_inside, "bench": run_bench,
               "figures": run_figures}
    for part in parts:
        t0 = time.perf_counter()
        if part == "report":
            (OUT / "evaluation.md").write_text(markdown(), encoding="utf-8")
            print(f"[report] wrote {OUT / 'evaluation.md'}", flush=True)
            continue
        result = runners[part](device)
        if part in ("score", "curve", "memorisation", "context", "inside", "bench"):
            pt.write_json(OUT / f"{part}.json", {**result, "device": str(device), "seconds": round(time.perf_counter() - t0, 1)})
        print(f"[{part}] done in {time.perf_counter() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
