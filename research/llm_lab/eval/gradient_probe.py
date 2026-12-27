"""
What the gradient does over a pretraining run (Phase 4C, step 4): per-window gradients at saved checkpoints,
part by part of the model, and the run's own record of gradient norms and clipping.

    .venv-research/bin/python -m research.llm_lab.eval.gradient_probe --config research/llm_lab/configs/pretrain_nano_2048.json \
        --report research/llm_lab/artifacts/eval/phase_4b/run_report.json --out research/llm_lab/artifacts/eval/phase_4c/gradients_4b.json

AT EACH CHECKPOINT (the step-0 weights rebuilt from the run's seed, then every kept step_<n>.pt, or --every-tokens):
N = PROBE_WINDOWS windows of T training tokens, drawn once from the train view with a generator of their own
(PROBE_SEED), the same windows at every checkpoint and for every run. For each window i ALONE: its loss and its
gradient g_i, without clipping and without any update. Then, for every group of parameters and in total:

    q_i = ||g_i||^2                 E q_i      = |G|^2 + S      G: the expected gradient over windows
    m   = ||mean_i g_i||^2           E m        = |G|^2 + S / N  S: tr Cov(g_i), the noise of one window
    so  |G|^2 = (N m - mean q) / (N - 1)   and   S = (mean q - m) N / (N - 1)     (both unbiased)

  A batch of b windows has on average ||g||^2 = |G|^2 + S / b: b = 4 is a Phase 4B update, b = 1 a Phase 4C
  update. B_simple = S / |G|^2 is the simple noise scale (McCandlish et al., 2018, "An Empirical Model of
  Large-Batch Training"), in windows: the batch at which noise and signal add equally to the squared norm.
  Intervals: the N windows form K = JACKKNIFE_GROUPS groups; each estimate is recomputed without one group at a
  time (the jackknife), from the per-window q_i and the K x K Gram matrix of the groups' gradient sums.

  Also per group: the norm of the weights, and from the checkpoint's AdamW moments the size of the last update
  relative to the weights, ||lr m_hat / (sqrt(v_hat) + eps)|| / ||w||, next to the decay term's lr x wd.

FROM THE RUN'S OWN RECORD (run_report.json), in stretches of 1/STRETCHES of the run's tokens, so two runs of
equal tokens compare stretch by stretch: the median gradient norm before clipping and the mean after it
(min(norm, clip)), the share of updates clipped, the rate, and two instability checks: the largest ratio of a
norm to the median of the 100 updates before it, and the largest rise of the stretch-mean training loss.

Shapes: N windows of T tokens; P parameters; K groups of N / K windows.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from research.llm_lab.training import checkpointing as ck
from research.llm_lab.training import pretrain as pt

PROBE_WINDOWS = 128
PROBE_SEED = 4242
JACKKNIFE_GROUPS = 8
STRETCHES = 50
SPIKE_LOOKBACK = 100


def groups(model) -> dict[str, list[str]]:
    """Parameter names by part of the model, in the model's order; every parameter in exactly one group."""
    out: dict[str, list[str]] = {}
    for name, _ in model.named_parameters():
        if name.startswith("token_embedding"):
            key = "token embedding"
        elif name.startswith("position_embedding"):
            key = "position embedding"
        elif name.startswith("blocks."):
            block, part = name.split(".")[1], name.split(".")[2]
            key = f"block {block} " + {"attn": "attention", "ffwd": "MLP", "ln1": "layer norms", "ln2": "layer norms"}[part]
        elif name.startswith("ln_f"):
            key = "final layer norm"
        elif name.startswith("lm_head"):
            key = "output head"
        else:
            raise ValueError(f"parameter {name} belongs to no group")
        out.setdefault(key, []).append(name)
    return out


def estimates(q: np.ndarray, gram: np.ndarray, groups_of: np.ndarray) -> dict:
    """
    q: (N,) squared norms of the per-window gradients; gram: (K, K) inner products of the K groups' gradient sums;
    groups_of: (N,) the group of each window. |G|^2, S and B_simple, with jackknife standard errors over groups.
    """
    def point(keep_windows: np.ndarray, keep_groups: np.ndarray) -> tuple[float, float]:
        n = int(keep_windows.sum())
        m = float(gram[np.ix_(keep_groups, keep_groups)].sum()) / n ** 2           # ||mean g||^2
        mean_q = float(q[keep_windows].mean())
        return (n * m - mean_q) / (n - 1), (mean_q - m) * n / (n - 1)               # |G|^2, S

    K = gram.shape[0]
    all_w, all_g = np.ones(len(q), bool), np.ones(K, bool)
    g2, s = point(all_w, all_g)
    loo = []
    for k in range(K):
        keep_g = all_g.copy()
        keep_g[k] = False
        loo.append(point(groups_of != k, keep_g))
    loo = np.asarray(loo)                                                            # (K, 2)

    def se(values: np.ndarray) -> float:
        return float(math.sqrt((K - 1) / K * ((values - values.mean()) ** 2).sum()))

    ratio = loo[:, 1] / np.where(loo[:, 0] > 0, loo[:, 0], np.nan)
    return {"G2": g2, "S": s, "G2_se": se(loo[:, 0]), "S_se": se(loo[:, 1]),
            "B_simple": s / g2 if g2 > 0 else None, "B_simple_se": se(ratio) if np.isfinite(ratio).all() else None,
            "mean_q": float(q.mean()), "norm_b1": math.sqrt(max(g2 + s, 0)), "norm_b4": math.sqrt(max(g2 + s / 4, 0)),
            "signal_share_b1": g2 / (g2 + s) if g2 + s > 0 else None, "signal_share_b4": g2 / (g2 + s / 4) if g2 + s / 4 > 0 else None}


def probe_windows(view, block_size: int, n: int = PROBE_WINDOWS, seed: int = PROBE_SEED) -> tuple[torch.Tensor, torch.Tensor]:
    """(n, T) inputs and targets: random training windows, from a generator no run draws from."""
    return view.batch(n, block_size, torch.Generator().manual_seed(seed))


def adam_update(model, optimizer, step: int, cfg: pt.PretrainConfig, names: dict[str, list[str]]) -> dict:
    """
    From restored AdamW moments: per group, ||lr m_hat / (sqrt(v_hat) + eps)|| of the last update (step - 1)
    divided by ||w||, and the decay term's share lr x wd (decayed groups only). torch.optim.AdamW's own formula.
    """
    lr = pt.lr_at(step - 1, pt.train_config(cfg))
    params = dict(model.named_parameters())
    decay_of = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    beta1, beta2 = optimizer.param_groups[0]["betas"]
    eps = optimizer.param_groups[0]["eps"]
    out = {}
    for key, members in names.items():
        u2 = w2 = 0.0
        wds = set()
        for name in members:
            p = params[name]
            state = optimizer.state[p]
            t = float(state["step"])
            m_hat = state["exp_avg"] / (1 - beta1 ** t)
            denom = state["exp_avg_sq"].sqrt() / math.sqrt(1 - beta2 ** t) + eps
            u2 += float(((lr * m_hat / denom) ** 2).sum())
            w2 += float((p.detach() ** 2).sum())
            wds.add(decay_of[id(p)])
        wd = max(wds)
        out[key] = {"update_to_weight": math.sqrt(u2) / math.sqrt(w2) if w2 else None, "decay_to_weight": lr * wd if wd else 0.0}
    return {"lr": lr, "groups": out}


def probe(model, x: torch.Tensor, y: torch.Tensor, device: torch.device, k: int = JACKKNIFE_GROUPS) -> dict:
    """Per-window gradients of `model` on x, y (N, T); estimates per group and in total. The model is not changed."""
    names = groups(model)
    params = dict(model.named_parameters())
    order = list(names)
    model.eval()                                                                   # dropout 0 here; eval for safety
    N = x.shape[0]
    groups_of = np.arange(N) % k                                                   # window i in group i mod K
    q = np.zeros((len(order) + 1, N))                                              # per group, then total
    sums = [{n: torch.zeros_like(p) for n, p in params.items()} for _ in range(k)]  # K gradient sums, (P,) each
    losses = []
    for i in range(N):
        model.zero_grad(set_to_none=True)
        _, loss = model(x[i:i + 1].to(device), y[i:i + 1].to(device))              # logits (1, T, V)
        loss.backward()
        per = torch.stack([sum((params[n].grad ** 2).sum() for n in names[g]) for g in order])   # (groups,)
        per = per.cpu().double().numpy()                                           # MPS has no float64
        q[:-1, i], q[-1, i] = per, per.sum()
        losses.append(float(loss.detach()))
        for n, p in params.items():
            sums[groups_of[i]][n] += p.grad
    model.zero_grad(set_to_none=True)
    result = {"windows": N, "loss_mean": float(np.mean(losses)), "groups": {}}
    weights = {g: math.sqrt(sum(float((params[n].detach() ** 2).sum()) for n in names[g])) for g in order}
    total_gram = np.zeros((k, k))
    for gi, g in enumerate(order):
        flat = [torch.cat([s[n].flatten() for n in names[g]]) for s in sums]         # K vectors
        stacked = torch.stack(flat).cpu().double()                                   # (K, P_g), on the CPU: MPS has no float64
        gram = (stacked @ stacked.T).cpu().numpy()                                    # (K, K)
        total_gram += gram
        result["groups"][g] = {"weight_norm": weights[g], **estimates(q[gi], gram, groups_of)}
    result["total"] = {"weight_norm": math.sqrt(sum(w ** 2 for w in weights.values())), **estimates(q[-1], total_gram, groups_of)}
    return result


def run_record(report: dict, stretches: int = STRETCHES, lookback: int = SPIKE_LOOKBACK) -> dict:
    """Clipping, norms, rate and instability checks from a run report's per-update rows, by stretch of tokens."""
    rows = report["steps"]
    clip = report["run_config"]["grad_clip"]
    per_update = report["run_config"]["batch_size"] * report["model_config"]["block_size"]
    norms = np.asarray([r["grad_norm"] for r in rows])
    losses = np.asarray([r["loss"] for r in rows])
    lrs = np.asarray([r["lr"] for r in rows])
    n = len(rows)
    edges = [round(i * n / stretches) for i in range(stretches + 1)]
    table = []
    for a, b in zip(edges[:-1], edges[1:]):
        part = norms[a:b]
        table.append({"updates": [a, b], "tokens_end": b * per_update, "median_norm_before_clip": float(np.median(part)),
                      "mean_norm_after_clip": float(np.minimum(part, clip).mean()), "clipped_share": float((part > clip).mean()),
                      "mean_clip_factor_when_clipped": float((clip / part[part > clip]).mean()) if (part > clip).any() else None,
                      "mean_lr": float(lrs[a:b].mean()), "mean_loss": float(losses[a:b].mean())})
    ratios = [norms[i] / np.median(norms[i - lookback:i]) for i in range(lookback, n)]
    means = [t["mean_loss"] for t in table]
    rises = [b - a for a, b in zip(means[:-1], means[1:])]
    after = report["run_config"]["warmup_steps"]
    tail = slice(after, n)
    rank = lambda v: np.argsort(np.argsort(v))
    rho = float(np.corrcoef(rank(norms[tail]), rank(lrs[tail]))[0, 1]) if n - after > 2 else None
    thirds = [round(i * n / 3) for i in range(4)]
    return {"updates": n, "clip": clip, "tokens_per_update": per_update, "stretches": table,
            "clipped_share_by_third": [float((norms[a:b] > clip).mean()) for a, b in zip(thirds[:-1], thirds[1:])],
            "clipped_share_all": float((norms > clip).mean()),
            "largest_norm_over_running_median": float(max(ratios)) if ratios else None,
            "norms_over_3x_running_median": int(sum(r > 3 for r in ratios)),
            "largest_rise_of_stretch_mean_loss": float(max(rises)) if rises else None,
            "spearman_norm_vs_lr_after_warmup": rho,
            "dev_rises": int(sum(b["dev_loss"] > a["dev_loss"] for a, b in zip(report["history"][:-1], report["history"][1:])))}


def checkpoints(run_dir: Path, every_tokens: int | None, per_update: int) -> list[Path]:
    """The kept step_<n>.pt of a run; with every_tokens, only those at multiples of that many tokens, plus the run's last."""
    kept = sorted(run_dir.glob("step_*.pt"))
    if every_tokens:
        kept = [p for i, p in enumerate(kept) if (int(p.stem.split("_")[1]) * per_update) % every_tokens == 0 or i == len(kept) - 1]
    return kept


def run_folder(run_dir: Path | None, checkpoint_dir: str) -> Path:
    """--run-dir is relative to the working directory, like every command-line path; the config's checkpoint_dir is inside the lab."""
    folder = Path(run_dir).resolve() if run_dir else pt.lab_path(checkpoint_dir)
    if not folder.is_dir():
        raise SystemExit(f"no checkpoint folder at {folder}")
    return folder


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Per-window gradients at a run's checkpoints, and its gradient-norm record.")
    ap.add_argument("--config", type=Path, default=pt.DEFAULT_CONFIG)
    ap.add_argument("--run-dir", type=Path, help="the run's checkpoint folder (default: the config's)")
    ap.add_argument("--report", type=Path, help="the run's run_report.json (for its own record of norms and clipping)")
    ap.add_argument("--every-tokens", type=int, help="probe only checkpoints at multiples of this many tokens")
    ap.add_argument("--windows", type=int, default=PROBE_WINDOWS)
    ap.add_argument("--device", default="mps", choices=("mps", "cpu", "auto"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    model_cfg, cfg = pt.load_config(args.config)
    device = pt.pick_device(args.device, "cpu")[0]
    run_dir = run_folder(args.run_dir, cfg.checkpoint_dir)
    per_update = cfg.batch_size * model_cfg.block_size
    data = pt.open_data(model_cfg, cfg)
    x, y = probe_windows(data.train, model_cfg.block_size, args.windows)
    result = {"config": str(args.config), "probe": {"windows": args.windows, "seed": PROBE_SEED, "block_size": model_cfg.block_size,
                                                    "jackknife_groups": JACKKNIFE_GROUPS}, "checkpoints": []}
    targets = [("rebuilt", None)] + [(p.name, p) for p in checkpoints(run_dir, args.every_tokens, per_update)]
    for label, path in targets:
        t0 = time.perf_counter()
        model = pt.build_model(model_cfg, cfg.seed, device)
        row = {"checkpoint": label, "step": 0}
        if path is not None:
            payload = ck.load(path)
            optimizer = pt.make_optimizer(model, pt.train_config(cfg))
            step = ck.restore(payload, model, optimizer)
            row["step"] = step
            row["adam"] = adam_update(model, optimizer, step, cfg, groups(model))
        row["tokens"] = row["step"] * per_update
        row.update(probe(model, x, y, device))
        row["seconds"] = round(time.perf_counter() - t0, 1)
        result["checkpoints"].append(row)
        t = row["total"]
        print(f"{label:16s} step {row['step']:6d}  loss {row['loss_mean']:.3f}  |G| {math.sqrt(max(t['G2'], 0)):.3f}  "
              f"noise sqrt(S) {math.sqrt(max(t['S'], 0)):.3f}  B_simple {t['B_simple'] if t['B_simple'] is None else round(t['B_simple'], 1)} "
              f"windows  norm(b=4) {t['norm_b4']:.3f}  norm(b=1) {t['norm_b1']:.3f}  ({row['seconds']} s)", flush=True)
    if args.report:
        result["record"] = run_record(json.loads(Path(args.report).read_text(encoding="utf-8")))
    pt.write_json(args.out, result)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
