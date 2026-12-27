"""
Are two pretraining runs comparable? The Phase 4C checks against Phase 4B, made before the second run trains.

    .venv-research/bin/python -m research.llm_lab.training.integrity \
        --a research/llm_lab/configs/pretrain_nano_2048.json --b research/llm_lab/configs/pretrain_nano_2048_b1.json \
        --reference-report research/llm_lab/artifacts/eval/phase_4b/run_report.json \
        --out research/llm_lab/artifacts/eval/phase_4c/integrity.json

Nothing here trains. Every check rebuilds what pretrain.train would build, from the two configurations.

WHAT MUST BE THE SAME, AND HOW IT IS CHECKED
    initial weights     both models built as pretrain.train builds them (build_model with the config's seed): SHA-256
                        over every tensor of the state dict, in order. With --reference-report, the rebuilt weights
                        must also give the dev loss the reference run recorded at step 0 (on the same device)
    tokenizer           the file's SHA-256 and its vocabulary
    training text       the train view: tokens, chunks, bytes, companies, and the SHA-256 of all its tokens
    selection text      the dev selection view (exclusions applied): tokens, chunks, the SHA-256 of its tokens, the
                        excluded companies and the exclusion file's SHA-256; and the 32 windows every evaluation
                        scores (eval_seed), as a chain of SHA-256 digests (pretrain.chain)
    token budget        updates x batch_size x T
    windows             the replayed (shard, start) of every training window, in order (coverage.run_windows), and
                        their fingerprint (coverage.fingerprint); the driver's own window source (pretrain.WindowSource)
                        checked against the replay for the first updates of each run

WHAT DIFFERS BY DESIGN, AND IS MEASURED
    learning rate       as a function of tokens processed, compared at every token count where both runs start an
                        update. After the warm-up the formulas agree exactly when warm-up and decay are set in tokens
                        (warmup_steps x tokens per update equal); during the warm-up, lr_at's (step + 1) puts a run
                        with smaller updates a little behind: its first update uses a quarter of the rate
    weight decay        AdamW shrinks every decayed weight by (1 - lr x wd) at every update, whatever its gradient,
                        so a weight that never gets a gradient keeps prod_s (1 - lr_s x wd) of itself. Four times
                        the updates at the same rates: about the fourth power of the product
    sum of rates        sum_s lr_s, the scale of how far Adam's normalised steps can move a weight in total
    Adam's horizons     1 / (1 - beta) updates: about 10 for the first moment and 100 for the second, in tokens 4
                        times shorter when an update holds 4 times fewer tokens
    clipping            the same threshold; how often it acts depends on the gradient norm, which noise raises
                        when an update holds fewer tokens (measured during the run, not here)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from research.llm_lab.training import coverage as cv
from research.llm_lab.training import pretrain as pt
from research.llm_lab.training import checkpointing as ck

VERIFY_UPDATES = 20             # updates of each run's own window source rebuilt from the replay and compared


def weights_fingerprint(model: torch.nn.Module) -> str:
    """SHA-256 over every tensor of the state dict, names included, in order."""
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def view_identity(view) -> dict:
    """Size and content of a TokenStream view: SHA-256 over all its tokens, shard by shard."""
    h = hashlib.sha256()
    for segment in view.segments():
        h.update(np.asarray(segment, dtype=np.uint16).tobytes())
    return {"tokens": view.n_tokens, "chunks": view.n_chunks, "bytes": view.n_bytes,
            "companies": int(len(np.unique(view.chunk_cik))), "content_sha256": h.hexdigest()}


def dev_windows(data: pt.Data, cfg: pt.PretrainConfig, block_size: int) -> dict:
    """The windows every evaluation of the run scores (pretrain.dev_loss draws them the same way), as a fingerprint."""
    generator = torch.Generator().manual_seed(cfg.eval_seed)
    digest = ""
    for _ in range(cfg.eval_batches):
        x, y = data.dev.batch(cfg.eval_batch_size, block_size, generator)        # (b, T) each
        digest = pt.chain(digest, x, y)
    return {"windows": cfg.eval_batches * cfg.eval_batch_size, "eval_seed": cfg.eval_seed, "fingerprint": digest}


def rates(cfg: pt.PretrainConfig) -> list[float]:
    """(steps,) the learning rate of every update of the schedule."""
    tc = pt.train_config(cfg)
    return [pt.lr_at(s, tc) for s in range(cfg.steps)]


def schedule_in_tokens(a: pt.PretrainConfig, b: pt.PretrainConfig, block_size: int) -> dict:
    """
    The two schedules as functions of tokens processed. At every token count where both runs start an update
    (multiples of the larger update when one divides the other), the rate each uses; their relative difference
    during run a's warm-up and after it.
    """
    ta, tb = a.batch_size * block_size, b.batch_size * block_size               # tokens per update
    if max(ta, tb) % min(ta, tb):
        raise ValueError(f"tokens per update {ta} and {tb}: one must divide the other")
    ra, rb = rates(a), rates(b)
    step = max(ta, tb)
    points = [(k * step // ta, k * step // tb) for k in range(min(len(ra) * ta, len(rb) * tb) // step)]
    rel = [abs(rb[j] - ra[i]) / ra[i] for i, j in points]
    warm = [r for (i, _), r in zip(points, rel) if i * ta < a.warmup_steps * ta]
    after = [r for (i, _), r in zip(points, rel) if i * ta >= a.warmup_steps * ta]
    return {"tokens_per_update": [ta, tb], "warmup_tokens": [a.warmup_steps * ta, b.warmup_steps * tb],
            "schedule_tokens": [a.steps * ta, b.steps * tb], "compared_at": len(points),
            "max_relative_difference_in_warmup": round(max(warm), 6) if warm else None,
            "max_relative_difference_after_warmup": float(f"{max(after):.3g}") if after else None,
            "first_update_rates": [ra[0], rb[0]],
            "mean_rate_per_token": [round(sum(ra) / len(ra), 9), round(sum(rb) / len(rb), 9)]}    # every update holds equal tokens


def decay(cfg: pt.PretrainConfig) -> dict:
    """What decoupled weight decay alone leaves of a weight: prod_s (1 - lr_s x wd); and sum_s lr_s."""
    r = rates(cfg)
    product = math.prod(1 - lr * cfg.weight_decay for lr in r)
    return {"weight_decay": cfg.weight_decay, "updates": len(r), "sum_of_rates": round(sum(r), 6),
            "decay_product": round(product, 6), "exp_minus_wd_sum": round(math.exp(-cfg.weight_decay * sum(r)), 6)}


def horizons(cfg: pt.PretrainConfig, block_size: int, betas=(0.9, 0.99)) -> dict:
    """Adam's averaging horizons, 1 / (1 - beta) updates, in updates and in tokens (pretrain uses train_gpt's betas)."""
    per = cfg.batch_size * block_size
    return {f"beta{i + 1}_{b}": {"updates": round(1 / (1 - b)), "tokens": round(per / (1 - b))} for i, b in enumerate(betas)}


@torch.no_grad()
def step0_dev(model_cfg, cfg: pt.PretrainConfig, data: pt.Data, device: torch.device) -> dict:
    model = pt.build_model(model_cfg, cfg.seed, device)
    return pt.dev_loss(model, data.dev, cfg, device, data.byte_lengths)


def compare(path_a: Path, path_b: Path, device: torch.device | None = None, reference_report: Path | None = None) -> dict:
    """Every check of the module docstring, for configurations a (the reference run) and b (the new run)."""
    (ma, a), (mb, b) = pt.load_config(path_a), pt.load_config(path_b)
    if ma != mb:
        raise ValueError(f"the model configurations differ: {ma} and {mb}")
    T = ma.block_size
    da, db = pt.open_data(ma, a), pt.open_data(mb, b)
    same: dict[str, dict] = {}

    def check(name: str, va, vb) -> None:
        same[name] = {"a": va, "b": vb, "same": va == vb}

    wa, wb = pt.build_model(ma, a.seed, torch.device("cpu")), pt.build_model(mb, b.seed, torch.device("cpu"))
    check("initial weights (SHA-256 of the state dict)", weights_fingerprint(wa), weights_fingerprint(wb))
    check("parameters", wa.num_parameters(), wb.num_parameters())
    check("tokenizer", ck.tokenizer_identity(da.tokenizer_path, da.tokenizer.vocab_size),
          ck.tokenizer_identity(db.tokenizer_path, db.tokenizer.vocab_size))
    check("dataset receipt", ck.dataset_identity(pt.lab_path(a.dataset)), ck.dataset_identity(pt.lab_path(b.dataset)))
    check("training text (train view)", view_identity(da.train), view_identity(db.train))
    check("selection text (dev view, exclusions applied)", view_identity(da.dev), view_identity(db.dev))
    check("excluded companies", da.exclusions["ciks"], db.exclusions["ciks"])
    check("exclusion file", (da.exclusions["file"] or {}).get("sha256"), (db.exclusions["file"] or {}).get("sha256"))
    check("excluded dev chunks", da.exclusions["removed"], db.exclusions["removed"])
    check("windows of every evaluation", dev_windows(da, a, T), dev_windows(db, b, T))
    check("token budget", a.steps * a.batch_size * T, b.steps * b.batch_size * T)
    check("data seed and initial-weight seed", [a.data_seed, a.seed], [b.data_seed, b.seed])
    check("optimizer settings (peak and floor rate, weight decay, clipping, precision)",
          [a.learning_rate, a.min_lr, a.weight_decay, a.grad_clip, a.precision],
          [b.learning_rate, b.min_lr, b.weight_decay, b.grad_clip, b.precision])

    win_a = cv.run_windows(da.train, a.batch_size, T, a.steps, a.data_seed, a.draw_size)
    win_b = cv.run_windows(db.train, b.batch_size, T, b.steps, b.data_seed, b.draw_size)
    fa = cv.fingerprint(da.train, win_a, T)
    fb = fa if win_b == win_a else cv.fingerprint(db.train, win_b, T)
    starts = lambda w: hashlib.sha256(np.asarray(w, dtype=np.int64).tobytes()).hexdigest()
    check("training windows: (shard, start) of every window, in order", {"windows": len(win_a), "sha256": starts(win_a)},
          {"windows": len(win_b), "sha256": starts(win_b)})
    check("training windows: fingerprint of their tokens, in order", fa, fb)
    sources = {"a": cv.verify_source(da.train, a.batch_size, T, VERIFY_UPDATES, a.data_seed, a.draw_size),
               "b": cv.verify_source(db.train, b.batch_size, T, VERIFY_UPDATES, b.data_seed, b.draw_size)}
    first_difference = next((i for i, (x, y) in enumerate(zip(win_a, win_b)) if x != y), None)

    result = {"a": str(path_a), "b": str(path_b), "same": same, "all_same": all(v["same"] for v in same.values()),
              "windows_first_difference": first_difference, "window_source_checked_updates": sources,
              "differs_by_design": {
                  "batch": {"a": [a.batch_size, a.micro_batches, a.draw_size or a.batch_size],
                            "b": [b.batch_size, b.micro_batches, b.draw_size or b.batch_size],
                            "fields": "sequences per update, accumulated passes, windows per sampler draw"},
                  "updates": {"a": a.steps, "b": b.steps}, "warmup_steps": {"a": a.warmup_steps, "b": b.warmup_steps},
                  "schedule_in_tokens": schedule_in_tokens(a, b, T),
                  "weight_decay": {"a": decay(a), "b": decay(b)},
                  "adam_horizons": {"a": horizons(a, T), "b": horizons(b, T)},
                  "evaluation_interval_updates": {"a": a.eval_interval, "b": b.eval_interval},
                  "log_interval_updates": {"a": a.log_interval, "b": b.log_interval}}}
    if reference_report is not None:
        report = json.loads(Path(reference_report).read_text(encoding="utf-8"))
        recorded = report["history"][0]
        device = device or torch.device("cpu")
        rebuilt = step0_dev(ma, a, da, device)
        result["step0_dev_against_reference"] = {
            "device": str(device), "recorded": recorded["dev_loss"], "rebuilt": rebuilt["dev_loss"],
            "difference": abs(rebuilt["dev_loss"] - recorded["dev_loss"]),
            "within_tolerance": abs(rebuilt["dev_loss"] - recorded["dev_loss"]) <= pt.MPS_RESUME_TOLERANCE,
            "tolerance": pt.MPS_RESUME_TOLERANCE}
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check that two pretraining configurations make comparable runs.")
    ap.add_argument("--a", type=Path, default=pt.DEFAULT_CONFIG, help="the reference run's configuration")
    ap.add_argument("--b", type=Path, required=True, help="the new run's configuration")
    ap.add_argument("--reference-report", type=Path, help="run a's report: its step-0 dev loss is recomputed")
    ap.add_argument("--device", default="mps", choices=("mps", "cpu", "auto"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    device = pt.pick_device(args.device, "cpu")[0]
    result = compare(args.a, args.b, device, args.reference_report)
    for name, row in result["same"].items():
        print(f"{'same     ' if row['same'] else 'DIFFERENT'}  {name}")
    print(f"window source checked against the replay for {result['window_source_checked_updates']} updates; "
          f"first differing window: {result['windows_first_difference']}")
    d = result["differs_by_design"]
    s, wa, wb = d["schedule_in_tokens"], d["weight_decay"]["a"], d["weight_decay"]["b"]
    print(f"by design: {d['updates']['a']:,} against {d['updates']['b']:,} updates; warm-up {s['warmup_tokens']} tokens; "
          f"rate difference at equal tokens after the warm-up {s['max_relative_difference_after_warmup']}, in it at most "
          f"{s['max_relative_difference_in_warmup']}; sum of rates {wa['sum_of_rates']} against {wb['sum_of_rates']}; "
          f"weight-decay product {wa['decay_product']} against {wb['decay_product']}")
    if "step0_dev_against_reference" in result:
        r = result["step0_dev_against_reference"]
        print(f"step-0 dev loss: recorded {r['recorded']:.6f}, rebuilt {r['rebuilt']:.6f} on {r['device']} "
              f"(difference {r['difference']:.2e}, within {r['tolerance']}: {r['within_tolerance']})")
    if args.out:
        pt.write_json(args.out, result)
        print(f"wrote {args.out}")
    return 0 if result["all_same"] and result.get("step0_dev_against_reference", {}).get("within_tolerance", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
