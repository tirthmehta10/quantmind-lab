"""
Is the transformer actually better? An honest comparison on a tiny corpus.

    .venv-research/bin/python -m research.llm_lab.eval.baseline_study                 # about 6 minutes
    .venv-research/bin/python -m research.llm_lab.eval.baseline_study --seeds 1337    # one seed, about 1 minute

Two things can make "best validation loss" look better than it is.

1. A weak baseline. The Phase 1 bigram network is one particular bigram
   model, trained for a fixed number of steps. Counting n-grams
   (models/ngram.py) is cheaper and, once smoothed, stronger.
2. Choosing on the reported set. Picking the checkpoint with the lowest
   validation loss uses the validation text to make a choice, so that minimum
   is biased low: part of it is luck that will not repeat on new text.

The protocol here removes both:

    corpus ─┬─ train (first 90%) ─┬─ fit (first 90% of train)   gradient steps, counts
            │                     └─ dev (last 10% of train)    every choice: stopping step, alpha
            └─ val (last 10%)        scored for the report, never used to choose

    stage 1  train on fit; evaluate on dev at every checkpoint step; pick the
             step with the lowest dev loss
    stage 2  retrain from the same seed on all of train and report val at THAT
             step ("honest"). The lowest val on the same curve ("picked on
             val") is reported beside it, to show the size of the bias.

Count models follow the same rule: alpha is chosen on dev, then the counts
are redone on all of train. Neural models are run for several seeds and
reported as mean ± standard deviation. A paired bootstrap over the
validation characters says whether a gap between two models is larger than
the noise of a 354-character test.

What "honest" does not fix: the validation text is still tiny, and the
models were configured by hand rather than searched. Read the result as
"what these configurations do on this text", not as a law about transformers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Callable

import torch

from research.llm_lab.data.dataset import load_corpus, prepare, train_val_split
from research.llm_lab.eval.lm_eval import full_split_loss, paired_bootstrap, per_token_losses
from research.llm_lab.models.bigram import BigramLanguageModel
from research.llm_lab.models.gpt import QuantMindNanoGPT
from research.llm_lab.models.ngram import CountNGram
from research.llm_lab.training.train_gpt import (
    ARTIFACTS,
    TrainConfig,
    load_config,
    make_optimizer,
    resolve_device,
    run_training,
)

LAB = Path(__file__).resolve().parents[1]
CONFIGS = LAB / "configs"
DEFAULT_CONFIG = CONFIGS / "baseline_study.json"
TRAIN_FRACTION = 0.9   # the same train/val split as every other script in the lab


def selection_split(train_data: torch.Tensor, dev_fraction: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """fit = the first part of train, dev = the rest. Val is not an argument, so it cannot leak in."""
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")
    cut = int(len(train_data) * (1 - dev_fraction))
    return train_data[:cut], train_data[cut:]


def sentence_groups(text: str) -> torch.Tensor:
    """For each predicted character text[1:], the number of the line it is on: shape (len(text) - 1,)."""
    groups, line = [], 0
    for position in range(1, len(text)):
        if text[position - 1] == "\n":
            line += 1
        groups.append(line)
    return torch.tensor(groups)


def pick_step(dev_curve: dict[int, float], val_curve: dict[int, float]) -> dict:
    """
    selected_step     the step with the lowest DEV loss (the earliest, on a tie)
    val_at_selected   val loss at that step: the honest number
    val_min           the lowest val loss anywhere on the curve: what "best
                      validation checkpoint" reports
    optimism          val_at_selected - val_min, never negative
    """
    selected = min(dev_curve, key=lambda step: (dev_curve[step], step))
    val_best = min(val_curve, key=lambda step: (val_curve[step], step))
    return {
        "selected_step": selected,
        "val_at_selected": val_curve[selected],
        "val_min": val_curve[val_best],
        "val_min_step": val_best,
        "optimism": val_curve[selected] - val_curve[val_best],
    }


# --------------------------------------------------------------------------- #
#  Count models
# --------------------------------------------------------------------------- #
def count_ngram_study(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    vocab_size: int,
    eval_block: int,
    orders: list[int],
    alphas: list[float],
    dev_fraction: float = 0.1,
) -> list[dict]:
    """One row per order: alpha chosen on dev, counts redone on all of train, val scored once."""
    fit, dev = selection_split(train_data, dev_fraction)
    rows = []
    for order in orders:
        counted = CountNGram(order, vocab_size).fit(fit)
        dev_loss = {a: full_split_loss(counted.with_alpha(a), dev, eval_block)["loss"] for a in alphas}
        alpha = min(dev_loss, key=lambda a: (dev_loss[a], a))
        final = CountNGram(order, vocab_size, alpha).fit(train_data)
        val_tokens = per_token_losses(final, val_data, eval_block)          # (N_val - 1,)
        rows.append({
            "name": f"count {order}-gram",
            "order": order,
            "alpha": alpha,
            "alpha_on_grid_edge": alpha in (min(alphas), max(alphas)),
            "dev_loss": dev_loss[alpha],
            "dev_loss_by_alpha": dev_loss,
            "train_loss": full_split_loss(final, train_data, eval_block)["loss"],
            "val_loss": val_tokens.mean().item(),
            "stored_counts": final.num_parameters(),
            "val_tokens": val_tokens,
            "model": final,
        })
    return rows


def dev_chosen(count_rows: list[dict]) -> dict:
    """The count model we would have deployed: the order with the lowest dev loss."""
    return min(count_rows, key=lambda row: (row["dev_loss"], row["order"]))


# --------------------------------------------------------------------------- #
#  Neural models
# --------------------------------------------------------------------------- #
def dev_selected_run(
    build: Callable[[], tuple[torch.nn.Module, torch.optim.Optimizer]],
    cfg: TrainConfig,
    batch_block: int,
    eval_block: int,
    device: torch.device,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    dev_fraction: float = 0.1,
    stop_step: int | None = None,
) -> dict:
    """
    The two-stage protocol for one seed.

    build() must seed torch and return a freshly initialised (model,
    optimizer); it is called once per stage so both start from the same
    weights. batch_block is the window length of the training batches,
    eval_block the chunk length used for scoring (the same for every model).
    """
    fit, dev = selection_split(train_data, dev_fraction)
    start = time.perf_counter()

    # Stage 1: choose the stopping step. Val is not touched.
    model, optimizer = build()
    stage1 = run_training(
        model, optimizer, fit, cfg, batch_block, device,
        evaluate=lambda step: {"dev_loss": full_split_loss(model, dev, eval_block, device)["loss"]},
        select_on="dev_loss", stop_step=stop_step,
    )
    dev_curve = {row["step"]: row["dev_loss"] for row in stage1["history"]}
    selected = min(dev_curve, key=lambda step: (dev_curve[step], step))

    # Stage 2: same seed, all of train. Val is scored at every checkpoint step
    # only so that the cost of picking on val can be shown next to the honest number.
    model, optimizer = build()
    kept: dict = {}

    def evaluate(step: int) -> dict:
        if step == selected:
            kept["val_tokens"] = per_token_losses(model, val_data, eval_block, device)   # (N_val - 1,)
            kept["train_loss"] = full_split_loss(model, train_data, eval_block, device)["loss"]
        return {"val_loss": full_split_loss(model, val_data, eval_block, device)["loss"]}

    stage2 = run_training(model, optimizer, train_data, cfg, batch_block, device, evaluate, stop_step=stop_step)
    val_curve = {row["step"]: row["val_loss"] for row in stage2["history"]}

    return {
        "seed": cfg.seed,
        **pick_step(dev_curve, val_curve),
        "selected_at_last_step": selected == stage1["steps_run"],
        "train_at_selected": kept["train_loss"],
        "dev_curve": dev_curve,
        "val_curve": val_curve,
        "val_tokens": kept["val_tokens"],
        "seconds": time.perf_counter() - start,
    }


def neural_setup(spec: dict, seed: int, device_override: str | None):
    """Turn one entry of the study config into (build, cfg, batch_block, device, parameters)."""
    if spec["kind"] == "gpt":
        model_cfg, cfg = load_config(CONFIGS / spec["config"])
        cfg.seed, cfg.eval_interval = seed, spec["eval_interval"]
        device = resolve_device(device_override or cfg.device)

        def build():
            torch.manual_seed(seed)
            model = QuantMindNanoGPT(model_cfg).to(device)
            return model, make_optimizer(model, cfg)

        return build, cfg, model_cfg.block_size, device

    if spec["kind"] == "bigram":
        # The Phase 1 model with its Phase 1 hyper-parameters (constant learning
        # rate, no clipping, plain AdamW); only the choice of checkpoint is new.
        p1 = json.loads((CONFIGS / spec["config"]).read_text())
        cfg = TrainConfig(
            seed=seed, batch_size=p1["batch_size"], steps=p1["steps"],
            learning_rate=p1["learning_rate"], min_lr=p1["learning_rate"], warmup_steps=0,
            weight_decay=p1["weight_decay"], grad_clip=0.0, eval_interval=spec["eval_interval"],
            device=p1["device"], sample_tokens=0, run_name="neural_bigram",
        )
        device = resolve_device(device_override or cfg.device)
        vocab_size = prepare()[0].vocab_size

        def build():
            torch.manual_seed(seed)
            model = BigramLanguageModel(vocab_size, p1["embed_dim"]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=p1["learning_rate"], weight_decay=p1["weight_decay"])
            return model, optimizer

        return build, cfg, p1["block_size"], device

    raise ValueError(f"unknown model kind {spec['kind']!r}")


def mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def neural_study(spec: dict, seeds: list[int], study: dict, train_data, val_data, device_override, say) -> dict:
    runs = []
    for seed in seeds:
        build, cfg, batch_block, device = neural_setup(spec, seed, device_override)
        if spec["kind"] == "gpt" and batch_block < study["eval_block_size"]:
            raise ValueError(f"{spec['name']}: block_size {batch_block} is shorter than the evaluation chunk "
                             f"({study['eval_block_size']}); every model must be scored on the same chunks")
        run = dev_selected_run(build, cfg, batch_block, study["eval_block_size"], device, train_data, val_data,
                               study["dev_fraction"], spec.get("stop_step"))
        runs.append(run)
        late = "  (dev was still improving at the last step: train longer)" if run["selected_at_last_step"] else ""
        say(f"  {spec['name']:16s} seed {seed:5d}  dev-selected step {run['selected_step']:5d}"
            f"  val there {run['val_at_selected']:.4f}  lowest val {run['val_min']:.4f} (step {run['val_min_step']})"
            f"  {run['seconds']:.0f}s{late}")
    model, _ = build()
    summary = {
        "name": spec["name"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "seeds": seeds,
        "runs": runs,
        # The mean over seeds of the loss at each validation position: (N_val - 1,)
        "val_tokens": torch.stack([run["val_tokens"] for run in runs]).mean(dim=0),
    }
    for key in ("val_at_selected", "val_min", "optimism", "train_at_selected"):
        summary[key + "_mean"], summary[key + "_sd"] = mean_sd([run[key] for run in runs])
    return summary


# --------------------------------------------------------------------------- #
#  Report
# --------------------------------------------------------------------------- #
def compare(a: dict, b: dict, groups: torch.Tensor, boot: dict) -> dict:
    """Paired bootstrap of A - B on the validation positions, resampling characters and whole sentences."""
    by_char = paired_bootstrap(a["val_tokens"], b["val_tokens"], None, boot["n_boot"], boot["seed"])
    by_sentence = paired_bootstrap(a["val_tokens"], b["val_tokens"], groups, boot["n_boot"], boot["seed"])
    return {"a": a["name"], "b": b["name"], "mean_diff": by_char["mean_diff"],
            "ci_by_character": [by_char["ci_low"], by_char["ci_high"]],
            "ci_by_sentence": [by_sentence["ci_low"], by_sentence["ci_high"]],
            "sentences": by_sentence["resampled_units"]}


def strip(obj):
    """Drop tensors and model objects so the result can be written as JSON."""
    if isinstance(obj, dict):
        return {str(k): strip(v) for k, v in obj.items() if k not in ("val_tokens", "model")}
    if isinstance(obj, (list, tuple)):
        return [strip(v) for v in obj]
    return obj


def run_study(study: dict, seeds: list[int] | None = None, device_override: str | None = None, say=print) -> dict:
    seeds = seeds or study["seeds"]
    text = load_corpus()
    tokenizer, data = prepare()
    train_data, val_data = train_val_split(data, TRAIN_FRACTION)
    fit, dev = selection_split(train_data, study["dev_fraction"])
    groups = sentence_groups(text[len(train_data):])
    say(f"fit {len(fit):,} chars  dev {len(dev):,}  (train = fit + dev = {len(train_data):,})  val {len(val_data):,}"
        f"  scored positions in val: {len(val_data) - 1}")

    say("\nCount n-gram models: alpha chosen on dev, counts redone on all of train")
    counts = count_ngram_study(train_data, val_data, tokenizer.vocab_size, study["eval_block_size"],
                               study["count_ngram"]["orders"], study["count_ngram"]["alphas"], study["dev_fraction"])
    say(f"  {'model':14s}{'alpha':>7s}{'dev':>9s}{'train':>9s}{'val':>9s}{'stored counts':>15s}")
    for row in counts:
        edge = "  (alpha at the edge of the grid)" if row["alpha_on_grid_edge"] else ""
        say(f"  {row['name']:14s}{row['alpha']:7g}{row['dev_loss']:9.4f}{row['train_loss']:9.4f}{row['val_loss']:9.4f}"
            f"{row['stored_counts']:15,}{edge}")
    chosen = dev_chosen(counts)
    say(f"  lowest dev loss: {chosen['name']} (val {chosen['val_loss']:.4f})")

    say(f"\nNeural models: stopping step chosen on dev, then retrained on all of train ({len(seeds)} seed(s))")
    neural = [neural_study(spec, seeds, study, train_data, val_data, device_override, say) for spec in study["neural"]]

    say(f"\n  {'model':16s}{'parameters':>11s}{'val, step chosen on dev':>26s}{'val, step chosen on val':>26s}"
        f"{'optimism':>10s}{'train loss':>12s}")
    for row in neural:
        say(f"  {row['name']:16s}{row['parameters']:11,}"
            f"{row['val_at_selected_mean']:17.4f} ± {row['val_at_selected_sd']:.4f}"
            f"{row['val_min_mean']:17.4f} ± {row['val_min_sd']:.4f}"
            f"{row['optimism_mean']:10.4f}{row['train_at_selected_mean']:12.4f}")

    by_name = {row["name"]: row for row in counts + neural}
    # Count models every neural model is compared with: the orders named in the
    # config (2 = the same information a bigram network has) and the dev-chosen one.
    wanted = study["bootstrap"].get("compare_orders", [2])
    references = [row for row in counts if row["order"] in wanted]
    if chosen not in references:
        references.append(chosen)
    pairs = [(row, other) for row in neural for other in references]
    gpts = [row for row in neural if row["name"] != "neural bigram"]
    if "neural bigram" in by_name:
        pairs += [(row, by_name["neural bigram"]) for row in gpts]
    pairs += [(gpts[i], gpts[j]) for i in range(len(gpts)) for j in range(i + 1, len(gpts))]

    comparisons = [compare(a, b, groups, study["bootstrap"]) for a, b in pairs]
    say("\nPaired bootstrap on the validation characters: mean loss of A minus B, 95% interval (negative: A is better)")
    for c in comparisons:
        say(f"  {c['a']:16s} - {c['b']:14s} {c['mean_diff']:+.4f}"
            f"   by character [{c['ci_by_character'][0]:+.3f}, {c['ci_by_character'][1]:+.3f}]"
            f"   by sentence ({c['sentences']}) [{c['ci_by_sentence'][0]:+.3f}, {c['ci_by_sentence'][1]:+.3f}]")

    return {"study_config": study, "seeds": seeds,
            "sizes": {"fit": len(fit), "dev": len(dev), "train": len(train_data), "val": len(val_data)},
            "count_models": counts, "dev_chosen_count_model": chosen["name"],
            "neural_models": neural, "comparisons": comparisons}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Dev-selected, multi-seed comparison of n-gram, bigram and GPT models.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--seeds", help="comma-separated, overrides the config (e.g. 1337 or 1,2,3)")
    parser.add_argument("--device", choices=["cpu", "mps", "auto"], help="override the device of every neural model")
    parser.add_argument("--out", default=str(ARTIFACTS / "eval" / "phase2_baseline_study.json"))
    args = parser.parse_args(argv)

    study = json.loads(Path(args.config).read_text())
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else None
    start = time.perf_counter()
    result = run_study(study, seeds, args.device)
    result["seconds"] = time.perf_counter() - start
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(strip(result), indent=1))
    print(f"\n{result['seconds']:.0f}s in total. Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
