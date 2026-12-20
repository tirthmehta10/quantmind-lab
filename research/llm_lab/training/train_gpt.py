"""
Train QuantMind Nano GPT on the finance corpus (same tokenizer, same split as
the Phase 1 bigram model).

    .venv-research/bin/python -m research.llm_lab.training.train_gpt --steps 50 --no-save   # smoke test
    .venv-research/bin/python -m research.llm_lab.training.train_gpt                        # full run
    .venv-research/bin/python -m research.llm_lab.training.train_gpt --benchmark            # CPU vs MPS speed

What is new compared with the Phase 1 loop:
  * learning-rate schedule: linear warm-up, then cosine decay to min_lr
  * gradient clipping at grad_clip, and the pre-clip gradient norm is logged
  * weight decay on 2-D parameters only (weight matrices and embedding
    tables), never on biases or LayerNorm gains
  * evaluation scores the WHOLE train and val splits deterministically
    (eval/lm_eval.full_split_loss) instead of random batches
  * the checkpoint with the best validation loss is the one saved

Three layers, smallest first:
  training_step   one optimiser update. Everything that trains goes through it.
  run_training    the loop: batches, schedule, periodic evaluation, best-so-far.
                  No file I/O and no knowledge of the model, so the baseline
                  study (eval/baseline_study.py) trains the bigram with it too.
  train           the GPT experiment: build model and data, run the loop, save
                  checkpoints, metrics and samples.

A caution about "best validation loss": the checkpoint is CHOSEN with the
validation text, so that number is a little too good to be an honest estimate
of the loss on new text. eval/baseline_study.py measures by how much.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch

from research.llm_lab.data.dataset import bigram_entropy, get_batch, prepare, train_val_split
from research.llm_lab.eval.lm_eval import full_split_loss
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT

LAB = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = LAB / "configs" / "nano_gpt.json"
ARTIFACTS = LAB / "artifacts"


@dataclass
class TrainConfig:
    seed: int = 1337
    batch_size: int = 32
    steps: int = 2000
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    train_fraction: float = 0.9
    device: str = "cpu"
    sample_tokens: int = 400
    sample_temperature: float = 0.8
    sample_prompts: list[str] = field(default_factory=lambda: ["The ", "Investors ", "Gold "])
    run_name: str = "nano_gpt"


def load_config(path: str | Path) -> tuple[GPTConfig, TrainConfig]:
    raw = json.loads(Path(path).read_text())
    return GPTConfig(**raw["model"]), TrainConfig(**raw["train"])


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up from 0 to learning_rate, then cosine decay down to min_lr."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    return cfg.min_lr + 0.5 * (cfg.learning_rate - cfg.min_lr) * (1 + math.cos(math.pi * min(1.0, progress)))


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    # Decay the 2-D parameters (weight matrices and embedding tables) toward
    # zero. Leave the 1-D ones alone: biases are few and do not drive
    # overfitting, and pulling a LayerNorm gain toward 0 would fight the
    # normalisation it exists to provide.
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.learning_rate,
        betas=(0.9, 0.99),
    )


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but not available on this machine.")
    return torch.device(name)


def training_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    grad_clip: float,
) -> tuple[float, float, torch.Tensor]:
    """
    One update: set the learning rate, forward, backward, clip, step.

    x, y: (B, T) token ids, already on the model's device.
    Returns (loss, gradient norm BEFORE clipping, logits (B, T, V)).
    grad_clip <= 0 switches clipping off; the norm is still measured.
    """
    for group in optimizer.param_groups:
        group["lr"] = lr
    logits, loss = model(x, y)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    # clip_grad_norm_ shrinks all gradients by one common factor so that their
    # overall length is at most max_norm (direction unchanged), and RETURNS the
    # length they had before. That pre-clip number is the one worth logging:
    # after clipping it would just read "grad_clip" whenever clipping is active.
    max_norm = grad_clip if grad_clip > 0 else float("inf")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()
    optimizer.step()
    return loss.item(), grad_norm, logits


def accumulated_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    lr: float,
    grad_clip: float,
    micro_batches: int,
) -> tuple[float, float]:
    """
    One update from `micro_batches` forward/backward passes (Phase 3.6, for long contexts).

    The batch (B, T) is split into k = micro_batches pieces of (B/k, T). Each
    piece's mean loss is divided by k before backward, and backward ADDS into
    .grad, so after k passes .grad holds

        sum_i (1/k) grad(mean loss of piece i) = grad(mean loss of the whole batch)

    exactly the gradient of training_step on the full batch (up to float
    rounding; dropout draws different masks). Memory for activations is that
    of one piece. Measured for the nano GPT at T = 2,048 with a batch of 3 and
    no gradient checkpointing: 1.2 to 2.5 GB, depending on the attention and
    the dropout (CONTEXT_WINDOW_EXPLAINED.md). A batch of 32 in one pass would
    hold about ten times those activations (an estimate, not measured), while
    8 pieces of 4 stay close to the measured size.
    Clipping and the optimizer step happen once, on the summed gradient.
    Returns (mean loss over the batch, gradient norm before clipping).
    """
    B = x.shape[0]
    if micro_batches < 1 or B % micro_batches:
        raise ValueError(f"batch of {B} cannot be split into {micro_batches} equal micro-batches")
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for xs, ys in zip(x.chunk(micro_batches), y.chunk(micro_batches)):   # (B/k, T) each
        _, loss = model(xs, ys)
        (loss / micro_batches).backward()
        total += loss.item() / micro_batches
    max_norm = grad_clip if grad_clip > 0 else float("inf")
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm).item()
    optimizer.step()
    return total, grad_norm


def run_training(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_data: torch.Tensor,
    cfg: TrainConfig,
    block_size: int,
    device: torch.device,
    evaluate: Callable[[int], dict],
    select_on: str = "val_loss",
    stop_step: int | None = None,
    on_best: Callable[[dict], None] | None = None,
    say: Callable[..., None] | None = None,
) -> dict:
    """
    The training loop itself: no file I/O, and nothing specific to the GPT.

    evaluate(step) -> dict   called before step 0, every cfg.eval_interval
                             steps, and after the last step. Whatever it
                             returns becomes that row of the history; it must
                             contain the key named by select_on.
    select_on                the held-out loss to minimise when deciding which
                             step was best.
    stop_step                stop here while keeping the learning-rate schedule
                             of a cfg.steps-long run, so a short run retraces
                             the beginning of a long one exactly.
    on_best(row)             called each time select_on improves, while the
                             model still holds those weights (save them here).

    Returns the history, the best row, a CPU copy of the weights at the best
    row, and timings.
    """
    say = say or (lambda *a, **k: None)
    last_step = cfg.steps if stop_step is None else min(stop_step, cfg.steps)
    batch_gen = torch.Generator().manual_seed(cfg.seed)   # training batches get their own random stream

    history: list[dict] = []
    best: dict | None = None
    best_state: dict[str, torch.Tensor] | None = None
    lr: float | None = None            # learning rate of the most recent update
    grad_norms: list[float] = []       # pre-clip norms of the updates since the last evaluation
    train_seconds = 0.0
    start = time.perf_counter()

    for step in range(last_step + 1):
        if step % cfg.eval_interval == 0 or step == last_step:
            row = {
                "step": step,
                **evaluate(step),
                "lr": lr,
                "grad_norm": sum(grad_norms) / len(grad_norms) if grad_norms else None,
            }
            grad_norms = []
            history.append(row)
            improved = best is None or row[select_on] < best[select_on]
            if improved:
                best = row
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if on_best is not None:
                    on_best(row)
            losses = "  ".join(f"{k} {v:.4f}" for k, v in row.items() if k.endswith("_loss"))
            lr_text = f"{lr:.2e}" if lr is not None else "   -    "
            gn_text = f"{row['grad_norm']:.3f}" if row["grad_norm"] is not None else "  -  "
            say(f"step {step:5d}  {losses}  lr {lr_text}  grad-norm {gn_text}{'  * best' if improved else ''}")
        if step == last_step:
            break

        t0 = time.perf_counter()
        lr = lr_at(step, cfg)
        x, y = get_batch(train_data, cfg.batch_size, block_size, batch_gen)   # (B, T) each
        loss, grad_norm, logits = training_step(model, optimizer, x.to(device), y.to(device), lr, cfg.grad_clip)
        if device.type == "mps":
            torch.mps.synchronize()
        train_seconds += time.perf_counter() - t0

        if not math.isfinite(loss):
            raise FloatingPointError(f"loss became {loss} at step {step}: lower the learning rate")
        grad_norms.append(grad_norm)
        if step == 0:
            say(f"first step, tensor shapes: x {tuple(x.shape)}  y {tuple(y.shape)}  "
                f"logits {tuple(logits.shape)}  loss {loss:.4f}")

    return {
        "history": history,
        "best": best,
        "best_state": best_state,
        "steps_run": last_step,
        "train_seconds": train_seconds,
        "total_seconds": time.perf_counter() - start,
    }


def sample_texts(model_cfg: GPTConfig, state: dict[str, torch.Tensor], tokenizer, cfg: TrainConfig) -> dict[str, str]:
    """cfg.sample_tokens new characters after each prompt, on CPU, with a fixed seed per prompt."""
    model = QuantMindNanoGPT(model_cfg)
    model.load_state_dict({k: v.cpu() for k, v in state.items()})
    out = {}
    for i, prompt in enumerate(cfg.sample_prompts):
        gen = torch.Generator().manual_seed(cfg.seed + i)
        ids = model.generate(torch.tensor([tokenizer.encode(prompt)]), cfg.sample_tokens, cfg.sample_temperature, gen)
        out[prompt] = tokenizer.decode(ids[0].tolist())
    return out


def train(
    model_cfg: GPTConfig,
    cfg: TrainConfig,
    verbose: bool = True,
    save: bool = True,
    artifacts_dir: str | Path = ARTIFACTS,
) -> dict:
    say = print if verbose else (lambda *a, **k: None)
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)

    tokenizer, data = prepare()
    if tokenizer.vocab_size != model_cfg.vocab_size:
        raise ValueError(f"config vocab_size {model_cfg.vocab_size} != tokenizer {tokenizer.vocab_size}")
    train_data, val_data = train_val_split(data, cfg.train_fraction)
    model = QuantMindNanoGPT(model_cfg).to(device)
    optimizer = make_optimizer(model, cfg)
    T = model_cfg.block_size

    uniform = math.log(model_cfg.vocab_size)
    floor = bigram_entropy(train_data.tolist())
    say(f"device={device}  parameters={model.num_parameters():,}  train={len(train_data):,} chars  val={len(val_data):,} chars")
    say(f"references: uniform ln(V)={uniform:.3f}  bigram floor (train)={floor:.3f}")
    if model_cfg.n_layer > 0:
        head = model.blocks[0].attn.heads[0]
        say(f"per head: q/k/v weight {tuple(head.query.weight.shape)} (PyTorch stores (hs, D))  "
            f"attention weights (B, T, T) = ({cfg.batch_size}, {T}, {T})")

    artifacts_dir = Path(artifacts_dir)
    ckpt_dir = artifacts_dir / "checkpoints" / cfg.run_name

    def checkpoint(row: dict) -> dict:
        return {"state_dict": model.state_dict(), "model_config": asdict(model_cfg),
                "train_config": asdict(cfg), "step": row["step"], "val_loss": row["val_loss"]}

    def evaluate(step: int) -> dict:
        tr = full_split_loss(model, train_data, T, device)
        va = full_split_loss(model, val_data, T, device)
        return {"train_loss": tr["loss"], "val_loss": va["loss"], "val_perplexity": va["perplexity"]}

    def save_best(row: dict) -> None:
        if save:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(checkpoint(row), ckpt_dir / "best.pt")

    run = run_training(model, optimizer, train_data, cfg, T, device, evaluate, on_best=save_best, say=say)
    history, best = run["history"], run["best"]

    steps_per_second = run["steps_run"] / max(run["train_seconds"], 1e-9)
    say(f"\ntraining steps: {run['steps_run']} in {run['train_seconds']:.1f}s ({steps_per_second:.1f} steps/s)"
        f"; with evaluation {run['total_seconds']:.1f}s")
    say(f"best val loss {best['val_loss']:.4f} at step {best['step']} (train loss then {best['train_loss']:.4f})")
    say(f"final val loss {history[-1]['val_loss']:.4f} at step {history[-1]['step']} "
        f"(train loss {history[-1]['train_loss']:.4f})")

    samples = {}
    if cfg.sample_tokens > 0 and cfg.sample_prompts:
        samples = {
            "best": sample_texts(model_cfg, run["best_state"], tokenizer, cfg),
            "final": sample_texts(model_cfg, model.state_dict(), tokenizer, cfg),
        }
        for which in ("best", "final"):
            say(f"\nsamples from the {which} weights (temperature {cfg.sample_temperature}):")
            for text in samples[which].values():
                say("  " + repr(text[:160]))

    result = {
        "model_config": asdict(model_cfg),
        "train_config": asdict(cfg),
        "device": str(device),
        "parameters": model.num_parameters(),
        "uniform_loss": uniform,
        "bigram_floor_train": floor,
        "history": history,
        "best": best,
        "final": history[-1],
        "train_seconds": run["train_seconds"],
        "total_seconds": run["total_seconds"],
        "steps_per_second": steps_per_second,
        "samples": samples,
    }
    if save:
        # Also keep the final weights: comparing them with the best-val ones
        # is how memorisation shows up (see eval/compare_models.py).
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint(history[-1]), ckpt_dir / "last.pt")
        tokenizer.save(artifacts_dir / "tokenizers" / f"{cfg.run_name}.json")
        out = artifacts_dir / "eval" / f"{cfg.run_name}_metrics.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=1))
        say(f"\nsaved best and last checkpoints to {ckpt_dir}\nsaved metrics to {out}")
    return result


def load_checkpoint(path: str | Path, device="cpu") -> QuantMindNanoGPT:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = QuantMindNanoGPT(GPTConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def benchmark(model_cfg: GPTConfig, cfg: TrainConfig, steps: int = 200) -> dict[str, float]:
    """
    Training steps per second on CPU and (if present) MPS: the same update that training uses.
    MPS timings wander by 20-30% from run to run on this fanless laptop; read them as a range.
    """
    results = {}
    _, data = prepare()
    train_data, _ = train_val_split(data, cfg.train_fraction)
    for name in ["cpu"] + (["mps"] if torch.backends.mps.is_available() else []):
        device = torch.device(name)
        torch.manual_seed(cfg.seed)
        model = QuantMindNanoGPT(model_cfg).to(device)
        optimizer = make_optimizer(model, cfg)
        gen = torch.Generator().manual_seed(cfg.seed)
        for i in range(steps + 10):                      # the first 10 steps are warm-up, not timed
            if i == 10:
                if name == "mps":
                    torch.mps.synchronize()
                t0 = time.perf_counter()
            x, y = get_batch(train_data, cfg.batch_size, model_cfg.block_size, gen)
            training_step(model, optimizer, x.to(device), y.to(device), lr_at(i, cfg), cfg.grad_clip)
        if name == "mps":
            torch.mps.synchronize()
        results[name] = steps / (time.perf_counter() - t0)
        print(f"{name}: {results[name]:.1f} training steps/s  (batch {cfg.batch_size} × {model_cfg.block_size} tokens)")
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train QuantMind Nano GPT.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", choices=["cpu", "mps", "auto"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--benchmark", action="store_true", help="Compare CPU vs MPS speed and exit.")
    args = parser.parse_args(argv)

    model_cfg, cfg = load_config(args.config)
    for key in ("steps", "device", "seed"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))
    if args.benchmark:
        benchmark(model_cfg, cfg)
        return 0
    train(model_cfg, cfg, save=not args.no_save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
