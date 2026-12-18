"""
Train the character-level bigram model on the finance corpus.

    .venv-research/bin/python -m research.llm_lab.training.train_char_lm
    .venv-research/bin/python -m research.llm_lab.training.train_char_lm --steps 500 --device mps

One training step, in order:
  1. sample a batch           x, y: (B, T) token ids
  2. forward pass             logits (B, T, V), loss = cross-entropy (a scalar)
  3. backward pass            loss.backward() fills p.grad for every parameter p
                              (dLoss/dp, same shape as p)
  4. parameter update         AdamW nudges every p against its gradient
  5. zero the gradients       so the next step's gradients don't add onto these

Outputs (git-ignored) in research/llm_lab/artifacts/:
  checkpoints/char_bigram/model.pt      weights + config
  tokenizers/char_bigram.json           the vocabulary
  eval/char_bigram_metrics.json         loss curve, timings, sample text
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from research.llm_lab.data.dataset import bigram_entropy, get_batch, prepare, train_val_split
from research.llm_lab.models.bigram import BigramLanguageModel

LAB = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = LAB / "configs" / "char_bigram.json"
ARTIFACTS = LAB / "artifacts"


@dataclass
class TrainConfig:
    seed: int = 1337
    embed_dim: int = 32
    block_size: int = 32
    batch_size: int = 32
    steps: int = 3000
    learning_rate: float = 1e-2
    weight_decay: float = 0.0
    eval_interval: int = 300
    eval_batches: int = 50
    train_fraction: float = 0.9
    device: str = "cpu"
    sample_tokens: int = 300
    sample_temperature: float = 0.8
    sample_prompt: str = "The "


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "mps" if torch.backends.mps.is_available() else "cpu"
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS requested but not available on this machine.")
    return torch.device(name)


@torch.no_grad()
def estimate_loss(model, splits, cfg: TrainConfig, device, generator) -> dict[str, float]:
    """Average loss over several random batches: one batch alone is too noisy to trust."""
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = []
        for _ in range(cfg.eval_batches):
            x, y = get_batch(data, cfg.batch_size, cfg.block_size, generator)
            _, loss = model(x.to(device), y.to(device))
            losses.append(loss.item())
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def train(cfg: TrainConfig, verbose: bool = True, save: bool = True) -> dict:
    torch.manual_seed(cfg.seed)
    device = resolve_device(cfg.device)
    say = print if verbose else (lambda *a, **k: None)

    tokenizer, data = prepare()
    train_data, val_data = train_val_split(data, cfg.train_fraction)
    model = BigramLanguageModel(tokenizer.vocab_size, cfg.embed_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    # Separate random streams: batches drawn for evaluation never change which
    # batches training sees, so runs are reproducible step for step.
    batch_gen = torch.Generator().manual_seed(cfg.seed)
    eval_gen = torch.Generator().manual_seed(cfg.seed + 1)

    V = tokenizer.vocab_size
    floor = bigram_entropy(train_data.tolist())
    say(f"device={device}  corpus={len(data):,} chars  train={len(train_data):,}  val={len(val_data):,}")
    say(f"vocab size V={V}  parameters={model.num_parameters():,}")
    say(f"reference losses (nats/char): uniform guess ln(V)={math.log(V):.3f}   best possible bigram on train={floor:.3f}")

    history = []
    splits = {"train": train_data, "val": val_data}
    start = time.perf_counter()
    for step in range(cfg.steps + 1):
        if step % cfg.eval_interval == 0 or step == cfg.steps:
            losses = estimate_loss(model, splits, cfg, device, eval_gen)
            history.append({"step": step, **losses})
            say(f"step {step:5d}  train loss {losses['train']:.4f}  val loss {losses['val']:.4f}")
        if step == cfg.steps:
            break

        x, y = get_batch(train_data, cfg.batch_size, cfg.block_size, batch_gen)
        x, y = x.to(device), y.to(device)
        logits, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if step == 0:
            emb_grad = model.token_embedding.weight.grad
            say("first step, tensor shapes:")
            say(f"  x {tuple(x.shape)}  y {tuple(y.shape)}  logits {tuple(logits.shape)}  loss {tuple(loss.shape)} = {loss.item():.4f}")
            say(f"  embedding weight {tuple(model.token_embedding.weight.shape)}  its gradient {tuple(emb_grad.shape)}")
            say(f"  head weight {tuple(model.lm_head.weight.shape)} (PyTorch stores it as (V, D))  bias {tuple(model.lm_head.bias.shape)}")
        optimizer.step()
    elapsed = time.perf_counter() - start

    model.eval()
    sample_gen = torch.Generator().manual_seed(cfg.seed)
    prompt = torch.tensor([tokenizer.encode(cfg.sample_prompt)], dtype=torch.long)
    sample_ids = model.cpu().generate(prompt, cfg.sample_tokens, cfg.sample_temperature, sample_gen)
    sample = tokenizer.decode(sample_ids[0].tolist())
    say(f"\ntrained {cfg.steps} steps in {elapsed:.1f}s ({cfg.steps / elapsed:.0f} steps/s)")
    say(f"sample (temperature {cfg.sample_temperature}):\n{sample}\n")

    result = {
        "config": asdict(cfg),
        "device": str(device),
        "vocab_size": V,
        "parameters": model.num_parameters(),
        "uniform_loss": math.log(V),
        "bigram_floor_train": floor,
        "history": history,
        "seconds": elapsed,
        "sample": sample,
    }
    if save:
        ckpt_dir = ARTIFACTS / "checkpoints" / "char_bigram"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "config": asdict(cfg), "vocab_size": V}, ckpt_dir / "model.pt")
        tokenizer.save(ARTIFACTS / "tokenizers" / "char_bigram.json")
        (ARTIFACTS / "eval").mkdir(parents=True, exist_ok=True)
        (ARTIFACTS / "eval" / "char_bigram_metrics.json").write_text(json.dumps(result, indent=1))
        say(f"saved checkpoint, tokenizer and metrics under {ARTIFACTS}")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train the character-level bigram model.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", choices=["cpu", "mps", "auto"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)

    cfg = TrainConfig(**json.loads(Path(args.config).read_text()))
    for key in ("steps", "device", "seed"):
        if getattr(args, key) is not None:
            setattr(cfg, key, getattr(args, key))
    train(cfg, save=not args.no_save)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
