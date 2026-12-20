"""
Can a model of ours read a whole bench prompt? Context-window feasibility (Phase 3.6).

Phase 3.6 found that every saved checkpoint reads at most 64 tokens, while a
bench prompt is 415 to 1,144 BPE tokens long. Before anyone trains a longer
model, three questions need numbers, not guesses. This module measures them
and trains nothing.

  lengths      How long is our own data in BPE-4096 tokens? Pretraining
               chunks and whole filings, SFT conversations, RL prompts, the
               28 bench prompts and the 8 data-quality prompts. Train and dev
               splits only: every file goes through data.locked.guard, so a
               sealed test set cannot be read by accident.
  memory       What does one training step cost at T = 512, 1,024, 1,536 and
               2,048 for the Phase 3 nano and small shapes, with each
               attention and memory option? Every configuration runs in its
               own process with a memory cap, so one that does not fit fails
               with an out-of-memory error instead of swapping the laptop.
               Each process does a few steps on random tokens: memory and
               speed do not depend on what the tokens say.
  components   Forward + backward time of LayerNorm against RMSNorm, and of
               the GELU MLP against SwiGLU with the same number of parameters.

Next to each measured memory figure the report prints a prediction from a
formula (estimate_bytes), so the formula can be checked against the device.

    .venv-research/bin/python -m research.llm_lab.training.long_context
    .venv-research/bin/python -m research.llm_lab.training.long_context --only lengths
    .venv-research/bin/python -m research.llm_lab.training.long_context --only memory --steps 3

Writes artifacts/eval/phase_3_6/context_feasibility/feasibility.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

LAB = Path(__file__).resolve().parents[1]
DATASETS = LAB / "artifacts" / "datasets"
BPE = DATASETS / "pretrain" / "v1" / "tokenizers" / "bpe4096.json"
OUT = LAB / "artifacts" / "eval" / "phase_3_6" / "context_feasibility"

WINDOWS = (512, 1024, 1536, 2048)
RESERVE = 128                       # tokens kept free for the answer when a PROMPT has to fit
TOKENS_PER_STEP = 6144              # B x T per micro-batch: B = 12, 6, 4, 3 at the four windows
VOCAB = 4096
SHAPES = {                          # the Phase 3 scaling-study shapes (configs/scaling_study.json)
    "nano": dict(n_embd=128, n_head=4, n_layer=4, ff_dim=512),
    "small": dict(n_embd=256, n_head=8, n_layer=6, ff_dim=1024),
}
VARIANTS = {                        # name -> GPTConfig options, autocast dtype
    "manual fp32": (dict(attention="manual"), None),
    "sdpa fp32": (dict(attention="sdpa"), None),
    "sdpa fp32 + checkpointing": (dict(attention="sdpa", checkpoint=True), None),
    "sdpa bf16 autocast": (dict(attention="sdpa"), "bf16"),
    "sdpa fp32 + rope": (dict(attention="sdpa", position="rope"), None),
    "manual fp32, dropout 0": (dict(attention="manual", dropout=0.0), None),
    "sdpa fp32, dropout 0": (dict(attention="sdpa", dropout=0.0), None),
}


# --------------------------------------------------------------------------- #
#  1. Token lengths of our own data
# --------------------------------------------------------------------------- #
def records(path: Path) -> Iterator[dict]:
    """The records of a JSONL file, after checking that it is not inside a sealed test set."""
    from research.llm_lab.data.locked import guard
    with open(guard(path), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def rank(sorted_values: list[int], p: float) -> int:
    """Nearest-rank percentile: the smallest value with at least p of the values at or below it."""
    return sorted_values[max(0, math.ceil(p * len(sorted_values)) - 1)]


def summary(lengths: Iterable[int], reserve: int = 0) -> dict:
    """Mean, percentiles and the share that fits each window (keeping `reserve` tokens free)."""
    xs = sorted(lengths)
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 1), "p50": rank(xs, 0.50), "p90": rank(xs, 0.90),
            "p95": rank(xs, 0.95), "p99": rank(xs, 0.99), "max": xs[-1], "reserve": reserve,
            "fits": {w: round(sum(1 for n in xs if n + reserve <= w) / len(xs), 4) for w in WINDOWS}}


def pretrain_lengths(tokenizer, root: Path = DATASETS) -> dict:
    """Tokens per 4,096-byte chunk and per filing (sum of its chunks), and bytes per token."""
    out = {}
    for split in ("train", "dev"):
        chunks, filings, n_bytes = [], Counter(), 0
        for part in sorted((root / "pretrain" / "v1" / "chunks" / split).glob("part_*.jsonl")):
            for rec in records(part):
                n = len(tokenizer.encode(rec["text"]))
                chunks.append(n)
                filings[rec["id"].split("#")[0]] += n
                n_bytes += len(rec["text"].encode("utf-8"))
        out[split] = {"chunks": summary(chunks), "filings": summary(filings.values()),
                      "bytes_per_token": round(n_bytes / sum(chunks), 3), "tokens": sum(chunks)}
    return out


def conversation_lengths(tokenizer, root: Path = DATASETS) -> dict:
    """SFT: whole conversations (what training must fit) and the answer alone. RL: prompts (+ answer reserve)."""
    out = {}
    for split in ("train", "dev"):
        whole, answers, system = [], [], set()
        for rec in records(root / "sft" / "v1" / f"{split}.jsonl"):
            parts = [m["content"] for m in rec["messages"]]
            whole.append(len(tokenizer.encode("\n\n".join(parts))))
            answers.append(len(tokenizer.encode(rec["messages"][-1]["content"])))
            system.add(rec["messages"][0]["content"])
        out[f"sft {split}"] = {"conversation": summary(whole), "answer": summary(answers),
                               "system_prompt_tokens": sorted(len(tokenizer.encode(s)) for s in system)}
        prompts, refs = [], []
        for rec in records(root / "rl" / "v1" / f"{split}.jsonl"):
            prompts.append(len(tokenizer.encode("\n\n".join(m["content"] for m in rec["prompt"]))))
            refs.append(len(tokenizer.encode(rec["reference_output"])))
        out[f"rl {split}"] = {"prompt": summary(prompts, RESERVE), "reference_output": summary(refs)}
    return out


def bench_lengths(tokenizer) -> dict:
    """The bench prompts as the strict solver sends them: prompt + blank line + 'Answer: '."""
    from research.llm_lab.bench import schema, supplement
    out = {}
    for name, scenarios in (("bench v0.1 (28)", schema.load_scenarios()), ("data-quality 3.6 (8)", supplement.load()[0])):
        out[name] = summary((len(tokenizer.encode(schema.render_prompt(s) + "\n\nAnswer: ")) for s in scenarios), RESERVE)
    return out


def lengths() -> dict:
    from research.llm_lab.tokenizer.bpe import BPETokenizer
    tokenizer = BPETokenizer.load(BPE)
    start = time.perf_counter()
    result = {"tokenizer": str(BPE.relative_to(LAB)), "pretrain": pretrain_lengths(tokenizer),
              **conversation_lengths(tokenizer), **bench_lengths(tokenizer)}
    result["seconds"] = round(time.perf_counter() - start, 1)
    return result


# --------------------------------------------------------------------------- #
#  2. Memory and speed of a training step
# --------------------------------------------------------------------------- #
def estimate_bytes(shape: dict, B: int, T: int, attention: str = "manual", checkpoint: bool = False,
                   vocab: int = VOCAB) -> dict:
    """
    A memory prediction for one fp32 AdamW training step (bytes), made before running it.

      weights, gradients, AdamW m and v   16 bytes per parameter
      activations kept for backward, per layer:
        about 10 (B, T, D) tensors and 2 (B, T, F) tensors outside the scores
        hand-written attention only: 3 (B, H, T, T) tensors (softmax output,
        dropout mask, dropout output); the fused kernel keeps none of size T^2
      logits and their gradient           2 (B, T, V) tensors
      checkpointing: one (B, T, D) input per layer is kept, and one layer's
      activations exist at a time while it is recomputed
    """
    from research.llm_lab.models.gpt import GPTConfig, expected_parameter_count
    D, H, L, F = shape["n_embd"], shape["n_head"], shape["n_layer"], shape["ff_dim"]
    params = expected_parameter_count(GPTConfig(vocab_size=vocab, block_size=T, **shape))["total"]
    per_layer = 4 * B * T * (10 * D + 2 * F) + (4 * 3 * B * H * T * T if attention == "manual" else 0)
    layers = (L * 4 * B * T * D + per_layer) if checkpoint else L * per_layer
    parts = {"state": 16 * params, "activations": layers, "logits": 2 * 4 * B * T * vocab}
    parts["total"] = sum(parts.values())
    return parts


def one(spec: dict) -> dict:
    """A few training steps of one configuration, in this process. Called through `measure` in a fresh process."""
    import torch
    from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
    from research.llm_lab.training.train_gpt import TrainConfig, make_optimizer
    device = torch.device(spec["device"])
    if device.type == "mps":
        torch.mps.set_per_process_memory_fraction(spec["cap"])
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=spec.get("vocab", VOCAB), block_size=spec["T"], **{"dropout": 0.1, **spec["shape"], **spec["options"]})
    model = QuantMindNanoGPT(cfg).to(device)
    optimizer = make_optimizer(model, TrainConfig())
    g = torch.Generator().manual_seed(1)
    x = torch.randint(0, cfg.vocab_size, (spec["B"], spec["T"]), generator=g).to(device)   # (B, T)
    y = torch.randint(0, cfg.vocab_size, (spec["B"], spec["T"]), generator=g).to(device)   # (B, T)
    sync = torch.mps.synchronize if device.type == "mps" else (lambda: None)
    allocated = torch.mps.current_allocated_memory if device.type == "mps" else (lambda: 0)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(spec.get("autocast"))
    times, after_forward, losses = [], [], []
    for step in range(spec["warmup"] + spec["steps"]):
        sync()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            _, loss = model(x, y)
        sync()
        forward_bytes = allocated()                      # weights + optimizer state + every activation kept for backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        sync()
        if step >= spec["warmup"]:
            times.append(time.perf_counter() - start)
            after_forward.append(forward_bytes)
        losses.append(loss.item())
    seconds = statistics.median(times)
    return {"ok": True, "parameters": model.num_parameters(), "step_seconds": round(seconds, 4),
            "tokens_per_second": round(spec["B"] * spec["T"] / seconds), "allocated_after_forward_mb": round(max(after_forward) / 2**20),
            "driver_mb": round(torch.mps.driver_allocated_memory() / 2**20) if device.type == "mps" else None,
            "losses_finite": all(math.isfinite(v) for v in losses), "first_loss": round(losses[0], 4)}


def measure(spec: dict, timeout: int = 600) -> dict:
    """Run `one(spec)` in a fresh Python process: a crash or an out-of-memory error stays in that process."""
    cmd = [sys.executable, "-B", "-m", "research.llm_lab.training.long_context", "--one", json.dumps(spec)]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=LAB.parents[1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout} s"}
    if done.returncode == 0:
        return json.loads(done.stdout.strip().splitlines()[-1])
    text = done.stderr.strip().splitlines()
    error = "out of memory" if "out of memory" in done.stderr.lower() else (text[-1] if text else f"exit {done.returncode}")
    return {"ok": False, "error": error}


def memory(device: str = "mps", steps: int = 5, warmup: int = 2, cap: float = 0.6) -> dict:
    rows = []
    for model, shape in SHAPES.items():
        for T in WINDOWS:
            B = TOKENS_PER_STEP // T
            for variant, (options, autocast) in VARIANTS.items():
                spec = {"model": model, "shape": shape, "T": T, "B": B, "options": options, "autocast": autocast,
                        "device": device, "cap": cap, "steps": steps, "warmup": warmup}
                predicted = estimate_bytes(shape, B, T, options.get("attention", "manual"), options.get("checkpoint", False))
                result = measure(spec)
                rows.append({"model": model, "T": T, "B": B, "variant": variant,
                             "predicted_mb": round(predicted["total"] / 2**20), **result})
                print(f"  {model:5} T={T:5} B={B:2} {variant:28} "
                      + (f"{result['step_seconds']:.3f} s/step  {result['tokens_per_second']:>7,} tok/s  "
                         f"{result['allocated_after_forward_mb']:>6,} MB (predicted {rows[-1]['predicted_mb']:,})"
                         if result["ok"] else result["error"]), flush=True)
    import torch
    return {"device": device, "steps": steps, "warmup": warmup, "tokens_per_micro_batch": TOKENS_PER_STEP,
            "cap_fraction": cap, "recommended_max_mb": round(torch.mps.recommended_max_memory() / 2**20) if device == "mps" else None,
            "rows": rows}


# --------------------------------------------------------------------------- #
#  3. Components: normalisation and MLP variants
# --------------------------------------------------------------------------- #
def components(device: str = "mps", n: int = TOKENS_PER_STEP, D: int = 256, F: int = 1024, reps: int = 30) -> dict:
    """Forward + backward milliseconds on an (n, D) activation, median of `reps` after warm-up."""
    import torch
    import torch.nn as nn

    class SwiGLU(nn.Module):
        """Shazeer (2020): silu(x W1) * (x W3), then W2. Hidden width chosen for the GELU MLP's parameter count."""

        def __init__(self, D: int, hidden: int) -> None:
            super().__init__()
            self.w1, self.w3 = nn.Linear(D, hidden, bias=False), nn.Linear(D, hidden, bias=False)
            self.w2 = nn.Linear(hidden, D, bias=False)

        def forward(self, x):
            return self.w2(nn.functional.silu(self.w1(x)) * self.w3(x))

    dev = torch.device(device)
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    hidden = round((2 * D * F + F + D) / (3 * D))
    modules = {"LayerNorm": nn.LayerNorm(D), "RMSNorm": nn.RMSNorm(D),
               "GELU MLP (D-F-D)": nn.Sequential(nn.Linear(D, F), nn.GELU(), nn.Linear(F, D)),
               f"SwiGLU (hidden {hidden})": SwiGLU(D, hidden)}
    out = {}
    for name, module in modules.items():
        module = module.to(dev)
        x = torch.randn(n, D, device=dev, requires_grad=True)
        times = []
        for i in range(reps + 5):
            sync()
            start = time.perf_counter()
            module(x).sum().backward()
            sync()
            if i >= 5:
                times.append(time.perf_counter() - start)
        out[name] = {"ms": round(1000 * statistics.median(times), 3), "parameters": sum(p.numel() for p in module.parameters())}
    return {"device": device, "rows": n, "D": D, "F": F, "results": out}


# --------------------------------------------------------------------------- #
#  Report
# --------------------------------------------------------------------------- #
def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def markdown(result: dict) -> str:
    lines = ["# Context-window feasibility (Phase 3.6)", "",
             f"Measured on {result['machine']}, {result['when']}. Nothing here is a training run: lengths come from the "
             "tokenizer, memory and speed from a few steps on random tokens.", ""]
    if "lengths" in result:
        L = result["lengths"]
        lines += ["## Token lengths (BPE-4096), train and dev splits only", "",
                  f"Fits = share whose length (plus {RESERVE} tokens for the answer, where a reserve is shown) is at most the window.", "",
                  "| Data | Unit | n | Mean | p50 | p90 | p99 | Max | Reserve | Fits 512 | Fits 1,024 | Fits 1,536 | Fits 2,048 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

        def row(data, unit, s):
            f = {int(w): share for w, share in s["fits"].items()}        # JSON turns the window keys into strings
            lines.append(f"| {data} | {unit} | {s['n']:,} | {s['mean']:,} | {s['p50']:,} | {s['p90']:,} | {s['p99']:,} | {s['max']:,} | "
                         f"{s['reserve']} | {_pct(f[512])} | {_pct(f[1024])} | {_pct(f[1536])} | {_pct(f[2048])} |")

        for split, p in L["pretrain"].items():
            row(f"pretrain {split}", "4,096-byte chunk", p["chunks"])
            row(f"pretrain {split}", "whole filing", p["filings"])
        for split in ("train", "dev"):
            row(f"SFT {split}", "conversation", L[f"sft {split}"]["conversation"])
            row(f"SFT {split}", "answer only", L[f"sft {split}"]["answer"])
            row(f"RL {split}", "prompt", L[f"rl {split}"]["prompt"])
        for name in ("bench v0.1 (28)", "data-quality 3.6 (8)"):
            row(name, "prompt + 'Answer: '", L[name])
        lines += ["", "Bytes per token: " + ", ".join(f"pretrain {s} {p['bytes_per_token']}" for s, p in L["pretrain"].items())
                  + f". SFT system prompt: {L['sft train']['system_prompt_tokens']} tokens. Measured in {L['seconds']} s.", ""]
    if "memory" in result:
        M = result["memory"]
        lines += ["## One training step: memory and speed", "",
                  f"Device {M['device']}, {M['tokens_per_micro_batch']:,} tokens per micro-batch (B x T), median of {M['steps']} steps after "
                  f"{M['warmup']} warm-up steps, AdamW, dropout 0.1, vocabulary {VOCAB:,}. Each configuration ran in its own process, capped at "
                  f"{_pct(M['cap_fraction'])} of the recommended {M['recommended_max_mb']:,} MB; 'out of memory' means it did not fit under the cap.", "",
                  "| Model | T | B | Variant | s/step | tokens/s | MB after forward | MB predicted | Driver MB | Loss finite |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in M["rows"]:
            if r["ok"]:
                lines.append(f"| {r['model']} | {r['T']:,} | {r['B']} | {r['variant']} | {r['step_seconds']:.3f} | {r['tokens_per_second']:,} | "
                             f"{r['allocated_after_forward_mb']:,} | {r['predicted_mb']:,} | {r['driver_mb']:,} | {r['losses_finite']} |")
            else:
                lines.append(f"| {r['model']} | {r['T']:,} | {r['B']} | {r['variant']} | {r['error']} | | | {r['predicted_mb']:,} | | |")
        lines.append("")
    if "components" in result:
        C = result["components"]
        lines += ["## Components: forward + backward on one activation", "",
                  f"Device {C['device']}, input ({C['rows']:,}, {C['D']}), median of 30.", "",
                  "| Module | ms | Parameters |", "|---|---|---|"]
        lines += [f"| {k} | {v['ms']} | {v['parameters']:,} |" for k, v in C["results"].items()]
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", choices=("lengths", "memory", "components"))
    ap.add_argument("--device", default="mps")
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--cap", type=float, default=0.6, help="fraction of the recommended MPS working set each run may use")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--combine", action="store_true", help="merge the feasibility_<part>.json files of earlier --only runs into one report")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.one:
        print(json.dumps(one(json.loads(args.one))))
        return 0
    if args.combine:
        result = {}
        for part in ("lengths", "memory", "components"):
            path = args.out / f"feasibility_{part}.json"
            if path.exists():
                piece = json.loads(path.read_text())
                result.setdefault("machine", piece["machine"])
                result["when"] = ", ".join(x for x in (result.get("when"), f"{part} {piece['when']}") if x)
                result[part] = piece[part]
        (args.out / "feasibility.json").write_text(json.dumps(result, indent=1) + "\n")
        (args.out / "feasibility.md").write_text(markdown(result) + "\n")
        print(f"wrote {args.out / 'feasibility'}.json and .md from {', '.join(k for k in ('lengths', 'memory', 'components') if k in result)}")
        return 0
    result = {"machine": f"{platform.machine()} {platform.mac_ver()[0] or platform.system()}",
              "when": time.strftime("%Y-%m-%d %H:%M"), "python": platform.python_version()}
    if args.only in (None, "lengths"):
        print("token lengths ...", flush=True)
        result["lengths"] = lengths()
    if args.only in (None, "memory"):
        print("training steps ...", flush=True)
        result["memory"] = memory(args.device, args.steps, cap=args.cap)
    if args.only in (None, "components"):
        print("components ...", flush=True)
        result["components"] = components(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = "feasibility" if args.only is None else f"feasibility_{args.only}"
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=1) + "\n")
    (args.out / f"{stem}.md").write_text(markdown(result) + "\n")
    print(f"wrote {args.out / stem}.json and .md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
