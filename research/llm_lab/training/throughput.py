"""
How fast, and for how long, can this laptop train the Phase 4 setup? (Phase 4A)

Two earlier figures disagree. Phase 3.6 measured 38,815 tokens/s in 5-step runs on random tokens,
with no accumulation and no real data. The Phase 3.7 smoke test measured 15,286 tokens/s, on
battery and with the machine asleep for most of the run. Before a full run is approved, this
module measures the run itself, awake and on mains power. It keeps no model: every model it
builds is thrown away. Each of the three parts that read the real text stops at 50 updates or fewer
(the driver's own limit without the owner's approval); together they make 130, each from fresh
weights. The long part runs on random tokens.

    .venv-research/bin/python -m research.llm_lab.training.throughput                   # every part, about 20 minutes
    .venv-research/bin/python -m research.llm_lab.training.throughput --only roof        # what the GPU reaches on matrix products
    .venv-research/bin/python -m research.llm_lab.training.throughput --only sustained --minutes 15

  conditions  power source, Low Power Mode, the macOS thermal state, chip, memory, versions; at
              the start and again at the end
  roof        achieved FLOP/s of matrix products: large square ones (the practical ceiling) and
              the model's own shapes, in fp32 and bf16
  parts       the pieces of one pass, timed alone (forward + backward): the attention kernel, one
              MLP, the four projections, the output layer with its loss, and the optimizer step
  real        the pretraining driver's own train() on the real train text, 50 updates: the time
              per update, a dev evaluation, a checkpoint write, and reading one batch
  variants    the configured update (8,192 tokens in 2 passes of 2 x 2,048) against one change at
              a time: 1 or 4 passes, hand-written attention, bf16 autocast, fused AdamW, one host
              sync per update, torch.compile, and the CPU. Random tokens, each in its own process
              with a memory cap. The configured update runs first and again last: the control
              for a machine that heats up during the measurement
  sustained   the configured update for N minutes on random tokens: tokens/s minute by minute and
              the thermal state every 30 s. A fanless laptop slows down when it is hot
  parity      bf16 autocast against fp32, from the same weights on the same real batches, 40
              updates each, then the dev loss of both
  budget      the full run's time from these measurements: its updates, evaluations and saves, at
              three speeds and along the sustained curve (--only budget recomputes it alone)

The order matters on a fanless laptop: the short real-text part and the sustained part run first,
from a cool machine, as a real run would start; then the machine idles until macOS reads it as
nominal again (at least 3 minutes), and the comparisons follow.

THE ARITHMETIC OF ONE TOKEN (flops_per_token). One token through L blocks of width D, MLP width
F, vocabulary V and window T costs, in the forward pass,

    projections and MLP   L x (8 D^2 + 4 D F)      q, k, v and the output projection hold 4 D^2
                                                   weights and the MLP 2 D F; a weight is one
                                                   multiply and one add: 2 FLOPs
    attention             L x 2 D (T + 1)          per key a token visible: q.k (2 D) and its share
                                                   of the weighted sum of v (2 D); a causal token
                                                   sees (T + 1) / 2 keys on average
    output layer          2 D V

and training about 3 times that: the backward pass computes two products for each one of the
forward (the gradient for the input and the one for the weights). For the nano shape at T =
2,048 that is 1,572,864 + 2,098,176 + 1,048,576 = 4,719,616 FLOPs forward and 14.2 MFLOP per
trained token. Attention is 44% of it: at a long window a narrow model spends most of its
arithmetic comparing tokens, not transforming them.

MEASURING ON MPS. The GPU runs asynchronously: a Python line returns when its work is queued, not
when it is done. Every timed region therefore starts and ends with torch.mps.synchronize(). The
first updates of a process (kernel compilation, memory allocation) are discarded, and times are
medians with the 10th and 90th percentiles, because a laptop's timings have long tails.

Writes artifacts/eval/phase_4a/throughput.{json,md}.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / "artifacts" / "eval" / "phase_4a"
REAL_MAX_UPDATES = 50                 # as pretrain.SMOKE_MAX_STEPS: past 50 updates on the real text is a training run
THERMAL = {0: "nominal", 1: "fair", 2: "serious", 3: "critical"}        # NSProcessInfo.thermalState
MB = 2 ** 20

# One change at a time against the configured update. Model fields go to GPTConfig, the rest to the update.
VARIANTS: dict[str, dict] = {
    "configured": {},
    "1 pass of 4 sequences": {"micro_batches": 1},
    "4 passes of 1 sequence": {"micro_batches": 4},
    "hand-written attention": {"attention": "manual"},
    "bf16 autocast": {"precision": "bf16"},
    "fused AdamW": {"optimizer": "fused"},
    "one host sync per update": {"syncs": "once"},
    "torch.compile": {"compile": True},
    "fused AdamW + one sync + compile": {"optimizer": "fused", "syncs": "once", "compile": True},
    "configured (repeat)": {},
    "CPU": {"device": "cpu", "steps": 3, "warmup": 1},
}
MODEL_FIELDS = {"attention", "dropout", "position", "tie_weights", "checkpoint"}


# --------------------------------------------------------------------------- #
#  Arithmetic
# --------------------------------------------------------------------------- #
def flops_per_token(n_embd: int, n_layer: int, ff_dim: int, vocab_size: int, block_size: int) -> dict:
    """
    Forward FLOPs for one token at a full window, by part, and the training estimate (3 x forward).
    Attention counts the keys a causal token sees, (T + 1) / 2 on average; a kernel that computes
    the masked half too does more work than this, which is then not useful work.
    """
    D, L, F, V, T = n_embd, n_layer, ff_dim, vocab_size, block_size
    parts = {"projections_and_mlp": L * (8 * D * D + 4 * D * F), "attention": L * 2 * D * (T + 1), "output_layer": 2 * D * V}
    forward = sum(parts.values())
    return {**parts, "forward": forward, "training": 3 * forward, "attention_share": round(parts["attention"] / forward, 4)}


def percentiles(values: list[float]) -> dict:
    """Median, 10th and 90th percentiles (nearest rank) of a list of seconds."""
    xs = sorted(values)
    pick = lambda p: xs[max(0, math.ceil(p * len(xs)) - 1)]
    return {"n": len(xs), "median": round(statistics.median(xs), 5), "p10": round(pick(0.10), 5), "p90": round(pick(0.90), 5)}


def sustained_summary(rows: list[tuple[float, float]], tokens_per_update: int, warmup_seconds: float = 30.0,
                      window_seconds: float = 180.0) -> dict:
    """
    rows: (seconds since the start when the update ended, seconds the update took), in order.
    Per minute: updates and tokens/s (from the median update). Early: the window after the warm-up;
    late: the last window. The ratio late / early is the sustained share of the early speed.
    """
    if not rows:
        return {}
    end = rows[-1][0]
    minutes = []
    for m in range(int(end // 60) + 1):
        inside = [s for t, s in rows if m * 60 <= t < (m + 1) * 60]
        if inside:
            minutes.append({"minute": m, "updates": len(inside), "tokens_per_second": round(tokens_per_update / statistics.median(inside))})
    early = [s for t, s in rows if warmup_seconds <= t < warmup_seconds + window_seconds] or [s for _, s in rows]
    late = [s for t, s in rows if t >= end - window_seconds] or [s for _, s in rows]
    early_rate, late_rate = tokens_per_update / statistics.median(early), tokens_per_update / statistics.median(late)
    slower = next((m["minute"] for m in minutes if m["minute"] > 0 and m["tokens_per_second"] < 0.9 * early_rate), None)
    return {"updates": len(rows), "seconds": round(end, 1), "early_tokens_per_second": round(early_rate),
            "late_tokens_per_second": round(late_rate), "late_over_early": round(late_rate / early_rate, 4),
            "first_minute_10_percent_slower": slower, "overall_median_seconds": round(statistics.median(s for _, s in rows), 5),
            "minutes": minutes}


def run_budget(updates: int, eval_interval: int, save_interval: int, seconds_per_update: float, eval_seconds: float,
               save_seconds: float, open_seconds: float) -> dict:
    """The run's wall time: its updates, the evaluations (step 0, every eval_interval, the last) and the saves."""
    evals = len({s for s in range(0, updates + 1, eval_interval)} | {updates})
    saves = len({s for s in range(save_interval, updates + 1, save_interval)} | {updates})
    parts = {"updates": updates * seconds_per_update, "evaluations": evals * eval_seconds,
             "best_and_latest_saves": (evals + saves) * save_seconds, "opening_the_data": open_seconds}
    return {"evaluations": evals, "latest_saves": saves, "seconds": {k: round(v, 1) for k, v in parts.items()},
            "total_minutes": round(sum(parts.values()) / 60, 1)}


CURVE = "along the sustained curve, from a cool start"


def budgets(result: dict, steps: int, eval_interval: int, save_interval: int) -> dict:
    """
    The full run's time from the saved measurements: at the early and the late sustained speeds, at
    the real-text speed, and along the sustained curve itself. The last is the time the sustained part
    took to make `steps` updates: a run that starts cool and heats up, as the real one will.
    """
    r, s = result["real"], result["sustained"]
    eval_seconds = statistics.median(e["seconds"] for e in r["dev_evaluations"])
    per_update = {"at the early sustained speed": r["tokens_per_update"] / s["summary"]["early_tokens_per_second"],
                  "at the late (hot) sustained speed": r["tokens_per_update"] / s["summary"]["late_tokens_per_second"],
                  "at the real-text speed (50 updates)": r["tokens_per_update"] / r["tokens_per_second"]}
    rows = s.get("rows", [])
    if len(rows) >= steps:
        per_update[CURVE] = rows[steps - 1][0] / steps                       # seconds since the start, at update `steps`
    return {name: run_budget(steps, eval_interval, save_interval, seconds, eval_seconds, r["save_seconds"],
                             r["open_data_seconds"]) for name, seconds in per_update.items()}


# --------------------------------------------------------------------------- #
#  The machine
# --------------------------------------------------------------------------- #
def _run(cmd: list[str], timeout: float = 10) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def parse_thermal(text: str) -> int | None:
    text = text.strip()
    return int(text) if text.isdigit() and int(text) in THERMAL else None


def thermal_state() -> int | None:
    """macOS's own reading of how hot the machine is (0 nominal ... 3 critical), through Foundation; no sudo needed."""
    if sys.platform != "darwin":
        return None
    return parse_thermal(_run(["osascript", "-l", "JavaScript", "-e",
                               'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState']))


def conditions() -> dict:
    import torch
    from research.llm_lab.training.pretrain import power_source
    pmset = _run(["pmset", "-g"]) if sys.platform == "darwin" else ""
    low_power = next((line.split()[-1] for line in pmset.splitlines() if line.strip().startswith("lowpowermode")), None)
    assertions = _run(["pmset", "-g", "assertions"]) if sys.platform == "darwin" else ""
    hardware = _run(["system_profiler", "SPHardwareDataType"], 20) if sys.platform == "darwin" else ""
    model = next((line.split(":", 1)[1].strip() for line in hardware.splitlines() if "Model Name" in line), None)
    chip = next((line.split(":", 1)[1].strip() for line in hardware.splitlines() if line.strip().startswith("Chip")), None)
    gpu = _run(["system_profiler", "SPDisplaysDataType"], 20) if sys.platform == "darwin" else ""
    gpu_cores = next((line.split(":", 1)[1].strip() for line in gpu.splitlines() if "Total Number of Cores" in line), None)
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "machine": model, "chip": chip, "gpu_cores": gpu_cores,
            "memory_gb": round(int(_run(["sysctl", "-n", "hw.memsize"]) or 0) / 2 ** 30, 1) if sys.platform == "darwin" else None,
            "os": platform.mac_ver()[0] or platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "mps": torch.backends.mps.is_available(), "power": power_source(), "low_power_mode": low_power,
            "thermal_state": thermal_state(), "sleep_prevented": "PreventUserIdleSystemSleep    1" in assertions
            or "PreventUserIdleSystemSleep 1" in " ".join(assertions.split())}


# --------------------------------------------------------------------------- #
#  One update, as the driver makes it or with one change
# --------------------------------------------------------------------------- #
def base_spec(model_cfg, cfg) -> dict:
    """The configured update of configs/pretrain_nano_2048.json, as a plain dict a fresh process can read."""
    return {"kind": "update", "device": cfg.device, "model": asdict(model_cfg), "batch_size": cfg.batch_size,
            "micro_batches": cfg.micro_batches, "precision": cfg.precision, "optimizer": "default", "syncs": "per_pass",
            "compile": False, "lr": cfg.learning_rate, "weight_decay": cfg.weight_decay, "grad_clip": cfg.grad_clip,
            "cap": cfg.mps_memory_fraction, "warmup": 5, "steps": 20, "seed": cfg.seed}


def with_changes(spec: dict, changes: dict) -> dict:
    out = {**spec, "model": dict(spec["model"])}
    for key, value in changes.items():
        (out["model"] if key in MODEL_FIELDS else out)[key] = value
    return out


def make_optimizer(model, spec: dict):
    """train_gpt.make_optimizer's AdamW (decay on matrices only, betas 0.9 and 0.99), optionally its fused kernel."""
    import torch
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": spec["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
                             lr=spec["lr"], betas=(0.9, 0.99), **({"fused": True} if spec["optimizer"] == "fused" else {}))


def update(forward, model, optimizer, x, y, spec: dict) -> tuple[float, float]:
    """
    One update of x, y (B, T) in k = micro_batches passes of (B/k, T). In fp32 with a host sync per
    pass this IS the driver's update: train_gpt.training_step (k = 1) or accumulated_step. The two
    changes measured here: bf16 autocast (the forward in bfloat16 where autocast allows it; the
    loss and the backward as autocast decides), and one host sync per update instead of k + 1
    (the losses are added on the device and read once, with the gradient norm).
    """
    import torch
    from research.llm_lab.training.train_gpt import accumulated_step, training_step
    if spec["precision"] == "fp32" and spec["syncs"] == "per_pass":
        if spec["micro_batches"] == 1:
            loss, norm, _ = training_step(forward, optimizer, x, y, spec["lr"], spec["grad_clip"])
            return loss, norm
        return accumulated_step(forward, optimizer, x, y, spec["lr"], spec["grad_clip"], spec["micro_batches"])
    k = spec["micro_batches"]
    dtype = torch.bfloat16 if spec["precision"] == "bf16" else None
    for group in optimizer.param_groups:
        group["lr"] = spec["lr"]
    optimizer.zero_grad(set_to_none=True)
    once = spec["syncs"] == "once"
    total = torch.zeros((), device=x.device) if once else 0.0
    for xs, ys in zip(x.chunk(k), y.chunk(k)):                                   # (B/k, T) each
        with torch.autocast(device_type=x.device.type, dtype=dtype, enabled=dtype is not None):
            _, loss = forward(xs, ys)                                            # logits (B/k, T, V) inside
        (loss / k).backward()                                                    # outside autocast, as the PyTorch docs advise
        total = total + loss.detach() / k if once else total + loss.item() / k
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), spec["grad_clip"])
    if once:
        optimizer.step()
        loss_value, norm_value = torch.stack([total, norm]).tolist()             # the update's one host sync
        return loss_value, norm_value
    norm_value = norm.item()                                                     # read before the step, as accumulated_step does
    optimizer.step()
    return total, norm_value


def one(spec: dict, say: Callable[..., None] = lambda *a, **k: None) -> dict:
    """
    Timed updates of one configuration in this process (measure() runs it in a fresh one). Random
    tokens, drawn on the CPU for every update as the token stream gives them, then moved: speed and
    memory do not depend on what the tokens say. kind 'sustained' repeats the update for
    spec['minutes'] and reads the thermal state every 30 s, outside the timed regions.
    """
    import torch
    from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
    device = torch.device(spec["device"])
    if device.type == "mps":
        torch.mps.set_per_process_memory_fraction(spec["cap"])
    torch.manual_seed(spec["seed"])
    model_cfg = GPTConfig(**spec["model"])
    model = QuantMindNanoGPT(model_cfg).to(device)
    optimizer = make_optimizer(model, spec)
    forward = torch.compile(model) if spec["compile"] else model
    B, T, V = spec["batch_size"], model_cfg.block_size, model_cfg.vocab_size
    g = torch.Generator().manual_seed(spec["seed"] + 1)
    sync = torch.mps.synchronize if device.type == "mps" else (lambda: None)
    peak = {"allocated": 0, "driver": 0}

    def sample(*_):                                                              # after each forward: activations for backward are alive
        if device.type == "mps":
            peak["allocated"] = max(peak["allocated"], torch.mps.current_allocated_memory())
            peak["driver"] = max(peak["driver"], torch.mps.driver_allocated_memory())

    # a hook on a compiled module can break its graph and slow it down: there, only the allocator's peak is read
    hook = None if spec["compile"] else model.register_forward_hook(sample)
    times, losses, rows, thermal = [], [], [], []
    started = time.perf_counter()
    next_reading, next_report = 0.0, 60.0
    step = 0
    while True:
        if spec["kind"] == "sustained":
            elapsed = time.perf_counter() - started
            if elapsed >= 60 * spec["minutes"]:
                break
            if elapsed >= next_reading:                                          # outside the timed region
                thermal.append((round(elapsed, 1), thermal_state()))
                next_reading += 30.0
            if elapsed >= next_report:
                say(f"  {elapsed / 60:4.1f} min  {len(rows):6,} updates  median {statistics.median(s for _, s in rows[-200:]):.4f} s"
                    f"  thermal {thermal[-1][1]}", flush=True)
                next_report += 60.0
        elif step >= spec["warmup"] + spec["steps"]:
            break
        x = torch.randint(0, V, (B, T), generator=g)                             # (B, T) on the CPU
        y = torch.randint(0, V, (B, T), generator=g)
        sync()
        t0 = time.perf_counter()
        loss, norm = update(forward, model, optimizer, x.to(device), y.to(device), spec)
        sync()
        seconds = time.perf_counter() - t0
        sample()
        losses.append(loss)
        if spec["kind"] == "sustained":
            rows.append((round(time.perf_counter() - started, 3), round(seconds, 5)))
        elif step >= spec["warmup"]:
            times.append(seconds)
        else:
            rows.append(round(seconds, 4))                                       # warm-up updates, kept to show compile and first-call costs
        step += 1
    if hook is not None:
        hook.remove()
    out = {"ok": True, "parameters": model.num_parameters(), "tokens_per_update": B * T, "first_loss": round(losses[0], 4),
           "losses_finite": all(math.isfinite(v) for v in losses),
           "mps_allocated_peak_mb": round(peak["allocated"] / MB) if device.type == "mps" and hook is not None else None,
           "mps_driver_peak_mb": round(peak["driver"] / MB) if device.type == "mps" else None}
    if spec["kind"] == "sustained":
        out.update(rows=rows, thermal=thermal, summary=sustained_summary(rows, B * T))
    else:
        timing = percentiles(times)
        out.update(warmup_seconds=rows, seconds=timing, tokens_per_second=round(B * T / timing["median"]))
    return out


def measure(spec: dict, timeout: int = 900, stream: bool = False) -> dict:
    """Run one(spec) in a fresh Python process: an out-of-memory error or a crash stays in that process."""
    cmd = [sys.executable, "-B", "-m", "research.llm_lab.training.throughput", "--one", json.dumps(spec)]
    try:
        done = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=None if stream else subprocess.PIPE, text=True,
                              timeout=timeout, cwd=LAB.parents[1])
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout} s"}
    if done.returncode == 0:
        return json.loads(done.stdout.strip().splitlines()[-1])
    text = (done.stderr or "").strip().splitlines()
    error = "out of memory" if "out of memory" in (done.stderr or "").lower() else (text[-1] if text else f"exit {done.returncode}")
    return {"ok": False, "error": error}


# --------------------------------------------------------------------------- #
#  The ceiling, and the pieces of one pass
# --------------------------------------------------------------------------- #
def _timed(fn: Callable[[], object], sync: Callable[[], None], reps: int, warmup: int = 3) -> float:
    for _ in range(warmup):
        fn()
    sync()
    times = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def roof(model_cfg, tokens_per_pass: int, device: str = "mps", reps: int = 20) -> dict:
    """Achieved TFLOP/s of matrix products (2 m k n FLOPs each): large squares, then the model's own shapes."""
    import torch
    dev = torch.device(device)
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    D, F, V, M = model_cfg.n_embd, model_cfg.ff_dim, model_cfg.vocab_size, tokens_per_pass
    shapes = {**{f"square {n:,}": (n, n, n) for n in (1024, 2048, 4096)},
              "q, k or v projection (M x D) @ (D x D)": (M, D, D), "MLP up (M x D) @ (D x F)": (M, D, F),
              "MLP down (M x F) @ (F x D)": (M, F, D), "output layer (M x D) @ (D x V)": (M, D, V)}
    out = {"device": device, "tokens_per_pass": M, "rows": []}
    for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        for name, (m, k, n) in shapes.items():
            a, b = torch.randn(m, k, device=dev, dtype=dtype), torch.randn(k, n, device=dev, dtype=dtype)
            seconds = _timed(lambda: a @ b, sync, reps)
            out["rows"].append({"shape": name, "m": m, "k": k, "n": n, "dtype": dtype_name, "ms": round(1000 * seconds, 4),
                                "tflops": round(2 * m * k * n / seconds / 1e12, 3)})
    return out


def parts(model_cfg, tokens_per_pass: int, device: str = "mps", reps: int = 20) -> dict:
    """
    Forward + backward of each piece of one pass, alone, in fp32, at the configured micro-batch:
    (b, T) tokens with b = tokens_per_pass / T. Summing them over the layers and comparing with a
    measured pass shows how much of the time is arithmetic and how much is everything else.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    dev = torch.device(device)
    sync = torch.mps.synchronize if dev.type == "mps" else (lambda: None)
    D, H, Fw, V, T, L = model_cfg.n_embd, model_cfg.n_head, model_cfg.ff_dim, model_cfg.vocab_size, model_cfg.block_size, model_cfg.n_layer
    b = tokens_per_pass // T
    M = b * T
    torch.manual_seed(0)
    h = torch.randn(M, D, device=dev, requires_grad=True)                                       # (b*T, D)
    q, k, v = (torch.randn(b, H, T, D // H, device=dev, requires_grad=True) for _ in range(3))  # (b, H, T, hs)
    mlp = nn.Sequential(nn.Linear(D, Fw), nn.GELU(), nn.Linear(Fw, D)).to(dev)
    projections = nn.ModuleList(nn.Linear(D, D, bias=False) for _ in range(3)).to(dev)
    out_proj = nn.Linear(D, D).to(dev)
    norm = nn.LayerNorm(D).to(dev)
    head = nn.Linear(D, V).to(dev)
    targets = torch.randint(0, V, (M,), device=dev)

    def attention_kernel():
        F.scaled_dot_product_attention(q, k, v, is_causal=True).sum().backward()

    def the_projections():
        (sum(p(h).sum() for p in projections) + out_proj(h).sum()).backward()

    pieces = {"attention kernel (causal, fused)": attention_kernel, "q, k, v and output projections": the_projections,
              "MLP (D -> F -> D, GELU)": lambda: mlp(h).sum().backward(), "LayerNorm (x 2 per block)": lambda: norm(h).sum().backward(),
              "output layer and cross-entropy": lambda: F.cross_entropy(head(h), targets).backward()}
    rows = {}
    for name, fn in pieces.items():
        rows[name] = round(1000 * _timed(fn, sync, reps), 3)
    per_block = rows["attention kernel (causal, fused)"] + rows["q, k, v and output projections"] + rows["MLP (D -> F -> D, GELU)"] \
        + 2 * rows["LayerNorm (x 2 per block)"]
    # the optimizer step over the model's parameters, default and fused kernels
    from research.llm_lab.models.gpt import QuantMindNanoGPT
    model = QuantMindNanoGPT(model_cfg).to(dev)
    for p in model.parameters():
        p.grad = torch.randn_like(p)
    steps = {}
    for kind in ("default", "fused"):
        opt = make_optimizer(model, {"weight_decay": 0.1, "lr": 1e-3, "optimizer": kind})
        steps[kind] = round(1000 * _timed(opt.step, sync, reps), 3)
    return {"device": device, "sequences_per_pass": b, "tokens_per_pass": M, "ms": rows, "optimizer_step_ms": steps,
            "one_pass_from_parts_ms": round(L * per_block + rows["output layer and cross-entropy"], 3),
            "parameter_tensors": sum(1 for _ in model.parameters())}


# --------------------------------------------------------------------------- #
#  The driver on the real text, and bf16 against fp32
# --------------------------------------------------------------------------- #
def _check_updates(steps: int) -> None:
    if not 1 <= steps <= REAL_MAX_UPDATES:
        raise ValueError(f"{steps} updates on the real text: this benchmark makes at most {REAL_MAX_UPDATES} "
                         "(more is a training run, which needs the owner's approval)")


def real(steps: int = REAL_MAX_UPDATES, config: str | Path | None = None, say: Callable[..., None] = print) -> dict:
    """
    The pretraining driver's own train(), unchanged, for `steps` updates on the real train text,
    with its checkpoints written to a scratch folder that is deleted afterwards. Then, timed on
    their own: one latest.pt write (weights, AdamW's moments, every random state) and 50 batch reads.
    """
    _check_updates(steps)
    import torch
    from research.llm_lab.training import pretrain
    model_cfg, cfg = pretrain.load_config(config or pretrain.DEFAULT_CONFIG)
    device, note = pretrain.pick_device(cfg.device, cfg.fallback_device)
    pretrain.prepare_device(device, cfg)
    t0 = time.perf_counter()
    data = pretrain.open_data(model_cfg, cfg)
    open_seconds = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="scratch_checkpoints_", dir=OUT))
    try:
        run = pretrain.train(model_cfg, cfg, device=device, stop=steps, checkpoint_dir=scratch, data=data, device_note=note,
                             say=lambda *a, **k: None)
        rows = run["state"]["steps"]
        seconds = [r["seconds"] for r in rows]
        t0 = time.perf_counter()
        source = pretrain.WindowSource(data.train, cfg.batch_size, model_cfg.block_size, cfg.draw_size, torch.Generator())
        path = pretrain.save_latest(scratch / "timed_latest.pt", run["model"], run["optimizer"], source, steps,
                                    run["state"], data, model_cfg, cfg)
        save_seconds = time.perf_counter() - t0
        size_mb = path.stat().st_size / MB
        g = torch.Generator().manual_seed(0)
        reads = []
        for _ in range(50):
            t0 = time.perf_counter()
            data.train.batch(cfg.batch_size, model_cfg.block_size, g)                # (B, T) twice, from the memory-mapped files
            reads.append(time.perf_counter() - t0)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    history = run["state"]["history"]
    tokens = cfg.batch_size * model_cfg.block_size
    timing = percentiles(seconds[5:])
    say(f"  real text: {len(rows)} updates, median {timing['median']:.4f} s after 5 warm-up updates = "
        f"{tokens / timing['median']:,.0f} tokens/s; dev evaluation {statistics.median(h['eval_seconds'] for h in history):.2f} s; "
        f"latest.pt {save_seconds:.2f} s ({size_mb:.1f} MB)", flush=True)
    return {"device": str(device), "device_note": note, "updates": len(rows), "warmup_updates_excluded": 5,
            "first_update_seconds": seconds[0], "seconds": timing, "tokens_per_update": tokens,
            "tokens_per_second": round(tokens / timing["median"]), "first_loss": round(rows[0]["loss"], 4),
            "last_loss": round(rows[-1]["loss"], 4), "losses_finite": all(math.isfinite(r["loss"]) for r in rows),
            "dev_evaluations": [{"step": h["step"], "dev_loss": round(h["dev_loss"], 4), "seconds": h["eval_seconds"]} for h in history],
            "eval_windows": cfg.eval_batches * cfg.eval_batch_size, "save_seconds": round(save_seconds, 3),
            "latest_pt_mb": round(size_mb, 1), "batch_read_seconds": percentiles(reads), "open_data_seconds": round(open_seconds, 2),
            "train_tokens_in_view": data.train.n_tokens, "memory": run["memory"]}


def parity(steps: int = 40, config: str | Path | None = None, say: Callable[..., None] = print) -> dict:
    """
    bf16 autocast against fp32: the same initial weights, the same real batches (the training
    stream's own generator) and the same schedule, `steps` updates each; then the dev loss of both,
    scored in fp32 on the same windows. Answers "does bf16 change the training, and by how much?"
    over a short horizon only.
    """
    _check_updates(steps)
    import torch
    from research.llm_lab.training import pretrain
    from research.llm_lab.training.train_gpt import lr_at, make_optimizer as driver_optimizer
    model_cfg, cfg = pretrain.load_config(config or pretrain.DEFAULT_CONFIG)
    device, _ = pretrain.pick_device(cfg.device, cfg.fallback_device)
    pretrain.prepare_device(device, cfg)
    data = pretrain.open_data(model_cfg, cfg)
    tcfg = pretrain.train_config(cfg)
    sync = torch.mps.synchronize if device.type == "mps" else (lambda: None)
    runs = {}
    for precision in ("fp32", "bf16"):
        model = pretrain.build_model(model_cfg, cfg.seed, device)
        optimizer = driver_optimizer(model, tcfg)
        batches = torch.Generator().manual_seed(cfg.data_seed)
        spec = {"precision": precision, "syncs": "per_pass", "micro_batches": cfg.micro_batches, "grad_clip": cfg.grad_clip, "lr": 0.0}
        losses, norms, seconds = [], [], []
        for step in range(steps):
            spec["lr"] = lr_at(step, tcfg)
            x, y = data.train.batch(cfg.batch_size, model_cfg.block_size, batches)    # (B, T) each
            sync()
            t0 = time.perf_counter()
            loss, norm = update(model, model, optimizer, x.to(device), y.to(device), spec)
            sync()
            seconds.append(time.perf_counter() - t0)
            losses.append(loss)
            norms.append(norm)
        dev = pretrain.dev_loss(model, data.dev, cfg, device, data.byte_lengths)
        runs[precision] = {"losses": [round(v, 5) for v in losses], "grad_norms": [round(v, 4) for v in norms],
                           "seconds": percentiles(seconds[5:]), "dev_loss": round(dev["dev_loss"], 5)}
        say(f"  parity {precision}: loss {losses[0]:.4f} -> {losses[-1]:.4f}, dev {dev['dev_loss']:.4f}, "
            f"median {runs[precision]['seconds']['median']:.4f} s per update", flush=True)
    diff = [abs(a - b) for a, b in zip(runs["fp32"]["losses"], runs["bf16"]["losses"])]
    return {"updates": steps, "runs": runs, "max_abs_loss_difference": round(max(diff), 5),
            "mean_abs_loss_difference": round(sum(diff) / len(diff), 5),
            "last_loss_difference": round(runs["bf16"]["losses"][-1] - runs["fp32"]["losses"][-1], 5),
            "dev_loss_difference": round(runs["bf16"]["dev_loss"] - runs["fp32"]["dev_loss"], 5)}


# --------------------------------------------------------------------------- #
#  Everything, and the report
# --------------------------------------------------------------------------- #
def cool_down(least: float = 180.0, most: float = 600.0, say: Callable[..., None] = print,
              wait: Callable[[float], None] = time.sleep, reading: Callable[[], int | None] | None = None) -> dict:
    """Idle until at least `least` seconds have passed and macOS reads the thermal state as nominal, or `most` have."""
    reading = reading or thermal_state
    start, states = time.monotonic(), []
    while True:
        elapsed = time.monotonic() - start
        states.append((round(elapsed), reading()))
        if (elapsed >= least and states[-1][1] == 0) or elapsed >= most:
            break
        wait(15.0)
    say(f"cool-down: {states[-1][0]} s, thermal state {states[-1][1]}", flush=True)
    return {"seconds": states[-1][0], "states": states}


def run_all(only: str | None = None, minutes: float = 15.0, out: Path = OUT, say: Callable[..., None] = print) -> dict:
    from research.llm_lab.training import pretrain
    model_cfg, cfg = pretrain.load_config(pretrain.DEFAULT_CONFIG)
    spec = base_spec(model_cfg, cfg)
    tokens_per_pass = cfg.batch_size // cfg.micro_batches * model_cfg.block_size
    path = out / "throughput.json"
    result = json.loads(path.read_text()) if path.exists() and only else {}
    result["flops_per_token"] = flops_per_token(model_cfg.n_embd, model_cfg.n_layer, model_cfg.ff_dim, model_cfg.vocab_size,
                                                model_cfg.block_size)
    result["config"] = {"model": asdict(model_cfg), "batch_size": cfg.batch_size, "micro_batches": cfg.micro_batches,
                        "steps": cfg.steps, "eval_interval": cfg.eval_interval, "save_interval": cfg.save_interval,
                        "precision": cfg.precision, "device": cfg.device, "mps_memory_fraction": cfg.mps_memory_fraction}
    if only in (None, "conditions"):
        result["conditions_start"] = conditions()
        say(f"conditions: {result['conditions_start']}", flush=True)
    # Order matters on a fanless laptop: the short real-text leg and then the sustained part run from a cool
    # machine, as a real run would start; the comparisons come after a cool-down, with a control at both ends.
    if only in (None, "real"):
        say("real: the driver's train() on the real text", flush=True)
        result["real"] = real(say=say)
    if only in (None, "sustained"):
        say(f"sustained: the configured update for {minutes:g} minutes", flush=True)
        result["sustained"] = measure({**spec, "kind": "sustained", "minutes": minutes}, timeout=int(60 * minutes + 600),
                                      stream=True)
        if result["sustained"].get("ok"):
            s = result["sustained"]["summary"]
            say(f"  early {s['early_tokens_per_second']:,} tokens/s, late {s['late_tokens_per_second']:,} "
                f"({100 * s['late_over_early']:.1f}%)", flush=True)
    if only is None:
        result["cool_down"] = cool_down(say=say)
    if only in (None, "roof"):
        say("roof: matrix products", flush=True)
        result["roof"] = measure({"kind": "roof", "model": asdict(model_cfg), "tokens_per_pass": tokens_per_pass,
                                  "device": cfg.device})
    if only in (None, "parts"):
        say("parts: the pieces of one pass", flush=True)
        result["parts"] = measure({"kind": "parts", "model": asdict(model_cfg), "tokens_per_pass": tokens_per_pass,
                                   "device": cfg.device})
    if only in (None, "variants"):
        result["variants"] = {}
        for name, changes in VARIANTS.items():
            row = measure(with_changes(spec, changes))
            result["variants"][name] = {"changes": changes, **row}
            say(f"  {name:34} " + (f"{row['seconds']['median']:.4f} s per update  {row['tokens_per_second']:>7,} tokens/s  "
                                     f"peak {row['mps_allocated_peak_mb']} MB" if row.get("ok") else row["error"]), flush=True)
    if only in (None, "parity"):
        say("parity: bf16 against fp32 on the real text", flush=True)
        result["parity"] = parity(say=say)
    if only in (None, "conditions"):
        result["conditions_end"] = conditions()
    if "real" in result and result.get("sustained", {}).get("ok"):
        r = result["real"]
        result["budget"] = budgets(result, cfg.steps, cfg.eval_interval, cfg.save_interval)
        result["budget_note"] = (f"{cfg.steps:,} updates x {r['tokens_per_update']:,} tokens = one pass over the "
                                 f"{r['train_tokens_in_view']:,} tokens in the train token files")
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    (out / "throughput.md").write_text(markdown(result), encoding="utf-8")
    return result


def _row(cells: list) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def markdown(r: dict) -> str:
    lines = ["# Phase 4A: training throughput on this laptop", "",
             "Written by `python -m research.llm_lab.training.throughput`. No model is kept: the real-text parts stop at "
             f"{REAL_MAX_UPDATES} updates and the long part runs on random tokens.", ""]
    for key in ("conditions_start", "conditions_end"):
        if key in r:
            c = r[key]
            lines.append(f"- **{key.replace('_', ' ')}**: {c.get('time')}; {c.get('machine')}, {c.get('chip')} ({c.get('gpu_cores')} GPU cores), "
                         f"{c.get('memory_gb')} GB; macOS {c.get('os')}, torch {c.get('torch')}; power: {c.get('power')}; Low Power Mode "
                         f"{c.get('low_power_mode')}; thermal state {c.get('thermal_state')} ({THERMAL.get(c.get('thermal_state'), '?')}); "
                         f"idle sleep prevented: {c.get('sleep_prevented')}")
    f = r.get("flops_per_token")
    if f:
        lines += ["", f"FLOPs per token, forward: {f['forward']:,} (projections and MLP {f['projections_and_mlp']:,}, attention "
                      f"{f['attention']:,}, output layer {f['output_layer']:,}); training about {f['training']:,}. Attention share "
                      f"{100 * f['attention_share']:.1f}%.", ""]
    if "cool_down" in r:
        lines += [f"Cool-down before the comparisons: {r['cool_down']['seconds']} s idle, ending at thermal state "
                  f"{r['cool_down']['states'][-1][1]}.", ""]
    if r.get("roof", {}).get("ok"):
        lines += ["## Matrix products (the ceiling)", "", _row(["Shape", "dtype", "ms", "TFLOP/s"]), _row(["---"] * 4)]
        lines += [_row([x["shape"], x["dtype"], x["ms"], x["tflops"]]) for x in r["roof"]["rows"]]
    if r.get("parts", {}).get("ok"):
        p = r["parts"]
        lines += ["", f"## The pieces of one pass ({p['sequences_per_pass']} sequences, {p['tokens_per_pass']:,} tokens), forward + backward",
                  "", _row(["Piece", "ms"]), _row(["---"] * 2)]
        lines += [_row([k, v]) for k, v in p["ms"].items()]
        lines += [_row([f"optimizer step, {k} AdamW ({p['parameter_tensors']} parameter tensors)", v]) for k, v in p["optimizer_step_ms"].items()]
        lines += ["", f"One pass from the pieces: {p['one_pass_from_parts_ms']} ms (the layers' pieces times {r['config']['model']['n_layer']}, "
                      "plus the output layer)."]
    if "real" in r:
        x = r["real"]
        lines += ["", "## The driver on the real text", "",
                  f"{x['updates']} updates of {x['tokens_per_update']:,} tokens on {x['device']}: median {x['seconds']['median']} s "
                  f"(10th to 90th percentile {x['seconds']['p10']} to {x['seconds']['p90']}) after {x['warmup_updates_excluded']} warm-up "
                  f"updates = **{x['tokens_per_second']:,} tokens/s**. First update {x['first_update_seconds']} s. Loss "
                  f"{x['first_loss']} -> {x['last_loss']}.",
                  f"Dev evaluation ({x['eval_windows']} windows): " + ", ".join(f"step {e['step']} {e['seconds']} s" for e in x["dev_evaluations"])
                  + f". latest.pt: {x['save_seconds']} s, {x['latest_pt_mb']} MB. One batch read: median "
                    f"{1000 * x['batch_read_seconds']['median']:.2f} ms. Opening the data: {x['open_data_seconds']} s.",
                  f"Memory: {x['memory']}."]
    if "variants" in r:
        lines += ["", "## One change at a time (random tokens, 5 warm-up and 20 timed updates, own process)", "",
                  _row(["Variant", "s per update (median)", "10th-90th", "tokens/s", "vs configured", "MPS peak MB", "warm-up updates (s)"]),
                  _row(["---"] * 7)]
        base = r["variants"].get("configured", {}).get("tokens_per_second")
        for name, v in r["variants"].items():
            if v.get("ok"):
                lines.append(_row([name, v["seconds"]["median"], f"{v['seconds']['p10']} to {v['seconds']['p90']}", f"{v['tokens_per_second']:,}",
                                   f"{v['tokens_per_second'] / base:.2f}x" if base else "-", v["mps_allocated_peak_mb"] or "-",
                                   ", ".join(str(s) for s in v["warmup_seconds"])]))
            else:
                lines.append(_row([name, v.get("error"), "", "", "", "", ""]))
    if r.get("sustained", {}).get("ok"):
        s = r["sustained"]["summary"]
        states = sorted({t for _, t in r["sustained"]["thermal"] if t is not None})
        lines += ["", "## Sustained", "",
                  f"{s['updates']:,} updates in {s['seconds'] / 60:.1f} minutes. Early (after 30 s, for 3 minutes): "
                  f"{s['early_tokens_per_second']:,} tokens/s; last 3 minutes: {s['late_tokens_per_second']:,} tokens/s "
                  f"(**{100 * s['late_over_early']:.1f}%** of early). First minute 10% slower than early: "
                  f"{s['first_minute_10_percent_slower']}. Thermal states seen: {[f'{t} ({THERMAL[t]})' for t in states]}.", "",
                  _row(["Minute", "updates", "tokens/s"]), _row(["---"] * 3)]
        lines += [_row([m["minute"], m["updates"], f"{m['tokens_per_second']:,}"]) for m in s["minutes"]]
    if "parity" in r:
        p = r["parity"]
        lines += ["", "## bf16 against fp32 (real text, same weights and batches)", "",
                  f"{p['updates']} updates each. Largest loss difference {p['max_abs_loss_difference']}, mean {p['mean_abs_loss_difference']}, "
                  f"at the last update {p['last_loss_difference']}; dev loss fp32 {p['runs']['fp32']['dev_loss']}, bf16 "
                  f"{p['runs']['bf16']['dev_loss']} (difference {p['dev_loss_difference']}). Median update: fp32 "
                  f"{p['runs']['fp32']['seconds']['median']} s, bf16 {p['runs']['bf16']['seconds']['median']} s."]
    if "budget" in r:
        lines += ["", "## The full run's time", "", r["budget_note"] + ".", "", _row(["Speed", "updates (min)", "evaluations (min)", "saves (min)", "total (min)"]),
                  _row(["---"] * 5)]
        for name, b in r["budget"].items():
            sec = b["seconds"]
            lines.append(_row([name, round(sec["updates"] / 60, 1), round(sec["evaluations"] / 60, 1),
                               round(sec["best_and_latest_saves"] / 60, 2), b["total_minutes"]]))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4A: training throughput on this laptop. Keeps no model.")
    ap.add_argument("--only", choices=("conditions", "roof", "parts", "real", "variants", "sustained", "parity", "budget"),
                    help="measure one part and merge it into the saved results; 'budget' measures nothing and "
                         "recomputes the full run's time and the report from them")
    ap.add_argument("--minutes", type=float, default=15.0, help="length of the sustained part")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--one", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.one:
        spec = json.loads(args.one)
        if spec["kind"] in ("roof", "parts"):
            from research.llm_lab.models.gpt import GPTConfig
            fn = roof if spec["kind"] == "roof" else parts
            print(json.dumps({"ok": True, **fn(GPTConfig(**spec["model"]), spec["tokens_per_pass"], spec["device"])}))
        else:
            print(json.dumps(one(spec, say=lambda *a, **k: print(*a, file=sys.stderr, **k))))
        return 0
    run_all(args.only, args.minutes, args.out)
    print(f"wrote {args.out / 'throughput.json'} and throughput.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
