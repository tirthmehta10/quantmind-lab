"""
Checkpoints that can be trusted: saved atomically, loaded safely, and enough
to resume a run exactly where it stopped.

WHAT WENT WRONG IN PHASE 3 (found in Phase 3.6). The scaling study
(training/scaling_study.py, run_arm) kept the best weights in memory, loaded
them back to score the evaluation views, wrote the per-chunk losses (.npz)
and a JSON summary, and returned. The weights of every Phase 3 model, the
10 MB and 100 MB BPE runs included, were never written to disk. The .npz
files hold losses, token counts, byte counts and company ids per chunk:
evaluation arrays, not a single weight.

WHAT A CHECKPOINT HOLDS (format "quantmind-checkpoint/1"):

    model          the state_dict (tensors)
    model_config   the architecture as a plain dict (GPTConfig)
    optimizer      AdamW's state: step, exp_avg and exp_avg_sq per parameter (latest only)
    schedule       the learning-rate schedule's settings; the rate itself is
                   lr_at(step, cfg), a pure function of the step, so the step
                   restores it
    rng            every random state the loop draws from: torch's global
                   generator (dropout), the batch generator, Python's random,
                   NumPy's legacy generator, and MPS's when it is used
    step           updates done when the file was written
    metrics        what the loop needs to carry on: history, best score,
                   evaluations without improvement
    tokenizer      path, sha256 of its file, vocabulary size
    dataset        path, version and sha256 of its RECEIPT.json
    created        UTC time; code: the git commit when there is one

best.pt holds the weights the dev set liked best (no optimizer: it is for
using the model). latest.pt holds everything, for resuming.

SAFE TO LOAD. torch.load(weights_only=True) unpickles only tensors and plain
containers (dict, list, tuple, int, float, str, bool, None), never arbitrary
objects, so a tampered file cannot run code. That is why NumPy's state is
stored as a list of ints and not as an array.

ATOMIC. A checkpoint is written to a temporary file in the same folder and
then renamed over the old one (os.replace). A crash halfway through leaves
the previous checkpoint intact instead of a truncated file.

Disk: a model of P parameters needs about 4P bytes for best.pt and 12P for
latest.pt (weights + AdamW's two moments, all 32-bit). The 1,852,672-parameter
nano GPT of Phase 3: about 7.4 MB and 22 MB; the 6,901,248-parameter small
GPT: about 28 MB and 83 MB.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

FORMAT = "quantmind-checkpoint/1"


class CheckpointError(RuntimeError):
    """A checkpoint cannot be used: missing, damaged, of another format, or made with another tokenizer."""


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenizer_identity(path: str | Path, vocab_size: int) -> dict:
    return {"path": str(path), "sha256": file_sha256(path), "vocab_size": int(vocab_size)}


def dataset_identity(dataset_dir: str | Path) -> dict:
    """The dataset's version and the hash of its receipt; an empty receipt hash when there is no receipt."""
    receipt = Path(dataset_dir) / "RECEIPT.json"
    if not receipt.exists():
        return {"path": str(dataset_dir), "version": None, "receipt_sha256": None}
    data = json.loads(receipt.read_text(encoding="utf-8"))
    return {"path": str(dataset_dir), "version": data.get("version"), "receipt_sha256": file_sha256(receipt)}


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


# ------------------------------------------------------------------ randomness
def capture_rng(generators: dict[str, torch.Generator] | None = None) -> dict:
    """Every random state a training loop draws from, as tensors and plain lists."""
    py = random.getstate()
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    state = {"torch": torch.get_rng_state(),
             "python": [py[0], list(py[1]), py[2]],
             "numpy": [kind, [int(k) for k in keys], int(pos), int(has_gauss), float(cached)],
             "generators": {name: g.get_state() for name, g in (generators or {}).items()}}
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def restore_rng(state: dict, generators: dict[str, torch.Generator] | None = None) -> None:
    torch.set_rng_state(state["torch"])
    random.setstate((state["python"][0], tuple(state["python"][1]), state["python"][2]))
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
    for name, g in (generators or {}).items():
        if name not in state["generators"]:
            raise CheckpointError(f"the checkpoint has no state for the generator {name!r}")
        g.set_state(state["generators"][name])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


# ------------------------------------------------------------------ save / load
def save(path: str | Path, *, model: torch.nn.Module, model_config: dict, step: int, metrics: dict,
         tokenizer: dict, dataset: dict, optimizer: torch.optim.Optimizer | None = None, schedule: dict | None = None,
         rng: dict | None = None, extra: dict | None = None) -> Path:
    """Write one checkpoint atomically. Returns its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": FORMAT, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "code": git_commit(),
        "state_dict": {k: t.detach().cpu() for k, t in model.state_dict().items()},     # the key bench/solvers.py reads
        "model_config": dict(model_config), "step": int(step), "metrics": metrics,
        "tokenizer": tokenizer, "dataset": dataset, "schedule": schedule or {},
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "rng": rng, "extra": extra or {},
    }
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(handle)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)                    # atomic on the same file system
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path


def load(path: str | Path, map_location: str = "cpu") -> dict:
    """Read a checkpoint safely (weights only). Raises CheckpointError for anything unusable."""
    path = Path(path)
    if not path.exists():
        raise CheckpointError(f"no checkpoint at {path}")
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as error:                         # truncated file, foreign pickle, disallowed object
        raise CheckpointError(f"{path} cannot be read safely: {type(error).__name__}: {str(error)[:200]}") from error
    if not isinstance(payload, dict) or payload.get("format") != FORMAT:
        raise CheckpointError(f"{path} is not a {FORMAT} checkpoint")
    return payload


def check_tokenizer(payload: dict, tokenizer_path: str | Path) -> None:
    """The tokenizer at `tokenizer_path` must be the very file the model was trained with."""
    expected = payload["tokenizer"]["sha256"]
    found = file_sha256(tokenizer_path)
    if found != expected:
        raise CheckpointError(f"tokenizer mismatch: the checkpoint was trained with sha256 {expected[:12]}..., "
                              f"{tokenizer_path} has {found[:12]}...")


def restore(payload: dict, model: torch.nn.Module, optimizer: torch.optim.Optimizer | None = None,
            generators: dict[str, torch.Generator] | None = None) -> int:
    """Put a checkpoint's state back into a freshly built model (and optimizer and generators). Returns the step."""
    model.load_state_dict(payload["state_dict"])
    if optimizer is not None:
        if payload.get("optimizer") is None:
            raise CheckpointError("this checkpoint holds no optimizer state (a best.pt is for using the model, latest.pt for resuming)")
        optimizer.load_state_dict(payload["optimizer"])
    if payload.get("rng") is not None:
        restore_rng(payload["rng"], generators)
    return int(payload["step"])
