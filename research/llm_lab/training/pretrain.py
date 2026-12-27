"""
Phase 4 pretraining driver, and the smoke test that has to pass before it trains anything for real.

    .venv-research/bin/python -m research.llm_lab.training.pretrain --smoke                  # readiness smoke test, MPS
    .venv-research/bin/python -m research.llm_lab.training.pretrain --steps 3 --device cpu   # a few plain steps
    .venv-research/bin/python -m research.llm_lab.training.pretrain --resume --steps 40      # carry on from latest.pt

The configuration (configs/pretrain_nano_2048.json) is the setup chosen in
docs/evaluation/PHASE_4_READINESS.md, section 3: BPE-4096 tokens, a 2,048-token
window, the nano shape, fused attention, learned positions, dropout 0, fp32. A
run past 50 updates is a Phase 4 training run and needs the owner's approval,
so the driver refuses one unless --approved is given.

WHAT IS REUSED, NOT REWRITTEN
    models/gpt.py              QuantMindNanoGPT and its Phase 3.6 options
    training/train_gpt.py      lr_at (warm-up, then cosine), make_optimizer (AdamW, decay on
                               matrices only), training_step and accumulated_step, resolve_device
    training/checkpointing.py  atomic save, safe load, restore, every random state, and the
                               identity of the tokenizer file and of the dataset
    data/stream.py             TokenStream: memory-mapped token files, random windows, and the
                               dev exclusion (exclude_ciks)
    eval/corpus_eval.py        greedy_continue and sample, for the inference check
    training/long_context.py   rank, for the prompt-fit percentiles

ONE UPDATE. Shapes: B sequences per update, k micro-batches, T = 2,048, V = 4,096.

    x, y = train.batch(B, T, batches)       (B, T) each; y[b, t] is the token after x[b, t]
    k passes, one per piece of B/k rows      logits (B/k, T, V); loss / k; backward ADDS into .grad
    clip the summed gradient to norm 1.0, then one AdamW step at lr_at(step)

With B = 4 and k = 2 an update sees 8,192 tokens and holds the activations of
2 sequences. Accumulation gives the gradient of the whole batch
(test_long_context.py checks it), so k is a memory setting, not a training one.

THREE RANDOM STREAMS, THREE SEEDS
    seed        torch's global generator: the initial weights and every dropout mask
    data_seed   the generator that draws training windows; its state is in every checkpoint
    eval_seed   a NEW generator at every evaluation: the same dev windows each time, so two
                evaluations are a paired comparison and evaluating never moves the training stream

DEV SELECTION WITHOUT LEAKED TEXT. best.pt is chosen on the dev loss, so dev
must not contain text the model could have seen or that we test it on later:

    companies   dev chunks of CIK 851968 and 849399 contain text that is also in QuantMind
                Bench prompts (QMB-002, QMB-028): data.dev_exclude_ciks, plus the "ciks" of
                the selection-exclusion file
    chunk ids   dev chunks with at least half of their 13-word runs in pretrain train
                (boilerplate, co-registrant filings): the "chunk_ids" of the file
                (data.dev_exclusions_file, written by data/leakage.py, section "pretrain_dev")

Token chunk k of tokens/<tokenizer>/dev is the k-th record of chunks/dev
(write_tokens encodes in stored order); chunk_positions checks that record by
record before it turns ids into positions. The removed chunks are not scored
and not even read as context (TokenStream(exclude_ciks=..., exclude_chunks=...)).
What was removed is in every report and inside best.pt, and the smoke test
reports the dev loss with the exclusions, with the companies only, and without.

THE FIRST LOSS, BEFORE ANY UPDATE. Weights start at std 0.02, and the final
LayerNorm gives each position a vector h with sum(h_i^2) = D. Every logit is then
z = h . w ~ N(0, s2) with s2 = D x 0.02^2. For V such logits
E[log sum_v exp z_v] ~ ln V + s2 / 2, and the target's own logit has mean 0, so

    expected first loss ~ ln V + D x 0.0004 / 2 = 8.3178 + 0.0256 = 8.343 nats   (V = 4,096, D = 128)

A first loss far from that means the data or the model is wired wrongly.

THE GUARDS
    non-finite loss or grad norm  FloatingPointError at once. The update that produced it is
                                  already applied, so nothing is saved from that state:
                                  latest.pt on disk stays the last good one.
    non-finite dev loss           the same, before best.pt could be written
    resume                        refused if the checkpoint was made with another model, schedule,
                                  batch, seed, evaluation, tokenizer file or dataset receipt
    precision                     fp32 only: bf16 waits for a loss-parity check
    sealed test data              unreachable: only the train and dev token files are opened,
                                  through TokenStream, which calls data.locked.guard

PROGRESS (Phase 4B). Every log_interval updates a line gives the update's loss,
the mean over the last log_interval updates and its perplexity e^loss, the
gradient norm, the rate, the tokens processed so far, the recent speed, MPS
memory, the wall-clock time so far and the time left at the recent speed. Each
row of the history also keeps the memory after its update; each evaluation
keeps the dev perplexity, the tokens processed and the wall-clock time.

CHECKPOINTS OF A RUN. best.pt (the weights dev liked best) and latest.pt (the
full state, every save_interval) are rewritten as a run goes. --keep-every N
also keeps latest.pt as step_<n>.pt at every multiple of N and at the last
step, each with the full state, so the final state and the trajectory stay on
disk. A new run refuses a directory that already holds a run's best.pt or
latest.pt: --resume continues that run, or choose another --checkpoint-dir.

THE ORDER OF THE WINDOWS (Phase 4C). train.draw_size sets how many windows one
call of the sampler draws. Unset (or equal to batch_size), one batch(B, T) call
per update, exactly as in Phase 4B. Set to m x B, one batch(draw_size, T) call
every m updates, its windows served B at a time in the order drawn
(WindowSource). With B = 1 and draw_size = 4, update u reads window u mod 4 of
the batch that Phase 4B drew at its update u // 4: the same windows, in the same
order, one per update. A checkpoint taken between two draws keeps the
generator's state from before the current draw ("batches_draw_start") and how
many of its windows were used, so a resumed run draws that batch again and
skips what was used. Every run also keeps a fingerprint of what it read: a
chain of SHA-256 digests, one link per window, over the window's T + 1 tokens.
Two runs read the same windows in the same order exactly when their chains end
in the same digest; training/coverage.py computes the chain of a replay.

THE SMOKE TEST (--smoke). At most SMOKE_MAX_STEPS = 50 optimizer steps, all
legs together. A plan that needs more is refused before any file is read.

    1. straight   N updates from scratch; latest.pt at N/2 (also kept as step_<N/2>.pt) and at N
    2. reload     a model loaded from latest.pt gives the in-memory model's logits (max |diff|)
    3. inference  greedy and sampled continuations of a short prompt, decoded
    4. dev        the dev loss with the exclusion, and once without it, for comparison
    5. one batch  a fresh model trained on one fixed batch at the peak rate: its loss must fall
    6. resume     a NEW process loads step_<N/2>.pt and trains to N; its losses must match 1.
    7. CPU        a new process runs a few plain steps on the CPU from the same start
    8. prompts    every bench prompt, in BPE tokens, against the window minus the answer reserve

Writes <smoke_out_dir>/smoke.json and smoke.md; checkpoints go to <smoke_checkpoint_dir>.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import resource
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from research.llm_lab.data import locked
from research.llm_lab.data.stream import TokenStream, iter_chunks
from research.llm_lab.eval import corpus_eval as ce
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT, expected_parameter_count
from research.llm_lab.tokenizer.bpe import BPETokenizer
from research.llm_lab.training import checkpointing as ck
from research.llm_lab.training.train_gpt import (TrainConfig, accumulated_step, lr_at, make_optimizer, resolve_device,
                                                 training_step)

LAB = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = LAB / "configs" / "pretrain_nano_2048.json"
SMOKE_MAX_STEPS = 50            # every optimizer step of a smoke test counts, all legs together
STEP0_TOLERANCE = 0.1           # nats: how far the first loss may sit from ln V before the wiring is suspect
MPS_RESUME_TOLERANCE = 1e-4     # MPS runs agree to about 4 decimal places, not bit for bit (README, decision 6)
MB = 2 ** 20                    # memory in MB of 2^20 bytes, as in training/long_context.py


# --------------------------------------------------------------------------- #
#  Configuration
# --------------------------------------------------------------------------- #
@dataclass
class PretrainConfig:
    name: str = "pretrain_nano_2048"
    # data: <dataset>/tokens/<tokenizer>/{train,dev} and <dataset>/tokenizers/<tokenizer>.json
    dataset: str = "artifacts/datasets/pretrain/v1"     # a relative path is inside the lab
    tokenizer: str = "bpe4096"
    train_bytes: int | None = None                      # the first N bytes of the train token files; None: all
    dev_bytes: int | None = None
    dev_exclude_ciks: list[int] = field(default_factory=list)
    dev_exclusions_file: str | None = "artifacts/datasets/exclusions/v1/selection_exclusions.json"   # None: no file
    # optimisation
    seed: int = 1337
    data_seed: int = 1338
    batch_size: int = 4                                 # sequences per update: tokens per update = batch_size x block_size
    micro_batches: int = 2                              # forward/backward passes per update (gradient accumulation)
    draw_size: int | None = None                        # windows per sampler draw (a multiple of batch_size); None: batch_size
    steps: int = 3355                                   # length of the learning-rate schedule
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    precision: str = "fp32"
    device: str = "mps"
    fallback_device: str | None = "cpu"                 # used when MPS is asked for and absent; None: stop instead
    mps_memory_fraction: float = 0.5                    # of the recommended working set: past it, an out-of-memory error, not swapping
    save_interval: int = 250
    log_interval: int = 25
    # evaluation on dev (selection)
    eval_interval: int = 250
    eval_batches: int = 16
    eval_batch_size: int = 2
    eval_seed: int = 2026
    # inference check
    sample_prompt: str = "Net sales increased"
    sample_tokens: int = 32
    sample_temperature: float = 0.8
    # smoke test
    smoke_steps: int = 20
    smoke_eval_interval: int = 10
    smoke_fixed_batch_steps: int = 10
    smoke_cpu_steps: int = 3
    answer_reserve: int = 128
    # outputs (relative paths are inside the lab)
    checkpoint_dir: str = "artifacts/checkpoints/pretrain_nano_2048"
    out_dir: str = "artifacts/eval/pretrain_nano_2048"
    smoke_checkpoint_dir: str = "artifacts/checkpoints/phase_3_7_smoke"
    smoke_out_dir: str = "artifacts/eval/phase_3_7/smoke"


SECTIONS = {
    "data": ("dataset", "tokenizer", "train_bytes", "dev_bytes", "dev_exclude_ciks", "dev_exclusions_file"),
    "train": ("seed", "data_seed", "batch_size", "micro_batches", "draw_size", "steps", "learning_rate", "min_lr", "warmup_steps",
              "weight_decay", "grad_clip", "precision", "device", "fallback_device", "mps_memory_fraction", "save_interval",
              "log_interval"),
    "eval": ("eval_interval", "eval_batches", "eval_batch_size", "eval_seed"),
    "sample": ("sample_prompt", "sample_tokens", "sample_temperature"),
    "smoke": ("smoke_steps", "smoke_eval_interval", "smoke_fixed_batch_steps", "smoke_cpu_steps", "answer_reserve"),
    "output": ("checkpoint_dir", "out_dir", "smoke_checkpoint_dir", "smoke_out_dir"),
}
# What must be equal for a checkpoint to continue this run (the device and the intervals may change).
RESUME_KEYS = ("tokenizer", "train_bytes", "dev_bytes", "dev_exclude_ciks", "seed", "data_seed", "batch_size",
               "micro_batches", "draw_size", "steps", "learning_rate", "min_lr", "warmup_steps", "weight_decay", "grad_clip",
               "precision", "eval_batches", "eval_batch_size", "eval_seed")


def load_config(path: str | Path) -> tuple[GPTConfig, PretrainConfig]:
    """The model section becomes a GPTConfig; the other sections one PretrainConfig. Keys ending in 'note' are comments."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    stray = sorted(k for k in raw if k not in ("name", "question", "model", *SECTIONS) and not k.endswith("note"))
    if stray:
        raise ValueError(f"{path}: unknown sections {stray}")
    values = {"name": raw.get("name", PretrainConfig.name)}
    for section, names in SECTIONS.items():
        given = {k: v for k, v in raw.get(section, {}).items() if not k.endswith("note")}
        unknown = sorted(set(given) - set(names))
        if unknown:
            raise ValueError(f"{path}: unknown keys in '{section}': {unknown}")
        values.update(given)
    model_cfg, cfg = GPTConfig(**raw["model"]), PretrainConfig(**values)
    validate(model_cfg, cfg)
    return model_cfg, cfg


def save_config(path: str | Path, model_cfg: GPTConfig, cfg: PretrainConfig) -> Path:
    """Write the configuration in the sectioned layout that load_config reads (the smoke test's legs use this copy)."""
    values = asdict(cfg)
    doc = {"name": cfg.name, "model": asdict(model_cfg), **{s: {k: values[k] for k in names} for s, names in SECTIONS.items()}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    return path


def validate(model_cfg: GPTConfig, cfg: PretrainConfig) -> None:
    if cfg.precision != "fp32":
        raise ValueError(f"precision {cfg.precision!r}: only fp32 is wired; bf16 needs a loss-parity check first "
                         "(PHASE_4_READINESS.md, section 3)")
    if cfg.micro_batches < 1 or cfg.batch_size % cfg.micro_batches:
        raise ValueError(f"batch_size {cfg.batch_size} cannot be split into {cfg.micro_batches} equal micro-batches")
    if cfg.draw_size is not None and (cfg.draw_size < cfg.batch_size or cfg.draw_size % cfg.batch_size):
        raise ValueError(f"draw_size {cfg.draw_size} must be a multiple of batch_size {cfg.batch_size} (or unset)")
    for name in ("steps", "eval_interval", "save_interval", "log_interval", "eval_batches", "eval_batch_size"):
        if getattr(cfg, name) < 1:
            raise ValueError(f"{name} must be at least 1")
    if model_cfg.vocab_size > 65536:
        raise ValueError("token files store 16-bit ids")


def lab_path(path: str | Path) -> Path:
    return Path(path) if Path(path).is_absolute() else LAB / path


def train_config(cfg: PretrainConfig) -> TrainConfig:
    """The fields train_gpt.lr_at and make_optimizer read, from this run's configuration."""
    return TrainConfig(seed=cfg.seed, batch_size=cfg.batch_size, steps=cfg.steps, learning_rate=cfg.learning_rate,
                       min_lr=cfg.min_lr, warmup_steps=cfg.warmup_steps, weight_decay=cfg.weight_decay,
                       grad_clip=cfg.grad_clip, eval_interval=cfg.eval_interval, device=cfg.device, run_name=cfg.name)


def schedule(cfg: PretrainConfig) -> dict:
    return {"learning_rate": cfg.learning_rate, "min_lr": cfg.min_lr, "warmup_steps": cfg.warmup_steps, "steps": cfg.steps,
            "rule": "linear warm-up, then cosine to min_lr (train_gpt.lr_at)"}


# --------------------------------------------------------------------------- #
#  Device, data, model
# --------------------------------------------------------------------------- #
def pick_device(requested: str, fallback: str | None = "cpu") -> tuple[torch.device, str | None]:
    """
    The device to run on, and a note when it is not the one asked for. 'mps'
    (or 'auto') on a machine without MPS runs on `fallback` and says so,
    where train_gpt.resolve_device would stop the program.
    """
    if requested in ("mps", "auto") and not torch.backends.mps.is_available():
        if fallback is None:
            raise SystemExit(f"{requested} requested, MPS is not available, and no fallback_device is configured")
        return torch.device(fallback), f"{requested} requested but MPS is not available here: running on {fallback}"
    return resolve_device(requested), None


def prepare_device(device: torch.device, cfg: PretrainConfig) -> None:
    """On MPS, cap this process's memory: a configuration that does not fit fails with an error instead of swapping."""
    if device.type == "mps":
        torch.mps.set_per_process_memory_fraction(cfg.mps_memory_fraction)


def read_exclusions(cfg: PretrainConfig) -> dict:
    """
    The dev items that must not choose a checkpoint: the companies of
    data.dev_exclude_ciks, plus the companies and chunk ids in the "pretrain_dev"
    section of data.dev_exclusions_file (data/leakage.py writes it; it is only
    read here). A configured file that is missing is an error: selecting on
    leaked text without noticing is worse than not starting.
    """
    ciks = {int(c) for c in cfg.dev_exclude_ciks}
    out = {"config_ciks": sorted(ciks), "file": None, "chunk_ids": []}
    if cfg.dev_exclusions_file:
        path = lab_path(cfg.dev_exclusions_file)
        if not path.exists():
            raise FileNotFoundError(f"dev_exclusions_file {path} does not exist: build it (python -m research.llm_lab.data.leakage) "
                                    "or set it to null on purpose")
        doc = json.loads(path.read_text(encoding="utf-8"))
        if "pretrain_dev" not in doc:
            raise ValueError(f"{path} has no 'pretrain_dev' section")
        section = doc["pretrain_dev"]
        file_ciks = sorted(int(c) for c in section.get("ciks", []))
        out["chunk_ids"] = sorted(set(section.get("chunk_ids", [])))
        out["file"] = {"path": str(path), "sha256": ck.file_sha256(path), "schema": doc.get("schema"), "ciks": file_ciks,
                       "chunk_ids": len(out["chunk_ids"])}
        ciks |= set(file_ciks)
    out["ciks"] = sorted(ciks)
    return out


def chunk_positions(chunk_dir: Path, token_dir: Path, ids: Iterable[str]) -> tuple[np.ndarray, dict]:
    """
    Positions (rows of chunks.npz) of the chunks named by `ids`. Token chunk k
    is the k-th record of the chunk files, because write_tokens encodes them in
    stored order; that is checked here for every token chunk (same company,
    same size in bytes), so token files built from other chunk files are
    refused instead of silently mismatched. An id that names no chunk is an
    error; an id past the tokenized prefix is counted and not used.
    Returns ((n,) int64 positions, counts).
    """
    wanted = set(ids)
    if not wanted:
        return np.empty(0, dtype=np.int64), {"requested": 0, "found": 0, "in_token_files": 0, "beyond_token_files": 0}
    meta = np.load(locked.guard(token_dir) / "chunks.npz")          # refuses a sealed directory before reading it
    ciks, sizes = meta["cik"], meta["bytes"]
    positions, found, records = [], set(), 0
    for k, record in enumerate(iter_chunks(chunk_dir)):             # refuses a sealed directory
        if k < len(ciks) and (int(record["cik"]) != int(ciks[k]) or len(record["text"].encode("utf-8")) != int(sizes[k])):
            raise ValueError(f"record {k} of {chunk_dir} ({record['id']}) is not token chunk {k} of {token_dir}: "
                             "the token files were built from other chunk files")
        if record["id"] in wanted:
            found.add(record["id"])
            if k < len(ciks):
                positions.append(k)
        records += 1
    if records < len(ciks):
        raise ValueError(f"{chunk_dir} has {records} records, {token_dir} {len(ciks)} token chunks")
    missing = sorted(wanted - found)
    if missing:
        raise ValueError(f"{len(missing)} of {len(wanted)} excluded ids name no chunk of {chunk_dir}, e.g. {missing[:3]}")
    return np.asarray(positions, dtype=np.int64), {"requested": len(wanted), "found": len(found), "in_token_files": len(positions),
                                                   "beyond_token_files": len(found) - len(positions)}


@dataclass
class Data:
    tokenizer: BPETokenizer
    tokenizer_path: Path
    train: TokenStream
    dev: TokenStream                  # the selection view: dev minus the excluded companies and chunks
    byte_lengths: torch.Tensor        # (V,) bytes of text each token id stands for; 0 for end-of-text
    exclusions: dict                  # what was asked to be excluded, from where, and what was removed


def open_data(model_cfg: GPTConfig, cfg: PretrainConfig) -> Data:
    """The tokenizer, the train view and the dev selection view. Only these two splits can be opened here."""
    root = lab_path(cfg.dataset)
    tokenizer_path = root / "tokenizers" / f"{cfg.tokenizer}.json"
    tokenizer = BPETokenizer.load(tokenizer_path)
    tokens = root / "tokens" / cfg.tokenizer
    train = TokenStream(tokens / "train", cfg.train_bytes)
    excluded = read_exclusions(cfg)
    positions, ids = chunk_positions(root / "chunks" / "dev", tokens / "dev", excluded.pop("chunk_ids"))
    dev = TokenStream(tokens / "dev", cfg.dev_bytes, exclude_ciks=excluded["ciks"], exclude_chunks=positions)
    exclusions = {**excluded, "ids": ids, "removed": dev.excluded}
    for split, view in (("train", train), ("dev", dev)):
        if not view.vocab_size == tokenizer.vocab_size == model_cfg.vocab_size:
            raise ValueError(f"{split} token files have vocabulary {view.vocab_size}, the tokenizer {tokenizer.vocab_size}, "
                             f"the model {model_cfg.vocab_size}")
        if view.eot_id != tokenizer.eot_id:
            raise ValueError(f"{split} token files use end-of-text id {view.eot_id}, the tokenizer {tokenizer.eot_id}")
    byte_lengths = torch.tensor([len(b) for b in tokenizer.token_bytes] + [0] * len(tokenizer.special_tokens))
    return Data(tokenizer, tokenizer_path, train, dev, byte_lengths, exclusions)


def dev_view(cfg: PretrainConfig, exclude_ciks: Iterable[int] | None = None) -> TokenStream:
    """Dev with only some (or none) of the exclusions, for reporting next to the selection view; never for choosing."""
    return TokenStream(lab_path(cfg.dataset) / "tokens" / cfg.tokenizer / "dev", cfg.dev_bytes, exclude_ciks=exclude_ciks)


def build_model(model_cfg: GPTConfig, seed: int, device: torch.device) -> QuantMindNanoGPT:
    torch.manual_seed(seed)                                   # the initial weights come from torch's global generator
    return QuantMindNanoGPT(model_cfg).to(device)


def load_model(path: str | Path, device: str | torch.device = "cpu") -> QuantMindNanoGPT:
    """A model from a checkpoint of this driver (best.pt or latest.pt), read with the safe loader, in eval mode."""
    payload = ck.load(path)
    model = QuantMindNanoGPT(GPTConfig(**payload["model_config"]))
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def chain(digest: str, x: torch.Tensor, y: torch.Tensor) -> str:
    """
    One link per window of x, y (b, T): h <- sha256(h || the window's T + 1 tokens as int64), in row order.
    The window of row r is x[r] followed by y[r, -1]. The chain starts from the empty digest "".
    """
    import hashlib
    for row in range(x.shape[0]):
        tokens = torch.cat([x[row], y[row, -1:]]).to(torch.int64).cpu().numpy()      # (T + 1,)
        digest = hashlib.sha256(bytes.fromhex(digest) + tokens.tobytes()).hexdigest()
    return digest


class WindowSource:
    """
    The training windows of each update, in a fixed order (see THE ORDER OF THE WINDOWS above).

        next()        x, y: (B, T) int64, the windows of the next update
        generators()  the random states a checkpoint must keep
        state()       the data position and the fingerprint, for a checkpoint's metrics
        restore(s)    after ck.restore has put the generators back: rebuild a draw that was partly used

    With draw_size equal to batch_size it calls view.batch(B, T, generator) once per update and
    nothing else, so a run without draw_size reads what it read before draw_size existed.
    """

    def __init__(self, view: TokenStream, batch_size: int, block_size: int, draw_size: int | None,
                 generator: torch.Generator) -> None:
        self.view, self.B, self.T = view, batch_size, block_size
        self.draw = draw_size or batch_size
        if self.draw % self.B:
            raise ValueError(f"draw_size {self.draw} is not a multiple of batch_size {self.B}")
        self.generator = generator                       # the "batches" stream of every checkpoint
        self.draw_start = torch.Generator()              # its state before the current draw (grouped draws only)
        self.draw_start.set_state(generator.get_state())
        self.pending: tuple[torch.Tensor, torch.Tensor] | None = None   # the current draw: (draw, T) each
        self.used = 0                                    # its windows already served
        self.windows = 0                                 # windows served since step 0, every leg
        self.fingerprint: str | None = ""                # None: a resumed run whose checkpoint kept no fingerprint

    @property
    def grouped(self) -> bool:
        return self.draw != self.B

    def next(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.grouped:
            x, y = self.view.batch(self.B, self.T, self.generator)                   # (B, T) each
        else:
            if self.pending is None or self.used == self.draw:
                self.draw_start.set_state(self.generator.get_state())
                self.pending = self.view.batch(self.draw, self.T, self.generator)    # (draw, T) each
                self.used = 0
            x, y = (t[self.used:self.used + self.B] for t in self.pending)          # (B, T) each, rows in drawn order
            self.used += self.B
        self.windows += self.B
        if self.fingerprint is not None:
            self.fingerprint = chain(self.fingerprint, x, y)
        return x, y

    def generators(self) -> dict[str, torch.Generator]:
        return {"batches": self.generator, "batches_draw_start": self.draw_start} if self.grouped else {"batches": self.generator}

    def state(self) -> dict:
        return {"draw_size": self.draw, "batch_size": self.B, "windows": self.windows,
                "used_in_draw": self.used if self.pending is not None else 0, "fingerprint": self.fingerprint}

    def restore(self, saved: dict | None, step: int) -> None:
        """Continue after `step` updates. A checkpoint from before Phase 4C has no position: its draws were whole."""
        saved = saved or {}
        self.windows = int(saved.get("windows", step * self.B))
        self.fingerprint = saved.get("fingerprint")                                  # None when it kept none
        used = int(saved.get("used_in_draw", 0))
        if self.grouped and 0 < used < self.draw:
            after = self.generator.get_state()
            self.generator.set_state(self.draw_start.get_state())
            self.pending = self.view.batch(self.draw, self.T, self.generator)        # the same draw again
            if not torch.equal(self.generator.get_state(), after):
                raise ck.CheckpointError("the saved draw does not lead to the saved generator state: the data position is broken")
            self.used = used


# --------------------------------------------------------------------------- #
#  One update, the guards, evaluation, memory
# --------------------------------------------------------------------------- #
def update(model, optimizer, x: torch.Tensor, y: torch.Tensor, lr: float, cfg: PretrainConfig) -> tuple[float, float]:
    """One optimizer update on x, y (B, T): in one pass, or in cfg.micro_batches accumulated passes. Returns (loss, pre-clip grad norm)."""
    if cfg.micro_batches == 1:
        loss, grad_norm, _ = training_step(model, optimizer, x, y, lr, cfg.grad_clip)
        return loss, grad_norm
    return accumulated_step(model, optimizer, x, y, lr, cfg.grad_clip, cfg.micro_batches)


def check_finite(step: int, loss: float, grad_norm: float) -> None:
    if not math.isfinite(loss):
        raise FloatingPointError(f"step {step}: the loss is {loss}. Stopping; nothing is saved from this state")
    if not math.isfinite(grad_norm):
        raise FloatingPointError(f"step {step}: the gradient norm is {grad_norm}. Stopping; nothing is saved from this state")


@torch.no_grad()
def dev_loss(model, view: TokenStream, cfg: PretrainConfig, device: torch.device, byte_lengths: torch.Tensor) -> dict:
    """
    Mean loss over eval_batches x eval_batch_size random windows of T tokens
    of `view` (nats per token), and the same total in bits per byte.

    The windows come from a generator created here with eval_seed, so every
    evaluation of a run scores the same windows and the training stream never
    moves. Bits per byte: a target token stands for byte_lengths[token] bytes
    of text (end-of-text for none; its loss still counts, as in
    eval/corpus_eval.py), so bits per byte = total nats / (ln 2 x those bytes).
    A window's first tokens have little context, so this reads a little higher
    than corpus_eval's strided scoring; it is for comparing checkpoints.
    The model's mode is put back afterwards.
    """
    generator = torch.Generator().manual_seed(cfg.eval_seed)
    was_training = model.training
    model.eval()
    T = model.cfg.block_size
    nats, tokens, n_bytes = 0.0, 0, 0
    for _ in range(cfg.eval_batches):
        x, y = view.batch(cfg.eval_batch_size, T, generator)                     # (b, T) each
        logits, _ = model(x.to(device))                                          # (b, T, V)
        nats += F.cross_entropy(logits.view(-1, logits.size(-1)), y.to(device).view(-1), reduction="sum").item()
        tokens += y.numel()
        n_bytes += int(byte_lengths[y].sum())
    model.train(was_training)
    loss = nats / tokens
    if not math.isfinite(loss):
        raise FloatingPointError(f"the dev loss is {loss}. Stopping before best.pt could be written")
    return {"dev_loss": loss, "dev_bits_per_byte": nats / (math.log(2) * n_bytes) if n_bytes else float("nan"),
            "dev_tokens": tokens}


class MemoryMonitor:
    """
    Peak memory of one run. On MPS: memory held by tensors (current allocated)
    and by the Metal driver (tensors plus the allocator's cache), sampled after
    every forward pass, when every activation kept for backward is still alive,
    and after every update. For the process: peak resident set size.
    """

    def __init__(self, device: torch.device) -> None:
        self.mps = device.type == "mps"
        self.allocated = self.driver = 0

    def sample(self, *_) -> None:                                # also a forward hook: (module, inputs, output)
        if self.mps:
            self.allocated = max(self.allocated, torch.mps.current_allocated_memory())
            self.driver = max(self.driver, torch.mps.driver_allocated_memory())

    def current(self) -> dict:
        """Memory right now, for one row of the history: tensors and the Metal driver, in MB (None off MPS)."""
        if not self.mps:
            return {"mps_allocated_mb": None, "mps_driver_mb": None}
        return {"mps_allocated_mb": round(torch.mps.current_allocated_memory() / MB, 1),
                "mps_driver_mb": round(torch.mps.driver_allocated_memory() / MB, 1)}

    def report(self) -> dict:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_bytes = rss if sys.platform == "darwin" else rss * 1024        # macOS reports bytes, Linux kilobytes
        return {"mps_allocated_peak_mb": round(self.allocated / MB, 1) if self.mps else None,
                "mps_driver_peak_mb": round(self.driver / MB, 1) if self.mps else None,
                "mps_recommended_max_mb": round(torch.mps.recommended_max_memory() / MB, 1) if self.mps else None,
                "process_peak_rss_mb": round(rss_bytes / MB, 1), "unit": "MB = 2^20 bytes"}


# --------------------------------------------------------------------------- #
#  Checkpoints
# --------------------------------------------------------------------------- #
def identity(data: Data, cfg: PretrainConfig) -> dict:
    ex = data.exclusions
    return {"tokenizer": ck.tokenizer_identity(data.tokenizer_path, data.tokenizer.vocab_size),
            "dataset": {**ck.dataset_identity(lab_path(cfg.dataset)), "tokenizer": cfg.tokenizer, "train_bytes": cfg.train_bytes,
                        "dev_bytes": cfg.dev_bytes, "train_tokens": data.train.n_tokens, "dev_tokens": data.dev.n_tokens,
                        "dev_exclusions": {"ciks": ex["ciks"], "file": ex["file"], "removed_chunks": ex["removed"]["chunks"]}}}


def selection(data: Data, cfg: PretrainConfig) -> dict:
    """How best.pt was chosen: which dev windows, and what was left out of them."""
    return {"view": "dev", "exclusions": data.exclusions, "dev_chunks": data.dev.n_chunks, "dev_tokens": data.dev.n_tokens,
            "windows": cfg.eval_batches * cfg.eval_batch_size, "eval_seed": cfg.eval_seed}


def save_latest(path: Path, model, optimizer, source: WindowSource, step: int, state: dict, data: Data,
                model_cfg: GPTConfig, cfg: PretrainConfig) -> Path:
    """
    Everything needed to continue: weights, AdamW's moments, the step, every random state (the data generator
    included), the data position and the fingerprint of what was read (state["windows"]), history.
    """
    state["windows"] = source.state()
    return ck.save(path, model=model, model_config=asdict(model_cfg), step=step, optimizer=optimizer, schedule=schedule(cfg),
                   rng=ck.capture_rng(source.generators()), metrics=state, extra={"run_config": asdict(cfg)},
                   **identity(data, cfg))


def save_best(path: Path, model, row: dict, data: Data, model_cfg: GPTConfig, cfg: PretrainConfig) -> Path:
    """The weights dev liked best, for using the model (no optimizer)."""
    return ck.save(path, model=model, model_config=asdict(model_cfg), step=row["step"], schedule=schedule(cfg),
                   metrics={"dev": row, "selection": selection(data, cfg)}, extra={"run_config": asdict(cfg)},
                   **identity(data, cfg))


def resume(path: Path, model, optimizer, source: WindowSource, data: Data, model_cfg: GPTConfig,
           cfg: PretrainConfig) -> tuple[int, dict]:
    """Restore a checkpoint into a freshly built model, optimizer and window source, after checking it belongs to this run."""
    payload = ck.load(path)
    ck.check_tokenizer(payload, data.tokenizer_path)
    problems = []
    if payload["model_config"] != asdict(model_cfg):
        problems.append(f"model {payload['model_config']} in the checkpoint, {asdict(model_cfg)} now")
    if payload.get("schedule") != schedule(cfg):
        problems.append(f"schedule {payload.get('schedule')} in the checkpoint, {schedule(cfg)} now")
    saved, now = (payload.get("extra") or {}).get("run_config", {}), asdict(cfg)
    problems += [f"{key}: {saved.get(key)!r} in the checkpoint, {now[key]!r} now" for key in RESUME_KEYS if saved.get(key) != now[key]]
    then_data, now_data = payload.get("dataset") or {}, identity(data, cfg)["dataset"]
    if then_data.get("receipt_sha256") != now_data["receipt_sha256"]:
        problems.append("the dataset receipt differs: the token files were rebuilt since")
    then_ex, now_ex = then_data.get("dev_exclusions") or {}, now_data["dev_exclusions"]
    if (then_ex.get("ciks"), (then_ex.get("file") or {}).get("sha256")) != (now_ex["ciks"], (now_ex["file"] or {}).get("sha256")):
        problems.append("the dev exclusions differ (the companies, or the content of the exclusion file)")
    if problems:
        raise ck.CheckpointError(f"{path} belongs to another run: " + "; ".join(problems))
    step = ck.restore(payload, model, optimizer, source.generators())
    source.restore(payload["metrics"].get("windows"), step)
    return step, payload["metrics"]


# --------------------------------------------------------------------------- #
#  The loop
# --------------------------------------------------------------------------- #
def perplexity(loss: float) -> float:
    """e^loss: the number of equally likely tokens the model is as unsure as. Infinite past e^700 instead of an OverflowError."""
    return math.exp(loss) if loss < 700 else float("inf")


def clock(seconds: float) -> str:
    """Seconds as m:ss, or h:mm:ss past an hour."""
    s = int(round(seconds))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def progress(rows: list[dict], step: int, stop: int, cfg: PretrainConfig, tokens_per_update: int, wall: float,
             history: list[dict]) -> dict:
    """
    The figures of one progress line, after the update at `step`. Loss,
    perplexity and speed are means over the last log_interval updates (one
    batch is noise). Time left: the updates still to make at that recent speed,
    plus the evaluations still due at the last evaluation's cost.
    """
    recent = rows[-cfg.log_interval:]
    seconds = sum(r["seconds"] for r in recent) / len(recent)
    loss = sum(r["loss"] for r in recent) / len(recent)
    evals_left = sum(1 for s in range(step + 1, stop + 1) if s % cfg.eval_interval == 0 or s == stop)
    eval_seconds = history[-1]["eval_seconds"] if history else 0.0
    return {"mean_loss": loss, "perplexity": perplexity(loss), "updates_averaged": len(recent),
            "tokens_processed": (step + 1) * tokens_per_update, "tokens_per_second": tokens_per_update / seconds,
            "elapsed_seconds": wall, "seconds_left": (stop - step - 1) * seconds + evals_left * eval_seconds}


def progress_line(row: dict, p: dict) -> str:
    memory = (f"  MPS {row['mps_allocated_mb']:,.0f} MB tensors, {row['mps_driver_mb']:,.0f} MB driver"
              if row.get("mps_driver_mb") is not None else "")
    return (f"step {row['step']:6d}  loss {row['loss']:.4f} (mean of {p['updates_averaged']}: {p['mean_loss']:.4f}, perplexity "
            f"{p['perplexity']:,.1f})  grad-norm {row['grad_norm']:.3f}  lr {row['lr']:.2e}  {row['seconds']:.3f} s | "
            f"{p['tokens_processed']:,} tokens, {p['tokens_per_second']:,.0f} tokens/s{memory} | {clock(p['elapsed_seconds'])} "
            f"elapsed, about {clock(p['seconds_left'])} left")


def train(model_cfg: GPTConfig, cfg: PretrainConfig, *, device: torch.device, stop: int | None = None,
          resume_from: str | Path | None = None, checkpoint_dir: str | Path | None = None, keep_steps: Iterable[int] = (),
          data: Data | None = None, device_note: str | None = None, say: Callable[..., None] = print) -> dict:
    """
    Train from scratch, or from a checkpoint, until the step counter reaches `stop`.

    stop          absolute: a run resumed at step 10 with stop 20 makes 10 updates. The schedule
                  stays that of cfg.steps, so a short run retraces the start of the long one and a
                  resumed run continues it exactly.
    resume_from   a latest.pt (or step_<n>.pt): weights, AdamW's moments, the step, every random
                  state and the history, after checking that it belongs to this run
    keep_steps    steps at which latest.pt is also kept as step_<n>.pt

    At an evaluation step (step % eval_interval == 0, and the stop step) dev is
    scored and best.pt written if it improved. At a save step (step %
    save_interval == 0, the stop step, keep_steps) latest.pt is written, after
    the evaluation, so a resumed run does not evaluate that step twice.
    Returns the model, the optimizer, the data, the state (history, one row per
    update, best) and the memory measurements.
    """
    validate(model_cfg, cfg)
    stop = cfg.steps if stop is None else int(stop)
    if not 1 <= stop <= cfg.steps:
        raise ValueError(f"stop step {stop} is outside the schedule of {cfg.steps} steps (train.steps)")
    data = data or open_data(model_cfg, cfg)
    ckpt_dir = lab_path(checkpoint_dir or cfg.checkpoint_dir)
    tcfg = train_config(cfg)
    model = build_model(model_cfg, cfg.seed, device)
    optimizer = make_optimizer(model, tcfg)
    batches = torch.Generator().manual_seed(cfg.data_seed)        # training windows: a random stream of their own
    source = WindowSource(data.train, cfg.batch_size, model_cfg.block_size, cfg.draw_size, batches)
    state: dict = {"history": [], "steps": [], "best": None, "train_seconds": 0.0}
    step = 0
    if resume_from is not None:
        step, state = resume(Path(resume_from), model, optimizer, source, data, model_cfg, cfg)
        say(f"resumed at step {step} from {resume_from}")
        if step >= stop:
            raise ValueError(f"the checkpoint is already at step {step}; nothing to do up to step {stop}")
    start, rows_before = step, len(state["steps"])
    B, T, k, V = cfg.batch_size, model_cfg.block_size, cfg.micro_batches, model_cfg.vocab_size
    expected = math.log(V) + model_cfg.n_embd * 0.02 ** 2 / 2
    say(f"{model.num_parameters():,} parameters on {device}" + (f" ({device_note})" if device_note else "")
        + f"; {B} x {T:,} = {B * T:,} tokens per update in {k} pass(es) of {B // k}"
        + (f", windows drawn {source.draw} at a time" if source.grouped else "") + f"; schedule {cfg.steps:,} steps, "
        f"warm-up {cfg.warmup_steps}, lr {cfg.learning_rate:g} -> {cfg.min_lr:g}; this run: steps {start} to {stop}")
    removed = data.exclusions["removed"]
    say(f"train view {data.train.n_tokens:,} tokens in {data.train.n_chunks:,} chunks; dev selection view {data.dev.n_tokens:,} tokens "
        f"in {data.dev.n_chunks:,} chunks, after leaving out {removed['chunks']:,} chunks ({removed['tokens']:,} tokens): companies "
        f"{data.exclusions['ciks']} and {removed['positions']['chunks']:,} listed chunk ids; ln V = {math.log(V):.4f}")
    monitor = MemoryMonitor(device)
    hook = model.register_forward_hook(monitor.sample)            # after each forward: every activation for backward is alive
    sync = torch.mps.synchronize if device.type == "mps" else (lambda: None)
    keep = set(keep_steps)
    wall_before, leg_start = state.get("wall_seconds", 0.0), time.perf_counter()
    elapsed = lambda: wall_before + time.perf_counter() - leg_start          # wall-clock seconds of the run, every leg
    model.train()
    try:
        while True:
            evaluated = bool(state["history"]) and state["history"][-1]["step"] == step
            if (step % cfg.eval_interval == 0 or step == stop) and not evaluated:
                t0 = time.perf_counter()
                row = {"step": step, **dev_loss(model, data.dev, cfg, device, data.byte_lengths)}
                row.update(dev_perplexity=perplexity(row["dev_loss"]), tokens_processed=step * B * T,
                           eval_seconds=round(time.perf_counter() - t0, 3), train_seconds=round(state["train_seconds"], 3),
                           wall_seconds=round(elapsed(), 3))
                state["history"].append(row)
                improved = state["best"] is None or row["dev_loss"] < state["best"]["dev_loss"]
                if improved:
                    state["best"] = {"step": step, "dev_loss": row["dev_loss"], "dev_bits_per_byte": row["dev_bits_per_byte"]}
                    save_best(ckpt_dir / "best.pt", model, row, data, model_cfg, cfg)
                say(f"step {step:6d}  dev {row['dev_loss']:.4f} nats/token, perplexity {row['dev_perplexity']:,.1f} "
                    f"({row['dev_bits_per_byte']:.4f} bits/byte, {row['dev_tokens']:,} tokens, {row['eval_seconds']:.1f} s) | "
                    f"{row['tokens_processed']:,} tokens trained, {clock(row['wall_seconds'])} elapsed"
                    f"{'  * best' if improved else ''}")
            if step > start and (step % cfg.save_interval == 0 or step == stop or step in keep):
                state["wall_seconds"] = round(elapsed(), 3)
                for name in ["latest.pt"] + ([f"step_{step:06d}.pt"] if step in keep else []):
                    save_latest(ckpt_dir / name, model, optimizer, source, step, state, data, model_cfg, cfg)
            if step == stop:
                break
            sync()
            t0 = time.perf_counter()
            lr = lr_at(step, tcfg)
            x, y = source.next()                                  # (B, T) each, int64
            loss, grad_norm = update(model, optimizer, x.to(device), y.to(device), lr, cfg)
            sync()
            seconds = time.perf_counter() - t0
            monitor.sample()
            check_finite(step, loss, grad_norm)
            state["steps"].append({"step": step, "loss": loss, "grad_norm": grad_norm, "lr": lr, "seconds": round(seconds, 4),
                                   **monitor.current()})
            state["train_seconds"] += seconds
            if step == start:
                say(f"first update: x {tuple(x.shape)}, micro-batch ({B // k}, {T}), logits ({B // k}, {T}, {V}); loss {loss:.4f} "
                    f"(ln V {math.log(V):.4f}; expected at initialisation {expected:.4f})" if step == 0 else
                    f"first update after resuming: x {tuple(x.shape)}, loss {loss:.4f}")
            if step < start + 3 or (step + 1) % cfg.log_interval == 0:
                say(progress_line(state["steps"][-1], progress(state["steps"], step, stop, cfg, B * T, elapsed(), state["history"])))
            step += 1
    finally:
        hook.remove()
    state["wall_seconds"] = round(elapsed(), 3)
    state["windows"] = source.state()
    return {"model": model, "optimizer": optimizer, "data": data, "state": state, "start": start, "stop": stop,
            "rows_before": rows_before, "device": device, "device_note": device_note, "memory": monitor.report(),
            "checkpoint_dir": ckpt_dir}


def timing(rows: list[dict], tokens_per_step: int) -> dict:
    """Seconds per update (batch read, transfer, forward, backward, step). The first update of a process warms up kernels."""
    if not rows:
        return {}
    seconds = [r["seconds"] for r in rows]
    later = seconds[1:] or seconds
    median = statistics.median(later)
    return {"updates": len(seconds), "first_step_seconds": round(seconds[0], 4),
            "median_seconds_per_step_after_first": round(median, 4),
            "mean_seconds_per_step_after_first": round(sum(later) / len(later), 4),
            "tokens_per_step": tokens_per_step, "tokens_per_second": round(tokens_per_step / median)}


def view_summary(view: TokenStream) -> dict:
    return {"chunks": view.n_chunks, "tokens": view.n_tokens, "bytes": view.n_bytes,
            "companies": int(len(np.unique(view.chunk_cik)))}


# --------------------------------------------------------------------------- #
#  Inference
# --------------------------------------------------------------------------- #
@torch.no_grad()
def generate_text(model, tokenizer, prompt: str, n_new: int, device: torch.device, temperature: float | None = None,
                  seed: int = 0) -> dict:
    """
    Continue `prompt` by n_new tokens. temperature None: greedy, each new token
    the argmax of the last position (repeatable on one device). Otherwise
    sampled, with the draw made on the CPU by a seeded generator. The model's
    mode is put back afterwards.
    """
    was_training = model.training
    ids = torch.tensor([tokenizer.encode(prompt)], device=device)                       # (1, P)
    if temperature is None:
        new = ce.greedy_continue(model, ids, n_new)                                     # (1, n_new)
    else:
        new = ce.sample(model, ids, n_new, torch.Generator().manual_seed(seed), temperature)
    model.train(was_training)
    new_ids = [int(i) for i in new[0].tolist()]
    return {"prompt": prompt, "prompt_tokens": int(ids.shape[1]), "mode": "greedy" if temperature is None else
            f"sampled at temperature {temperature}, seed {seed}", "new_ids": new_ids, "text": tokenizer.decode(new_ids)}


# --------------------------------------------------------------------------- #
#  Reports for a plain run
# --------------------------------------------------------------------------- #
def power_source() -> str | None:
    """What the laptop runs on (a run on battery can stall when the machine sleeps). macOS only."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return " ".join(line.strip() for line in out.splitlines()[:2]) or None


def run_report(run: dict, model_cfg: GPTConfig, cfg: PretrainConfig) -> dict:
    model, data, state = run["model"], run["data"], run["state"]
    here = state["steps"][run["rows_before"]:]                    # the updates made by this process
    sample = generate_text(model, data.tokenizer, cfg.sample_prompt, cfg.sample_tokens, run["device"])
    without = dev_loss(model, dev_view(cfg), cfg, run["device"], data.byte_lengths)   # reported, never used to choose
    return {
        "name": cfg.name, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": f"{platform.machine()} {platform.mac_ver()[0]}",
        "python": platform.python_version(), "torch": torch.__version__, "power": power_source(),
        "device": str(run["device"]), "device_note": run["device_note"],
        "model_config": asdict(model_cfg), "parameters": model.num_parameters(),
        "parameters_formula": expected_parameter_count(model_cfg)["total"], "run_config": asdict(cfg),
        "start_step": run["start"], "stop_step": run["stop"], "train_view": view_summary(data.train),
        "dev_view": view_summary(data.dev), "dev_exclusions": data.exclusions,
        "history": state["history"], "steps": state["steps"], "steps_run_here": here, "best": state["best"],
        "dev_without_exclusions_at_stop": {"step": run["stop"], **without},
        "timing": timing(here, cfg.batch_size * model_cfg.block_size), "wall_seconds": state.get("wall_seconds"),
        "windows": state.get("windows"), "memory": run["memory"],
        "checkpoints": sorted(str(p) for p in run["checkpoint_dir"].glob("*.pt")), "sample": sample,
    }


def write_json(path: Path, payload: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
#  The smoke test
# --------------------------------------------------------------------------- #
def plan_smoke(steps: int, fixed_batch_steps: int, cpu_steps: int) -> dict:
    """The optimizer steps each leg will take. Refuses a plan of more than SMOKE_MAX_STEPS in total."""
    if steps < 2:
        raise SystemExit("--smoke needs at least 2 straight steps: one before the resume point and one after")
    mid = steps // 2
    legs = {"straight": steps, "resumed": steps - mid, "fixed_batch": fixed_batch_steps, "cpu": cpu_steps}
    total = sum(legs.values())
    if total > SMOKE_MAX_STEPS:
        raise SystemExit(f"--smoke refuses this plan: {total} optimizer steps ({legs}); the limit is {SMOKE_MAX_STEPS} "
                         "in total. Anything longer is a training run, not a smoke test.")
    return {"legs": legs, "total": total, "limit": SMOKE_MAX_STEPS, "resume_from_step": mid}


def fixed_batch_check(model_cfg: GPTConfig, cfg: PretrainConfig, data: Data, device: torch.device, steps: int) -> dict:
    """
    Can the model learn at all? A fresh model (the run's initial weights) is
    trained on ONE batch, at the peak learning rate without warm-up, and that
    batch's loss must fall. 10 updates on real text are far from a full
    overfit (that takes hundreds); what is checked is that the updates lower
    the loss, which a missing step, a zero rate, a sign error or detached
    weights would prevent.
    """
    model = build_model(model_cfg, cfg.seed, device)
    optimizer = make_optimizer(model, train_config(cfg))
    x, y = data.train.batch(cfg.batch_size, model_cfg.block_size, torch.Generator().manual_seed(cfg.data_seed + 1))
    x, y = x.to(device), y.to(device)                             # (B, T) each, the same batch for every update
    losses, norms = [], []
    for step in range(steps):
        loss, grad_norm = update(model, optimizer, x, y, cfg.learning_rate, cfg)
        check_finite(step, loss, grad_norm)
        losses.append(loss)
        norms.append(grad_norm)
    model.eval()
    with torch.no_grad():
        pieces = zip(x.chunk(cfg.micro_batches), y.chunk(cfg.micro_batches))
        after = sum(model(xs, ys)[1].item() for xs, ys in pieces) / cfg.micro_batches
    return {"steps": steps, "learning_rate": cfg.learning_rate, "tokens": int(y.numel()), "losses": losses,
            "grad_norms": norms, "loss_after": after, "drop": losses[0] - after, "falls": after < losses[0]}


def reload_check(model, path: Path, model_cfg: GPTConfig, data: Data, cfg: PretrainConfig, device: torch.device) -> dict:
    """
    Load `path` with the safe loader into new models and compare logits with
    the in-memory model on one dev window (1, T). On the same device they must
    be identical; the CPU copy shows how far two devices disagree on the same
    weights.
    """
    x, _ = data.dev.batch(1, model_cfg.block_size, torch.Generator().manual_seed(cfg.eval_seed + 1))   # (1, T)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        expected = model(x.to(device))[0]                         # (1, T, V)
        same = (load_model(path, device)(x.to(device))[0] - expected).abs().max().item()
        cross = (load_model(path, "cpu")(x)[0] - expected.cpu()).abs().max().item()
    model.train(was_training)
    return {"checkpoint": str(path), "step": ck.load(path)["step"], "logits_shape": list(expected.shape),
            "max_abs_logit_diff_same_device": same, "max_abs_logit_diff_cpu_copy": cross}


def prompt_fit(tokenizer, window: int, reserve: int) -> dict:
    """
    Does every bench prompt fit the window with room for the answer? Each
    prompt is measured as the strict solver sends it, render_prompt + blank
    line + 'Answer: ', and fits when its length + reserve <= window.
    """
    from research.llm_lab.bench import robustness, schema, supplement
    from research.llm_lab.training.long_context import rank
    suites = {"bench v0.1": schema.load_scenarios(), "data-quality 3.6": supplement.load()[0],
              "robustness 3.6": robustness.load()[0]}
    lengths = {name: [len(tokenizer.encode(schema.render_prompt(s) + "\n\nAnswer: ")) for s in scenarios]
               for name, scenarios in suites.items()}
    limit = window - reserve

    def row(xs: list[int]) -> dict:
        xs = sorted(xs)
        return {"n": len(xs), "mean": round(sum(xs) / len(xs), 1), "p50": rank(xs, 0.5), "p95": rank(xs, 0.95), "max": xs[-1],
                "fit": sum(1 for n in xs if n <= limit), "margin_tokens": limit - xs[-1]}

    every = [n for xs in lengths.values() for n in xs]
    return {"window": window, "answer_reserve": reserve, "limit": limit,
            "rendering": "render_prompt(scenario) + '\\n\\nAnswer: ', as the strict solver sends it",
            "percentiles": "nearest rank", "suites": {name: row(xs) for name, xs in lengths.items()}, "all": row(every),
            "all_fit": all(n <= limit for n in every)}


def run_leg(config_path: Path, args: list[str], report: Path, in_process: bool, say: Callable[..., None]) -> dict:
    """
    One leg of the smoke test as its own run of this module: in a NEW process
    by default, so it shares nothing in memory with the run that wrote the
    checkpoint; in_process=True (the tests) calls main() directly.
    Returns the leg's report, with ok False and the error when it failed.
    """
    argv = ["--config", str(config_path), *args, "--report", str(report)]
    if report.exists():
        report.unlink()
    say(f"\n--- leg: {' '.join(args)} ({'this process' if in_process else 'new process'})")
    if in_process:
        try:
            main(argv)
        except Exception as error:                            # reported as a failed leg, never hidden
            return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    else:
        done = subprocess.run([sys.executable, "-m", "research.llm_lab.training.pretrain", *argv], cwd=LAB.parents[1],
                              stderr=subprocess.PIPE, text=True, timeout=900)
        if done.stderr.strip():
            say(done.stderr.strip()[-3000:])
        if done.returncode != 0:
            return {"ok": False, "error": (done.stderr.strip().splitlines() or [f"exit {done.returncode}"])[-1]}
    return {"ok": True, **json.loads(report.read_text(encoding="utf-8"))}


def _max_abs(a: list[float], b: list[float]) -> float | None:
    return max(abs(p - q) for p, q in zip(a, b)) if a and len(a) == len(b) else None


def _weights_diff(a: Path, b: Path) -> float:
    sa, sb = ck.load(a)["state_dict"], ck.load(b)["state_dict"]
    if sa.keys() != sb.keys():
        return float("inf")
    return max((sa[k].float() - sb[k].float()).abs().max().item() for k in sa)


def smoke(model_cfg: GPTConfig, cfg: PretrainConfig, *, steps: int, device: torch.device, device_note: str | None = None,
          config_source: str | Path | None = None, in_process: bool = False, say: Callable[..., None] = print) -> dict:
    """The readiness smoke test (module notes, items 1 to 8). Writes smoke.json and smoke.md; returns the result."""
    started, awake_from = time.time(), time.monotonic()           # on macOS the monotonic clock stops while the machine sleeps
    plan = plan_smoke(steps, cfg.smoke_fixed_batch_steps, cfg.smoke_cpu_steps)
    planned = cfg                                                 # the real run's settings, for the time estimate
    cfg = replace(cfg, eval_interval=cfg.smoke_eval_interval, save_interval=cfg.smoke_eval_interval, log_interval=1)
    out, ckpt = lab_path(cfg.smoke_out_dir), lab_path(cfg.smoke_checkpoint_dir)
    for leg in ("straight", "resumed", "cpu"):                    # leave nothing from an earlier smoke run to be mistaken for new
        for old in (ckpt / leg).glob("*.pt"):
            old.unlink()
    out.mkdir(parents=True, exist_ok=True)
    config_path = save_config(out / "config_effective.json", model_cfg, cfg)
    mid = plan["resume_from_step"]
    V = model_cfg.vocab_size

    data = open_data(model_cfg, cfg)
    dev_companies, dev_all = dev_view(cfg, data.exclusions["ciks"]), dev_view(cfg)    # for the comparison only
    say(f"smoke test: {plan['total']} optimizer steps in all (limit {SMOKE_MAX_STEPS}): {plan['legs']}")
    fit = prompt_fit(data.tokenizer, model_cfg.block_size, cfg.answer_reserve)
    say(f"prompt fit: {fit['all']['fit']} of {fit['all']['n']} bench prompts fit {fit['window']:,} - {fit['answer_reserve']} "
        f"= {fit['limit']:,} tokens; longest {fit['all']['max']:,}, p95 {fit['all']['p95']:,}")

    # 1. straight run
    run = train(model_cfg, cfg, device=device, stop=steps, checkpoint_dir=ckpt / "straight", keep_steps={mid}, data=data,
                device_note=device_note, say=say)
    model, state = run["model"], run["state"]
    rows = state["steps"]
    losses, norms = [r["loss"] for r in rows], [r["grad_norm"] for r in rows]
    files = {name: (ckpt / "straight" / name) for name in ("latest.pt", f"step_{mid:06d}.pt", "best.pt")}
    saved = {name: {"exists": p.exists(), "mb": round(p.stat().st_size / MB, 1) if p.exists() else None,
                    "step": ck.load(p)["step"] if p.exists() else None} for name, p in files.items()}
    # 2. reload, 3. inference, 4. dev both ways
    reload = reload_check(model, files["latest.pt"], model_cfg, data, cfg, device)
    inference = {"greedy": generate_text(model, data.tokenizer, cfg.sample_prompt, cfg.sample_tokens, device),
                 "sampled": generate_text(model, data.tokenizer, cfg.sample_prompt, cfg.sample_tokens, device,
                                          cfg.sample_temperature, cfg.seed)}
    dev = {"with_exclusions": state["history"][-1],
           "companies_only": dev_loss(model, dev_companies, cfg, device, data.byte_lengths),
           "without_exclusions": dev_loss(model, dev_all, cfg, device, data.byte_lengths),
           "exclusions": data.exclusions, "selection_view": view_summary(data.dev),
           "companies_only_view": view_summary(dev_companies), "full_view": view_summary(dev_all),
           "train_chunks_of_excluded_companies": int(np.isin(data.train.chunk_cik, data.exclusions["ciks"]).sum()),
           "note": "random windows drawn with the same eval_seed; the views hold different text, so they draw different "
                   "windows: the differences mix composition and window noise"}
    # 5. one fixed batch
    fixed = fixed_batch_check(model_cfg, cfg, data, device, cfg.smoke_fixed_batch_steps)
    say(f"one fixed batch, {fixed['steps']} updates at lr {fixed['learning_rate']:g}: loss {fixed['losses'][0]:.4f} -> "
        f"{fixed['loss_after']:.4f}")
    straight_report = {"history": state["history"], "steps": rows, "timing": timing(rows, cfg.batch_size * model_cfg.block_size),
                       "memory": run["memory"], "checkpoints": saved}
    del model, run, state                                         # free the device before the other processes start
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    # 6. resume in a new process, 7. a few CPU steps in a new process
    resumed = run_leg(config_path, ["--device", device.type, "--resume-from", str(files[f"step_{mid:06d}.pt"]), "--steps", str(steps),
                                    "--checkpoint-dir", str(ckpt / "resumed")], out / "leg_resumed.json", in_process, say)
    cpu = run_leg(config_path, ["--device", "cpu", "--steps", str(cfg.smoke_cpu_steps), "--checkpoint-dir", str(ckpt / "cpu")],
                  out / "leg_cpu.json", in_process, say)

    resume_result: dict = {"from": str(files[f"step_{mid:06d}.pt"]), "from_step": mid, "to_step": steps,
                           "process": "this process (tests)" if in_process else "new process", "ok": resumed["ok"]}
    if resumed["ok"]:
        new = {r["step"]: r for r in resumed["steps_run_here"]}
        compared = [r for r in rows if r["step"] in new]
        resume_result.update({
            "steps_compared": [r["step"] for r in compared],
            "straight_losses": [r["loss"] for r in compared], "resumed_losses": [new[r["step"]]["loss"] for r in compared],
            "max_abs_loss_diff": _max_abs([r["loss"] for r in compared], [new[r["step"]]["loss"] for r in compared]),
            "max_abs_grad_norm_diff": _max_abs([r["grad_norm"] for r in compared], [new[r["step"]]["grad_norm"] for r in compared]),
            "dev_loss_diff_at_stop": abs(resumed["history"][-1]["dev_loss"] - straight_report["history"][-1]["dev_loss"]),
            "weights_max_abs_diff": _weights_diff(files["latest.pt"], ckpt / "resumed" / "latest.pt"),
            "timing": resumed["timing"], "memory": resumed["memory"]})
        resume_result["bit_exact"] = resume_result["max_abs_loss_diff"] == 0.0 and resume_result["weights_max_abs_diff"] == 0.0
    else:
        resume_result["error"] = resumed["error"]
    cpu_result: dict = {"ok": cpu["ok"]}
    if cpu["ok"]:
        here = cpu["steps_run_here"]
        cpu_result.update({"device": cpu["device"], "losses": [r["loss"] for r in here], "grad_norms": [r["grad_norm"] for r in here],
                           "max_abs_loss_diff_vs_straight": _max_abs([r["loss"] for r in here], losses[:len(here)]),
                           "dev_loss_diff_at_step_0": abs(cpu["history"][0]["dev_loss"] - straight_report["history"][0]["dev_loss"]),
                           "timing": cpu["timing"], "memory": cpu["memory"], "sample": cpu["sample"]["text"]})
    else:
        cpu_result["error"] = cpu["error"]

    taken = {"straight": len(rows), "resumed": len(resumed["steps_run_here"]) if resumed["ok"] else 0,
             "fixed_batch": len(fixed["losses"]), "cpu": len(cpu["steps_run_here"]) if cpu["ok"] else 0}
    taken.update(total=sum(taken.values()), planned=plan["total"], limit=SMOKE_MAX_STEPS)      # counted, not planned
    ln_v = math.log(V)
    removed = data.exclusions["removed"]
    expected = ln_v + model_cfg.n_embd * 0.02 ** 2 / 2
    tol = 0.0 if device.type == "cpu" else MPS_RESUME_TOLERANCE
    resume_diff = resume_result.get("max_abs_loss_diff")
    straight_timing = straight_report["timing"]
    checks = {
        "first loss near ln V": {"value": f"{losses[0]:.4f} (ln V {ln_v:.4f}, expected {expected:.4f})",
                                 "rule": f"|loss - ln V| < {STEP0_TOLERANCE}", "pass": abs(losses[0] - ln_v) < STEP0_TOLERANCE},
        "losses finite": {"value": f"{sum(map(math.isfinite, losses))} of {len(losses)}", "rule": "all", "pass": all(map(math.isfinite, losses))},
        "gradient norms finite": {"value": f"{min(norms):.3f} to {max(norms):.3f}", "rule": "all finite",
                                  "pass": all(map(math.isfinite, norms))},
        "checkpoints saved": {"value": ", ".join(f"{n} (step {s['step']}, {s['mb']} MB)" for n, s in saved.items() if s["exists"]),
                              "rule": "latest.pt, the resume snapshot and best.pt exist and load", "pass": all(s["exists"] for s in saved.values())},
        "reload gives the same logits": {"value": f"{reload['max_abs_logit_diff_same_device']:.3g}", "rule": "max |diff| == 0 on the same device",
                                         "pass": reload["max_abs_logit_diff_same_device"] == 0.0},
        "resume continuity": {"value": "failed" if resume_diff is None else f"{resume_diff:.3g}",
                              "rule": f"max |loss diff| over the resumed steps <= {tol:g}" + (" (MPS: not bit-exact by design)" if tol else ""),
                              "pass": resume_diff is not None and resume_diff <= tol},
        "one-batch loss falls": {"value": f"{fixed['losses'][0]:.4f} -> {fixed['loss_after']:.4f}", "rule": "after < first",
                                 "pass": fixed["falls"]},
        "dev loss finite": {"value": f"{dev['with_exclusions']['dev_loss']:.4f}", "rule": "finite",
                            "pass": math.isfinite(dev["with_exclusions"]["dev_loss"])},
        "dev exclusions applied": {
            "value": (f"{removed['chunks']:,} chunks, {removed['tokens']:,} tokens removed: companies "
                      f"{', '.join(f'{c} ({v['chunks']})' for c, v in removed['ciks'].items())}; "
                      f"{removed['positions']['chunks']:,} of {data.exclusions['ids']['requested']:,} chunk ids "
                      f"({removed['positions']['also_excluded_by_cik']} also by company)"),
            "rule": "every listed company had chunks and every id named a chunk; none is left in the selection view",
            "pass": all(v["chunks"] > 0 for v in removed["ciks"].values())
                    and data.exclusions["ids"]["found"] == data.exclusions["ids"]["requested"]
                    and not np.isin(data.dev.chunk_cik, data.exclusions["ciks"]).any()
                    and data.dev.n_chunks == dev_all.n_chunks - removed["chunks"]},
        "CPU leg": {"value": (f"{len(cpu_result['losses'])} steps on {cpu_result['device']}, "
                              f"{cpu_result['timing']['median_seconds_per_step_after_first']} s/step") if cpu["ok"] else cpu_result["error"],
                    "rule": "runs and every loss is finite", "pass": cpu["ok"] and all(map(math.isfinite, cpu_result["losses"]))},
        "within the step budget": {"value": f"{taken['total']} ({', '.join(f'{k} {taken[k]}' for k in plan['legs'])})",
                                   "rule": f"<= {SMOKE_MAX_STEPS} optimizer steps, counted", "pass": taken["total"] <= SMOKE_MAX_STEPS},
    }
    tokens_per_second = straight_timing["tokens_per_second"]
    eval_seconds = [h["eval_seconds"] for h in straight_report["history"]]
    estimate = {
        "basis": "median seconds per update of the straight leg; a short run, so sustained (thermal) speed is not measured",
        "tokens_per_second": tokens_per_second,
        "minutes_per_pass_over_the_train_view": round(data.train.n_tokens / tokens_per_second / 60, 1),
        "schedule_steps": planned.steps,
        "minutes_for_the_schedule_training_only": round(planned.steps * straight_timing["median_seconds_per_step_after_first"] / 60, 1),
        "evaluations_in_the_schedule": planned.steps // planned.eval_interval + 1,
        "minutes_of_evaluation": round((planned.steps // planned.eval_interval + 1) * statistics.median(eval_seconds) / 60, 1),
    }
    result = {
        "what": "Phase 4 readiness smoke test (Phase 3.7): the planned setup, end to end, on the real pretraining text. "
                "No real training: the numbers test the mechanics, not a model.",
        "when": time.strftime("%Y-%m-%d %H:%M:%S"), "machine": f"{platform.machine()} {platform.mac_ver()[0]}",
        "python": platform.python_version(), "torch": torch.__version__, "power": power_source(),
        "device": str(device), "device_note": device_note,
        "config": str(config_source) if config_source else None, "effective_config": str(config_path),
        "model": {"config": asdict(model_cfg), "parameters": expected_parameter_count(model_cfg)["total"]},
        "run": {"batch_size": cfg.batch_size, "micro_batches": cfg.micro_batches, "tokens_per_step": cfg.batch_size * model_cfg.block_size,
                "schedule": schedule(cfg), "seeds": {"seed": cfg.seed, "data_seed": cfg.data_seed, "eval_seed": cfg.eval_seed},
                "eval": {"batches": cfg.eval_batches, "batch_size": cfg.eval_batch_size, "interval_in_smoke": cfg.eval_interval}},
        "steps_taken": taken,
        "data": {"train": view_summary(data.train), "dev_selection": view_summary(data.dev), "dev_all": view_summary(dev_all)},
        "step0": {"train_loss": losses[0], "dev_loss": straight_report["history"][0]["dev_loss"], "ln_v": ln_v,
                  "expected": expected, "train_minus_ln_v": losses[0] - ln_v},
        "straight": straight_report, "reload": reload, "inference": inference, "dev": dev, "fixed_batch": fixed,
        "resume": resume_result, "cpu": cpu_result, "prompt_fit": fit, "estimate": estimate, "checks": checks,
        "passed": all(c["pass"] for c in checks.values()), "seconds_total": round(time.time() - started, 1),
        "seconds_awake": round(time.monotonic() - awake_from, 1),
    }
    write_json(out / "smoke.json", result)
    (out / "smoke.md").write_text(smoke_markdown(result), encoding="utf-8")
    say(f"\nsmoke test {'PASSED' if result['passed'] else 'FAILED'} in {result['seconds_total']} s; wrote {out / 'smoke.json'} and smoke.md")
    for name, c in checks.items():
        say(f"  {'ok  ' if c['pass'] else 'FAIL'} {name}: {c['value']}")
    return result


def smoke_markdown(r: dict) -> str:
    yes = lambda ok: "yes" if ok else "**NO**"
    cell = lambda text: str(text).replace("|", "\\|")             # a | inside a table cell would start a new cell
    power = " ".join(str(r["power"]).split()) if r.get("power") else "unknown"
    asleep = r["seconds_total"] - r["seconds_awake"] if r.get("seconds_awake") is not None else None
    st, fit, ex = r["straight"], r["prompt_fit"], r["dev"]["exclusions"]
    mem, tim = st["memory"], st["timing"]
    legs = ", ".join(f"{k} {v}" for k, v in r["steps_taken"].items() if k not in ("total", "planned", "limit"))
    lines = [
        "# Phase 4 readiness smoke test (Phase 3.7)", "",
        f"{r['when']}, {r['machine']}, Python {r['python']}, torch {r['torch']}, device {r['device']}"
        + (f" ({r['device_note']})" if r["device_note"] else "") + f". Power: {power}.", "",
        f"Config `{r['config']}`, effective copy `config_effective.json`. {r['steps_taken']['total']} optimizer steps in all "
        f"(limit {r['steps_taken']['limit']}): {legs}. These numbers test the mechanics at T = {r['model']['config']['block_size']:,}; "
        "no model worth evaluating was trained.", "",
        f"**Result: {'all checks passed' if r['passed'] else 'at least one check FAILED'}.**", "",
        "| Check | Measured | Rule | Pass |", "|---|---|---|---|",
        *(f"| {cell(name)} | {cell(c['value'])} | {cell(c['rule'])} | {yes(c['pass'])} |" for name, c in r["checks"].items()), "",
        "## Measurements", "",
        f"- Model: {r['model']['parameters']:,} parameters; {r['run']['batch_size']} sequences x "
        f"{r['model']['config']['block_size']:,} tokens = {r['run']['tokens_per_step']:,} tokens per update in "
        f"{r['run']['micro_batches']} passes.",
        f"- Straight leg losses: {', '.join(f'{x:.4f}' for x in (s['loss'] for s in st['steps']))}.",
        f"- Gradient norms (before clipping): {', '.join(f'{x:.3f}' for x in (s['grad_norm'] for s in st['steps']))}.",
        f"- Speed: first update {tim['first_step_seconds']} s, then a median of {tim['median_seconds_per_step_after_first']} s "
        f"per update ({tim['tokens_per_second']:,} tokens/s).",
        f"- Memory: MPS allocated peak {mem['mps_allocated_peak_mb']} MB, MPS driver peak {mem['mps_driver_peak_mb']} MB, "
        f"process peak RSS {mem['process_peak_rss_mb']} MB ({mem['unit']}).",
        "- Dev loss at the last step (nats/token, bits/byte): " + "; ".join(
            f"{label} {r['dev'][key]['dev_loss']:.4f}, {r['dev'][key]['dev_bits_per_byte']:.4f}"
            for label, key in (("with the exclusions (selection)", "with_exclusions"), ("companies only", "companies_only"),
                               ("without exclusions", "without_exclusions"))) + ".",
        f"- Removed from the selection view: {ex['removed']['chunks']:,} of {r['dev']['full_view']['chunks']:,} chunks, "
        f"{ex['removed']['tokens']:,} tokens, {ex['removed']['bytes']:,} bytes. Companies "
        f"{', '.join(f'{c}: {v['chunks']} chunks' for c, v in ex['removed']['ciks'].items())}; chunk ids from "
        f"`{(ex['file'] or {}).get('path')}`: {ex['removed']['positions']['chunks']:,} of {ex['ids']['requested']:,} "
        f"({ex['removed']['positions']['also_excluded_by_cik']} also by company). Kept: {r['dev']['selection_view']['chunks']:,} "
        f"chunks of {r['dev']['selection_view']['companies']} companies.",
        f"- Reload: max |logit difference| {r['reload']['max_abs_logit_diff_same_device']:.3g} on the same device, "
        f"{r['reload']['max_abs_logit_diff_cpu_copy']:.3g} for a CPU copy of the same weights.",
    ]
    res = r["resume"]
    if res["ok"]:
        lines.append(f"- Resume from step {res['from_step']} ({res['process']}): max |loss difference| {res['max_abs_loss_diff']:.3g}, "
                     f"max |grad-norm difference| {res['max_abs_grad_norm_diff']:.3g}, max |weight difference| at step "
                     f"{res['to_step']} {res['weights_max_abs_diff']:.3g}; bit-exact: {res['bit_exact']}.")
    else:
        lines.append(f"- Resume: FAILED ({res['error']}).")
    cpu = r["cpu"]
    if cpu["ok"]:
        lines.append(f"- CPU leg: losses {', '.join(f'{x:.4f}' for x in cpu['losses'])}; max |difference| from the device run "
                     f"{cpu['max_abs_loss_diff_vs_straight']:.3g}; median {cpu['timing']['median_seconds_per_step_after_first']} s per update.")
    else:
        lines.append(f"- CPU leg: FAILED ({cpu['error']}).")
    fx = r["fixed_batch"]
    lines += [
        f"- One fixed batch, {fx['steps']} updates at lr {fx['learning_rate']:g}: {fx['losses'][0]:.4f} -> {fx['loss_after']:.4f} "
        "(a mechanics check, not a full overfit).",
        f"- Prompt fit ({fit['rendering']}): window {fit['window']:,} - answer reserve {fit['answer_reserve']} = {fit['limit']:,}.",
        "", "| Suite | Prompts | p50 | p95 | Max | Fit | Margin |", "|---|---|---|---|---|---|---|",
        *(f"| {name} | {s['n']} | {s['p50']:,} | {s['p95']:,} | {s['max']:,} | {s['fit']} | {s['margin_tokens']:,} |"
          for name, s in [*fit["suites"].items(), ("all", fit["all"])]), "",
        "## Inference (the model has had a few updates; the text shows the path works, not quality)", "",
        *(f"- {g['mode']}, prompt {g['prompt']!r}: {g['text']!r}" for g in r["inference"].values()), "",
        "## Time estimate (extrapolated from the smoke run)", "",
        f"- {r['estimate']['tokens_per_second']:,} tokens/s: one pass over the train view in about "
        f"{r['estimate']['minutes_per_pass_over_the_train_view']} minutes; the schedule of {r['estimate']['schedule_steps']:,} "
        f"updates in about {r['estimate']['minutes_for_the_schedule_training_only']} minutes of training plus "
        f"{r['estimate']['minutes_of_evaluation']} of evaluation. {r['estimate']['basis']}.",
        f"- Wall time of the smoke test {r['seconds_total']} s" + ("" if asleep is None else
            f", awake {r['seconds_awake']} s" + (f": the machine slept for about {asleep:.0f} s during the test. Per-update "
            "times use a clock that stops during sleep; a long run on this machine stalls while it sleeps" if asleep > 30 else "")) + ".",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  Command line
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Phase 4 pretraining driver. --smoke runs the readiness smoke test (at most 50 steps).")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--steps", type=int, help="stop when the step counter reaches this (with --smoke: the straight leg's "
                                              "length); the learning-rate schedule stays that of train.steps")
    ap.add_argument("--device", choices=("mps", "cpu", "auto"))
    ap.add_argument("--seed", type=int, help="overrides train.seed (initial weights, dropout); data_seed and eval_seed stay")
    ap.add_argument("--smoke", action="store_true", help="the readiness smoke test; refuses more than 50 optimizer steps in all")
    ap.add_argument("--resume", action="store_true", help="continue from <checkpoint_dir>/latest.pt")
    ap.add_argument("--resume-from", type=Path, help="continue from this checkpoint")
    ap.add_argument("--checkpoint-dir", type=Path)
    ap.add_argument("--report", type=Path, help="where to write the run's JSON report")
    ap.add_argument("--keep-every", type=int, help="also keep latest.pt as step_<n>.pt at every multiple of this step "
                                                   "and at the last one (each copy has the full training state)")
    ap.add_argument("--approved", action="store_true", help="the owner approved a training run of more than 50 updates")
    args = ap.parse_args(argv)
    if args.keep_every is not None and args.keep_every < 1:
        raise SystemExit("--keep-every must be at least 1")

    model_cfg, cfg = load_config(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device:
        cfg.device = args.device
    if args.smoke:
        steps = cfg.smoke_steps if args.steps is None else args.steps
        plan_smoke(steps, cfg.smoke_fixed_batch_steps, cfg.smoke_cpu_steps)       # refuses before any data or model
        if args.resume or args.resume_from:
            raise SystemExit("--smoke always starts from scratch; it tests resuming by itself")
        device, note = pick_device(cfg.device, cfg.fallback_device)
        prepare_device(device, cfg)
        result = smoke(model_cfg, cfg, steps=steps, device=device, device_note=note, config_source=args.config)
        return 0 if result["passed"] else 1

    stop = cfg.steps if args.steps is None else args.steps
    if stop > SMOKE_MAX_STEPS and not args.approved:
        raise SystemExit(f"{stop} updates is a Phase 4 training run. It needs the owner's approval "
                         "(PHASE_4_READINESS.md, section 5); pass --approved once it is given.")
    device, note = pick_device(cfg.device, cfg.fallback_device)
    prepare_device(device, cfg)
    ckpt_dir = lab_path(args.checkpoint_dir or cfg.checkpoint_dir)
    resume_from = args.resume_from
    if args.resume and resume_from is None:
        resume_from = ckpt_dir / "latest.pt"
    if resume_from is None and any((ckpt_dir / name).exists() for name in ("latest.pt", "best.pt")):
        raise SystemExit(f"{ckpt_dir} already holds the checkpoints of a run, and a new run would overwrite them. "
                         "Pass --resume to continue that run, or choose another --checkpoint-dir.")
    keep = sorted(set(range(args.keep_every, stop + 1, args.keep_every)) | {stop}) if args.keep_every else ()
    run = train(model_cfg, cfg, device=device, stop=stop, resume_from=resume_from, checkpoint_dir=ckpt_dir,
                keep_steps=keep, device_note=note)
    report = run_report(run, model_cfg, cfg)
    path = write_json(args.report or lab_path(cfg.out_dir) / f"{cfg.name}_metrics.json", report)
    timing_row = report["timing"]
    print(f"done: steps {run['start']} to {run['stop']} on {run['device']}; "
          + (f"median {timing_row['median_seconds_per_step_after_first']} s per update; " if timing_row else "")
          + f"report {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
