"""
Checkpoints (training/checkpointing.py): resuming gives exactly the run that
was never interrupted, a crash mid-write never breaks the last good file,
and a damaged, foreign or mismatched file is refused with a clear reason.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_checkpointing.py
"""

from __future__ import annotations

import pickle
import random
from dataclasses import asdict

import numpy as np
import pytest
import torch

from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
from research.llm_lab.training import checkpointing as ck
from research.llm_lab.training.train_gpt import TrainConfig, lr_at, make_optimizer, training_step

CFG = GPTConfig(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.2)   # dropout: the global RNG matters
TCFG = TrainConfig(steps=12, batch_size=4, learning_rate=3e-3, min_lr=3e-4, warmup_steps=3, weight_decay=0.1, grad_clip=1.0)
DATA = torch.randint(0, 11, (500,), generator=torch.Generator().manual_seed(5))


def fresh(seed: int):
    torch.manual_seed(seed)
    model = QuantMindNanoGPT(CFG)
    return model, make_optimizer(model, TCFG), torch.Generator().manual_seed(seed)


def train(model, optimizer, batches, first: int, last: int) -> None:
    model.train()
    for step in range(first, last):
        starts = torch.randint(0, len(DATA) - CFG.block_size - 1, (TCFG.batch_size,), generator=batches)
        x = torch.stack([DATA[s:s + CFG.block_size] for s in starts])             # (B, T)
        y = torch.stack([DATA[s + 1:s + 1 + CFG.block_size] for s in starts])     # (B, T)
        random.random(), np.random.rand()                                         # other generators a loop may touch
        training_step(model, optimizer, x, y, lr_at(step, TCFG), TCFG.grad_clip)


@pytest.fixture()
def tokenizer_file(tmp_path):
    path = tmp_path / "tok.json"
    CharTokenizer.train("abcdefghij").save(path)
    return path


def _save_latest(path, model, optimizer, batches, step, tokenizer_file):
    return ck.save(path, model=model, model_config=asdict(CFG), step=step, optimizer=optimizer,
                   rng=ck.capture_rng({"batches": batches}), metrics={"history": [1.0, None]},
                   tokenizer=ck.tokenizer_identity(tokenizer_file, 11), dataset={"version": "test"})


def test_resuming_gives_exactly_the_uninterrupted_run(tmp_path, tokenizer_file):
    model, optimizer, batches = fresh(0)
    train(model, optimizer, batches, 0, 12)                                       # never interrupted
    whole = {k: v.clone() for k, v in model.state_dict().items()}

    model, optimizer, batches = fresh(0)
    train(model, optimizer, batches, 0, 6)
    _save_latest(tmp_path / "latest.pt", model, optimizer, batches, 6, tokenizer_file)
    torch.manual_seed(99), random.seed(99), np.random.seed(99)                    # the process dies; another starts elsewhere
    model, optimizer, batches = fresh(123)                                        # different weights, different generators
    payload = ck.load(tmp_path / "latest.pt")
    ck.check_tokenizer(payload, tokenizer_file)
    step = ck.restore(payload, model, optimizer, {"batches": batches})
    assert step == 6 and payload["metrics"]["history"] == [1.0, None] and payload["format"] == ck.FORMAT
    train(model, optimizer, batches, step, 12)
    resumed = model.state_dict()
    assert all(torch.equal(whole[k], resumed[k]) for k in whole)                  # bit for bit


def test_without_the_random_states_the_resumed_run_differs(tmp_path, tokenizer_file):
    """The negative control: weights and optimizer alone are not enough when dropout and batches are random."""
    model, optimizer, batches = fresh(0)
    train(model, optimizer, batches, 0, 12)
    whole = {k: v.clone() for k, v in model.state_dict().items()}
    model, optimizer, batches = fresh(0)
    train(model, optimizer, batches, 0, 6)
    _save_latest(tmp_path / "latest.pt", model, optimizer, batches, 6, tokenizer_file)
    model, optimizer, batches = fresh(123)
    payload = ck.load(tmp_path / "latest.pt")
    payload["rng"] = None                                                         # forget the generators
    train_from = ck.restore(payload, model, optimizer)
    train(model, optimizer, batches, train_from, 12)
    assert not all(torch.equal(whole[k], v) for k, v in model.state_dict().items())


def test_a_crash_while_writing_leaves_the_previous_checkpoint_intact(tmp_path, tokenizer_file, monkeypatch):
    model, optimizer, batches = fresh(0)
    path = _save_latest(tmp_path / "latest.pt", model, optimizer, batches, 1, tokenizer_file)
    before = path.read_bytes()

    def dies_halfway(obj, f):
        with open(f, "wb") as handle:
            handle.write(b"half a checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(ck.torch, "save", dies_halfway)
    with pytest.raises(OSError):
        _save_latest(path, model, optimizer, batches, 2, tokenizer_file)
    assert path.read_bytes() == before and ck.load(path)["step"] == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == ["latest.pt", "tok.json"]                # no temporary file left behind


class Payload:
    def __reduce__(self):
        return (print, ("this would run on load",))


def test_damaged_foreign_or_unsafe_files_are_refused(tmp_path):
    (tmp_path / "unsafe.pt").write_bytes(pickle.dumps({"format": ck.FORMAT, "x": Payload()}, protocol=2))
    with pytest.raises(ck.CheckpointError, match="cannot be read safely"):
        ck.load(tmp_path / "unsafe.pt")                                           # weights_only refuses to call anything
    torch.save({"state_dict": {}, "model_config": {}}, tmp_path / "old.pt")
    with pytest.raises(ck.CheckpointError, match="is not a quantmind-checkpoint/1"):
        ck.load(tmp_path / "old.pt")                                              # a Phase 2 file: no format, no identity
    good = tmp_path / "good.pt"
    torch.save({"format": ck.FORMAT}, good)
    (tmp_path / "cut.pt").write_bytes(good.read_bytes()[: len(good.read_bytes()) // 2])
    with pytest.raises(ck.CheckpointError):
        ck.load(tmp_path / "cut.pt")
    with pytest.raises(ck.CheckpointError, match="no checkpoint"):
        ck.load(tmp_path / "missing.pt")


def test_the_wrong_tokenizer_and_a_missing_optimizer_are_refused(tmp_path, tokenizer_file):
    model, optimizer, batches = fresh(0)
    _save_latest(tmp_path / "latest.pt", model, optimizer, batches, 3, tokenizer_file)
    other = tmp_path / "other.json"
    CharTokenizer.train("abcdefghik").save(other)                                 # same size, one character different
    with pytest.raises(ck.CheckpointError, match="tokenizer mismatch"):
        ck.check_tokenizer(ck.load(tmp_path / "latest.pt"), other)
    ck.save(tmp_path / "best.pt", model=model, model_config=asdict(CFG), step=3, metrics={},
            tokenizer=ck.tokenizer_identity(tokenizer_file, 11), dataset={})
    with pytest.raises(ck.CheckpointError, match="no optimizer state"):
        ck.restore(ck.load(tmp_path / "best.pt"), *fresh(1)[:2])
    state = ck.load(tmp_path / "latest.pt")["rng"]
    with pytest.raises(ck.CheckpointError, match="generator 'batches'"):
        ck.restore_rng({**state, "generators": {}}, {"batches": batches})          # a generator the file knows nothing about


def test_dataset_identity_reads_the_receipt(tmp_path):
    assert ck.dataset_identity(tmp_path) == {"path": str(tmp_path), "version": None, "receipt_sha256": None}
    (tmp_path / "RECEIPT.json").write_text('{"version": "v1"}')
    found = ck.dataset_identity(tmp_path)
    assert found["version"] == "v1" and found["receipt_sha256"] == ck.file_sha256(tmp_path / "RECEIPT.json")
