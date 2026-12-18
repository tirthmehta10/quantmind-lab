"""
Unit tests for the character tokenizer, the bigram model and training.

Run from the repository root:
    .venv-research/bin/python -m pytest
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from research.llm_lab.data.dataset import bigram_entropy, get_batch, prepare, train_val_split
from research.llm_lab.models.bigram import BigramLanguageModel
from research.llm_lab.tokenizer.char_tokenizer import UNK_ID, CharTokenizer
from research.llm_lab.training.train_char_lm import TrainConfig, train

REPO = Path(__file__).resolve().parents[3]


# --------------------------------------------------------------------------- #
#  Tokenizer
# --------------------------------------------------------------------------- #
def test_tokenizer_roundtrip():
    tok = CharTokenizer.train("AAPL rose 2.5%")
    text = "PAL 5%"
    assert tok.decode(tok.encode(text)) == text


def test_vocabulary_is_sorted_and_deterministic():
    a = CharTokenizer.train("zebra apple")
    b = CharTokenizer.train("apple zebra")
    assert a.chars == b.chars == sorted(set("zebra apple"))
    assert a.vocab_size == len(set("zebra apple")) + 1  # + <unk>


def test_unknown_characters_map_to_unk():
    tok = CharTokenizer.train("abc")
    assert tok.encode("a📈c") == [tok.stoi["a"], UNK_ID, tok.stoi["c"]]
    assert tok.decode([UNK_ID]) == "?"


def test_tokenizer_save_load(tmp_path):
    tok = CharTokenizer.train("S&P 500 +0.8%")
    tok.save(tmp_path / "tok.json")
    again = CharTokenizer.load(tmp_path / "tok.json")
    assert again.chars == tok.chars
    assert again.encode("S&P") == tok.encode("S&P")


def test_tokenizer_rejects_bad_input():
    with pytest.raises(ValueError):
        CharTokenizer.train("")
    with pytest.raises(ValueError):
        CharTokenizer(["a", "a"])


# --------------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------------- #
def test_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(100)
    x, y = get_batch(data, batch_size=4, block_size=8, generator=torch.Generator().manual_seed(0))
    assert x.shape == y.shape == (4, 8)
    assert torch.equal(y, x + 1)  # with data = 0..99, "next token" is just +1


def test_split_is_by_position():
    data = torch.arange(10)
    train, val = train_val_split(data, 0.8)
    assert train.tolist() == list(range(8)) and val.tolist() == [8, 9]


def test_bigram_entropy_of_a_deterministic_sequence_is_zero():
    # 0 -> 1 -> 2 -> 0 -> ... : the next token is always certain.
    assert bigram_entropy([0, 1, 2] * 20) == pytest.approx(0.0, abs=1e-12)


def test_corpus_loads():
    tok, data = prepare()
    assert len(data) > 3000 and 30 < tok.vocab_size < 120


# --------------------------------------------------------------------------- #
#  Model
# --------------------------------------------------------------------------- #
def test_forward_shapes_and_parameter_count():
    V, D, B, T = 20, 8, 3, 5
    model = BigramLanguageModel(V, D)
    idx = torch.randint(0, V, (B, T))
    logits, loss = model(idx, idx)
    assert logits.shape == (B, T, V)
    assert loss.shape == ()
    assert model.num_parameters() == V * D + D * V + V


def test_loss_matches_cross_entropy_by_hand():
    torch.manual_seed(0)
    model = BigramLanguageModel(10, 4)
    idx = torch.randint(0, 10, (2, 6))
    targets = torch.randint(0, 10, (2, 6))
    logits, loss = model(idx, targets)
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)   # log softmax
    manual = -log_probs.gather(-1, targets.unsqueeze(-1)).mean()          # -log p(target)
    assert torch.allclose(loss, manual, atol=1e-6)
    assert torch.allclose(loss, F.cross_entropy(logits.reshape(-1, 10), targets.reshape(-1)))


def test_untrained_loss_is_near_uniform_guess():
    torch.manual_seed(0)
    V = 80
    model = BigramLanguageModel(V, 32)
    idx = torch.randint(0, V, (16, 32))
    _, loss = model(idx, torch.randint(0, V, (16, 32)))
    assert abs(loss.item() - math.log(V)) < 0.6


def test_one_optimizer_step_changes_parameters_and_lowers_loss():
    torch.manual_seed(0)
    model = BigramLanguageModel(5, 4)
    x = torch.tensor([[0, 1, 2, 3]])
    y = torch.tensor([[1, 2, 3, 4]])
    before = model.lm_head.weight.detach().clone()
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    _, loss0 = model(x, y)
    opt.zero_grad()
    loss0.backward()
    grad = model.lm_head.weight.grad.clone()
    opt.step()
    # SGD rule: p_new = p_old - lr * dLoss/dp
    assert torch.allclose(model.lm_head.weight, before - 0.5 * grad)
    _, loss1 = model(x, y)
    assert loss1.item() < loss0.item()


def test_generate_appends_tokens_deterministically():
    model = BigramLanguageModel(12, 4)
    start = torch.zeros((2, 3), dtype=torch.long)
    a = model.generate(start, 7, generator=torch.Generator().manual_seed(1))
    b = model.generate(start, 7, generator=torch.Generator().manual_seed(1))
    assert a.shape == (2, 10) and torch.equal(a, b)
    assert torch.equal(a[:, :3], start)


# --------------------------------------------------------------------------- #
#  Training
# --------------------------------------------------------------------------- #
def _small(**overrides) -> TrainConfig:
    cfg = TrainConfig(steps=300, eval_interval=100, eval_batches=10, sample_tokens=20)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_training_learns_and_approaches_the_bigram_floor():
    result = train(_small(), verbose=False, save=False)
    first, last = result["history"][0], result["history"][-1]
    assert first["train"] > last["train"] + 1.0              # it actually learned
    assert last["train"] < result["uniform_loss"] - 1.0      # far better than guessing
    assert last["train"] > result["bigram_floor_train"] - 0.05  # cannot beat the floor (allowing batch noise)


def test_training_is_reproducible():
    a = train(_small(steps=50, eval_interval=50), verbose=False, save=False)
    b = train(_small(steps=50, eval_interval=50), verbose=False, save=False)
    assert a["history"] == b["history"] and a["sample"] == b["sample"]


# --------------------------------------------------------------------------- #
#  Isolation contract: production must never depend on the lab
# --------------------------------------------------------------------------- #
def test_production_code_does_not_import_research():
    lab_import = re.compile(r"^\s*(?:import|from)\s+research\b", re.MULTILINE)
    for path in REPO.glob("*.py"):
        assert not lab_import.search(path.read_text(encoding="utf-8")), path.name


def test_production_requirements_have_no_ml_libraries():
    prod = (REPO / "requirements.txt").read_text().lower()
    for lib in ("torch", "mlx", "transformers", "peft", "trl"):
        assert lib not in prod, lib
