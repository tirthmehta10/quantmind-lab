"""
Tests added by the Phase 2 review.

The review broke the lab code on purpose, one small change at a time (154
changes: a dropped mask, a wrong seed, the wrong split, a flipped sign ...) and
ran the test suite after each one. 42 real changes went unnoticed. Each test
below fails for at least one of them, and all of them pass on the correct code.

Run from the repository root:  .venv-research/bin/python -m pytest
"""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.llm_lab.data.dataset import load_corpus, prepare, train_val_split
from research.llm_lab.eval.baseline_study import (
    compare,
    dev_selected_run,
    mean_sd,
    neural_setup,
    run_study,
    selection_split,
    sentence_groups,
)
from research.llm_lab.eval.compare_models import greedy_line
from research.llm_lab.eval.lm_eval import completion_accuracy, full_split_loss, paired_bootstrap
from research.llm_lab.models.bigram import BigramLanguageModel
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.models.ngram import CountNGram
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
from research.llm_lab.training import train_gpt
from research.llm_lab.training.train_gpt import TrainConfig, load_checkpoint, make_optimizer, run_training, train

CPU = torch.device("cpu")


def tiny_cfg(**kw) -> GPTConfig:
    base = dict(vocab_size=65, block_size=16, n_embd=32, n_head=4, n_layer=2, ff_dim=64, dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)


@pytest.fixture(scope="module")
def splits():
    tokenizer, data = prepare()
    train_data, val_data = train_val_split(data, 0.9)
    return tokenizer.vocab_size, train_data, val_data


# --------------------------------------------------------------------------- dropout sites and eval mode
def _dropout_log(model) -> list[tuple[str, bool]]:
    """(layer name, was it in training mode) for every Dropout layer that runs from now on."""
    seen: list[tuple[str, bool]] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Dropout):
            module.register_forward_hook(lambda m, i, o, name=name: seen.append((name, m.training)))
    return seen


def test_dropout_runs_at_the_four_documented_places():
    model = QuantMindNanoGPT(tiny_cfg(n_layer=1, n_head=2, dropout=0.1))
    seen = _dropout_log(model)
    model(torch.randint(0, 65, (1, 8)))
    assert {name for name, _ in seen} == {
        "drop",                                   # embeddings
        "blocks.0.attn.heads.0.dropout",          # attention weights, head 0
        "blocks.0.attn.heads.1.dropout",          # attention weights, head 1
        "blocks.0.attn.dropout",                  # attention output, before the residual
        "blocks.0.ffwd.net.3",                    # feed-forward output, before the residual
    }


def test_generate_and_completion_accuracy_run_the_model_in_eval_mode():
    model = QuantMindNanoGPT(tiny_cfg(dropout=0.5))
    tok, _ = prepare()
    seen = _dropout_log(model)
    model.train()
    model.generate(torch.zeros((1, 4), dtype=torch.long), 3, generator=torch.Generator().manual_seed(0))
    assert seen and not any(training for _, training in seen)
    seen.clear()
    completion_accuracy(model, tok, "The market closed", prompt_chars=5)
    assert seen and not any(training for _, training in seen)
    assert model.training


def test_load_checkpoint_returns_a_model_in_eval_mode(tmp_path):
    cfg = tiny_cfg(dropout=0.5)
    torch.save({"state_dict": QuantMindNanoGPT(cfg).state_dict(), "model_config": asdict(cfg)}, tmp_path / "c.pt")
    assert not load_checkpoint(tmp_path / "c.pt").training


# --------------------------------------------------------------------------- model
def test_position_p_reads_row_p_of_the_position_table():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg()).eval()
    idx = torch.randint(0, 65, (1, 8))
    before = model(idx)[0]
    with torch.no_grad():
        model.position_embedding.weight[3, :8] += 1.0       # not the whole row: LayerNorm removes a shift common to all features
    moved = ((model(idx)[0] - before).abs().amax(dim=-1)[0] > 1e-6).tolist()
    assert moved == [False, False, False, True, True, True, True, True]    # position 3 and everything that can see it


def test_generate_samples_instead_of_always_taking_the_top_token():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg())
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), 200, temperature=1e6, generator=torch.Generator().manual_seed(0))
    assert len(set(out[0, 1:].tolist())) > 40        # a flat distribution visits most of the 65 tokens


def test_every_bias_starts_at_zero():
    model = QuantMindNanoGPT(tiny_cfg())
    assert all(bool(torch.all(p == 0)) for name, p in model.named_parameters() if name.endswith(".bias"))


# --------------------------------------------------------------------------- training loop
def test_grad_norm_column_is_the_mean_since_the_previous_row(monkeypatch):
    norms: list[float] = []
    real = train_gpt.training_step

    def spy(*args, **kw):
        out = real(*args, **kw)
        norms.append(out[1])
        return out

    monkeypatch.setattr(train_gpt, "training_step", spy)
    torch.manual_seed(0)
    cfg = TrainConfig(steps=30, eval_interval=10, warmup_steps=5, device="cpu", sample_tokens=0)
    _, data = prepare()
    model = QuantMindNanoGPT(tiny_cfg())
    run = run_training(model, make_optimizer(model, cfg), data, cfg, 16, CPU, lambda step: {"val_loss": 0.0})
    assert len(norms) == 30
    for i, row in enumerate(run["history"][1:]):
        assert row["grad_norm"] == pytest.approx(sum(norms[10 * i : 10 * i + 10]) / 10, rel=1e-12)


def test_a_tie_keeps_the_earlier_checkpoint():
    model = QuantMindNanoGPT(tiny_cfg())
    cfg = TrainConfig(steps=20, eval_interval=10, warmup_steps=0, device="cpu", sample_tokens=0)
    _, data = prepare()
    run = run_training(model, make_optimizer(model, cfg), data, cfg, 16, CPU, lambda step: {"val_loss": 1.0})
    assert run["best"]["step"] == 0


def test_checkpoint_metadata_and_optimizer_settings(tmp_path):
    cfg = TrainConfig(steps=20, eval_interval=10, warmup_steps=2, device="cpu", run_name="meta", sample_tokens=0)
    result = train(tiny_cfg(), cfg, verbose=False, save=True, artifacts_dir=tmp_path)
    best = torch.load(tmp_path / "checkpoints" / "meta" / "best.pt", weights_only=False)
    last = torch.load(tmp_path / "checkpoints" / "meta" / "last.pt", weights_only=False)
    assert best["step"] == result["best"]["step"] and best["val_loss"] == result["best"]["val_loss"]
    assert last["step"] == 20 and last["val_loss"] == result["final"]["val_loss"]
    assert make_optimizer(QuantMindNanoGPT(tiny_cfg()), cfg).defaults["betas"] == (0.9, 0.99)


# --------------------------------------------------------------------------- evaluation helpers
class _ShortMemory(torch.nn.Module):
    """Predicts table[last token] and, like the GPT, refuses more than block_size tokens."""

    def __init__(self, table: list[int], block_size: int) -> None:
        super().__init__()
        self.table = torch.tensor(table)
        self.cfg = SimpleNamespace(block_size=block_size)

    def forward(self, idx, targets=None):
        assert idx.shape[1] <= self.cfg.block_size
        return F.one_hot(self.table[idx], len(self.table)).float(), None


def test_long_sequences_are_cropped_to_the_newest_block():
    tok = CharTokenizer.train("abc\n")                       # ids: "\n"=1, a=2, b=3, c=4
    model = _ShortMemory([0, 1, 3, 4, 1], block_size=2)      # a -> b, b -> c, c -> newline
    assert completion_accuracy(model, tok, "abc\n", prompt_chars=1) == 1.0
    assert greedy_line(model, tok, "a", block_size=2) == "abc"


def test_bootstrap_interval_is_the_central_95_percent():
    d = torch.randn(400, generator=torch.Generator().manual_seed(0))
    result = paired_bootstrap(d, torch.zeros(400), n_boot=10_000)
    se = d.std().item() / 400 ** 0.5
    assert result["ci_high"] - result["mean_diff"] == pytest.approx(1.96 * se, rel=0.08)
    assert result["mean_diff"] - result["ci_low"] == pytest.approx(1.96 * se, rel=0.08)


def test_group_bootstrap_divides_each_resample_by_its_own_size():
    # Sentence A: 1 character, difference +4. Sentence B: 3 characters, -2 each.
    d = torch.tensor([4.0, -2.0, -2.0, -2.0])
    result = paired_bootstrap(d, torch.zeros(4), torch.tensor([0, 1, 1, 1]), n_boot=4000)
    # Four equally likely resamples: AA -> 8/2 = 4;  AB, BA -> (4 - 6)/4 = -0.5;  BB -> -12/6 = -2.
    assert result["ci_low"] == -2.0 and result["ci_high"] == 4.0
    assert result["share_a_better"] == pytest.approx(0.75, abs=0.03)


# --------------------------------------------------------------------------- count n-gram
def test_ngram_generation_uses_temperature_and_the_generator(splits):
    V, train_data, _ = splits
    model = CountNGram(2, V, alpha=1.0).fit(train_data)
    token = int(train_data[3])                                           # the space after "The": many possible next characters
    rows = torch.full((4000, 1), token)
    p = model.next_probs([token])
    expected = p ** 2 / (p ** 2).sum()                                   # temperature 0.5 squares the probabilities
    out = model.generate(rows, 1, temperature=0.5, generator=torch.Generator().manual_seed(0))
    freq = torch.bincount(out[:, 1], minlength=V).double() / 4000
    assert 0.5 * (freq - expected).abs().sum().item() < 0.05             # total variation distance
    assert 0.5 * (p - expected).abs().sum().item() > 0.2                 # and that is far from temperature 1
    again = model.generate(rows, 1, temperature=0.5, generator=torch.Generator().manual_seed(0))
    assert torch.equal(out, again)


def test_refitting_forgets_cached_predictions():
    model = CountNGram(2, 3, alpha=1.0).fit([0, 1, 0, 1])
    before = model.next_probs([0]).clone()
    model.fit([0, 2, 0, 2])
    assert not torch.equal(model.next_probs([0]), before)


# --------------------------------------------------------------------------- the protocol
def _bigram_setup(V, steps=120):
    cfg = TrainConfig(seed=3, steps=steps, eval_interval=20, learning_rate=3e-2, min_lr=3e-2, warmup_steps=0,
                      weight_decay=0.0, grad_clip=0.0, device="cpu", sample_tokens=0)

    def build():
        torch.manual_seed(cfg.seed)
        model = BigramLanguageModel(V, 16)
        return model, torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    return cfg, build


def test_stage1_trains_on_fit_only_and_stage2_restarts_on_all_of_train(splits):
    V, train_data, val_data = splits
    cfg, build = _bigram_setup(V)
    run = dev_selected_run(build, cfg, 32, 64, CPU, train_data, val_data, dev_fraction=0.1, stop_step=80)
    fit, dev = selection_split(train_data, 0.1)

    model, optimizer = build()                               # stage 1 by hand: fit only, dev scored
    by_hand = run_training(model, optimizer, fit, cfg, 32, CPU,
                           lambda step: {"dev_loss": full_split_loss(model, dev, 64)["loss"]}, select_on="dev_loss", stop_step=80)
    assert run["dev_curve"] == {row["step"]: row["dev_loss"] for row in by_hand["history"]}

    model, optimizer = build()                               # stage 2 by hand: fresh weights, all of train
    by_hand = run_training(model, optimizer, train_data, cfg, 32, CPU,
                           lambda step: {"val_loss": full_split_loss(model, val_data, 64)["loss"]}, stop_step=80)
    assert run["val_curve"] == {row["step"]: row["val_loss"] for row in by_hand["history"]}


@pytest.mark.parametrize("spec", [
    {"name": "neural bigram", "kind": "bigram", "config": "char_bigram.json", "eval_interval": 25},
    {"name": "nano GPT tiny", "kind": "gpt", "config": "nano_gpt_tiny.json", "eval_interval": 25},
])
def test_neural_setup_gives_both_stages_one_start_and_each_seed_its_own(spec):
    build, cfg, _, _ = neural_setup(spec, 7, "cpu")
    first, _ = build()
    second, _ = build()
    assert all(torch.equal(p, q) for p, q in zip(first.parameters(), second.parameters()))
    assert cfg.seed == 7 and cfg.eval_interval == 25
    other, _ = neural_setup(spec, 8, "cpu")[0]()
    assert not all(torch.equal(p, q) for p, q in zip(first.parameters(), other.parameters()))
    if spec["kind"] == "bigram":                             # trained as in Phase 1: constant rate, no clipping
        assert cfg.grad_clip == 0 and cfg.warmup_steps == 0 and cfg.min_lr == cfg.learning_rate


def test_study_averages_seeds_and_reports_a_minus_b():
    study = {
        "seeds": [5, 6, 7],
        "dev_fraction": 0.1,
        "eval_block_size": 64,
        "count_ngram": {"orders": [2], "alphas": [1, 8]},
        "neural": [
            {"name": "neural bigram", "kind": "bigram", "config": "char_bigram.json", "eval_interval": 50, "stop_step": 100},
            {"name": "nano GPT tiny", "kind": "gpt", "config": "nano_gpt_tiny.json", "eval_interval": 25, "stop_step": 50},
        ],
        "bootstrap": {"n_boot": 200, "seed": 0},
    }
    result = run_study(study, seeds=[0, 1], device_override="cpu", say=lambda *a, **k: None)
    assert result["seeds"] == [0, 1]
    rows = {row["name"]: row for row in result["count_models"] + result["neural_models"]}
    for row in result["neural_models"]:
        assert [run["seed"] for run in row["runs"]] == [0, 1]
        assert row["val_tokens"].mean().item() == pytest.approx(row["val_at_selected_mean"], abs=1e-5)   # the mean over seeds
    for c in result["comparisons"]:                          # "A - B": negative when A is better
        assert c["mean_diff"] == pytest.approx(rows[c["a"]]["val_tokens"].mean().item() - rows[c["b"]]["val_tokens"].mean().item(), abs=1e-6)
    text = load_corpus()
    _, data = prepare()
    train_data, _ = train_val_split(data, 0.9)
    c = result["comparisons"][0]                             # sentences are those of the validation text
    again = compare(rows[c["a"]], rows[c["b"]], sentence_groups(text[len(train_data):]), study["bootstrap"])
    assert again["ci_by_sentence"] == c["ci_by_sentence"]
    assert mean_sd([1.0, 3.0]) == (2.0, pytest.approx(2 ** 0.5))          # sample standard deviation


def test_ngram_near_zero_temperature_is_greedy(splits):
    # p ** (1 / temperature) underflows to all zeros here; softmax(log p / temperature) does not.
    V, train_data, _ = splits
    model = CountNGram(3, V, alpha=1.0).fit(train_data)
    prompt = train_data[:5].unsqueeze(0)                                  # (1, 5)
    out = model.generate(prompt, 20, temperature=1e-6, generator=torch.Generator().manual_seed(0))
    ids = prompt[0].tolist()
    for _ in range(20):
        ids.append(int(model.next_probs(ids).argmax()))
    assert out[0].tolist() == ids
