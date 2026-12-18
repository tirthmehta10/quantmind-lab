"""
Tests for the count n-gram baseline, the paired bootstrap and the
"choose on dev, report on val" protocol.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_baselines.py
"""

from __future__ import annotations

import json
import math

import pytest
import torch

from research.llm_lab.data.dataset import bigram_entropy, prepare, train_val_split
from research.llm_lab.eval.baseline_study import (
    count_ngram_study,
    dev_chosen,
    dev_selected_run,
    pick_step,
    run_study,
    selection_split,
    sentence_groups,
    strip,
)
from research.llm_lab.eval.lm_eval import full_split_loss, paired_bootstrap, per_token_losses
from research.llm_lab.models.bigram import BigramLanguageModel
from research.llm_lab.models.ngram import CountNGram
from research.llm_lab.training.train_gpt import TrainConfig


@pytest.fixture(scope="module")
def splits():
    tokenizer, data = prepare()
    train_data, val_data = train_val_split(data, 0.9)
    return tokenizer.vocab_size, train_data, val_data


# --------------------------------------------------------------------------- #
#  Count n-gram model
# --------------------------------------------------------------------------- #
def test_ngram_matches_a_hand_computed_example():
    # Vocabulary {0, 1, 2}, text 0 1 0 1 0 2, alpha = 1.
    model = CountNGram(order=2, vocab_size=3, alpha=1.0).fit([0, 1, 0, 1, 0, 2])
    # Unigram: counts 3, 2, 1 out of 6, plus one imaginary observation spread uniformly (1/3 each).
    #   p1 = (count + 1/3) / (6 + 1) = 10/21, 7/21, 4/21
    assert torch.allclose(model.next_probs([]), torch.tensor([10 / 21, 7 / 21, 4 / 21], dtype=torch.float64))
    # After 0 came 1, 1, 2. One imaginary observation spread like the unigram:
    #   p2(. | 0) = (count + p1) / (3 + 1) = (0 + 10/21)/4, (2 + 7/21)/4, (1 + 4/21)/4
    expected = torch.tensor([10 / 84, 49 / 84, 25 / 84], dtype=torch.float64)
    assert torch.allclose(model.next_probs([0]), expected)
    assert torch.allclose(model.next_probs([2, 1, 0]), expected)         # only the last order-1 ids matter
    # 2 was never followed by anything: fall back to the unigram exactly.
    assert torch.equal(model.next_probs([2]), model.next_probs([]))


@pytest.mark.parametrize("order", [1, 2, 4, 6])
def test_ngram_probabilities_always_sum_to_one(order, splits):
    V, train_data, _ = splits
    model = CountNGram(order, V, alpha=0.5).fit(train_data)
    seen = train_data[100:110].tolist()
    unseen = [0] * 10                                                    # <unk> never occurs in the corpus
    for context in (seen, unseen, seen[:1], []):
        p = model.next_probs(context)
        assert p.shape == (V,) and torch.all(p > 0)                      # nothing gets probability 0
        assert p.sum().item() == pytest.approx(1.0, abs=1e-12)


def test_unsmoothed_bigram_reaches_the_phase1_entropy_floor(splits):
    V, train_data, _ = splits
    model = CountNGram(2, V, alpha=1e-9).fit(train_data)                 # alpha -> 0: the maximum-likelihood bigram
    floor = bigram_entropy(train_data.tolist())                          # 2.256, the Phase 1 reference
    assert full_split_loss(model, train_data, 64)["loss"] == pytest.approx(floor, abs=1e-5)
    assert full_split_loss(model, train_data, 7)["loss"] == pytest.approx(floor, abs=1e-5)   # chunking is irrelevant to a bigram


def test_a_longer_order_falls_back_when_the_context_is_short_or_unseen(splits):
    V, train_data, _ = splits
    bigram = CountNGram(2, V, alpha=2.0).fit(train_data)
    fivegram = CountNGram(5, V, alpha=2.0).fit(train_data)
    token = int(train_data[50])
    # One token of context is all a bigram can use, so the 5-gram can do no better.
    assert torch.equal(fivegram.next_probs([token]), bigram.next_probs([token]))
    # An unseen long context (<unk> in front) falls back to the seen shorter one.
    assert torch.equal(fivegram.next_probs([0, token]), bigram.next_probs([token]))
    # With a full, seen context the 5-gram is sharper than the bigram.
    context = train_data[46:50].tolist()
    assert fivegram.next_probs(context).max() > bigram.next_probs(context).max()


def test_ngram_is_causal_and_normalised_when_called_like_the_gpt(splits):
    V, train_data, _ = splits
    model = CountNGram(4, V, alpha=1.0).fit(train_data)
    a = train_data[200:216].unsqueeze(0)                                 # (1, 16)
    b = a.clone()
    b[0, 9:] = (b[0, 9:] + 1) % V                                        # change the tokens after position 8
    log_a, loss = model(a, a)
    log_b, _ = model(b)
    assert log_a.shape == (1, 16, V) and loss.shape == ()
    assert torch.equal(log_a[0, :9], log_b[0, :9])                       # earlier predictions do not move
    assert torch.allclose(log_a.exp().sum(-1), torch.ones(1, 16), atol=1e-5)   # each row is a distribution
    # full_split_loss therefore reads exactly -log p(target): compare with a direct computation.
    direct = -sum(math.log(model.next_probs(a[0, : t + 1].tolist())[a[0, t + 1]]) for t in range(15)) / 15
    assert full_split_loss(model, a[0], 16)["loss"] == pytest.approx(direct, abs=1e-5)


def test_ngram_generation_only_produces_seen_pairs_when_barely_smoothed(splits):
    V, train_data, _ = splits
    model = CountNGram(2, V, alpha=1e-9).fit(train_data)
    out = model.generate(train_data[:1].unsqueeze(0), 200, temperature=1.0, generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, 201)
    seen_pairs = set(zip(train_data[:-1].tolist(), train_data[1:].tolist()))
    assert set(zip(out[0, :-1].tolist(), out[0, 1:].tolist())) <= seen_pairs
    assert model.num_parameters() == len(seen_pairs) + len(set(train_data.tolist()))   # bigram + unigram counts
    with pytest.raises(ValueError):
        CountNGram(2, V, alpha=0.0)


def test_with_alpha_shares_counts_but_not_predictions(splits):
    V, train_data, _ = splits
    light = CountNGram(3, V, alpha=0.5).fit(train_data)
    heavy = light.with_alpha(64.0)
    context = train_data[10:12].tolist()
    assert heavy.counts is light.counts
    assert heavy.next_probs(context).max() < light.next_probs(context).max()   # more smoothing, flatter prediction


# --------------------------------------------------------------------------- #
#  Paired bootstrap
# --------------------------------------------------------------------------- #
def test_bootstrap_of_identical_losses_is_exactly_zero():
    a = torch.rand(100)
    result = paired_bootstrap(a, a.clone(), n_boot=200)
    assert result["mean_diff"] == 0.0 and result["ci_low"] == 0.0 and result["ci_high"] == 0.0


def test_bootstrap_separates_a_real_gap_from_noise():
    gen = torch.Generator().manual_seed(0)
    shared = torch.rand(400, generator=gen) * 3              # both models find the same positions hard
    noise = torch.randn(400, generator=gen) * 0.3
    better = paired_bootstrap(shared - 0.2 + noise, shared, n_boot=2000)
    assert better["mean_diff"] == pytest.approx(-0.2, abs=0.05)
    assert better["ci_high"] < 0 and better["share_a_better"] == 1.0     # the interval excludes 0
    same = paired_bootstrap(shared + noise, shared, n_boot=2000)
    assert same["ci_low"] < 0 < same["ci_high"]                           # no real gap: the interval straddles 0
    assert paired_bootstrap(shared + noise, shared, n_boot=2000) == same  # seeded: the same answer every time
    with pytest.raises(ValueError):
        paired_bootstrap(torch.zeros(3), torch.zeros(4))


def test_resampling_whole_groups_widens_the_interval_when_errors_cluster():
    # Four "sentences" of 50 characters. A is better on two of them and worse on the
    # other two, by the same amount on every character of a sentence.
    groups = torch.arange(4).repeat_interleave(50)
    diff = torch.tensor([1.0, 1.0, -1.0, -1.0]).repeat_interleave(50)
    a, b = diff, torch.zeros(200)
    by_character = paired_bootstrap(a, b, n_boot=2000)
    by_sentence = paired_bootstrap(a, b, groups, n_boot=2000)
    assert by_character["resampled_units"] == 200 and by_sentence["resampled_units"] == 4
    # Treating 200 characters as independent looks precise; there are really only 4 observations.
    assert by_character["ci_high"] - by_character["ci_low"] < 0.4
    assert by_sentence["ci_high"] - by_sentence["ci_low"] > 1.5


# --------------------------------------------------------------------------- #
#  The selection protocol
# --------------------------------------------------------------------------- #
def test_selection_split_cuts_train_and_nothing_else(splits):
    _, train_data, _ = splits
    fit, dev = selection_split(train_data, 0.1)
    assert torch.equal(torch.cat([fit, dev]), train_data)
    assert len(dev) == len(train_data) - int(len(train_data) * 0.9)
    with pytest.raises(ValueError):
        selection_split(train_data, 1.0)


def test_sentence_groups_follow_the_newlines():
    assert sentence_groups("ab\ncd\n").tolist() == [0, 0, 1, 1, 1]       # targets: b, \n, c, d, \n
    assert len(sentence_groups("x" * 10)) == 9


def test_pick_step_chooses_on_dev_and_reports_val_there():
    dev_curve = {0: 3.0, 10: 2.0, 20: 2.5, 30: 2.0}
    val_curve = {0: 3.1, 10: 2.4, 20: 2.2, 30: 2.3}
    picked = pick_step(dev_curve, val_curve)
    assert picked["selected_step"] == 10                     # lowest dev loss, earliest on a tie
    assert picked["val_at_selected"] == 2.4                  # the honest number
    assert picked["val_min"] == 2.2 and picked["val_min_step"] == 20     # what picking on val would report
    assert picked["optimism"] == pytest.approx(0.2)


def test_count_study_chooses_alpha_on_dev_and_recounts_on_all_of_train(splits):
    V, train_data, val_data = splits
    alphas = [0.5, 4, 32]
    rows = count_ngram_study(train_data, val_data, V, 64, orders=[2, 3], alphas=alphas)
    fit, dev = selection_split(train_data, 0.1)
    for row in rows:
        # alpha is the dev minimum, recomputed here from scratch
        dev_loss = {a: full_split_loss(CountNGram(row["order"], V, a).fit(fit), dev, 64)["loss"] for a in alphas}
        assert row["alpha"] == min(dev_loss, key=dev_loss.get)
        assert row["dev_loss"] == pytest.approx(dev_loss[row["alpha"]], abs=1e-9)
        # the reported model was counted on all of train, with that alpha
        assert row["model"].alpha == row["alpha"]
        assert row["model"].counts[1][()].sum().item() == len(train_data)
        assert row["val_loss"] == pytest.approx(full_split_loss(row["model"], val_data, 64)["loss"], abs=1e-5)
        assert row["val_tokens"].shape == (len(val_data) - 1,)
    assert dev_chosen(rows)["order"] == min(rows, key=lambda r: r["dev_loss"])["order"]
    # Val takes no part in any choice: scramble it and every choice stays the same.
    scrambled = count_ngram_study(train_data, val_data.flip(0), V, 64, orders=[2, 3], alphas=alphas)
    assert [r["alpha"] for r in scrambled] == [r["alpha"] for r in rows]
    assert dev_chosen(scrambled)["order"] == dev_chosen(rows)["order"]
    assert scrambled[0]["val_loss"] != rows[0]["val_loss"]


def _bigram_run(V, train_data, val_data, steps=120):
    cfg = TrainConfig(seed=3, steps=steps, eval_interval=20, learning_rate=3e-2, min_lr=3e-2, warmup_steps=0,
                      weight_decay=0.0, grad_clip=0.0, device="cpu", sample_tokens=0)

    def build():
        torch.manual_seed(cfg.seed)
        model = BigramLanguageModel(V, 16)
        return model, torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)

    return dev_selected_run(build, cfg, 32, 64, torch.device("cpu"), train_data, val_data, dev_fraction=0.1)


def test_dev_selected_run_reports_val_at_the_dev_chosen_step(splits):
    V, train_data, val_data = splits
    run = _bigram_run(V, train_data, val_data)
    steps = [0, 20, 40, 60, 80, 100, 120]
    assert list(run["dev_curve"]) == steps and list(run["val_curve"]) == steps
    assert run["selected_step"] == min(run["dev_curve"], key=run["dev_curve"].get)
    assert run["val_at_selected"] == run["val_curve"][run["selected_step"]]
    assert run["val_min"] == min(run["val_curve"].values())
    assert run["optimism"] >= 0
    assert run["val_tokens"].shape == (len(val_data) - 1,)
    assert run["val_tokens"].mean().item() == pytest.approx(run["val_at_selected"], abs=1e-5)
    assert run["dev_curve"][0] == pytest.approx(math.log(V), abs=0.5)    # untrained: near uniform
    assert run["train_at_selected"] < run["dev_curve"][0]


def test_the_chosen_step_does_not_depend_on_the_validation_text(splits):
    V, train_data, val_data = splits
    run = _bigram_run(V, train_data, val_data)
    other = _bigram_run(V, train_data, val_data.flip(0))                 # a different "validation set"
    assert other["dev_curve"] == run["dev_curve"]
    assert other["selected_step"] == run["selected_step"]
    assert other["val_curve"] != run["val_curve"]


def test_study_runs_end_to_end_and_its_result_is_json(tmp_path):
    study = {
        "seeds": [0, 1],
        "dev_fraction": 0.1,
        "eval_block_size": 64,
        "count_ngram": {"orders": [2, 3], "alphas": [1, 8]},
        "neural": [
            {"name": "neural bigram", "kind": "bigram", "config": "char_bigram.json", "eval_interval": 50, "stop_step": 100},
            {"name": "nano GPT small", "kind": "gpt", "config": "nano_gpt_small.json", "eval_interval": 10, "stop_step": 20},
        ],
        "bootstrap": {"n_boot": 200, "seed": 0},
    }
    result = run_study(study, device_override="cpu", say=lambda *a, **k: None)
    assert [row["name"] for row in result["count_models"]] == ["count 2-gram", "count 3-gram"]
    assert result["sizes"] == {"fit": 2872, "dev": 320, "train": 3192, "val": 355}
    for row in result["neural_models"]:
        assert len(row["runs"]) == 2 and row["val_tokens"].shape == (354,)
        assert row["val_at_selected_mean"] >= row["val_min_mean"]        # choosing on val can only look better
        assert row["val_at_selected_sd"] > 0                             # two seeds really are two different runs
    pairs = {(c["a"], c["b"]) for c in result["comparisons"]}
    assert ("nano GPT small", "neural bigram") in pairs and ("neural bigram", "count 2-gram") in pairs
    for c in result["comparisons"]:
        assert c["ci_by_character"][0] <= c["mean_diff"] <= c["ci_by_character"][1]
        assert c["sentences"] == 6
    saved = json.loads(json.dumps(strip(result)))                        # no tensors or models left inside
    assert saved["neural_models"][0]["runs"][0]["dev_curve"]["0"] > 3.0


def test_study_refuses_a_gpt_that_cannot_read_a_whole_evaluation_chunk():
    study = {
        "seeds": [0],
        "dev_fraction": 0.1,
        "eval_block_size": 128,                              # longer than the model's 64-token context
        "count_ngram": {"orders": [2], "alphas": [1]},
        "neural": [{"name": "nano GPT small", "kind": "gpt", "config": "nano_gpt_small.json",
                    "eval_interval": 10, "stop_step": 10}],
        "bootstrap": {"n_boot": 100, "seed": 0},
    }
    with pytest.raises(ValueError, match="evaluation chunk"):
        run_study(study, device_override="cpu", say=lambda *a, **k: None)
