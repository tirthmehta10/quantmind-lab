"""
Tests for attention, the transformer block, QuantMind Nano GPT and its training loop.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_gpt.py
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from research.llm_lab.data.dataset import prepare, train_val_split
from research.llm_lab.eval.compare_models import greedy_line, split_sentences
from research.llm_lab.eval.lm_eval import completion_accuracy, full_split_loss, ngram_overlap, per_token_losses
from research.llm_lab.models.attention import Head, MultiHeadAttention
from research.llm_lab.models.bigram import BigramLanguageModel
from research.llm_lab.models.gpt import Block, FeedForward, GPTConfig, QuantMindNanoGPT, expected_parameter_count
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
from research.llm_lab.training.train_gpt import (
    TrainConfig,
    benchmark,
    load_checkpoint,
    lr_at,
    make_optimizer,
    run_training,
    sample_texts,
    train,
    training_step,
)

LAB = Path(__file__).resolve().parents[1]


def tiny_cfg(**kw) -> GPTConfig:
    base = dict(vocab_size=65, block_size=16, n_embd=32, n_head=4, n_layer=2, ff_dim=64, dropout=0.0)
    base.update(kw)
    return GPTConfig(**base)


# --------------------------------------------------------------------------- #
#  Single head
# --------------------------------------------------------------------------- #
def test_head_shapes_and_weights_sum_to_one():
    torch.manual_seed(0)
    head = Head(n_embd=8, head_size=4, block_size=10)
    out = head(torch.randn(3, 7, 8))
    assert out.shape == (3, 7, 4)
    w = head.last_weights
    assert w.shape == (3, 7, 7)
    assert torch.allclose(w.sum(-1), torch.ones(3, 7))       # every row is a probability distribution


def test_causal_mask_puts_zero_weight_on_the_future():
    torch.manual_seed(0)
    head = Head(8, 4, 10)
    head(torch.randn(2, 6, 8))
    upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
    assert torch.all(head.last_weights[:, upper] == 0)
    assert torch.all(head.last_weights[:, 0, 0] == 1)        # position 0 can only see itself


def test_head_matches_hand_computed_attention():
    torch.manual_seed(0)
    head = Head(n_embd=3, head_size=2, block_size=4)
    x = torch.randn(1, 4, 3)
    q, k, v = x @ head.query.weight.T, x @ head.key.weight.T, x @ head.value.weight.T
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(2)
    scores = scores + torch.triu(torch.full((4, 4), float("-inf")), diagonal=1)
    expected = torch.softmax(scores, -1) @ v
    assert torch.allclose(head(x), expected, atol=1e-6)


def test_one_attention_layer_cannot_see_the_order_of_earlier_tokens():
    """'abc' vs 'bac' with no position information: the last token's output is identical."""
    torch.manual_seed(0)
    head = Head(8, 4, 10)
    x = torch.randn(1, 3, 8)
    swapped = x[:, [1, 0, 2]]
    assert torch.allclose(head(x)[0, -1], head(swapped)[0, -1], atol=1e-6)


@pytest.mark.parametrize("hs", [16, 64, 256])
def test_score_spread_does_not_grow_with_head_size(hs):
    """
    Why scores are divided by sqrt(hs). For unit-variance q and k the dot
    product q·k has variance hs, so without the scale wider heads would have
    wilder scores and softmax would collapse onto one position.

    Head does not expose its scores, but softmax only removes a per-row
    constant, so log w[i, j] - log w[i, 0] = score[i, j] - score[i, 0] exactly.
    """
    torch.manual_seed(0)
    T = 12
    head = Head(n_embd=hs, head_size=hs, block_size=T)
    with torch.no_grad():
        head.query.weight.copy_(torch.eye(hs))               # q = x
        head.key.weight.copy_(torch.eye(hs))                 # k = x
    head(torch.randn(400, T, hs))
    w = head.last_weights[:, -1, :].double()                 # (400, T): the last row sees every position
    diffs = w[:, 1:-1].log() - w[:, :1].log()                # score[j] - score[0], j = 1 .. T-2 (not the self-score)
    assert 1.6 < diffs.var().item() < 2.4                    # two unit-variance scores: 2, whatever hs is


# --------------------------------------------------------------------------- #
#  Multi-head + block
# --------------------------------------------------------------------------- #
def test_multihead_shapes_and_parameter_count():
    mha = MultiHeadAttention(n_embd=32, n_head=4, block_size=16)
    assert mha(torch.randn(2, 9, 32)).shape == (2, 9, 32)
    assert sum(p.numel() for p in mha.parameters()) == 3 * 32 * 32 + 32 * 32 + 32
    with pytest.raises(ValueError):
        MultiHeadAttention(n_embd=30, n_head=4, block_size=16)


def test_feed_forward_is_linear_gelu_linear():
    torch.manual_seed(0)
    ff = FeedForward(8, 32, dropout=0.0)
    x = torch.randn(2, 5, 8)
    first, second = ff.net[0], ff.net[2]
    expected = F.gelu(x @ first.weight.T + first.bias) @ second.weight.T + second.bias
    assert ff(x).shape == (2, 5, 8)
    assert torch.allclose(ff(x), expected, atol=1e-6)
    # With the biases at zero, two stacked Linears alone would give f(2x) = 2 f(x).
    # The GELU between them is what breaks that.
    with torch.no_grad():
        first.bias.zero_()
        second.bias.zero_()
    assert not torch.allclose(ff(2 * x), 2 * ff(x), atol=1e-3)


def test_block_is_pre_norm_with_an_untouched_residual_path():
    torch.manual_seed(0)
    block = Block(tiny_cfg()).eval()
    x = torch.randn(2, 10, 32)
    assert block(x).shape == (2, 10, 32)
    # The formula, rebuilt from the sub-modules: normalise INSIDE each branch, add the result to x.
    mid = x + block.attn(block.ln1(x))
    assert torch.allclose(block(x), mid + block.ffwd(block.ln2(mid)), atol=1e-6)
    # Silence both branches: a pre-norm block is then exactly the identity,
    # because nothing, not even a LayerNorm, sits on the residual path.
    with torch.no_grad():
        for layer in (block.attn.proj, block.ffwd.net[2]):
            layer.weight.zero_()
            layer.bias.zero_()
    assert torch.equal(block(x), x)


def test_no_builtin_attention_or_transformer_classes_are_used():
    # Inspect the code itself (not comments or docstrings) for any use of them.
    import ast

    banned = {"MultiheadAttention", "scaled_dot_product_attention", "Transformer",
              "TransformerEncoderLayer", "TransformerDecoderLayer"}
    for name in ("attention.py", "gpt.py"):
        tree = ast.parse((LAB / "models" / name).read_text())
        used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        used |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        assert not (used & banned), f"{used & banned} in {name}"


# --------------------------------------------------------------------------- #
#  Full model
# --------------------------------------------------------------------------- #
def test_gpt_forward_shapes():
    model = QuantMindNanoGPT(tiny_cfg())
    idx = torch.randint(0, 65, (3, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (3, 16, 65) and loss.shape == ()
    with pytest.raises(ValueError):
        model(torch.randint(0, 65, (1, 17)))                 # longer than block_size


def test_phase2_config_has_exactly_816705_parameters():
    cfg = GPTConfig(vocab_size=65, block_size=64, n_embd=128, n_head=4, n_layer=4, ff_dim=512, dropout=0.1)
    model = QuantMindNanoGPT(cfg)
    assert model.num_parameters() == expected_parameter_count(cfg)["total"] == 816_705


@pytest.mark.parametrize("kw", [{}, {"n_layer": 3, "n_embd": 48, "n_head": 3, "ff_dim": 100, "block_size": 7}])
def test_parameter_formula_holds_for_other_shapes(kw):
    cfg = tiny_cfg(**kw)
    assert QuantMindNanoGPT(cfg).num_parameters() == expected_parameter_count(cfg)["total"]


def test_initial_loss_is_close_to_uniform():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg())
    idx = torch.randint(0, 65, (8, 16))
    _, loss = model(idx, torch.randint(0, 65, (8, 16)))
    assert abs(loss.item() - math.log(65)) < 0.05


@pytest.mark.parametrize("T", [5, 11, 16])                   # shorter than the block (16), and exactly the block
def test_no_future_token_leakage(T):
    """Changing tokens after position t must not change the logits at positions <= t."""
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg()).eval()
    a = torch.randint(0, 65, (1, T))
    b = a.clone()
    t = T // 2
    b[0, t + 1:] = (a[0, t + 1:] + 1 + torch.randint(0, 64, (T - t - 1,))) % 65   # every later token differs
    la, _ = model(a)
    lb, _ = model(b)
    assert torch.allclose(la[0, : t + 1], lb[0, : t + 1], atol=1e-6)
    assert not torch.allclose(la[0, t + 1:], lb[0, t + 1:])  # the future positions DO change


def test_every_parameter_receives_a_gradient():
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = QuantMindNanoGPT(cfg)
    idx = torch.randint(0, 65, (4, cfg.block_size))
    _, loss = model(idx, torch.randint(0, 65, (4, cfg.block_size)))
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, name
        if name != "token_embedding.weight":   # rows of tokens absent from the batch stay zero
            assert p.grad.abs().sum() > 0, name


def test_one_step_lowers_loss_on_a_fixed_batch():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg())
    x = torch.randint(0, 65, (4, 16))
    y = torch.randint(0, 65, (4, 16))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    _, l0 = model(x, y)
    opt.zero_grad(); l0.backward(); opt.step()
    _, l1 = model(x, y)
    assert l1.item() < l0.item()


def test_zero_block_gpt_cannot_use_context_like_a_bigram():
    """With no blocks, the prediction at t depends only on token t and its position: no attention, no context."""
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg(n_layer=0)).eval()
    a = torch.randint(0, 65, (1, 8))
    b = a.clone()
    b[0, :5] = (b[0, :5] + 1) % 65                           # change everything before position 5
    assert torch.allclose(model(a)[0][0, 5:], model(b)[0][0, 5:], atol=1e-6)


def test_generate_turns_dropout_off_and_restores_the_mode():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg(dropout=0.5))
    prompt = torch.zeros((1, 4), dtype=torch.long)
    model.train()
    in_train_mode = model.generate(prompt, 15, generator=torch.Generator().manual_seed(1))
    assert model.training                                    # left as it was found
    model.eval()
    in_eval_mode = model.generate(prompt, 15, generator=torch.Generator().manual_seed(1))
    assert not model.training
    assert torch.equal(in_train_mode, in_eval_mode)          # dropout played no part in either


def test_dropout_is_off_in_eval_mode():
    model = QuantMindNanoGPT(tiny_cfg(dropout=0.5))
    idx = torch.randint(0, 65, (2, 16))
    model.eval()
    assert torch.equal(model(idx)[0], model(idx)[0])
    model.train()
    assert not torch.equal(model(idx)[0], model(idx)[0])


# --------------------------------------------------------------------------- #
#  The training step and the loop
# --------------------------------------------------------------------------- #
def _quick(**kw) -> TrainConfig:
    cfg = TrainConfig(steps=150, eval_interval=50, warmup_steps=10, device="cpu", run_name="test", sample_tokens=0)
    for k, v in kw.items():
        setattr(cfg, k, v)
    return cfg


def test_lr_schedule_warms_up_then_decays():
    cfg = TrainConfig(steps=1000, warmup_steps=100, learning_rate=1e-3, min_lr=1e-4)
    assert lr_at(0, cfg) == pytest.approx(1e-5)
    assert lr_at(99, cfg) == pytest.approx(1e-3)
    assert lr_at(999, cfg) == pytest.approx(1e-4, rel=1e-3)
    assert lr_at(500, cfg) < lr_at(200, cfg)
    constant = TrainConfig(steps=1000, warmup_steps=0, learning_rate=1e-2, min_lr=1e-2)   # how the bigram is trained
    assert {lr_at(s, constant) for s in (0, 1, 500, 999)} == {1e-2}


def test_weight_decay_applies_to_matrices_and_embedding_tables_only():
    model = QuantMindNanoGPT(tiny_cfg())
    decayed, plain = make_optimizer(model, TrainConfig(weight_decay=0.1)).param_groups
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    name_of = {id(p): name for name, p in model.named_parameters()}
    decayed_names = {name_of[id(p)] for p in decayed["params"]}
    plain_names = {name_of[id(p)] for p in plain["params"]}
    assert decayed_names | plain_names == set(name_of.values())          # every parameter is in a group
    assert not decayed_names & plain_names                               # and in only one
    assert all(n.endswith(".weight") and "ln" not in n for n in decayed_names)    # Linear and Embedding weights
    assert all(n.endswith(".bias") or "ln" in n for n in plain_names)             # biases and LayerNorm gains
    assert {"token_embedding.weight", "position_embedding.weight", "lm_head.weight"} <= decayed_names


def _flat(model) -> torch.Tensor:
    return torch.cat([p.detach().flatten().clone() for p in model.parameters()])


def test_training_step_logs_the_pre_clip_norm_and_clips_the_update():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg())
    x, y = torch.randint(0, 65, (4, 16)), torch.randint(0, 65, (4, 16))
    # The true gradient length, computed without training_step.
    model.zero_grad()
    model(x, y)[1].backward()
    true_norm = torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters())).item()
    clip = true_norm / 10

    # Plain SGD with learning rate 1 moves the weights by exactly the gradient it is given.
    before = _flat(model)
    loss, reported, logits = training_step(model, torch.optim.SGD(model.parameters(), lr=0.5), x, y, lr=1.0, grad_clip=clip)
    assert reported == pytest.approx(true_norm, rel=1e-4)                # the length BEFORE clipping
    assert (_flat(model) - before).norm().item() == pytest.approx(clip, rel=1e-3)   # the update WAS clipped, and lr=1.0 was applied
    assert logits.shape == (4, 16, 65) and loss == pytest.approx(math.log(65), abs=0.1)


def test_grad_clip_zero_means_no_clipping():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg())
    x, y = torch.randint(0, 65, (4, 16)), torch.randint(0, 65, (4, 16))
    before = _flat(model)
    _, reported, _ = training_step(model, torch.optim.SGD(model.parameters(), lr=1.0), x, y, lr=1.0, grad_clip=0.0)
    assert (_flat(model) - before).norm().item() == pytest.approx(reported, rel=1e-3)


def _loop(stop_step=None):
    torch.manual_seed(0)
    cfg = _quick(steps=40, eval_interval=10)
    _, data = prepare()
    train_data, val_data = train_val_split(data, 0.9)
    model = QuantMindNanoGPT(tiny_cfg())
    run = run_training(
        model, make_optimizer(model, cfg), train_data, cfg, 16, torch.device("cpu"),
        lambda step: {"val_loss": full_split_loss(model, val_data, 16)["loss"]}, stop_step=stop_step,
    )
    return cfg, run


def test_stop_step_retraces_the_start_of_the_full_run():
    cfg, full = _loop()
    _, short = _loop(stop_step=20)
    assert [row["step"] for row in full["history"]] == [0, 10, 20, 30, 40]
    assert short["steps_run"] == 20
    assert short["history"] == full["history"][:3]           # same weights AND same learning-rate schedule
    first = full["history"][0]
    assert first["lr"] is None and first["grad_norm"] is None   # nothing has been updated before step 0
    for row in full["history"][1:]:
        assert row["lr"] == lr_at(row["step"] - 1, cfg)      # the rate of the update just made
        assert row["grad_norm"] > 0


def test_training_stops_on_a_non_finite_loss():
    class Broken(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, idx, targets=None):
            return torch.zeros(*idx.shape, 65), self.w.sum() * float("nan")

    model = Broken()
    with pytest.raises(FloatingPointError):
        run_training(model, torch.optim.SGD(model.parameters(), lr=0.1), torch.arange(200) % 65,
                     _quick(steps=5, eval_interval=5), 16, torch.device("cpu"), lambda step: {"val_loss": 0.0})


def test_training_is_reproducible():
    a = train(tiny_cfg(), _quick(steps=40, eval_interval=20), verbose=False, save=False)
    b = train(tiny_cfg(), _quick(steps=40, eval_interval=20), verbose=False, save=False)
    assert a["history"] == b["history"]


def test_benchmark_runs_the_real_training_step(capsys):
    speeds = benchmark(tiny_cfg(), _quick(), steps=3)
    assert speeds["cpu"] > 0
    assert "training steps/s" in capsys.readouterr().out


# --------------------------------------------------------------------------- #
#  One real run with everything saved, shared by the tests below (about 2 s)
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def saved_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("artifacts")
    model_cfg = tiny_cfg(block_size=32)
    cfg = _quick(steps=300, eval_interval=50, learning_rate=5e-3, run_name="unit", sample_tokens=20)
    result = train(model_cfg, cfg, verbose=False, save=True, artifacts_dir=root)
    return root, model_cfg, cfg, result


def test_training_converges_below_the_bigram_floor_on_train_data(saved_run):
    history = saved_run[3]["history"]
    assert history[0]["train_loss"] > 4.0
    assert history[-1]["train_loss"] < 2.256      # needs context: impossible for a bigram model
    assert all(row["grad_norm"] is not None for row in history[1:])


def test_best_checkpoint_holds_the_weights_with_the_lowest_validation_loss(saved_run):
    root, _, cfg, result = saved_run
    history = result["history"]
    lowest = min(history, key=lambda row: row["val_loss"])
    assert result["best"]["step"] == lowest["step"]
    assert 0 < lowest["step"] < cfg.steps         # the minimum is mid-run here, so "best" and "last" differ
    folder = root / "checkpoints" / "unit"
    assert torch.load(folder / "best.pt", weights_only=False)["step"] == lowest["step"]
    assert torch.load(folder / "last.pt", weights_only=False)["step"] == cfg.steps
    # The saved weights really are the ones that scored those losses.
    _, data = prepare()
    _, val = train_val_split(data, cfg.train_fraction)
    assert full_split_loss(load_checkpoint(folder / "best.pt"), val, 32)["loss"] == pytest.approx(lowest["val_loss"], abs=1e-6)
    assert full_split_loss(load_checkpoint(folder / "last.pt"), val, 32)["loss"] == pytest.approx(history[-1]["val_loss"], abs=1e-6)


def test_run_saves_its_own_tokenizer_metrics_and_samples(saved_run):
    root, model_cfg, cfg, result = saved_run
    tokenizer = CharTokenizer.load(root / "tokenizers" / "unit.json")     # named after the run, not shared
    assert tokenizer.vocab_size == 65
    metrics = json.loads((root / "eval" / "unit_metrics.json").read_text())
    assert metrics["best"] == result["best"] and metrics["history"] == result["history"]
    for which in ("best", "final"):
        assert set(result["samples"][which]) == set(cfg.sample_prompts)
        for prompt, text in result["samples"][which].items():
            assert text.startswith(prompt) and len(text) == len(prompt) + cfg.sample_tokens
    # "best" samples come from the best-validation weights, not from whatever the model held last.
    best_state = torch.load(root / "checkpoints" / "unit" / "best.pt", weights_only=False)["state_dict"]
    assert sample_texts(model_cfg, best_state, tokenizer, cfg) == result["samples"]["best"]
    assert result["samples"]["best"] != result["samples"]["final"]


def test_generate_reads_the_newest_block_and_its_last_position(saved_run):
    """
    At near-zero temperature sampling is argmax, so generate() can be checked
    against the rule it should follow: each new token is the top prediction
    made from the most recent block_size tokens, read at the last position.
    A trained model is used because its greedy text keeps changing; an
    untrained one just repeats a single token, which would prove nothing.
    """
    root, model_cfg, _, _ = saved_run
    model = load_checkpoint(root / "checkpoints" / "unit" / "best.pt")
    tokenizer, _ = prepare()
    block = model_cfg.block_size                                         # 32
    prompt = torch.tensor([tokenizer.encode("Guidance often matters more to investors than ")])
    start = prompt.shape[1]
    assert start > block                                                 # the prompt alone overflows the context
    out = model.generate(prompt, 40, temperature=1e-6, generator=torch.Generator().manual_seed(0))
    assert out.shape == (1, start + 40) and torch.equal(out[:, :start], prompt)
    for t in range(start, start + 40):
        logits, _ = model(out[:, t - block : t])                         # the 32 tokens just before position t
        assert out[0, t] == logits[0, -1].argmax()
    assert len(set(out[0, start:].tolist())) >= 4                        # the text keeps changing, so the check has teeth


def test_checkpoint_roundtrip(tmp_path):
    torch.manual_seed(0)
    cfg = tiny_cfg()
    model = QuantMindNanoGPT(cfg).eval()
    path = tmp_path / "ckpt.pt"
    torch.save({"state_dict": model.state_dict(), "model_config": asdict(cfg), "step": 0}, path)
    again = load_checkpoint(path)
    idx = torch.randint(0, 65, (2, 16))
    assert torch.equal(model(idx)[0], again(idx)[0])


# --------------------------------------------------------------------------- #
#  Evaluation helpers
# --------------------------------------------------------------------------- #
def test_full_split_loss_scores_every_token_once_for_both_models():
    tok, data = prepare()
    _, val = train_val_split(data, 0.9)
    gpt = QuantMindNanoGPT(tiny_cfg())
    bigram = BigramLanguageModel(65, 8)
    a = full_split_loss(gpt, val, 16)
    b = full_split_loss(bigram, val, 16)
    assert a["tokens"] == b["tokens"] == len(val) - 1


def test_evaluation_ignores_dropout_and_restores_the_mode():
    torch.manual_seed(0)
    _, data = prepare()
    _, val = train_val_split(data, 0.9)
    model = QuantMindNanoGPT(tiny_cfg(dropout=0.5))
    model.eval()
    reference = full_split_loss(model, val, 16)["loss"]
    model.train()                                            # as it is in the middle of training
    assert full_split_loss(model, val, 16)["loss"] == reference
    assert model.training
    per_token = per_token_losses(model, val, 16)
    assert per_token.shape == (len(val) - 1,)
    assert per_token.mean().item() == pytest.approx(reference, abs=1e-5)
    assert model.training


class _Chain(torch.nn.Module):
    """A fake model with a fixed rule: after token i always predict token table[i]."""

    def __init__(self, table: list[int]) -> None:
        super().__init__()
        self.table = torch.tensor(table)

    def forward(self, idx, targets=None):
        return F.one_hot(self.table[idx], len(self.table)).float(), None


def test_completion_accuracy_counts_only_correct_predictions():
    tok = CharTokenizer.train("abcd")                        # ids: <unk>=0, a=1, b=2, c=3, d=4
    model = _Chain([0, 2, 3, 4, 0]).train()                  # a -> b, b -> c, c -> d, d -> <unk>
    assert completion_accuracy(model, tok, "abcd", prompt_chars=1) == 1.0                    # b, c, d all follow the rule
    assert completion_accuracy(model, tok, "abdd", prompt_chars=1) == pytest.approx(1 / 3)   # only b does
    assert completion_accuracy(model, tok, "abca", prompt_chars=2) == pytest.approx(1 / 2)   # c right, a wrong
    assert model.training                                    # the caller's mode is restored


def test_greedy_line_follows_the_top_prediction_until_newline():
    tok = CharTokenizer.train("abc\n")                       # ids: <unk>=0, "\n"=1, a=2, b=3, c=4
    model = _Chain([0, 1, 3, 4, 1])                          # a -> b, b -> c, c -> newline
    assert greedy_line(model, tok, "a") == "abc"             # stops at the newline, which is not included
    assert greedy_line(model, tok, "a", max_chars=1) == "ab"


def test_split_sentences_keeps_only_whole_lines_on_each_side():
    text = "aaa\nbbb\nccc\nddd\n"
    train_lines, val_lines = split_sentences(text, cut=6)    # the cut falls inside "bbb"
    assert train_lines == ["aaa"] and val_lines == ["ccc", "ddd"]


def test_ngram_overlap_detects_copying():
    train_text = "The market closed higher for a third straight session."
    assert ngram_overlap(train_text[4:40], train_text, 10)["copied_10gram_fraction"] == 1.0
    assert ngram_overlap("zzzz qqqq wwww xxxx", train_text, 10)["copied_10gram_fraction"] == 0.0
    mixed = ngram_overlap("zzzz" + train_text[4:24] + "qqqq", train_text, 10)
    assert mixed["longest_copied_span"] == 20 and 0 < mixed["copied_10gram_fraction"] < 1


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_and_cpu_agree():
    torch.manual_seed(0)
    model = QuantMindNanoGPT(tiny_cfg()).eval()
    idx = torch.randint(0, 65, (2, 16))
    cpu = model(idx)[0]
    mps = model.to("mps")(idx.to("mps"))[0].cpu()
    assert torch.allclose(cpu, mps, atol=1e-4)
