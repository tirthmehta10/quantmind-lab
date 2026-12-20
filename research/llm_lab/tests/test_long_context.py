"""
Tests for the Phase 3.6 long-context options of the GPT (all off by default):
fused attention, rotary positions, weight tying, gradient checkpointing, and
gradient accumulation in the training step.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_long_context.py
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from research.llm_lab.models.attention import rope_tables, rotate
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT, expected_parameter_count
from research.llm_lab.training.train_gpt import accumulated_step, load_checkpoint, training_step

LAB = Path(__file__).resolve().parents[1]
V, T, D = 50, 32, 32


def build(seed: int = 0, **kw) -> QuantMindNanoGPT:
    torch.manual_seed(seed)
    base = dict(vocab_size=V, block_size=T, n_embd=D, n_head=4, n_layer=2, ff_dim=64, dropout=0.0)
    return QuantMindNanoGPT(GPTConfig(**{**base, **kw}))


def batch(seed: int = 1, B: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, V, (B, T), generator=g), torch.randint(0, V, (B, T), generator=g)


# --------------------------------------------------------------------------- #
#  The original model is untouched
# --------------------------------------------------------------------------- #
def test_the_defaults_are_the_original_model():
    cfg = GPTConfig()
    assert (cfg.attention, cfg.position, cfg.tie_weights, cfg.checkpoint) == ("manual", "learned", False, False)
    keys = set(build().state_dict())
    assert "position_embedding.weight" in keys and "lm_head.weight" in keys
    assert sum(k.endswith(".mask") for k in keys) == 2 * 4          # one causal mask per head per layer, as before


@pytest.mark.parametrize("name", ["nano_gpt/best.pt", "nano_gpt_small/last.pt"])
def test_the_saved_phase_2_checkpoints_still_load(name):
    path = LAB / "artifacts" / "checkpoints" / name
    if not path.exists():
        pytest.skip("checkpoint not on this machine (artifacts are git-ignored)")
    model = load_checkpoint(path)
    assert model.cfg.attention == "manual" and model.cfg.position == "learned"
    assert model.num_parameters() == expected_parameter_count(model.cfg)["total"]


def test_an_unknown_option_is_refused():
    with pytest.raises(ValueError, match="unknown attention"):
        build(attention="flash")
    with pytest.raises(ValueError, match="unknown attention"):
        build(position="alibi")


# --------------------------------------------------------------------------- #
#  Fused attention: same weights, same numbers
# --------------------------------------------------------------------------- #
def test_fused_attention_gives_the_hand_written_outputs_with_the_same_weights():
    manual, fused = build(), build(seed=9, attention="sdpa")
    fused.load_state_dict(manual.state_dict())                 # the hook drops the 8 mask buffers it does not keep
    manual.eval(), fused.eval()
    x, _ = batch()
    expected = manual(x)[0]                                   # (B, T, V)
    assert torch.allclose(fused(x)[0], expected, atol=1e-5)
    back = build(seed=7)                                      # and the other way: the hook supplies the masks
    back.load_state_dict(fused.state_dict())
    assert torch.equal(back.eval()(x)[0], expected)


def test_fused_and_hand_written_gradients_agree():
    manual, fused = build(), build(attention="sdpa")
    fused.load_state_dict(manual.state_dict())
    x, y = batch()
    manual(x, y)[1].backward()
    fused(x, y)[1].backward()
    for (n1, p1), (n2, p2) in zip(manual.named_parameters(), fused.named_parameters()):
        assert n1 == n2 and torch.allclose(p1.grad, p2.grad, atol=1e-5), n1


def test_a_state_missing_only_some_masks_still_fails():
    state = build().state_dict()
    del state["blocks.0.attn.heads.0.mask"]
    with pytest.raises(RuntimeError, match="Missing key"):
        build(seed=1).load_state_dict(state)


@pytest.mark.parametrize("kw", [{}, dict(attention="sdpa"), dict(position="rope"), dict(attention="sdpa", position="rope")])
def test_no_option_lets_a_position_see_the_future(kw):
    model = build(**kw).eval()
    x, _ = batch()
    changed = x.clone()
    changed[:, 20:] = (changed[:, 20:] + 7) % V                # change every token from position 20 on
    a, b = model(x)[0], model(changed)[0]
    assert torch.allclose(a[:, :20], b[:, :20], atol=1e-6)    # earlier positions cannot tell
    assert not torch.allclose(a[:, 20:], b[:, 20:])


# --------------------------------------------------------------------------- #
#  Rotary position embeddings
# --------------------------------------------------------------------------- #
def test_rotary_pairs_match_a_hand_computation():
    # head size 4: theta_0 = 10000^0 = 1, theta_1 = 10000^(-2/4) = 0.01
    cos, sin = rope_tables(3, 4)
    x = torch.tensor([[1.0, 0.0, 1.0, 0.0]] * 3)              # (T=3, hs=4)
    y = rotate(x, cos, sin)
    assert torch.allclose(y[0], x[0])                         # position 0: angle 0, no rotation
    assert torch.allclose(y[2], torch.tensor([math.cos(2), math.sin(2), math.cos(0.02), math.sin(0.02)]), atol=1e-6)


def test_rotation_keeps_every_vector_length():
    cos, sin = rope_tables(16, 8)
    x = torch.randn(2, 16, 8)
    assert torch.allclose(rotate(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rotary_scores_depend_only_on_the_distance():
    hs = 16
    cos, sin = rope_tables(80, hs)
    torch.manual_seed(0)
    q = rotate(torch.randn(hs).expand(80, hs), cos, sin)      # the same query vector placed at every position
    k = rotate(torch.randn(hs).expand(80, hs), cos, sin)
    score = lambda i, j: (q[i] @ k[j]).item()
    for i, j in [(5, 2), (10, 3), (40, 0)]:
        for shift in (1, 7, 30):
            assert score(i + shift, j + shift) == pytest.approx(score(i, j), abs=1e-4)
    assert score(9, 2) != pytest.approx(score(9, 5), abs=1e-3)   # a different distance gives a different score


def test_rotary_needs_an_even_head_size():
    with pytest.raises(ValueError, match="even head size"):
        rope_tables(8, 5)


# --------------------------------------------------------------------------- #
#  Parameter counts and weight tying
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw", [{}, dict(position="rope"), dict(tie_weights=True),
                                dict(attention="sdpa", position="rope", tie_weights=True)])
def test_the_parameter_formula_holds_for_every_option(kw):
    model = build(**kw)
    assert model.num_parameters() == expected_parameter_count(model.cfg)["total"]


def test_tying_saves_v_times_d_and_rotary_positions_save_t_times_d():
    base = build().num_parameters()
    assert base - build(tie_weights=True).num_parameters() == V * D
    assert base - build(position="rope").num_parameters() == T * D


def test_tied_weights_stay_one_matrix_through_an_update_and_a_reload():
    model = build(tie_weights=True)
    assert model.lm_head.weight is model.token_embedding.weight
    x, y = batch()
    training_step(model, torch.optim.AdamW(model.parameters(), lr=1e-2), x, y, 1e-2, 1.0)
    assert model.lm_head.weight.data_ptr() == model.token_embedding.weight.data_ptr()
    again = build(seed=3, tie_weights=True)
    again.load_state_dict(model.state_dict())
    assert torch.equal(again.lm_head.weight, model.token_embedding.weight)


def test_an_untied_state_is_refused_by_a_tied_model():
    with pytest.raises(RuntimeError, match="ties lm_head"):
        build(tie_weights=True).load_state_dict(build().state_dict())


# --------------------------------------------------------------------------- #
#  Gradient checkpointing and accumulation: less memory, the same gradient
# --------------------------------------------------------------------------- #
def test_gradient_checkpointing_changes_memory_not_gradients():
    plain, saved = build(dropout=0.2), build(dropout=0.2, checkpoint=True)   # same seed: same weights
    x, y = batch()
    torch.manual_seed(5)
    loss_a = plain(x, y)[1]
    loss_a.backward()
    torch.manual_seed(5)
    loss_b = saved(x, y)[1]
    loss_b.backward()                                         # recomputes each block with the same dropout masks
    assert torch.equal(loss_a, loss_b)
    for p1, p2 in zip(plain.parameters(), saved.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-6)


def test_accumulated_micro_batches_give_the_full_batch_update():
    full, split = build(), build()
    x, y = batch(B=8)
    loss_a, norm_a, _ = training_step(full, torch.optim.SGD(full.parameters(), lr=0.1), x, y, 0.1, 1.0)
    loss_b, norm_b = accumulated_step(split, torch.optim.SGD(split.parameters(), lr=0.1), x, y, 0.1, 1.0, micro_batches=4)
    assert loss_b == pytest.approx(loss_a, rel=1e-5)
    assert norm_b == pytest.approx(norm_a, rel=1e-4)
    for p1, p2 in zip(full.parameters(), split.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6)


def test_negative_control_forgetting_to_divide_by_k_multiplies_the_gradient():
    model = build()
    x, y = batch(B=8)
    for xs, ys in zip(x.chunk(4), y.chunk(4)):
        model(xs, ys)[1].backward()                           # the bug: no division by k = 4
    wrong = torch.cat([p.grad.flatten() for p in model.parameters()]).norm().item()
    same = build()                                            # identical weights; lr 0 and no clipping: only the norm is read
    _, right = accumulated_step(same, torch.optim.SGD(same.parameters(), lr=0.0), x, y, 0.0, 0.0, micro_batches=4)
    assert wrong == pytest.approx(4 * right, rel=1e-4)


def test_accumulation_refuses_an_uneven_split():
    model = build()
    x, y = batch(B=6)
    with pytest.raises(ValueError, match="cannot be split"):
        accumulated_step(model, torch.optim.SGD(model.parameters(), lr=0.1), x, y, 0.1, 1.0, micro_batches=4)


# --------------------------------------------------------------------------- #
#  The measurement tool (training/long_context.py)
# --------------------------------------------------------------------------- #
from research.llm_lab.data.locked import LockedError
from research.llm_lab.training import long_context as lc


def test_nearest_rank_percentiles():
    xs = list(range(1, 11))                                   # 1, 2, ..., 10
    assert (lc.rank(xs, 0.0), lc.rank(xs, 0.5), lc.rank(xs, 0.9), lc.rank(xs, 0.99)) == (1, 5, 9, 10)


def test_the_fit_share_keeps_the_answer_reserve_free():
    s = lc.summary([384, 385, 896, 1920], reserve=128)        # 384 + 128 = 512 fits 512 exactly; 385 does not
    assert s["fits"] == {512: 0.25, 1024: 0.75, 1536: 0.75, 2048: 1.0}
    assert (s["p50"], s["max"], s["n"]) == (385, 1920, 4)


def test_the_length_reader_refuses_a_sealed_test_set_without_opening_it(tmp_path):
    sealed = tmp_path / "test"
    sealed.mkdir()
    (sealed / "LOCK.json").write_text("{}")
    (sealed / "test.jsonl").write_text('{"a": 1}\n')
    with pytest.raises(LockedError):
        next(lc.records(sealed / "test.jsonl"))
    (tmp_path / "dev.jsonl").write_text('{"a": 1}\n')
    assert list(lc.records(tmp_path / "dev.jsonl")) == [{"a": 1}]


@pytest.mark.parametrize("name", ["sft", "rl"])
def test_the_real_sealed_test_sets_are_refused(name):
    path = LAB / "artifacts" / "datasets" / name / "v1" / "test" / "test.jsonl"
    if not path.exists():
        pytest.skip("dataset not built on this machine")
    with pytest.raises(LockedError):                          # guard() raises before the file is opened
        next(lc.records(path))


def test_the_memory_prediction_by_hand():
    shape = dict(n_embd=8, n_head=2, n_layer=1, ff_dim=16)
    e = lc.estimate_bytes(shape, B=1, T=4, attention="manual", vocab=10)
    # parameters: token 10x8 + position 4x8 + block 576 + final norm 16 + lm_head 8x10+10 = 794
    assert e["state"] == 16 * 794
    assert e["activations"] == 4 * 1 * 4 * (10 * 8 + 2 * 16) + 4 * 3 * 1 * 2 * 4 * 4
    assert e["logits"] == 2 * 4 * 1 * 4 * 10


def test_only_hand_written_attention_memory_grows_with_t_squared():
    act = lambda T, attention: lc.estimate_bytes(lc.SHAPES["nano"], 1, T, attention)["activations"]
    assert act(2048, "sdpa") / act(1024, "sdpa") == pytest.approx(2.0)
    assert 3.0 < act(2048, "manual") / act(1024, "manual") < 4.0
    with_checkpoints = lc.estimate_bytes(lc.SHAPES["small"], 3, 2048, "sdpa", checkpoint=True)["activations"]
    assert with_checkpoints < lc.estimate_bytes(lc.SHAPES["small"], 3, 2048, "sdpa")["activations"]


SPEC = {"shape": dict(n_embd=16, n_head=2, n_layer=1, ff_dim=32), "vocab": 50, "T": 16, "B": 2, "options": {"attention": "sdpa"},
        "autocast": None, "device": "cpu", "cap": 0.5, "steps": 2, "warmup": 0}


def test_one_benchmark_process_reports_its_measurements():
    r = lc.measure(SPEC, timeout=180)
    assert r["ok"] and r["losses_finite"] and r["tokens_per_second"] > 0
    assert r["first_loss"] == pytest.approx(math.log(50), abs=0.3)   # untrained: near the uniform loss ln V


def test_a_failing_configuration_is_reported_not_raised():
    r = lc.measure({**SPEC, "options": {"attention": "flash"}}, timeout=180)
    assert r == {"ok": False, "error": "ValueError: unknown attention 'flash' or position 'learned'"}
