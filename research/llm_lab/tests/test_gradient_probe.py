"""
eval/gradient_probe.py: per-window gradient statistics, AdamW's update size, and the run record's clipping summary.
All on the CPU with tiny models.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_gradient_probe.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from research.llm_lab.eval import gradient_probe as gp
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.training import pretrain as pt

MODEL = GPTConfig(vocab_size=50, block_size=12, n_embd=16, n_head=2, n_layer=2, ff_dim=32, dropout=0.0, attention="sdpa")


def tiny():
    torch.manual_seed(0)
    return QuantMindNanoGPT(MODEL)


def test_every_parameter_is_in_exactly_one_group():
    model = tiny()
    names = gp.groups(model)
    flat = [n for members in names.values() for n in members]
    assert sorted(flat) == sorted(n for n, _ in model.named_parameters()) and len(flat) == len(set(flat))
    assert {"token embedding", "position embedding", "block 0 attention", "block 1 MLP", "block 0 layer norms",
            "final layer norm", "output head"} <= set(names)


def test_signal_and_noise_estimates_recover_a_known_mean_and_covariance():
    rng = np.random.default_rng(0)
    N, K, P = 4000, 8, 6
    G = np.array([0.5, -0.2, 0.1, 0.0, 0.3, 0.0])                            # |G|^2 = 0.39
    sd = np.array([1.0, 0.5, 0.5, 2.0, 0.1, 0.0])                            # S = 1 + 0.25 + 0.25 + 4 + 0.01 = 5.51
    g = G + rng.normal(size=(N, P)) * sd                                     # (N, P) per-window gradients
    of = np.arange(N) % K
    sums = np.stack([g[of == k].sum(0) for k in range(K)])                   # (K, P)
    e = gp.estimates((g ** 2).sum(1), sums @ sums.T, of)
    assert abs(e["G2"] - 0.39) < 3 * e["G2_se"] < 0.15                        # within three jackknife standard errors
    assert abs(e["S"] - 5.51) < 3 * e["S_se"] < 0.5
    assert abs(e["B_simple"] - 5.51 / 0.39) < 3 * e["B_simple_se"]
    assert e["G2"] + e["S"] == pytest.approx(e["mean_q"])                    # E||g_1||^2 = |G|^2 + S, exactly
    assert e["norm_b4"] ** 2 == pytest.approx(e["G2"] + e["S"] / 4) and e["S_se"] > 0
    m = float(((g.mean(0)) ** 2).sum())                                       # ||mean g||^2 from the Gram matrix
    assert (N * m - e["mean_q"]) / (N - 1) == pytest.approx(e["G2"])


def test_the_mean_of_window_gradients_is_the_batch_gradient():
    model = tiny()
    x = torch.randint(0, 50, (8, 12), generator=torch.Generator().manual_seed(1))
    y = torch.randint(0, 50, (8, 12), generator=torch.Generator().manual_seed(2))
    r = gp.probe(model, x, y, torch.device("cpu"), k=4)
    assert all(p.grad is None for p in model.parameters())                   # the probe leaves no gradient behind
    model.zero_grad()
    _, loss = model(x, y)                                                     # mean over all windows and tokens
    loss.backward()
    batch = sum(float((p.grad ** 2).sum()) for p in model.parameters())
    t = r["total"]
    m = (t["G2"] * (8 - 1) + t["mean_q"]) / 8                                 # back out ||mean g||^2 from the estimates
    assert m == pytest.approx(batch, rel=1e-5)
    assert sum(g["mean_q"] for g in r["groups"].values()) == pytest.approx(t["mean_q"], rel=1e-9)


def test_the_update_size_is_what_one_adamw_step_moved():
    model = tiny()
    cfg = pt.PretrainConfig(learning_rate=1e-2, min_lr=1e-3, warmup_steps=1, steps=10, weight_decay=0.1)
    optimizer = pt.make_optimizer(model, pt.train_config(cfg))
    x = torch.randint(0, 50, (2, 12), generator=torch.Generator().manual_seed(3))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    lr = pt.lr_at(0, pt.train_config(cfg))
    pt.training_step(model, optimizer, x, x, lr, 0.0)                         # one step, no clipping
    r = gp.adam_update(model, optimizer, 1, cfg, gp.groups(model))
    params = dict(model.named_parameters())
    decay = {id(p): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    for key, members in gp.groups(model).items():
        moved = sum(float(((before[n] * (1 - lr * decay[id(params[n])]) - params[n].detach()) ** 2).sum()) for n in members)
        w = math.sqrt(sum(float((params[n].detach() ** 2).sum()) for n in members))
        assert r["groups"][key]["update_to_weight"] == pytest.approx(math.sqrt(moved) / w, rel=1e-4)
    assert r["lr"] == lr and r["groups"]["output head"]["decay_to_weight"] == pytest.approx(lr * 0.1)
    assert r["groups"]["final layer norm"]["decay_to_weight"] == 0.0         # 1-D parameters are not decayed


def test_the_run_record_counts_clipping_spikes_and_rises_by_hand():
    norms = [0.5] * 150 + [5.0] + [1.5] * 49                                   # 200 updates; one spike at 150
    report = {"run_config": {"grad_clip": 1.0, "batch_size": 2, "warmup_steps": 10}, "model_config": {"block_size": 4},
              "steps": [{"grad_norm": v, "loss": 3.0 - 0.01 * i, "lr": 1e-3 * (1 - i / 200)} for i, v in enumerate(norms)],
              "history": [{"dev_loss": d} for d in (5.0, 4.0, 4.2, 3.9)]}
    r = gp.run_record(report, stretches=4)
    assert r["clipped_share_all"] == pytest.approx(50 / 200) and r["tokens_per_update"] == 8
    assert [s["clipped_share"] for s in r["stretches"]] == [0.0, 0.0, 0.0, 1.0]   # the spike and the 1.5s: updates 150-199
    assert r["stretches"][3]["mean_norm_after_clip"] == 1.0
    assert r["stretches"][3]["mean_clip_factor_when_clipped"] == pytest.approx((1 / 5 + 49 / 1.5) / 50)
    assert r["largest_norm_over_running_median"] == pytest.approx(10.0) and r["norms_over_3x_running_median"] == 1
    assert r["dev_rises"] == 1 and r["largest_rise_of_stretch_mean_loss"] < 0     # the training loss only falls here
    assert r["spearman_norm_vs_lr_after_warmup"] < 0                          # norms rise as the rate falls


def test_probing_by_tokens_keeps_the_runs_last_checkpoint(tmp_path):
    for step in (250, 500, 750, 1000, 1250, 1342):
        (tmp_path / f"step_{step:06d}.pt").write_bytes(b"")
    names = [p.name for p in gp.checkpoints(tmp_path, every_tokens=2048 * 500, per_update=2048)]
    assert names == ["step_000500.pt", "step_001000.pt", "step_001342.pt"]
    assert len(gp.checkpoints(tmp_path, None, 2048)) == 6


def test_a_relative_run_folder_is_read_from_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs" / "b1").mkdir(parents=True)
    assert gp.run_folder(Path("runs/b1"), "artifacts/checkpoints/ignored") == (tmp_path / "runs" / "b1").resolve()
    with pytest.raises(SystemExit, match="no checkpoint folder"):
        gp.run_folder(Path("runs/missing"), "ignored")
