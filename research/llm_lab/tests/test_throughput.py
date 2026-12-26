"""
Phase 4A's throughput benchmark (training/throughput.py): its arithmetic, its summaries, its limits,
and that the update it times is the driver's own. On the CPU, with a tiny untrained model; the
measurements themselves are in docs/evaluation/PHASE_4A_RESULTS.md.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_throughput.py
"""

from __future__ import annotations

import math
from dataclasses import asdict

import pytest
import torch

from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.training import throughput as tp
from research.llm_lab.training.train_gpt import TrainConfig, accumulated_step, make_optimizer

TINY = GPTConfig(vocab_size=50, block_size=16, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.0, attention="sdpa")


def spec(**changes) -> dict:
    base = {"kind": "update", "device": "cpu", "model": asdict(TINY), "batch_size": 4, "micro_batches": 2, "precision": "fp32",
            "optimizer": "default", "syncs": "per_pass", "compile": False, "lr": 1e-3, "weight_decay": 0.1, "grad_clip": 1.0,
            "cap": 0.5, "warmup": 1, "steps": 2, "seed": 0}
    return tp.with_changes(base, changes)


def batch(seed: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 50, (4, 16), generator=g), torch.randint(0, 50, (4, 16), generator=g)    # (B, T) each


# ------------------------------------------------------------------ arithmetic
def test_flops_per_token_by_hand():
    # D 2, L 1, F 4, V 3, T 3: projections and MLP 8*4 + 4*2*4 = 64; attention 2*2*(3+1) = 16; output layer 2*2*3 = 12
    f = tp.flops_per_token(2, 1, 4, 3, 3)
    assert (f["projections_and_mlp"], f["attention"], f["output_layer"], f["forward"], f["training"]) == (64, 16, 12, 92, 276)


def test_attention_flops_count_the_keys_a_causal_token_sees():
    """The token at position t (from 1) compares itself with t keys, 4 D FLOPs each; averaged over the window."""
    D, T = 8, 5
    by_position = sum(4 * D * t for t in range(1, T + 1)) / T
    assert tp.flops_per_token(D, 1, 1, 1, T)["attention"] == by_position == 96


def test_the_phase_4_shape_spends_44_percent_of_its_arithmetic_on_attention():
    f = tp.flops_per_token(128, 4, 512, 4096, 2048)
    assert (f["projections_and_mlp"], f["attention"], f["output_layer"], f["forward"]) == (1_572_864, 2_098_176, 1_048_576, 4_719_616)
    assert f["attention_share"] == 0.4446 and f["training"] == 14_158_848


def test_percentiles_are_nearest_rank():
    assert tp.percentiles([0.5, 0.1, 0.4, 0.2, 0.3, 0.9, 0.6, 0.8, 0.7, 1.0]) == {"n": 10, "median": 0.55, "p10": 0.1, "p90": 0.9}


def test_the_sustained_summary_finds_when_the_laptop_slowed_down():
    rows, t = [], 0.0
    while t < 600:                                        # 0.2 s per update for 5 minutes, then 0.25 s: 80% of the speed
        s = 0.2 if t < 300 else 0.25
        t += s
        rows.append((round(t, 3), s))
    out = tp.sustained_summary(rows, 8192)
    assert (out["early_tokens_per_second"], out["late_tokens_per_second"], out["late_over_early"]) == (40_960, 32_768, 0.8)
    assert out["first_minute_10_percent_slower"] == 5 and out["minutes"][0]["tokens_per_second"] == 40_960


def test_the_budget_counts_evaluations_and_saves_as_the_driver_makes_them():
    # pretrain.train evaluates at step 0, every eval_interval and the last step (15 for 3,355 updates), and writes
    # latest.pt every save_interval and at the last step (14); best.pt is counted at every evaluation, the worst case
    b = tp.run_budget(3355, 250, 250, 0.2, 2.0, 0.1, 5.0)
    assert (b["evaluations"], b["latest_saves"]) == (15, 14)
    assert b["seconds"] == {"updates": 671.0, "evaluations": 30.0, "best_and_latest_saves": 2.9, "opening_the_data": 5.0}
    assert b["total_minutes"] == round(708.9 / 60, 1)


def test_the_run_is_also_timed_along_the_sustained_curve():
    """A run starts cool and heats up: the sustained part's own clock at update `steps` gives that run's time."""
    rows, t = [], 0.0
    for n in range(4000):                                  # 0.2 s per update, then 0.25 s from update 2,000
        t += 0.2 if n < 2000 else 0.25
        rows.append((round(t, 3), 0.2 if n < 2000 else 0.25))
    result = {"real": {"tokens_per_update": 8192, "tokens_per_second": 40_960, "save_seconds": 0.1, "open_data_seconds": 1.0,
                       "dev_evaluations": [{"seconds": 2.0}, {"seconds": 1.0}]},
              "sustained": {"rows": rows, "summary": {"early_tokens_per_second": 40_960, "late_tokens_per_second": 32_768}}}
    b = tp.budgets(result, steps=3355, eval_interval=250, save_interval=250)
    assert b[tp.CURVE]["seconds"]["updates"] == round(2000 * 0.2 + 1355 * 0.25, 1) == 738.8
    assert b["at the early sustained speed"]["seconds"]["updates"] == 671.0 and b["at the late (hot) sustained speed"]["seconds"]["updates"] == 838.8
    assert b[tp.CURVE]["seconds"]["evaluations"] == 15 * 1.5                          # the median of the dev evaluations
    short = {**result, "sustained": {**result["sustained"], "rows": rows[:100]}}
    assert tp.CURVE not in tp.budgets(short, 3355, 250, 250)                        # a curve shorter than the run is not extrapolated


def test_the_thermal_state_is_read_or_left_unknown():
    assert tp.parse_thermal("0\n") == 0 and tp.parse_thermal("3") == 3
    assert tp.parse_thermal("") is None and tp.parse_thermal("execution error") is None and tp.parse_thermal("7") is None


# ------------------------------------------------------------------ the update that is timed
def test_the_fp32_update_is_the_drivers_accumulated_step_bit_for_bit():
    x, y = batch()
    torch.manual_seed(0)
    ours = QuantMindNanoGPT(TINY)
    torch.manual_seed(0)
    driver = QuantMindNanoGPT(TINY)
    o1, o2 = tp.make_optimizer(ours, spec()), make_optimizer(driver, TrainConfig(learning_rate=1e-3, weight_decay=0.1))
    for _ in range(3):
        assert tp.update(ours, ours, o1, x, y, spec()) == accumulated_step(driver, o2, x, y, 1e-3, 1.0, 2)
    assert all(torch.equal(a, b) for a, b in zip(ours.parameters(), driver.parameters()))


def test_one_host_sync_per_update_changes_the_syncs_and_nothing_else():
    x, y = batch()
    results, weights = [], []
    for syncs in ("per_pass", "once"):
        torch.manual_seed(0)
        model = QuantMindNanoGPT(TINY)
        optimizer = tp.make_optimizer(model, spec(syncs=syncs))
        results.append([tp.update(model, model, optimizer, x, y, spec(syncs=syncs)) for _ in range(3)])
        weights.append([p.detach().clone() for p in model.parameters()])
    for (l1, n1), (l2, n2) in zip(*results):
        assert abs(l1 - l2) < 1e-6 and abs(n1 - n2) < 1e-6
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(*weights))


def test_a_bf16_update_stays_close_to_fp32_on_one_batch():
    x, y = batch()
    losses = {}
    for precision in ("fp32", "bf16"):
        torch.manual_seed(0)
        model = QuantMindNanoGPT(TINY)
        losses[precision], _ = tp.update(model, model, tp.make_optimizer(model, spec()), x, y, spec(precision=precision))
    assert math.isfinite(losses["bf16"]) and abs(losses["bf16"] - losses["fp32"]) < 0.05


def test_changes_go_to_the_model_or_to_the_update():
    s = spec(attention="manual", micro_batches=1, optimizer="fused")
    assert s["model"]["attention"] == "manual" and (s["micro_batches"], s["optimizer"]) == (1, "fused") and "attention" not in s
    assert spec()["model"]["attention"] == "sdpa"                                  # the base is not changed in place


def test_one_times_a_tiny_update_on_the_cpu():
    out = tp.one(spec())
    assert out["ok"] and out["losses_finite"] and out["seconds"]["n"] == 2 and len(out["warmup_seconds"]) == 1
    assert out["tokens_per_update"] == 64 and abs(out["first_loss"] - math.log(50)) < 0.5     # untrained: near ln V
    assert out["mps_allocated_peak_mb"] is None


def test_the_sustained_part_stops_on_time_and_reads_the_thermal_state(monkeypatch):
    monkeypatch.setattr(tp, "thermal_state", lambda: 0)
    out = tp.one({**spec(), "kind": "sustained", "minutes": 0.02})                 # 1.2 seconds
    assert out["ok"] and out["summary"]["updates"] == len(out["rows"]) > 0 and out["thermal"][0] == (0.0, 0)
    assert out["rows"][-1][0] < 60 * 0.02 + 1


def test_the_cool_down_waits_for_a_nominal_reading_and_gives_up_in_time():
    clock = {"t": 0.0}
    readings = iter([2, 1, 1, 0, 0, 0])
    waits = []

    def wait(seconds):
        waits.append(seconds)
        clock["t"] += seconds

    import research.llm_lab.training.throughput as module
    real_monotonic = module.time.monotonic
    module.time.monotonic = lambda: clock["t"]
    try:
        out = tp.cool_down(least=30, most=600, say=lambda *a, **k: None, wait=wait, reading=lambda: next(readings))
        assert out["states"][-1] == (45, 0) and out["seconds"] == 45                 # at least 30 s, and nominal
        clock["t"] = 0.0
        out = tp.cool_down(least=30, most=60, say=lambda *a, **k: None, wait=wait, reading=lambda: 2)
        assert out["seconds"] == 60 and out["states"][-1][1] == 2                     # still hot: it stops at `most`
    finally:
        module.time.monotonic = real_monotonic


# ------------------------------------------------------------------ limits and the report
def test_the_real_text_parts_refuse_a_training_run():
    for steps in (0, 51, 3355):
        with pytest.raises(ValueError, match="at most 50"):
            tp.real(steps=steps)
        with pytest.raises(ValueError, match="at most 50"):
            tp.parity(steps=steps)


def test_the_report_renders_every_section():
    """A long run must not fail at its last line: every section of the Markdown, from a synthetic result."""
    minutes = [{"minute": m, "updates": 300, "tokens_per_second": 40_000 - 100 * m} for m in range(3)]
    timing = {"n": 20, "median": 0.2, "p10": 0.19, "p90": 0.22}
    result = {
        "flops_per_token": tp.flops_per_token(128, 4, 512, 4096, 2048), "config": {"model": {"n_layer": 4}},
        "conditions_start": {"time": "t", "machine": "MacBook Air", "thermal_state": 0}, "conditions_end": {"thermal_state": 1},
        "roof": {"ok": True, "rows": [{"shape": "square 1,024", "dtype": "fp32", "ms": 1.0, "tflops": 2.1}]},
        "parts": {"ok": True, "sequences_per_pass": 2, "tokens_per_pass": 4096, "ms": {"attention kernel (causal, fused)": 10.0},
                  "optimizer_step_ms": {"default": 2.0, "fused": 0.5}, "parameter_tensors": 42, "one_pass_from_parts_ms": 50.0},
        "real": {"updates": 50, "tokens_per_update": 8192, "device": "mps", "seconds": timing, "warmup_updates_excluded": 5,
                 "tokens_per_second": 40_960, "first_update_seconds": 1.0, "first_loss": 8.35, "last_loss": 7.9,
                 "dev_evaluations": [{"step": 0, "dev_loss": 8.3, "seconds": 2.0}], "eval_windows": 32, "save_seconds": 0.1,
                 "latest_pt_mb": 25.3, "batch_read_seconds": timing, "open_data_seconds": 3.0, "memory": {}},
        "variants": {"configured": {"ok": True, "seconds": timing, "tokens_per_second": 40_960, "mps_allocated_peak_mb": 900,
                                    "warmup_seconds": [1.0]}, "torch.compile": {"ok": False, "error": "timeout after 900 s"}},
        "sustained": {"ok": True, "thermal": [(0.0, 0), (30.0, 1)],
                      "summary": {"updates": 900, "seconds": 180.0, "early_tokens_per_second": 40_000, "late_tokens_per_second": 39_800,
                                  "late_over_early": 0.995, "first_minute_10_percent_slower": None, "minutes": minutes}},
        "parity": {"updates": 40, "max_abs_loss_difference": 0.01, "mean_abs_loss_difference": 0.004, "last_loss_difference": 0.002,
                   "dev_loss_difference": 0.003, "runs": {p: {"dev_loss": 7.5, "seconds": timing} for p in ("fp32", "bf16")}},
        "budget": {"at the early sustained speed": tp.run_budget(3355, 250, 250, 0.2, 2.0, 0.1, 3.0),
                   tp.CURVE: tp.run_budget(3355, 250, 250, 0.21, 2.0, 0.1, 3.0)}, "budget_note": "one pass",
    }
    text = tp.markdown(result)
    for heading in ("## Matrix products", "## The pieces of one pass", "## The driver on the real text", "## One change at a time",
                    "## Sustained", "## bf16 against fp32", "## The full run's time"):
        assert heading in text, heading
    assert "timeout after 900 s" in text and "1.00x" in text and "99.5%" in text
