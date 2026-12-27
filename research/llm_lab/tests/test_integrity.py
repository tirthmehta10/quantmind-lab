"""
training/integrity.py: the checks that two pretraining configurations make comparable runs (Phase 4C).
A tiny token directory in tmp_path (byte tokenizer, V 257, T 16), as in test_pretrain.py.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_integrity.py
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import pytest

from research.llm_lab.data import stream
from research.llm_lab.models.gpt import GPTConfig
from research.llm_lab.tokenizer.bpe import bytes_tokenizer
from research.llm_lab.training import integrity as ig
from research.llm_lab.training import pretrain as pt

MODEL = GPTConfig(vocab_size=257, block_size=16, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.0, attention="sdpa")


@pytest.fixture()
def dataset(tmp_path):
    root = tmp_path / "ds"
    tok = bytes_tokenizer()
    tok.save(root / "tokenizers" / "bytes.json")
    for split, ciks in (("train", range(100, 110)), ("dev", (200, 201, 202))):
        rows = [{"id": f"{c}#{i}", "cik": c, "year": 2019, "text": f"company {c} part {i}: revenue rose. " * (3 + i % 4)}
                for c in ciks for i in range(5)]
        stream.write_parts(sorted(rows, key=lambda r: stream.order_key("t", r["id"])), root / "chunks" / split, part_bytes=4000)
        stream.write_tokens(root / "chunks" / split, root / "tokens" / "bytes" / split, tok, shard_tokens=3000)
    return root


def configs(tmp_path, dataset, **b_overrides):
    """a: 4 sequences per update in 2 passes, 12 updates; b: 1 per update from draws of 4, 48 updates, warm-up x 4."""
    a = pt.PretrainConfig(name="a", dataset=str(dataset), tokenizer="bytes", dev_exclusions_file=None, seed=3, data_seed=4,
                          batch_size=4, micro_batches=2, steps=12, learning_rate=3e-3, min_lr=3e-4, warmup_steps=3,
                          device="cpu", eval_batches=2, eval_batch_size=2, eval_seed=5)
    b = replace(a, name="b", batch_size=1, micro_batches=1, draw_size=4, steps=48, warmup_steps=12, **b_overrides)
    return pt.save_config(tmp_path / "a.json", MODEL, a), pt.save_config(tmp_path / "b.json", MODEL, b)


def test_a_run_of_one_window_per_update_from_draws_of_four_matches_the_batch_run(tmp_path, dataset):
    pa, pb = configs(tmp_path, dataset)
    r = ig.compare(pa, pb)
    assert r["all_same"], [k for k, v in r["same"].items() if not v["same"]]
    assert r["windows_first_difference"] is None and r["window_source_checked_updates"] == {"a": 20, "b": 20}
    d = r["differs_by_design"]
    s = d["schedule_in_tokens"]
    assert s["warmup_tokens"] == [3 * 64, 12 * 16] and s["max_relative_difference_after_warmup"] < 1e-12
    assert s["first_update_rates"] == [pytest.approx(3e-3 / 3), pytest.approx(3e-3 / 12)]   # (step + 1) / warm-up
    assert s["max_relative_difference_in_warmup"] == pytest.approx(0.75)                     # at the first update
    wa, wb = d["weight_decay"]["a"], d["weight_decay"]["b"]
    assert 3 < wb["sum_of_rates"] / wa["sum_of_rates"] < 4             # four times the updates; this short warm-up costs some
    assert wb["decay_product"] == pytest.approx(math.prod(1 - lr * 0.1 for lr in ig.rates(pt.load_config(pb)[1])))
    assert d["adam_horizons"]["a"]["beta2_0.99"] == {"updates": 100, "tokens": 6400}
    assert d["adam_horizons"]["b"]["beta2_0.99"] == {"updates": 100, "tokens": 1600}


def test_negative_controls_another_data_seed_or_initial_seed_is_caught(tmp_path, dataset):
    r = ig.compare(*configs(tmp_path, dataset, data_seed=9))
    assert not r["all_same"] and r["windows_first_difference"] == 0
    assert not r["same"]["training windows: fingerprint of their tokens, in order"]["same"]
    r = ig.compare(*configs(tmp_path, dataset, seed=8))
    assert not r["same"]["initial weights (SHA-256 of the state dict)"]["same"]
    assert r["same"]["training windows: fingerprint of their tokens, in order"]["same"]


def test_the_step0_dev_loss_is_checked_against_the_reference_report(tmp_path, dataset):
    pa, pb = configs(tmp_path, dataset)
    model_cfg, cfg = pt.load_config(pa)
    data = pt.open_data(model_cfg, cfg)
    true = pt.dev_loss(pt.build_model(model_cfg, cfg.seed, pt.torch.device("cpu")), data.dev, cfg, pt.torch.device("cpu"),
                       data.byte_lengths)["dev_loss"]
    for recorded, ok in ((true, True), (true + 1e-3, False)):
        (tmp_path / "report.json").write_text(json.dumps({"history": [{"step": 0, "dev_loss": recorded}]}))
        r = ig.compare(pa, pb, reference_report=tmp_path / "report.json")["step0_dev_against_reference"]
        assert r["within_tolerance"] is ok


def test_at_the_real_schedule_lengths_four_times_the_updates_is_four_times_the_decay_exponent():
    """Phase 4B (3,355 updates, warm-up 100) against Phase 4C (13,420, warm-up 400): the same rates per token."""
    a = pt.PretrainConfig(steps=3355, warmup_steps=100)
    b = replace(a, batch_size=1, micro_batches=1, draw_size=4, steps=13420, warmup_steps=400)
    da, db = ig.decay(a), ig.decay(b)
    assert db["sum_of_rates"] / da["sum_of_rates"] == pytest.approx(4, rel=1e-3)
    assert db["decay_product"] == pytest.approx(da["decay_product"] ** 4, rel=2e-3)
    assert da["decay_product"] == pytest.approx(0.83183, abs=1e-5)       # what the never-read rows of Phase 4B kept
    s = ig.schedule_in_tokens(a, b, 2048)
    assert s["warmup_tokens"] == [819_200, 819_200] and s["schedule_tokens"] == [27_484_160, 27_484_160]
    assert s["max_relative_difference_after_warmup"] < 1e-12 and s["compared_at"] == 3355
