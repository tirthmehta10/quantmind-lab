"""
Phase 3, part 7: the scaling study, end to end, on a made-up corpus and a tiny model.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_scaling_study.py
"""

from __future__ import annotations

import json
import math

import pytest

from research.llm_lab.data import build_pretrain, locked
from research.llm_lab.training import scaling_study as study

TINY = {"block_size": 16, "n_embd": 32, "n_head": 2, "n_layer": 1, "ff_dim": 64, "dropout": 0.0,
        "batch_size": 16, "steps": 60, "learning_rate": 0.003, "min_lr": 0.0003, "warmup_steps": 5,
        "weight_decay": 0.1, "grad_clip": 1.0, "eval_interval": 20, "patience": 3, "eval_batch": 64, "device": "cpu"}


def fake_filing(cik: int, year: int) -> dict:
    body = "\n\n".join(f"Company {cik} reported revenue of ${(cik * 7 + year + i) % 900} million in {year}. "
                       f"Risk factor {i}: demand may fall and costs may rise." for i in range(40))
    return {"filename": f"{cik}_{year}.htm", "cik": str(cik), "year": str(year), "section_1": f"Item 1. Business.\n{body}"}


def make_config(root, name: str) -> tuple[dict, str]:
    cfg = {"name": name, "question": "does the pipeline run?", "dataset": str(root / "data"), "out": str(root / name),
           "seed": 7, "tokenizers": ["bytes", "bpe300"], "train_bytes": [20_000, 60_000], "eval_bytes": 20_000,
           "early_stop_bytes": 8_000, "models": {"tiny": TINY},
           "ngram": {"max_order": {"bytes": 5, "bpe300": 3}, "discounts": [0.5, 0.8]},
           "memorisation": {"window_bytes": 20, "samples": 4, "sample_bytes": 100, "recall_chunks": 4}}
    path = root / f"{name}.json"
    path.write_text(json.dumps(cfg))
    return cfg, str(path)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    root = tmp_path_factory.mktemp("study")
    raw = []
    for year in (2016, 2017, 2018, 2019, 2020):
        path = root / f"{year}_validate.jsonl"
        path.write_text("".join(json.dumps(fake_filing(cik, year)) + "\n" for cik in range(2000, 2150) if (cik + year) % 4))
        raw.append(path)
    build_pretrain.build(raw, root / "data", cfg=build_pretrain.BuildConfig(
        chunk_bytes=400, tokenizer_bytes=30_000, bpe_vocab=300, train_token_bytes=None, n_buckets=4))
    cfg, path = make_config(root, "run_a")
    ran = study.run_all(cfg, path, in_process=True)
    return root, cfg, path, ran


def test_every_part_runs_once_and_a_second_call_does_nothing(finished):
    root, cfg, path, ran = finished
    assert ran == [stem for stem, _ in study.parts(cfg)] and len(ran) == 2 * (1 + 2 + 2)
    assert ran[0] == "data_20KB" and ran[1].startswith("baseline_") and ran[3].startswith("arm_")
    assert study.run_all(cfg, path, in_process=True) == []                    # finished parts are skipped
    assert study.size_label(100_000) == "100KB" and study.size_label(10_000_000) == "10MB"


def test_a_run_starts_at_ln_v_learns_and_records_what_it_did(finished):
    root, cfg, _, _ = finished
    for tok in ("bytes", "bpe300"):
        arm = json.loads((root / "run_a" / f"arm_{tok}_60KB_tiny.json").read_text())
        assert arm["initial"]["dev_loss_per_token"] == pytest.approx(arm["initial"]["ln_vocab"], rel=0.15)
        assert arm["history"][0]["step"] == 0 and arm["history"][0]["train_loss_per_token"] is None
        assert arm["history"][-1]["dev_bits_per_byte"] < arm["history"][0]["dev_bits_per_byte"] * 0.8      # it learned
        assert arm["steps_run"] == 60 and arm["stopped_by"] == "budget" and 0 < arm["best_step"] <= 60
        assert arm["model"]["parameters"] > 0 and arm["device"] == "cpu" and arm["seed"] == 7
        assert set(arm["final"]) == set(study.EVAL_VIEWS)
        uniform = math.log2(arm["model"]["vocab_size"]) * arm["final"]["val"]["tokens"] / arm["final"]["val"]["bytes"]
        assert arm["final"]["val"]["bits_per_byte"] < uniform
        assert arm["final"]["val"]["ci95"][0] <= arm["final"]["val"]["bits_per_byte"] <= arm["final"]["val"]["ci95"][1]
        assert arm["gap_val_minus_train"] == pytest.approx(
            arm["final"]["val"]["bits_per_byte"] - arm["final"]["train_eval"]["bits_per_byte"], abs=1e-3)
        memo = arm["memorisation"]
        assert 0 <= memo["sample_copy_rate"] <= 1 and 0 <= memo["natural_copy_rate_val"] <= 1
        assert memo["recall_train"]["chunks"] > 0 and 0 <= memo["recall_train"]["token_match"] <= 1
        assert arm["hardware"]["steps_per_second"] > 0 and arm["hardware"]["peak_rss_mb"] > 0
        assert arm["passes_over_train"] == pytest.approx(60 * 16 * 16 / arm["train_tokens"], abs=0.01)
        assert isinstance(arm["sample"], str)


def test_baselines_choose_on_dev_and_report_every_view(finished):
    root, cfg, _, _ = finished
    base = json.loads((root / "run_a" / "baseline_bytes_60KB.json").read_text())
    rows = base["rows"]
    assert rows["uniform"]["val"]["bits_per_byte"] == pytest.approx(math.log2(257) * rows["uniform"]["val"]["tokens"]
                                                                    / rows["uniform"]["val"]["bytes"], abs=1e-3)
    assert rows["uniform"]["val"]["bits_per_byte"] > rows["unigram"]["val"]["bits_per_byte"] > rows["bigram"]["val"]["bits_per_byte"]
    assert rows["ngram"]["dev"]["bits_per_byte"] <= rows["bigram"]["dev"]["bits_per_byte"]     # best on dev by construction
    assert rows["unigram"]["order"] == 1 and rows["bigram"]["order"] == 2 and 1 <= rows["ngram"]["order"] <= 5
    assert set(base["dev_loss_by_order"]) == {"1", "2", "3", "4", "5"}
    assert rows["ngram"]["train_eval"]["bits_per_byte"] < rows["ngram"]["val"]["bits_per_byte"]  # it has seen the training text


def test_the_data_audit_counts_copies(finished):
    root, cfg, _, _ = finished
    small = json.loads((root / "run_a" / "data_20KB.json").read_text())
    large = json.loads((root / "run_a" / "data_60KB.json").read_text())
    assert set(small["views"]) == {"dev", "val", "val_seen"}
    for view in ("dev", "val", "val_seen"):
        assert 0 <= small["views"][view]["natural_copy_rate"] <= large["views"][view]["natural_copy_rate"] <= 1
    assert large["train_chunks"] > small["train_chunks"] and large["distinct_train_windows"] > small["distinct_train_windows"]
    assert large["views"]["val"]["natural_copy_rate"] > 0            # the made-up filings share their boilerplate


def test_the_repetition_breakdown_adds_up_to_the_published_figures(finished):
    root, cfg, _, _ = finished
    result = study.run_repetition(cfg, "bytes", 60_000)
    audit = json.loads((root / "run_a" / "data_60KB.json").read_text())
    ngram = json.loads((root / "run_a" / "baseline_bytes_60KB.json").read_text())["rows"]["ngram"]
    gpt = json.loads((root / "run_a" / "arm_bytes_60KB_tiny.json").read_text())["final"]
    assert result["models"] == ["baseline_bytes_60KB", "arm_bytes_60KB_tiny"]
    assert json.loads((root / "run_a" / "repetition_bytes_60KB.json").read_text()) == result
    for view in ("val", "val_seen"):
        v = result["views"][view]
        assert v["copy_rate"] == audit["views"][view]["natural_copy_rate"]       # the same windows, counted chunk by chunk
        assert [g["group"] for g in v["groups"]] == ["under 5%", "5% to 50%", "50% or more"]
        assert sum(g["chunks"] for g in v["groups"]) == v["chunks"] == audit["views"][view]["chunks"]
        used = [g for g in v["groups"] if g["chunks"]]
        size = sum(g["bytes"] for g in used)
        for stem, published in (("baseline_bytes_60KB", ngram[view]), ("arm_bytes_60KB_tiny", gpt[view])):
            mean = sum(g["bits_per_byte"][stem] * g["bytes"] for g in used) / size
            assert size == published["bytes"] and mean == pytest.approx(published["bits_per_byte"], abs=2e-4)
        for g in used:
            d = g["gpt_minus_ngram"]["arm_bytes_60KB_tiny"]
            assert d["difference"] == pytest.approx(g["bits_per_byte"]["arm_bytes_60KB_tiny"]
                                                    - g["bits_per_byte"]["baseline_bytes_60KB"], abs=2e-4)
            assert (d["ci95"] is None) == (g["companies"] < study.MIN_COMPANIES_FOR_AN_INTERVAL)
    assert "minus n-gram" in study.repetition_markdown(result)
    # the smaller models on the groups of the larger training text: the same chunks in every group, other models in them
    same_groups = study.run_repetition(cfg, "bytes", 20_000, group_bytes=60_000)
    assert same_groups["models"] == ["baseline_bytes_20KB", "arm_bytes_20KB_tiny"] and same_groups["groups_defined_by_bytes"] == 60_000
    assert (root / "run_a" / "repetition_bytes_20KB_by_60KB.json").exists()
    for view in ("val", "val_seen"):
        assert same_groups["views"][view]["copy_rate"] == result["views"][view]["copy_rate"]
        assert ([(g["chunks"], g["bytes"]) for g in same_groups["views"][view]["groups"]]
                == [(g["chunks"], g["bytes"]) for g in result["views"][view]["groups"]])
    assert "Models trained on its first 20KB" in study.repetition_markdown(same_groups)
    with pytest.raises(SystemExit):
        study.run_repetition(cfg, "bytes", 5_000)                    # no baseline of that size was run


def test_the_same_seed_gives_the_same_run(finished):
    root, cfg, _, _ = finished
    other, _ = make_config(root, "run_b")
    again = study.run_arm(other, "bytes", 20_000, "tiny")
    first = json.loads((root / "run_a" / "arm_bytes_20KB_tiny.json").read_text())
    assert again["history"] == [{**row, "train_seconds": again["history"][i]["train_seconds"]} for i, row in enumerate(first["history"])]
    assert again["final"] == first["final"] and again["sample"] == first["sample"]
    assert again["memorisation"] == first["memorisation"]


def test_summary_tables_and_paired_comparisons(finished):
    root, cfg, _, _ = finished
    summary = study.summarise(cfg)
    assert summary["missing"] == []
    assert len(summary["rows"]) == 2 * (2 * 4 + 2)                   # per size: 4 baselines per tokenizer + 2 runs
    assert len(summary["gpt_minus_best_ngram_on_val"]) == 4
    for c in summary["gpt_minus_best_ngram_on_val"]:
        assert c["ci95"][0] <= c["difference"] <= c["ci95"][1] and not (c["a_better"] and c["b_better"])
    text = (root / "run_a" / "summary.md").read_text()
    assert "Kneser-Ney order" in text and "GPT tiny" in text and "Not finished yet" not in text
    partial, _ = make_config(root, "run_c")
    study.run_data(partial, 20_000)
    assert "arm_bytes_20KB_tiny" in study.summarise(partial)["missing"]          # an unfinished study still summarises
    guest = {**cfg, "name": "run_a_guest", "models": {}}                         # a second config writing into run_a's folder
    before = (root / "run_a" / "summary.md").read_text()
    assert len(study.summarise(guest)["rows"]) == 2 * 2 * 4                      # the baselines only: it has no models
    assert (root / "run_a" / "summary.md").read_text() == before                 # the owner's tables were not replaced
    assert "GPT tiny" not in (root / "run_a" / "summary_run_a_guest.md").read_text()


def test_the_sealed_test_set_was_never_opened(finished):
    root, cfg, path, _ = finished
    test_dir = root / "data" / "chunks" / "test"
    assert locked.is_sealed(test_dir) and locked.access_log(test_dir) == [] and locked.verify(test_dir) == []
    assert "passes" in study.plan(cfg)
    locked.open_locked(test_dir, reason="simulating a run that touches the test set", who="unit test")
    assert study.main(["--config", path, "--summary"]) == 0          # opened before the run started: not this run's doing


def test_memory_estimate_has_a_t_squared_and_a_vocabulary_term():
    m = dict(TINY)
    base = study.memory_estimate(1000, m, 300)
    B, T, D, L, H = 16, 16, 32, 1, 2
    assert base == 1000 * 16 + 4 * (B * T * D * L * 12 + B * H * T * T * L * 3 + B * T * 300 * 3)
    longer = study.memory_estimate(1000, {**m, "block_size": 32}, 300) - 16000
    assert longer > 2 * (base - 16000)                               # more than double: attention grows with T squared
    assert study.memory_estimate(1000, m, 4096) - base == 4 * B * T * (4096 - 300) * 3


def test_a_relative_output_path_stays_inside_the_lab(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "LAB", tmp_path)
    assert study.out_dir({"name": "n"}) == tmp_path / "artifacts" / "eval" / "n"
    assert study.out_dir({"name": "n", "out": "artifacts/eval/shared"}) == tmp_path / "artifacts" / "eval" / "shared"
    assert study.out_dir({"name": "n", "out": str(tmp_path / "elsewhere")}) == tmp_path / "elsewhere"


# ------------------------------------------------- weights kept (Phase 3.6)
def test_every_model_run_keeps_its_best_and_latest_weights(finished):
    """Phase 3 kept the best weights in memory only. Now each run leaves best.pt and latest.pt, tied to its tokenizer."""
    import torch
    from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
    from research.llm_lab.training import checkpointing as ck
    root, cfg, _, _ = finished
    result = json.loads((root / "run_a" / "arm_bytes_20KB_tiny.json").read_text())
    best = ck.load(result["checkpoints"]["best"])
    latest = ck.load(result["checkpoints"]["latest"])
    ck.check_tokenizer(best, study.dataset_dir(cfg) / "tokenizers" / "bytes.json")
    assert best["step"] == result["best_step"] and latest["step"] == result["steps_run"] and best["optimizer"] is None
    assert latest["metrics"]["stopped_by"] == result["stopped_by"] and latest["optimizer"]["state"]
    assert best["dataset"]["receipt_sha256"] and best["dataset"]["train_bytes"] == 20_000
    model = QuantMindNanoGPT(GPTConfig(**best["model_config"]))
    model.load_state_dict(best["state_dict"])                                     # loads into a freshly built model
    assert model.num_parameters() == result["model"]["parameters"]
    with pytest.raises(ck.CheckpointError, match="tokenizer mismatch"):
        ck.check_tokenizer(best, study.dataset_dir(cfg) / "tokenizers" / "bpe300.json")


def test_a_run_that_crashes_resumes_and_ends_as_if_it_never_stopped(finished, monkeypatch):
    root, cfg, _, _ = finished
    crashed, _ = make_config(root, "run_c")
    real = study.training_step
    calls = {"n": 0}

    def dies_at_step_30(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 31:                                                       # after the evaluation at step 20 was saved
            raise KeyboardInterrupt("power cut")
        return real(*args, **kwargs)

    monkeypatch.setattr(study, "training_step", dies_at_step_30)
    with pytest.raises(KeyboardInterrupt):
        study.run_arm(crashed, "bytes", 20_000, "tiny")
    monkeypatch.setattr(study, "training_step", real)
    resumed = study.run_arm(crashed, "bytes", 20_000, "tiny", resume=True)
    first = json.loads((root / "run_a" / "arm_bytes_20KB_tiny.json").read_text())
    strip = lambda history: [{k: v for k, v in row.items() if k != "train_seconds"} for row in history]
    assert resumed["checkpoints"]["resumed_from_step"] == 20
    assert strip(resumed["history"]) == strip(first["history"]) and resumed["steps_run"] == first["steps_run"]
    assert resumed["final"] == first["final"] and resumed["sample"] == first["sample"]
    assert resumed["memorisation"] == first["memorisation"] and resumed["best_step"] == first["best_step"]
