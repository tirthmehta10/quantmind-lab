"""
eval/phase_4c.py: the Phase 4C comparisons and the reconciliation of Phase 4B's scores, on the CPU, with a
tiny model and a tiny byte-token view.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_phase_4c.py
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from research.llm_lab.data import stream
from research.llm_lab.eval import phase_4c as p4
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.bpe import bytes_tokenizer
from research.llm_lab.training import pretrain as pt

TOK = bytes_tokenizer()
CPU = torch.device("cpu")


@pytest.fixture()
def view(tmp_path):
    texts = ["abcdefghijklmnopqrstuvwxy" * 3, "the company reported revenue growth in fiscal 2019",
             "net income decreased because of higher interest expense", "cash and cash equivalents were"]
    rows = [{"id": f"{100 + i}#0", "cik": 100 + i, "year": 2019, "text": t} for i, t in enumerate(texts)]
    stream.write_parts(rows, tmp_path / "chunks", part_bytes=4000)
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", TOK, shard_tokens=10_000)
    return stream.TokenStream(tmp_path / "tokens")


def test_window_scores_add_up_to_the_drivers_dev_loss(view):
    torch.manual_seed(0)
    model = QuantMindNanoGPT(GPTConfig(vocab_size=TOK.vocab_size, block_size=16, n_embd=16, n_head=2, n_layer=1,
                                       ff_dim=32)).eval()
    cfg = SimpleNamespace(eval_seed=2026, eval_batches=3, eval_batch_size=2)
    lengths = torch.tensor([len(b) for b in TOK.token_bytes] + [0])
    got = p4.window_scores(model, view, cfg, CPU, lengths, split=8)
    want = pt.dev_loss(model, view, cfg, CPU, lengths)
    assert got["windows"] == 6 and got["tokens"] == want["dev_tokens"] == 96
    assert got["loss_per_token"] == pytest.approx(want["dev_loss"], rel=1e-6)
    assert got["bits_per_byte"] == pytest.approx(want["dev_bits_per_byte"], rel=1e-6)
    lo, hi = got["bits_per_byte_positions_before_split"], got["bits_per_byte_positions_from_split"]
    assert min(lo, hi) <= got["bits_per_byte"] <= max(lo, hi)              # the whole is a byte-weighted mean of the halves
    assert got["standard_error_of_the_mean"] == pytest.approx(got["per_window_bits_per_byte_sd"] / 6 ** 0.5)


def report(batch: int, steps: int, every: int, dev, norms=None, warmup: int = 0) -> dict:
    """A run report reduced to what the comparison reads: T = 4, dev(step) at every `every` updates and at the end."""
    evaluated = sorted(set(range(0, steps, every)) | {steps})
    norms = norms if norms is not None else [0.5] * steps
    return {"run_config": {"batch_size": batch, "steps": steps, "grad_clip": 1.0, "warmup_steps": warmup},
            "model_config": {"block_size": 4},
            "history": [{"step": s, "dev_loss": dev(s), "dev_bits_per_byte": dev(s) / 3} for s in evaluated],
            "steps": [{"step": i, "loss": 2.0, "grad_norm": n, "lr": 1e-3} for i, n in enumerate(norms)]}


def test_dev_pairs_at_equal_tokens_and_at_equal_updates():
    a = report(4, 12, 4, lambda s: 10.0 - s)                         # 16 tokens per update
    b = report(1, 48, 4, lambda s: 10.0 - s / 4)                     # 4 tokens per update: the same loss at equal tokens
    pairs = p4.dev_pairs(a, b)
    assert [(r["step_a"], r["step_b"]) for r in pairs["equal_tokens"]] == [(4, 16), (8, 32), (12, 48)]
    assert all(r["tokens_a"] == r["tokens_b"] and r["b_minus_a"] == 0 for r in pairs["equal_tokens"])
    assert [(r["step_a"], r["step_b"]) for r in pairs["equal_updates"]] == [(4, 4), (8, 8), (12, 12)]
    assert [r["b_minus_a"] for r in pairs["equal_updates"]] == [3.0, 6.0, 9.0]          # a quarter of the tokens: behind


def test_matched_checkpoints_need_both_kept():
    a, b = report(4, 12, 4, lambda s: 1.0), report(1, 48, 4, lambda s: 1.0)
    pairs = p4.matched_steps(a, b, {4: "a4", 8: "a8", 12: "a12"}, {4: "b4", 8: "b8", 16: "b16", 48: "b48"})
    assert pairs == {"equal_tokens": [(4, 16), (12, 48)], "equal_updates": [(4, 4), (8, 8)]}


@pytest.mark.parametrize("ci, reading", [((-0.06, -0.04), "supports H-updates"), ((-0.02, 0.01), "supports H-tokens"),
                                         ((0.04, 0.05), "one sequence per update is worse"), ((-0.05, -0.01), "inconclusive"),
                                         ((-0.03, 0.03), "supports H-tokens")])
def test_the_pre_registered_reading_of_the_val_interval(ci, reading):
    assert p4.verdict_p1({"ci95": list(ci)}) == reading


def test_clipped_shares_by_both_definitions():
    norms = [2.0] * 3 + [0.5] * 3 + [0.5] * 2 + [1.5] * 1 + [1.5] * 3       # 12 updates, warm-up 3
    r = p4.clipping(report(1, 12, 4, lambda s: 1.0, norms=norms, warmup=3))
    assert r["clipped_updates"] == 7 and r["clipped_share_all"] == pytest.approx(7 / 12)
    assert r["clipped_share_by_third_after_warmup"] == [0.0, pytest.approx(1 / 3), 1.0]   # thirds of updates 3 to 11
    assert r["record"]["clipped_share_by_third"] == [pytest.approx(3 / 4), 0.0, 1.0]      # thirds of all 12


def test_malformed_figures_and_repetition_by_hand():
    text = "revenue increased $2.5.5 million, 1653,134 shares and 1,23 units; net income of $1,234.5 million rose 4%"
    m = p4.text_metrics(text, 30)
    assert m["malformed"] == 3                                     # 2.5.5, 1653,134, 1,23; $1,234.5 and 4% are well formed
    assert m["numbers"] == 6
    loop = p4.text_metrics("the company the company the company the company", 8)
    assert loop["fourgrams"] == 5 and loop["repeated_fourgrams"] == 5      # every 4-gram occurs more than once
    r = p4.rates([m, loop])
    assert r["numbers_per_100_tokens"] == pytest.approx(100 * 6 / 38)
    assert r["malformed_per_number"] == pytest.approx(3 / 6)


def test_a_comparison_names_the_lower_run_not_the_functions_first_argument():
    import numpy as np
    from research.llm_lab.eval import corpus_eval as ce
    cik = np.repeat(np.arange(6), 4)                                     # 6 companies, 4 chunks each
    ones = np.full(len(cik), 100)
    score_4b = ce.Score(np.full(len(cik), 80.0), ones, ones, cik)
    score_4c = ce.Score(np.full(len(cik), 70.0), ones, ones, cik)        # lower: Phase 4C is better
    d = p4.phase_4c_minus_4b(score_4c, score_4b)
    assert d["difference"] < 0 and d["ci95"][1] < 0
    assert d["phase_4c_lower"] and not d["phase_4b_lower"]
    assert "a_better" not in d and "b_better" not in d                  # in compare.json, "a" is Phase 4B
    assert p4.phase_4c_minus_4b(score_4b, score_4c)["phase_4b_lower"]


def test_the_paired_difference_by_prompt():
    row = lambda numbers: {"tokens": 100, "numbers": numbers, "malformed": 0, "bigrams": 1, "distinct_bigrams": 1,
                           "fourgrams": 1, "repeated_fourgrams": 0}
    a = {"p1": [row(2)], "p2": [row(4)], "p3": [row(6)]}
    b = {"p1": [row(1)], "p2": [row(3)], "p3": [row(5)]}           # one number fewer per 100 tokens on every prompt
    d = p4.paired_by_prompt(a, b, "numbers_per_100_tokens")
    assert d["difference"] == pytest.approx(-1.0) and d["ci95"] == [pytest.approx(-1.0), pytest.approx(-1.0)]
    assert d["prompts"] == 3


def test_coverage_with_replacement_grows_like_one_minus_e_to_the_minus_x(view):
    """Random windows reach new positions ever more slowly; one pass in order reaches them all by one pass."""
    from research.llm_lab.training import coverage as cv
    windows = cv.run_windows(view, 1, 8, 200, 1338)                     # 200 windows of 8: about 11 passes by count
    rows = p4.coverage_rows(cv.shard_lengths(view), windows, 8, view.n_tokens, points=4)
    measured = [r["with_replacement_measured"] for r in rows]
    assert measured == sorted(measured) and 0 < measured[0] <= measured[-1] <= 1
    assert [r["without_replacement"] for r in rows] == [1.0] * 4
    x = rows[0]["passes_by_count"]
    assert rows[0]["poisson_expectation"] == pytest.approx(1 - 2.718281828 ** -x, abs=1e-4)
    counts = cv.target_counts(cv.shard_lengths(view), windows, 8)
    assert measured[-1] == pytest.approx(sum(int((c > 0).sum()) for c in counts) / view.n_tokens, abs=1e-4)


def test_one_update_twice_from_a_file_is_identical_on_the_cpu(tmp_path):
    from dataclasses import asdict
    from research.llm_lab.training import checkpointing as ck
    cfg = GPTConfig(vocab_size=64, block_size=16, n_embd=16, n_head=2, n_layer=1, ff_dim=32)
    run = pt.PretrainConfig(batch_size=1, micro_batches=1, steps=10, warmup_steps=2, device="cpu")
    model = pt.build_model(cfg, run.seed, CPU)
    optimizer = pt.make_optimizer(model, pt.train_config(run))
    g = torch.Generator().manual_seed(0)
    x = torch.randint(0, 64, (1, 16), generator=g)                       # (1, T)
    y = torch.randint(0, 64, (1, 16), generator=g)                       # (1, T)
    pt.update(model, optimizer, x, y, 1e-3, run)                          # Adam has state to restore
    path = ck.save(tmp_path / "step_000001.pt", model=model, optimizer=optimizer, model_config=asdict(cfg), step=1,
                   metrics={}, tokenizer={"sha256": "ab"}, dataset={"receipt_sha256": "cd"})
    r = p4.update_twice(path, cfg, run, x, y, CPU)
    assert r["largest_weight_difference"] == 0.0
    assert r["loss"][0] == r["loss"][1] and r["grad_norm"][0] == r["grad_norm"][1]
    before = ck.load(path)["state_dict"]
    assert p4.largest_difference(before, ck.load(path)["state_dict"]) == 0.0           # the file itself is untouched
    moved = {k: v + (1.0 if k == next(iter(before)) else 0.0) for k, v in before.items()}
    assert p4.largest_difference(before, moved) == 1.0


def test_a_checkpoint_record_reads_it_safely_and_runs_it(tmp_path):
    from dataclasses import asdict
    from research.llm_lab.training import checkpointing as ck
    tok_path = tmp_path / "bpe.json"
    TOK.save(tok_path)
    cfg = GPTConfig(vocab_size=TOK.vocab_size, block_size=32, n_embd=16, n_head=2, n_layer=1, ff_dim=32)
    torch.manual_seed(0)
    path = tmp_path / "step_000004.pt"
    ck.save(path, model=QuantMindNanoGPT(cfg), model_config=asdict(cfg), step=4,
            metrics={"windows": {"windows": 4, "fingerprint": "ab"}}, tokenizer=ck.tokenizer_identity(tok_path, TOK.vocab_size),
            dataset={"receipt_sha256": "cd"})
    r = p4.file_record(path, TOK, CPU)
    assert r["step"] == 4 and r["logits_finite"] and r["windows"] == {"windows": 4, "fingerprint": "ab"}
    assert r["sha256"] == p4.sha256_of(path) and len(r["sha256"]) == 64 and r["dataset_receipt"] == "cd"
    assert isinstance(r["greedy_12"], str) and r["optimizer_states"] == 0
