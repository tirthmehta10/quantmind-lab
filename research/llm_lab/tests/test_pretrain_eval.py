"""
eval/pretrain_eval.py: the Phase 4B evaluation helpers, on the CPU, with stub models whose answers are
known by construction and a tiny byte-token view.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_pretrain_eval.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from research.llm_lab.data import stream
from research.llm_lab.eval import corpus_eval as ce
from research.llm_lab.eval import pretrain_eval as pe
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.bpe import bytes_tokenizer

V = 257                                          # 256 bytes and end-of-text
CPU = torch.device("cpu")
COUNTING = "abcdefghijklmnopqrstuvwxy"           # every byte is the one before it plus 1


class Successor(torch.nn.Module):
    """Predicts token x + 1 after token x, almost surely: it 'knows' every counting sequence and nothing else."""

    def __init__(self, T: int = 32) -> None:
        super().__init__()
        self.cfg = SimpleNamespace(block_size=T, vocab_size=V)

    def forward(self, idx, targets=None):
        logits = torch.full((*idx.shape, V), -20.0)                               # (b, t, V)
        logits.scatter_(-1, ((idx + 1) % V).unsqueeze(-1), 20.0)
        return logits, None


class Uniform(torch.nn.Module):
    """Every token equally likely: ln V nats each."""

    def __init__(self, T: int = 32) -> None:
        super().__init__()
        self.cfg = SimpleNamespace(block_size=T, vocab_size=V)

    def forward(self, idx, targets=None):
        return torch.zeros(*idx.shape, V), None


@pytest.fixture()
def view(tmp_path):
    """Chunks in this stored order: counting, words, counting, too short, words; one shard."""
    texts = [COUNTING, "the company reported revenue growth", COUNTING, "ab", "net income decreased because"]
    rows = [{"id": f"{100 + i}#0", "cik": 100 + i, "year": 2019, "text": t} for i, t in enumerate(texts)]
    stream.write_parts(rows, tmp_path / "chunks", part_bytes=4000)
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", bytes_tokenizer(), shard_tokens=10_000)
    return stream.TokenStream(tmp_path / "tokens")


def test_chunk_starts_point_just_after_an_end_of_text(view):
    starts, (segment,) = pe.chunk_starts(view), view.segments()
    eot = bytes_tokenizer().eot_id
    assert starts[0] == 1 and all(segment[s - 1] == eot for s in starts)       # the leading EOT, then each closing EOT
    assert bytes(segment[starts[0]:starts[0] + 5].tolist()) == b"abcde"


def test_recall_on_chunks_reads_the_chosen_chunks_only(view):
    model = Successor()
    counting = pe.recall_on_chunks(model, view, np.array([0, 2]), 4, 8, CPU)
    assert counting == {"chunks": 2, "prompt_tokens": 4, "new_tokens": 8, "token_match": 1.0,
                        "mean_run_before_first_error": 8.0, "fully_reproduced": 2, "chunk_indices": [0, 2]}
    words = pe.recall_on_chunks(model, view, np.array([1, 3, 4]), 4, 8, CPU)
    assert words["chunk_indices"] == [1, 4]                                     # chunk 3 ("ab") is too short
    assert words["fully_reproduced"] == 0 and words["token_match"] < 0.5
    assert pe.recall_on_chunks(model, view, np.array([3]), 4, 8, CPU) == {"chunks": 0}


def test_loss_by_position_of_a_uniform_model_is_ln_v_everywhere(view):
    tok = bytes_tokenizer()
    byte_lengths = np.asarray([len(b) for b in tok.token_bytes] + [0] * len(tok.special_tokens))
    per = pe.loss_by_position(Uniform(T=8), view, CPU, byte_lengths, batch_size=3)
    (segment,) = view.segments()
    assert per["windows"] == len(np.arange(0, len(segment) - 8, 8))
    assert np.allclose(per["nats"], math.log(V))
    assert np.all((per["bytes"] > 0) & (per["bytes"] <= 1))                    # one byte per target, none for an EOT


def test_buckets_by_hand():
    per = {"nats": np.array([1.0, 2.0, 3.0, 4.0]), "bytes": np.array([1.0, 1.0, 2.0, 0.0])}
    assert pe.buckets(per, ((0, 1), (1, 4))) == [
        {"positions": [0, 0], "nats_per_token": 1.0, "bits_per_byte": round(1.0 / math.log(2), 4)},
        {"positions": [1, 3], "nats_per_token": 3.0, "bits_per_byte": round(9.0 / (3.0 * math.log(2)), 4)}]


def test_a_shorter_window_scores_with_its_own_stride(view):
    model, (segment,) = Successor(T=32), view.segments()
    cut = pe.gpt_scorer(model, CPU, block_size=8)(np.asarray(segment))
    assert np.array_equal(cut, ce.gpt_token_nll(model, np.asarray(segment), 8, 4, 64, CPU))
    assert cut[2:24].max() < 1e-6                                               # inside the counting chunk: certain


def test_selection_mask_drops_listed_companies_and_positions_inside_the_prefix():
    prefix = SimpleNamespace(chunk_cik=np.array([1, 2, 1, 3]), n_chunks=4)
    assert pe.selection_mask(prefix, [2], np.array([0, 7])).tolist() == [False, False, True, True]   # 7 is past the prefix


def test_final_path_prefers_the_kept_final_step(tmp_path):
    assert pe.final_path(3355, tmp_path) == tmp_path / "latest.pt"
    (tmp_path / "step_003355.pt").write_bytes(b"")
    assert pe.final_path(3355, tmp_path) == tmp_path / "step_003355.pt"


def test_same_weights():
    cfg = GPTConfig(vocab_size=V, block_size=8, n_embd=16, n_head=2, n_layer=1, ff_dim=32)
    torch.manual_seed(0)
    a = QuantMindNanoGPT(cfg)
    torch.manual_seed(0)
    b = QuantMindNanoGPT(cfg)
    torch.manual_seed(1)
    c = QuantMindNanoGPT(cfg)
    assert pe.same_weights(a, b) and not pe.same_weights(a, c)


def test_each_verdict_gets_one_kind_in_a_fixed_order():
    from research.llm_lab.bench.verify import CODES, Reason, Verdict

    def v(passed, *codes):
        return Verdict("QMB-000", passed, 1.0 if passed else 0.0, {}, [Reason(c, "") for c in codes])

    assert pe.kind_of(v(False, "context_overflow")) == "context overflow"
    assert pe.kind_of(v(True)) == "correct"
    assert pe.kind_of(v(False, "missing_evidence", "no_answer_line")) == "formatting error"        # format comes first
    assert pe.kind_of(v(False, "wrong_value", "hallucinated_answer")) == "unsupported claim"
    assert pe.kind_of(v(False, "missing_evidence", "scale_error")) == "numerical reasoning error"
    assert pe.kind_of(v(False, "fabricated_evidence")) == "evidence error"
    mapped = {c for members in pe.FAILURE_KINDS.values() for c in members}
    assert mapped | {"context_overflow"} == set(CODES)                       # every verifier code has exactly one kind
    assert sum(len(m) for m in pe.FAILURE_KINDS.values()) == len(mapped)


def test_moving_mean_by_hand():
    assert pe.moving_mean([2.0, 4.0, 6.0, 8.0], 2) == [2.0, 3.0, 5.0, 7.0]


def test_figures_are_written_from_a_run_report(tmp_path):
    import xml.etree.ElementTree as ET
    rows = [{"step": s, "loss": 8.3 - 0.01 * s, "grad_norm": 1.5 - 0.002 * s, "lr": 1e-3 * min(1, (s + 1) / 10),
             "seconds": 0.22} for s in range(100)]
    report = {"steps": rows, "history": [{"step": s, "dev_loss": 8.3 - 0.01 * s} for s in (0, 50, 100)],
              "run_config": {"batch_size": 4, "log_interval": 25}, "model_config": {"block_size": 2048}}
    curve = {"rows": [{"step": 0, "tokens_processed": 0, "bits_per_byte": 2.76}, {"step": 100, "tokens_processed": 819200,
                                                                                  "bits_per_byte": 1.5}]}
    phase4a = {"sustained": {"tokens_per_update": 8192, "rows": [[0.22 * (i + 1), 0.22] for i in range(60)]}}
    paths = pe.figures(report, curve, 0.94, phase4a, tmp_path)
    assert sorted(p.name for p in paths) == ["phase_4b_grad_norm.svg", "phase_4b_loss.svg", "phase_4b_lr.svg",
                                             "phase_4b_throughput.svg", "phase_4b_val_bpb.svg"]
    for path in paths:
        ET.fromstring(path.read_text())                                        # every file is well-formed SVG
    val_chart = (tmp_path / "phase_4b_val_bpb.svg").read_text()
    assert "n-gram: 0.940" in val_chart and "the n-gram fitted to the same 120 MB" in val_chart
    assert "Phase 4A" in (tmp_path / "phase_4b_throughput.svg").read_text()


# --------------------------------------------------------------------------- #
#  Inside the model: embeddings and attention
# --------------------------------------------------------------------------- #
@pytest.fixture()
def shards(tmp_path):
    """The same five chunks in shards of 40 tokens: three shards, so windows are drawn across shards."""
    texts = [COUNTING, "the company reported revenue growth", COUNTING, "ab", "net income decreased because"]
    rows = [{"id": f"{100 + i}#0", "cik": 100 + i, "year": 2019, "text": t} for i, t in enumerate(texts)]
    stream.write_parts(rows, tmp_path / "chunks", part_bytes=4000)
    stream.write_tokens(tmp_path / "chunks", tmp_path / "tokens", bytes_tokenizer(), shard_tokens=40)
    return stream.TokenStream(tmp_path / "tokens")


def test_input_counts_are_the_tokens_the_replayed_windows_read(shards):
    from research.llm_lab.training import coverage as cv
    assert len(shards.segments()) >= 2
    windows = cv.run_windows(shards, batch_size=3, block_size=8, updates=20, data_seed=11)
    segments = shards.segments()
    by_hand = np.zeros(V, dtype=np.int64)
    for shard, start in windows:                                             # x of a window: start .. start + T - 1
        by_hand += np.bincount(np.asarray(segments[shard][start:start + 8], dtype=np.int64), minlength=V)
    counts = pe.input_counts(shards, windows, block_size=8, vocab_size=V)
    assert counts.sum() == 20 * 3 * 8
    assert np.array_equal(counts, by_hand)


def test_embedding_change_separates_rows_only_the_decay_touched():
    torch.manual_seed(0)
    e0 = torch.randn(6, 4)
    counts = np.array([0, 5, 0, 200, 1, 50_000])
    e1 = e0 * 0.83                                                           # what decay alone leaves
    moved = torch.tensor([1, 3, 4, 5])
    e1[moved] += 0.5 * torch.randn(4, 4)                                     # the rows that were read also took steps
    out = pe.embedding_change(e0, e1, counts, factor=0.83)
    assert (out["ids_never_input"], out["ids_input"]) == (2, 4)
    assert out["never_input"]["factor_min"] == out["never_input"]["factor_max"] == 0.83
    assert out["never_input"]["largest_residual_relative"] < 1e-6
    assert [b["ids"] for b in out["input"]["by_reads"]] == [2, 1, 1]          # reads 1-99: 5 and 1; 100-9,999: 200; 10,000+: 50,000
    assert out["input"]["relative_change"]["p50"] > 0


def test_neighbours_are_ranked_by_cosine():
    tok = SimpleNamespace(encode=lambda w: {"a": [0], "b": [1], "c": [2], "d": [3], "ab": [0, 1]}[w],
                          decode=lambda ids: "abcd"[ids[0]])
    e = torch.tensor([[1.0, 0.0], [0.9, 0.1], [0.0, 2.0], [-1.0, 0.0]])
    out = pe.neighbours(e, tok, words=("a", "ab"), k=3)
    assert list(out) == ["a"]                                                # "ab" is two tokens: skipped
    assert [w for w, _ in out["a"]] == ["b", "c", "d"]
    assert out["a"][1][1] == 0.0 and out["a"][2][1] == -1.0


def test_the_manual_twin_has_the_same_weights_and_outputs():
    cfg = GPTConfig(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=2, ff_dim=32, dropout=0.0, attention="sdpa")
    torch.manual_seed(0)
    fused = QuantMindNanoGPT(cfg).eval()
    twin = pe.manual_twin(fused)
    x = torch.randint(0, 11, (2, 8), generator=torch.Generator().manual_seed(1))
    assert twin.cfg.attention == "manual" and fused.cfg.attention == "sdpa"
    assert torch.allclose(twin(x)[0], fused(x)[0], atol=1e-5)


def test_attention_profile_of_heads_that_cannot_choose():
    """With W_q = 0 every score is 0, so each query spreads its weight evenly over positions 0 .. t."""
    cfg = GPTConfig(vocab_size=11, block_size=8, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.0, attention="manual")
    torch.manual_seed(0)
    model = QuantMindNanoGPT(cfg).eval()
    with torch.no_grad():
        for head in model.blocks[0].attn.heads:
            head.query.weight.zero_()
    rows = pe.attention_profile(model, torch.randint(0, 11, (3, 8), generator=torch.Generator().manual_seed(1)))
    t = np.arange(1, 8)
    assert len(rows) == 2
    for r in rows:
        assert r["mean_distance"] == round(float(np.mean(t / 2)), 1) == 2.0
        for key in ("self", "previous", "first"):
            assert r[key] == pytest.approx(float(np.mean(1 / (t + 1))), abs=1e-4)
        assert r["within_16"] == pytest.approx(1.0) and r["beyond_256"] == 0.0
        assert r["entropy_bits"] == pytest.approx(float(np.mean(np.log2(t + 1))), abs=0.01)


def test_the_replay_of_a_one_window_run_reads_the_batch_runs_windows(shards):
    """Phase 4C: batch 1 drawn 4 at a time replays exactly the windows of batch 4, in order."""
    from research.llm_lab.training import coverage as cv
    model_cfg = SimpleNamespace(block_size=8)
    one = SimpleNamespace(batch_size=1, data_seed=1338, draw_size=4)
    four = SimpleNamespace(batch_size=4, data_seed=1338, draw_size=None)
    assert pe.replay(shards, model_cfg, one, 12) == pe.replay(shards, model_cfg, four, 3)
    assert pe.replay(shards, model_cfg, four, 3) == cv.run_windows(shards, 4, 8, 3, 1338)
    assert pe.replay(shards, model_cfg, one, 6) == pe.replay(shards, model_cfg, four, 2)[:6]     # stops inside a draw
    assert pe.replay(shards, model_cfg, SimpleNamespace(batch_size=1, data_seed=1338, draw_size=None), 4) != \
        pe.replay(shards, model_cfg, four, 1)                                      # without draw_size: other windows


def test_another_runs_figures_cannot_overwrite_phase_4b(monkeypatch):
    monkeypatch.setattr(pe, "CONFIG", pe.LAB / "configs" / "pretrain_nano_2048_b1.json")
    with pytest.raises(SystemExit, match="phase_4b"):
        pe.run_figures()


def test_first_windows_are_laid_end_to_end(shards):
    x = pe.first_windows(shards, T=8, n=5)
    first = np.asarray(shards.segments()[0], dtype=np.int64)
    assert x.shape == (5, 8)
    assert np.array_equal(x[0].numpy(), first[:8]) and np.array_equal(x[1].numpy(), first[8:16])


def test_decay_factor_is_the_product_of_the_schedule():
    cfg = SimpleNamespace(seed=0, batch_size=1, steps=10, learning_rate=0.1, min_lr=0.01, warmup_steps=2, weight_decay=0.5,
                          grad_clip=1.0, eval_interval=5, device="cpu", name="t")
    rates = [0.05, 0.1] + [0.01 + 0.5 * 0.09 * (1 + math.cos(math.pi * (s - 2) / 8)) for s in range(2, 10)]
    assert pe.decay_factor(cfg, 10) == pytest.approx(math.prod(1 - 0.5 * r for r in rates))
    assert pe.decay_factor(cfg, 0) == 1.0


def test_a_relative_out_folder_is_the_folder_it_names_not_one_inside_the_lab(tmp_path, monkeypatch):
    from pathlib import Path
    from research.llm_lab.training import scaling_study as ss
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pe, "OUT", Path("results") / "phase_x")          # as `--out results/phase_x` from the repository root
    wanted = tmp_path.resolve() / "results" / "phase_x"
    assert Path(pe.study()["out"]) == wanted
    assert ss.out_dir(pe.study()) == wanted and wanted.is_dir()
    assert not (pe.LAB / "results").exists()
