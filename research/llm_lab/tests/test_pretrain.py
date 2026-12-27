"""
The Phase 4 pretraining driver (training/pretrain.py) and the dev exclusions
it relies on in data/stream.py (TokenStream(exclude_ciks=..., exclude_chunks=...)).

Everything runs on the CPU with a tiny model (V 257, T 16) and a tiny token
directory written to tmp_path: a byte tokenizer, train chunks of 12 companies,
dev chunks of 5 companies, two of them the excluded CIKs, and a selection
exclusion file shaped like data/leakage.py's.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_pretrain.py
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, fields, replace

import numpy as np
import pytest
import torch

from research.llm_lab.data import locked, stream
from research.llm_lab.models.gpt import GPTConfig, expected_parameter_count
from research.llm_lab.tokenizer.bpe import END_OF_TEXT, BPETokenizer, bytes_tokenizer
from research.llm_lab.training import checkpointing as ck
from research.llm_lab.training import pretrain as pt

CPU = torch.device("cpu")
EXCLUDED = (849399, 851968)                    # the two dev companies whose text is in QuantMind Bench (QMB-002, QMB-028)
TRAIN_CIKS = tuple(range(100, 112))
DEV_CIKS = (200, 201, 202, *EXCLUDED)
FILE_IDS = ("200#1", "202#3", "851968#0")      # chunk ids in the exclusion file; the last is also excluded by its company
MODEL = GPTConfig(vocab_size=257, block_size=16, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.1, attention="sdpa")


def quiet(*args, **kwargs) -> None:
    pass


def company_text(cik: int, i: int) -> str:
    return f"CIK{cik} filing part {i}: revenue rose {i % 7} percent; the company {cik} reported results. " * (3 + i % 4)


def records(ciks, per_company: int) -> list[dict]:
    rows = [{"id": f"{c}#{i}", "cik": c, "year": 2019, "text": company_text(c, i)} for c in ciks for i in range(per_company)]
    return sorted(rows, key=lambda r: stream.order_key("test", r["id"]))     # companies interleaved, as the real shuffle does


@pytest.fixture()
def dataset(tmp_path):
    """<tmp>/ds laid out like artifacts/datasets/pretrain/v1, plus <tmp>/exclusions.json."""
    root = tmp_path / "ds"
    tok = bytes_tokenizer()
    tok.save(root / "tokenizers" / "bytes.json")
    for split, ciks, n in (("train", TRAIN_CIKS, 6), ("dev", DEV_CIKS, 5)):
        stream.write_parts(records(ciks, n), root / "chunks" / split, part_bytes=4000)
        stream.write_tokens(root / "chunks" / split, root / "tokens" / "bytes" / split, tok, shard_tokens=3000)
    (tmp_path / "exclusions.json").write_text(json.dumps(
        {"schema": "quantmind-selection-exclusions/1", "pretrain_dev": {"ciks": [849399], "chunk_ids": list(FILE_IDS)}}))
    return root


def config(tmp_path, dataset, **kw) -> pt.PretrainConfig:
    base = dict(name="tiny", dataset=str(dataset), tokenizer="bytes", dev_exclude_ciks=[851968],
                dev_exclusions_file=str(tmp_path / "exclusions.json"), seed=3, data_seed=4, batch_size=4, micro_batches=2,
                steps=12, learning_rate=3e-3, min_lr=3e-4, warmup_steps=3, device="cpu", save_interval=4, log_interval=100,
                eval_interval=4, eval_batches=2, eval_batch_size=4, eval_seed=5, sample_prompt="CIK100 ", sample_tokens=6,
                smoke_steps=6, smoke_eval_interval=3, smoke_fixed_batch_steps=3, smoke_cpu_steps=2, answer_reserve=4,
                checkpoint_dir=str(tmp_path / "ckpt"), out_dir=str(tmp_path / "out"),
                smoke_checkpoint_dir=str(tmp_path / "smoke_ckpt"), smoke_out_dir=str(tmp_path / "smoke_out"))
    return pt.PretrainConfig(**{**base, **kw})


def rows(run: dict) -> list[tuple]:
    return [(r["step"], r["loss"], r["grad_norm"], r["lr"]) for r in run["state"]["steps"]]


# --------------------------------------------------------------------------- #
#  Training mechanics
# --------------------------------------------------------------------------- #
def test_the_first_loss_is_ln_v_plus_half_the_logit_variance(tmp_path, dataset):
    run = pt.train(MODEL, config(tmp_path, dataset), device=CPU, stop=1, say=quiet)
    expected = math.log(257) + MODEL.n_embd * 0.02 ** 2 / 2         # logits z = h . w with sum(h^2) = D, w ~ N(0, 0.02^2)
    assert run["state"]["steps"][0]["loss"] == pytest.approx(expected, abs=0.05)
    assert run["state"]["history"][0]["dev_loss"] == pytest.approx(expected, abs=0.05)
    assert [h["step"] for h in run["state"]["history"]] == [0, 1]              # every eval_interval (4) steps, and at the stop


def test_one_update_lowers_the_loss_on_a_fixed_batch(tmp_path, dataset):
    cfg = config(tmp_path, dataset, learning_rate=1e-2)
    data = pt.open_data(MODEL, cfg)
    model = pt.build_model(replace(MODEL, dropout=0.0), cfg.seed, CPU)
    optimizer = pt.make_optimizer(model, pt.train_config(cfg))
    x, y = data.train.batch(cfg.batch_size, MODEL.block_size, torch.Generator().manual_seed(0))   # (B, T)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        loss_before = model(x, y)[1].item()
    loss, grad_norm = pt.update(model, optimizer, x, y, cfg.learning_rate, cfg)        # two accumulated passes of 2
    with torch.no_grad():
        loss_after = model(x, y)[1].item()
    assert loss == pytest.approx(loss_before, rel=1e-5) and grad_norm > 0
    assert loss_after < loss_before
    assert all(not torch.equal(before[k], v) for k, v in model.state_dict().items() if k.endswith("weight"))


def test_save_then_load_gives_identical_logits(tmp_path, dataset):
    run = pt.train(MODEL, config(tmp_path, dataset), device=CPU, stop=4, say=quiet)
    x, _ = run["data"].dev.batch(2, MODEL.block_size, torch.Generator().manual_seed(0))
    model = run["model"].eval()
    for name in ("latest.pt", "best.pt"):
        loaded = pt.load_model(tmp_path / "ckpt" / name)
        assert not loaded.training and torch.equal(loaded(x)[0], model(x)[0])


def test_resuming_halfway_gives_exactly_the_uninterrupted_run(tmp_path, dataset):
    cfg = config(tmp_path, dataset)
    straight = pt.train(MODEL, cfg, device=CPU, stop=8, checkpoint_dir=tmp_path / "a", say=quiet)
    pt.train(MODEL, cfg, device=CPU, stop=4, checkpoint_dir=tmp_path / "b", say=quiet)
    torch.manual_seed(99), random.seed(99), np.random.seed(99)          # "another process": every generator moved elsewhere
    resumed = pt.train(MODEL, cfg, device=CPU, stop=8, resume_from=tmp_path / "b" / "latest.pt",
                       checkpoint_dir=tmp_path / "b", say=quiet)
    assert resumed["start"] == 4 and resumed["rows_before"] == 4
    assert rows(resumed) == rows(straight)                              # every loss, gradient norm and rate, bit for bit
    rates = [r[3] for r in rows(straight)]
    assert rates == [pt.lr_at(s, pt.train_config(cfg)) for s in range(8)] and len(set(rates)) == 8   # warm-up, then cosine
    a, b = straight["model"].state_dict(), resumed["model"].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    dev = lambda run: [(h["step"], h["dev_loss"]) for h in run["state"]["history"]]
    assert dev(resumed) == dev(straight)


# --------------------------------------------------------------------------- #
#  Phase 4C: the order of the windows (train.draw_size) and their fingerprint
# --------------------------------------------------------------------------- #
def test_without_draw_size_the_source_reads_what_batch_reads(tmp_path, dataset):
    """The Phase 4B path is unchanged: one batch(B, T) call per update and nothing else on the generator."""
    data = pt.open_data(MODEL, config(tmp_path, dataset))
    source = pt.WindowSource(data.train, 4, MODEL.block_size, None, torch.Generator().manual_seed(4))
    g = torch.Generator().manual_seed(4)
    for _ in range(5):
        x, y = source.next()                                                       # (4, T) each
        x0, y0 = data.train.batch(4, MODEL.block_size, g)
        assert torch.equal(x, x0) and torch.equal(y, y0)
    assert torch.equal(source.generator.get_state(), g.get_state()) and not source.grouped
    assert set(source.generators()) == {"batches"} and source.windows == 20


def test_one_window_per_update_from_draws_of_four_is_the_batch_runs_windows_in_order(tmp_path, dataset):
    data = pt.open_data(MODEL, config(tmp_path, dataset))
    four = pt.WindowSource(data.train, 4, MODEL.block_size, None, torch.Generator().manual_seed(4))
    one = pt.WindowSource(data.train, 1, MODEL.block_size, 4, torch.Generator().manual_seed(4))
    for _ in range(3):
        x4, y4 = four.next()                                                      # (4, T)
        for row in range(4):
            x1, y1 = one.next()                                                   # (1, T)
            assert torch.equal(x1[0], x4[row]) and torch.equal(y1[0], y4[row])
    assert one.fingerprint == four.fingerprint and one.windows == four.windows == 12 and len(one.fingerprint) == 64
    plain = pt.WindowSource(data.train, 1, MODEL.block_size, None, torch.Generator().manual_seed(4))
    for _ in range(12):
        plain.next()
    assert plain.fingerprint != four.fingerprint          # negative control: drawing one at a time is another sequence


def test_resuming_inside_a_draw_gives_exactly_the_uninterrupted_run(tmp_path, dataset):
    cfg = config(tmp_path, dataset, batch_size=1, micro_batches=1, draw_size=4, save_interval=5, eval_interval=5)
    straight = pt.train(MODEL, cfg, device=CPU, stop=12, checkpoint_dir=tmp_path / "a", say=quiet)
    pt.train(MODEL, cfg, device=CPU, stop=5, checkpoint_dir=tmp_path / "b", say=quiet)    # one draw of 4, one window of the next
    saved = ck.load(tmp_path / "b" / "latest.pt")
    assert saved["metrics"]["windows"]["used_in_draw"] == 1 and saved["metrics"]["windows"]["windows"] == 5
    assert set(saved["rng"]["generators"]) == {"batches", "batches_draw_start"}
    torch.manual_seed(99), random.seed(99), np.random.seed(99)          # "another process": every generator moved elsewhere
    resumed = pt.train(MODEL, cfg, device=CPU, stop=12, resume_from=tmp_path / "b" / "latest.pt",
                       checkpoint_dir=tmp_path / "b", say=quiet)
    assert rows(resumed) == rows(straight)                              # every loss, gradient norm and rate, bit for bit
    assert resumed["state"]["windows"] == straight["state"]["windows"]  # position and fingerprint
    a, b = straight["model"].state_dict(), resumed["model"].state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_the_run_reports_the_fingerprint_its_replay_computes(tmp_path, dataset):
    from research.llm_lab.training import coverage as cv
    cfg = config(tmp_path, dataset, batch_size=1, micro_batches=1, draw_size=4)
    run = pt.train(MODEL, cfg, device=CPU, stop=8, say=quiet)
    view, w = run["data"].train, run["state"]["windows"]
    replayed = cv.run_windows(view, 1, MODEL.block_size, 8, cfg.data_seed, draw_size=4)
    assert w["windows"] == 8 and w["fingerprint"] == cv.fingerprint(view, replayed, MODEL.block_size)
    assert replayed == cv.run_windows(view, 4, MODEL.block_size, 2, cfg.data_seed)     # the B = 4 run's windows, in order
    report = pt.run_report(run, MODEL, cfg)
    assert report["windows"]["fingerprint"] == w["fingerprint"]


def test_draw_size_must_be_a_multiple_of_the_batch_and_belongs_to_the_run(tmp_path, dataset):
    with pytest.raises(ValueError, match="multiple of batch_size"):
        pt.validate(MODEL, config(tmp_path, dataset, batch_size=2, micro_batches=1, draw_size=3))
    assert "draw_size" in pt.RESUME_KEYS
    cfg = config(tmp_path, dataset, batch_size=1, micro_batches=1, draw_size=4)
    pt.train(MODEL, cfg, device=CPU, stop=4, say=quiet)
    with pytest.raises(ck.CheckpointError, match="draw_size"):
        pt.train(MODEL, replace(cfg, draw_size=None), device=CPU, stop=8, resume_from=tmp_path / "ckpt" / "latest.pt",
                 say=quiet)


def test_a_checkpoint_from_before_the_fingerprint_resumes_without_one(tmp_path, dataset):
    data = pt.open_data(MODEL, config(tmp_path, dataset))
    source = pt.WindowSource(data.train, 4, MODEL.block_size, None, torch.Generator().manual_seed(4))
    source.restore(None, step=7)                                        # a Phase 4B checkpoint keeps no position
    assert source.windows == 28 and source.fingerprint is None
    source.next()
    assert source.windows == 32 and source.fingerprint is None          # never a fingerprint that misses the first legs


def test_negative_control_a_resume_with_another_data_stream_differs(tmp_path, dataset):
    """Weights and optimizer alone are not enough: the data generator's state must come back too."""
    cfg = config(tmp_path, dataset)
    straight = pt.train(MODEL, cfg, device=CPU, stop=8, checkpoint_dir=tmp_path / "a", say=quiet)
    pt.train(MODEL, cfg, device=CPU, stop=4, checkpoint_dir=tmp_path / "b", say=quiet)
    payload = ck.load(tmp_path / "b" / "latest.pt")
    payload["rng"]["generators"]["batches"] = torch.Generator().manual_seed(123).get_state()
    torch.save(payload, tmp_path / "b" / "tampered.pt")
    resumed = pt.train(MODEL, cfg, device=CPU, stop=8, resume_from=tmp_path / "b" / "tampered.pt",
                       checkpoint_dir=tmp_path / "c", say=quiet)
    assert rows(resumed)[:4] == rows(straight)[:4] and rows(resumed)[4:] != rows(straight)[4:]


def test_a_checkpoint_of_another_run_is_refused(tmp_path, dataset):
    cfg = config(tmp_path, dataset)
    pt.train(MODEL, cfg, device=CPU, stop=4, say=quiet)
    latest = tmp_path / "ckpt" / "latest.pt"
    with pytest.raises(ck.CheckpointError, match="learning_rate"):
        pt.train(MODEL, replace(cfg, learning_rate=1e-2), device=CPU, stop=8, resume_from=latest, say=quiet)
    with pytest.raises(ck.CheckpointError, match="model"):
        pt.train(replace(MODEL, n_layer=2), cfg, device=CPU, stop=8, resume_from=latest, say=quiet)
    with pytest.raises(ck.CheckpointError, match="micro_batches"):
        pt.train(MODEL, replace(cfg, micro_batches=1), device=CPU, stop=8, resume_from=latest, say=quiet)
    original = (tmp_path / "exclusions.json").read_text()
    doc = json.loads(original)
    doc["pretrain_dev"]["chunk_ids"].append("201#2")
    (tmp_path / "exclusions.json").write_text(json.dumps(doc))
    with pytest.raises(ck.CheckpointError, match="dev exclusions differ"):
        pt.train(MODEL, cfg, device=CPU, stop=8, resume_from=latest, say=quiet)
    (tmp_path / "exclusions.json").write_text(original)
    BPETokenizer([], info={"note": "another file, same vocabulary"}).save(dataset / "tokenizers" / "bytes.json")
    with pytest.raises(ck.CheckpointError, match="tokenizer mismatch"):
        pt.train(MODEL, cfg, device=CPU, stop=8, resume_from=latest, say=quiet)


def test_non_finite_values_stop_the_run_and_keep_the_last_good_checkpoint(tmp_path, dataset, monkeypatch):
    cfg = config(tmp_path, dataset)
    real_update, real_build = pt.update, pt.build_model
    calls = []

    def norm_goes_infinite(*args, **kwargs):
        loss, norm = real_update(*args, **kwargs)
        calls.append(loss)
        return (loss, float("inf")) if len(calls) == 6 else (loss, norm)      # the update of step 5

    monkeypatch.setattr(pt, "update", norm_goes_infinite)
    with pytest.raises(FloatingPointError, match="gradient norm is inf"):
        pt.train(MODEL, cfg, device=CPU, stop=8, say=quiet)
    assert ck.load(tmp_path / "ckpt" / "latest.pt")["step"] == 4                # the save before the bad step survives

    monkeypatch.setattr(pt, "update", lambda *args, **kwargs: (float("nan"), 1.0))
    with pytest.raises(FloatingPointError, match="loss is nan"):
        pt.train(MODEL, cfg, device=CPU, stop=8, checkpoint_dir=tmp_path / "nan", say=quiet)
    assert not (tmp_path / "nan" / "latest.pt").exists()

    def poisoned(*args, **kwargs):
        model = real_build(*args, **kwargs)
        with torch.no_grad():
            model.lm_head.bias[0] = float("nan")
        return model

    monkeypatch.setattr(pt, "update", real_update)
    monkeypatch.setattr(pt, "build_model", poisoned)
    with pytest.raises(FloatingPointError, match="dev loss is nan"):
        pt.train(MODEL, cfg, device=CPU, stop=8, checkpoint_dir=tmp_path / "poisoned", say=quiet)
    assert not (tmp_path / "poisoned" / "best.pt").exists()


def test_evaluation_scores_the_same_windows_and_never_moves_the_training_stream(tmp_path, dataset):
    cfg = config(tmp_path, dataset)
    data = pt.open_data(MODEL, cfg)
    model = pt.build_model(MODEL, cfg.seed, CPU).train()
    batches = torch.Generator().manual_seed(cfg.data_seed)
    before, global_before = batches.get_state().clone(), torch.get_rng_state().clone()
    lengths = torch.arange(257) % 3 + 1                                          # (V,) uneven bytes per token, so tokens != bytes
    lengths[data.tokenizer.eot_id] = 0
    first = pt.dev_loss(model, data.dev, cfg, CPU, lengths)
    assert pt.dev_loss(model, data.dev, cfg, CPU, lengths) == first and model.training
    assert torch.equal(batches.get_state(), before) and torch.equal(torch.get_rng_state(), global_before)
    # By hand: the same windows, and the bytes each target token stands for.
    g = torch.Generator().manual_seed(cfg.eval_seed)
    nats = tokens = text_bytes = 0
    model.eval()
    with torch.no_grad():
        for _ in range(cfg.eval_batches):
            x, y = data.dev.batch(cfg.eval_batch_size, MODEL.block_size, g)
            logp = torch.log_softmax(model(x)[0], dim=-1)                       # (b, T, V)
            nats -= logp.gather(-1, y.unsqueeze(-1)).sum().item()
            tokens += y.numel()
            text_bytes += int(lengths[y].sum())
    assert first["dev_tokens"] == tokens and first["dev_loss"] == pytest.approx(nats / tokens, rel=1e-6)
    assert first["dev_bits_per_byte"] == pytest.approx(nats / (math.log(2) * text_bytes), rel=1e-6)


def test_greedy_generation_takes_the_argmax_and_restores_the_mode(tmp_path, dataset):
    tokenizer = pt.open_data(MODEL, config(tmp_path, dataset)).tokenizer
    model = pt.build_model(MODEL, 0, CPU).train()
    out = pt.generate_text(model, tokenizer, "CIK100 revenue", 20, CPU)          # 14 + 20 tokens: the window of 16 slides
    assert model.training and len(out["new_ids"]) == 20 and out["text"] == tokenizer.decode(out["new_ids"])
    ids = tokenizer.encode("CIK100 revenue")
    model.eval()
    with torch.no_grad():
        for new in out["new_ids"]:
            logits, _ = model(torch.tensor([ids[-MODEL.block_size:]]))
            assert new == int(logits[0, -1].argmax())
            ids.append(new)
    sampled = pt.generate_text(model.train(), tokenizer, "CIK100 ", 5, CPU, temperature=0.8, seed=1)
    assert sampled == pt.generate_text(model, tokenizer, "CIK100 ", 5, CPU, temperature=0.8, seed=1) and model.training


# --------------------------------------------------------------------------- #
#  Dev exclusions (data/stream.py and the driver)
# --------------------------------------------------------------------------- #
def rebuild(full: stream.TokenStream, keep: np.ndarray) -> np.ndarray:
    """[EOT] + the kept chunks in order, cut straight from the unfiltered stream: an independent version of the filter."""
    flat, out, position = full.array(), [full.array()[:1]], 1
    for n, k in zip(full.chunk_tokens, keep):
        if k:
            out.append(flat[position:position + n])
        position += int(n)
    return np.concatenate(out)


def test_excluding_companies_removes_exactly_their_chunks(dataset):
    directory = dataset / "tokens" / "bytes" / "dev"
    full = stream.TokenStream(directory)
    view = stream.TokenStream(directory, exclude_ciks=EXCLUDED)
    drop = np.isin(full.chunk_cik, EXCLUDED)
    assert drop.sum() == 10 and view.n_chunks == full.n_chunks - 10 and not np.isin(view.chunk_cik, EXCLUDED).any()
    assert (view.excluded["chunks"], view.excluded["tokens"], view.excluded["bytes"]) == (
        10, int(full.chunk_tokens[drop].sum()), int(full.chunk_bytes[drop].sum()))
    assert {c: v["chunks"] for c, v in view.excluded["ciks"].items()} == {"849399": 5, "851968": 5}
    texts = [r["text"] for r in stream.iter_chunks(dataset / "chunks" / "dev")]
    pieces = []
    for segment in view.segments():
        assert segment[0] == segment[-1] == 256                                  # each segment is [EOT] chunk [EOT] ... [EOT]
        pieces += bytes_tokenizer().decode(segment[1:].tolist()).split(END_OF_TEXT)[:-1]
    assert pieces == [t for t, d in zip(texts, drop) if not d]                  # the kept chunks, whole and in order
    assert np.array_equal(view.array(), rebuild(full, ~drop))
    assert view.n_tokens == len(view.segments()) + int(view.chunk_tokens.sum())
    haystack = [seg.astype(np.uint16).tobytes() for seg in view.segments()]
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        x, y = view.batch(8, 32, g)
        for row in torch.cat([x, y[:, -1:]], dim=1).numpy().astype(np.uint16):
            assert any(row.tobytes() in h for h in haystack)                    # every window lies in the kept text


def test_excluding_positions_counts_a_chunk_named_twice_once(dataset):
    directory = dataset / "tokens" / "bytes" / "dev"
    full = stream.TokenStream(directory)
    by_cik = full.chunk_cik == 851968
    others = np.flatnonzero(~by_cik)[[0, 3]]
    named = [int(others[0]), int(others[1]), int(np.flatnonzero(by_cik)[0])]   # two plain chunks and one of the company
    view = stream.TokenStream(directory, exclude_ciks=[851968], exclude_chunks=named)
    drop = by_cik.copy()
    drop[others] = True
    assert view.excluded["chunks"] == int(drop.sum()) == 7
    p = view.excluded["positions"]
    assert (p["requested"], p["in_view"], p["chunks"], p["also_excluded_by_cik"]) == (3, 3, 3, 1)
    assert np.array_equal(view.chunk_bytes, full.chunk_bytes[~drop]) and np.array_equal(view.array(), rebuild(full, ~drop))


def test_without_exclusions_nothing_changes_and_nothing_is_copied(dataset):
    directory = dataset / "tokens" / "bytes" / "dev"
    plain = stream.TokenStream(directory)
    for empty in (None, [], ()):
        view = stream.TokenStream(directory, exclude_ciks=empty, exclude_chunks=empty)
        assert np.array_equal(view.array(), plain.array())
        for name in ("chunk_tokens", "chunk_bytes", "chunk_cik", "chunk_shard"):
            assert np.array_equal(getattr(view, name), getattr(plain, name))
        assert all(isinstance(m, np.memmap) for m in view._maps)                # still memory-mapped
        assert view.excluded["chunks"] == 0 and view.excluded["ciks"] == {} and view.excluded["positions"]["requested"] == 0
    absent = stream.TokenStream(directory, exclude_ciks=[999])                  # a company that is not there: reported as 0
    assert absent.n_chunks == plain.n_chunks and absent.excluded["ciks"]["999"]["chunks"] == 0


def test_the_budget_picks_the_prefix_before_anything_is_removed(dataset):
    directory = dataset / "tokens" / "bytes" / "dev"
    total = len(np.load(directory / "chunks.npz")["bytes"])
    prefix = stream.TokenStream(directory, budget_bytes=4000)
    view = stream.TokenStream(directory, budget_bytes=4000, exclude_ciks=EXCLUDED)
    keep = ~np.isin(prefix.chunk_cik, EXCLUDED)
    assert 0 < keep.sum() < prefix.n_chunks < total                             # the prefix holds excluded chunks, and is a prefix
    assert np.array_equal(view.chunk_bytes, prefix.chunk_bytes[keep]) and np.array_equal(view.chunk_cik, prefix.chunk_cik[keep])
    beyond = stream.TokenStream(directory, budget_bytes=4000, exclude_chunks=[total - 1])
    assert beyond.excluded["positions"]["in_view"] == 0 and beyond.n_chunks == prefix.n_chunks
    for bad in ([total], [-1]):
        with pytest.raises(ValueError, match="between 0 and"):
            stream.TokenStream(directory, exclude_chunks=bad)
    with pytest.raises(ValueError, match="every chunk"):
        stream.TokenStream(directory, exclude_ciks=DEV_CIKS)


def test_chunk_ids_become_positions_only_when_the_files_line_up(tmp_path, dataset):
    chunks, tokens = dataset / "chunks" / "dev", dataset / "tokens" / "bytes" / "dev"
    ids = [r["id"] for r in stream.iter_chunks(chunks)]
    positions, counts = pt.chunk_positions(chunks, tokens, [ids[4], ids[0], ids[7]])
    assert positions.tolist() == [0, 4, 7]
    assert counts == {"requested": 3, "found": 3, "in_token_files": 3, "beyond_token_files": 0}
    with pytest.raises(ValueError, match="name no chunk"):
        pt.chunk_positions(chunks, tokens, ["nobody_2019.htm#00001"])
    moved = list(stream.iter_chunks(chunks))
    stream.write_parts(moved[1:] + moved[:1], tmp_path / "rotated", part_bytes=4000)     # the same chunks in another order
    with pytest.raises(ValueError, match="built from other chunk files"):
        pt.chunk_positions(tmp_path / "rotated", tokens, [ids[0]])
    stream.write_tokens(chunks, tmp_path / "short", bytes_tokenizer(), budget_bytes=2000)  # token files for a prefix only
    positions, counts = pt.chunk_positions(chunks, tmp_path / "short", [ids[0], ids[-1]])
    assert positions.tolist() == [0] and counts["beyond_token_files"] == 1


def test_the_driver_never_selects_on_excluded_dev_chunks(tmp_path, dataset):
    cfg = config(tmp_path, dataset)
    data = pt.open_data(MODEL, cfg)
    ex = data.exclusions
    assert ex["ciks"] == list(EXCLUDED) and ex["config_ciks"] == [851968] and ex["file"]["ciks"] == [849399]
    assert ex["ids"] == {"requested": 3, "found": 3, "in_token_files": 3, "beyond_token_files": 0}
    assert ex["removed"]["chunks"] == 12 and ex["removed"]["positions"]["also_excluded_by_cik"] == 1     # 5 + 5 + 3 - 1
    full = stream.TokenStream(dataset / "tokens" / "bytes" / "dev")
    ids = [r["id"] for r in stream.iter_chunks(dataset / "chunks" / "dev")]
    drop = np.isin(full.chunk_cik, EXCLUDED) | np.isin(ids, FILE_IDS)          # computed here from the ids themselves
    assert np.array_equal(data.dev.chunk_cik, full.chunk_cik[~drop]) and np.array_equal(data.dev.array(), rebuild(full, ~drop))
    pt.train(MODEL, cfg, device=CPU, stop=4, say=quiet)
    best = ck.load(tmp_path / "ckpt" / "best.pt")
    assert best["metrics"]["selection"]["exclusions"]["removed"]["chunks"] == 12
    assert best["dataset"]["dev_exclusions"]["file"]["sha256"] == ck.file_sha256(tmp_path / "exclusions.json")
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pt.open_data(MODEL, replace(cfg, dev_exclusions_file=str(tmp_path / "missing.json")))
    only = pt.open_data(MODEL, replace(cfg, dev_exclusions_file=None))           # no file: only the configured company
    assert only.exclusions["ciks"] == [851968] and only.exclusions["removed"]["chunks"] == 5


def test_the_driver_cannot_open_a_sealed_split(tmp_path, dataset):
    locked.seal(dataset / "chunks" / "dev", note="unit test")
    with pytest.raises(locked.LockedError):
        pt.open_data(MODEL, config(tmp_path, dataset))
    other = tmp_path / "other"
    other.mkdir()
    ds = other / "ds"
    tok = bytes_tokenizer()
    tok.save(ds / "tokenizers" / "bytes.json")
    for split, ciks in (("train", TRAIN_CIKS), ("dev", DEV_CIKS)):
        stream.write_parts(records(ciks, 3), ds / "chunks" / split, part_bytes=4000)
        stream.write_tokens(ds / "chunks" / split, ds / "tokens" / "bytes" / split, tok, shard_tokens=3000)
    locked.seal(ds / "tokens" / "bytes" / "dev", note="unit test")
    with pytest.raises(locked.LockedError):
        pt.open_data(MODEL, config(tmp_path, ds))


# --------------------------------------------------------------------------- #
#  Configuration, devices, guards on the command line
# --------------------------------------------------------------------------- #
def test_the_real_config_is_the_readiness_setup():
    model_cfg, cfg = pt.load_config(pt.DEFAULT_CONFIG)
    assert asdict(model_cfg) == {"vocab_size": 4096, "block_size": 2048, "n_embd": 128, "n_head": 4, "n_layer": 4, "ff_dim": 512,
                                 "dropout": 0.0, "attention": "sdpa", "position": "learned", "tie_weights": False,
                                 "checkpoint": False}
    assert expected_parameter_count(model_cfg)["total"] == 2_106_624           # PHASE_4_READINESS.md, section 3
    assert sorted(cfg.dev_exclude_ciks) == list(EXCLUDED) and cfg.dev_exclusions_file.endswith("selection_exclusions.json")
    assert (cfg.precision, cfg.device, cfg.fallback_device, cfg.tokenizer, cfg.answer_reserve) == ("fp32", "mps", "cpu", "bpe4096", 128)
    assert cfg.batch_size % cfg.micro_batches == 0 and cfg.batch_size * model_cfg.block_size == 8192
    assert pt.plan_smoke(cfg.smoke_steps, cfg.smoke_fixed_batch_steps, cfg.smoke_cpu_steps)["total"] <= pt.SMOKE_MAX_STEPS


def test_the_config_round_trips_and_mistakes_are_refused(tmp_path, dataset):
    cfg = config(tmp_path, dataset)
    path = pt.save_config(tmp_path / "c.json", MODEL, cfg)
    assert pt.load_config(path) == (MODEL, cfg)
    assert set().union(*pt.SECTIONS.values()) | {"name"} == {f.name for f in fields(pt.PretrainConfig)}
    raw = json.loads(path.read_text())
    edits = ((lambda d: d["train"].update(learning_rte=1), "learning_rte"),
             (lambda d: d.update(trian={}), "trian"),
             (lambda d: d["train"].update(precision="bf16"), "only fp32"),
             (lambda d: d["train"].update(batch_size=5), "cannot be split"))
    for edit, match in edits:
        doc = json.loads(json.dumps(raw))
        edit(doc)
        (tmp_path / "bad.json").write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=match):
            pt.load_config(tmp_path / "bad.json")


def test_smoke_refuses_more_than_50_optimizer_steps(tmp_path, dataset):
    path = pt.save_config(tmp_path / "tiny.json", MODEL, config(tmp_path, dataset))
    with pytest.raises(SystemExit, match="the limit is 50"):
        pt.main(["--config", str(path), "--smoke", "--steps", "51"])
    assert not (tmp_path / "smoke_ckpt").exists() and not (tmp_path / "smoke_out").exists()     # refused before anything ran
    assert pt.plan_smoke(20, 10, 3)["total"] == 43
    assert pt.plan_smoke(24, 11, 3)["total"] == 50                              # 24 + 12 + 11 + 3: exactly the limit is allowed
    with pytest.raises(SystemExit, match="the limit is 50"):
        pt.plan_smoke(25, 10, 3)                                                # 25 + 13 + 10 + 3 = 51
    with pytest.raises(SystemExit, match="approval"):
        pt.main(["--config", str(path), "--steps", "51"])                       # a plain run that long needs the owner


def test_mps_requested_falls_back_to_cpu_when_it_is_not_available(tmp_path, dataset, monkeypatch):
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    device, note = pt.pick_device("mps", "cpu")
    assert device == CPU and "MPS is not available" in note
    assert pt.pick_device("cpu", "cpu") == (CPU, None)
    with pytest.raises(SystemExit, match="no fallback_device"):
        pt.pick_device("mps", None)
    path = pt.save_config(tmp_path / "tiny.json", MODEL, config(tmp_path, dataset, device="mps"))
    assert pt.main(["--config", str(path), "--steps", "2", "--report", str(tmp_path / "report.json")]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["device"] == "cpu" and "MPS is not available" in report["device_note"]
    assert len(report["steps_run_here"]) == 2 and all(math.isfinite(r["loss"]) for r in report["steps"])
    assert math.isfinite(report["dev_without_exclusions_at_stop"]["dev_loss"])


def test_progress_figures_by_hand(tmp_path, dataset):
    cfg = config(tmp_path, dataset, log_interval=2, eval_interval=4)
    rows = [{"step": s, "loss": loss, "seconds": t} for s, loss, t in ((0, 9.0, 3.0), (1, 2.0, 1.0), (2, 4.0, 3.0))]
    p = pt.progress(rows, step=2, stop=12, cfg=cfg, tokens_per_update=64, wall=30.0, history=[{"step": 0, "eval_seconds": 5.0}])
    assert p["updates_averaged"] == 2 and p["mean_loss"] == 3.0 and p["perplexity"] == pytest.approx(math.exp(3.0))  # last 2
    assert p["tokens_processed"] == 3 * 64 and p["tokens_per_second"] == 32.0                       # 64 tokens / 2.0 s
    assert p["seconds_left"] == 9 * 2.0 + 3 * 5.0        # updates 3..11 at 2 s, and evaluations at steps 4, 8 and 12 at 5 s
    assert pt.clock(75) == "1:15" and pt.clock(3725) == "1:02:05" and pt.perplexity(800.0) == float("inf")


def test_the_history_records_perplexity_tokens_memory_and_wall_time(tmp_path, dataset):
    lines = []
    run = pt.train(MODEL, config(tmp_path, dataset, log_interval=3), device=CPU, stop=8, say=lines.append)
    for h in run["state"]["history"]:
        assert h["dev_perplexity"] == pytest.approx(math.exp(h["dev_loss"])) and h["tokens_processed"] == h["step"] * 4 * 16
    walls = [h["wall_seconds"] for h in run["state"]["history"]]
    assert walls == sorted(walls) and run["state"]["wall_seconds"] >= walls[-1]
    assert all(r["mps_allocated_mb"] is None and r["mps_driver_mb"] is None for r in run["state"]["steps"])   # CPU: no MPS figures
    assert any("tokens/s" in line and "left" in line and "perplexity" in line for line in lines)


def test_main_keeps_step_checkpoints_and_never_overwrites_a_run(tmp_path, dataset):
    path = pt.save_config(tmp_path / "tiny.json", MODEL, config(tmp_path, dataset))
    args = ["--config", str(path), "--device", "cpu", "--report", str(tmp_path / "r.json")]
    assert pt.main(args + ["--steps", "6", "--keep-every", "4"]) == 0
    ckpt = tmp_path / "ckpt"
    assert sorted(p.name for p in ckpt.glob("step_*.pt")) == ["step_000004.pt", "step_000006.pt"]   # every 4th, and the last
    kept = ck.load(ckpt / "step_000004.pt")
    assert kept["step"] == 4 and kept["optimizer"] is not None and "batches" in kept["rng"]["generators"]   # the full state
    before = {p.name: p.read_bytes() for p in ckpt.glob("*.pt")}
    with pytest.raises(SystemExit, match="would overwrite"):
        pt.main(args + ["--steps", "6"])                                         # a fresh run into a run's directory
    assert {p.name: p.read_bytes() for p in ckpt.glob("*.pt")} == before
    assert pt.main(args + ["--resume", "--steps", "8"]) == 0                    # continuing that run is allowed
    assert ck.load(ckpt / "latest.pt")["step"] == 8 and ck.load(ckpt / "step_000006.pt")["step"] == 6
    with pytest.raises(SystemExit, match="at least 1"):
        pt.main(args + ["--keep-every", "0"])


def test_prompt_fit_keeps_the_answer_reserve_free():
    from research.llm_lab.bench import robustness, schema, supplement
    tok = bytes_tokenizer()                                                     # one token per byte
    scenarios = schema.load_scenarios() + supplement.load()[0] + robustness.load()[0]
    lengths = [len((schema.render_prompt(s) + "\n\nAnswer: ").encode("utf-8")) for s in scenarios]
    longest, at_max = max(lengths), lengths.count(max(lengths))
    edge = pt.prompt_fit(tok, longest + 128, 128)                               # the longest prompt plus its answer fill the window
    assert edge["limit"] == longest and edge["all_fit"] and edge["all"]["margin_tokens"] == 0
    assert (edge["all"]["n"], edge["all"]["max"], edge["all"]["fit"]) == (len(lengths), longest, len(lengths))
    short = pt.prompt_fit(tok, longest + 127, 128)                              # one token short for the answer
    assert not short["all_fit"] and short["all"]["fit"] == len(lengths) - at_max and short["all"]["margin_tokens"] == -1


# --------------------------------------------------------------------------- #
#  The smoke procedure, end to end, on the CPU
# --------------------------------------------------------------------------- #
def test_the_smoke_procedure_end_to_end_on_cpu(tmp_path, dataset):
    from research.llm_lab.bench import robustness, schema, supplement
    result = pt.smoke(MODEL, config(tmp_path, dataset), steps=6, device=CPU, in_process=True, say=quiet)
    assert result["passed"], {k: v for k, v in result["checks"].items() if not v["pass"]}
    res = result["resume"]
    assert res["steps_compared"] == [3, 4, 5] and res["max_abs_loss_diff"] == 0.0 and res["bit_exact"]   # exact on the CPU
    assert result["reload"]["max_abs_logit_diff_same_device"] == 0.0
    assert result["cpu"]["max_abs_loss_diff_vs_straight"] == 0.0               # same device, same start: the same losses
    assert result["steps_taken"] == {"straight": 6, "resumed": 3, "fixed_batch": 3, "cpu": 2, "total": 14, "planned": 14, "limit": 50}
    assert result["dev"]["exclusions"]["removed"]["chunks"] == 12
    assert all(math.isfinite(result["dev"][k]["dev_loss"]) for k in ("with_exclusions", "companies_only", "without_exclusions"))
    n = len(schema.load_scenarios()) + len(supplement.load()[0]) + len(robustness.load()[0])
    assert result["prompt_fit"]["all"]["n"] == n and not result["prompt_fit"]["all_fit"]   # a 16-token window fits no prompt
    assert 0 <= result["seconds_awake"] <= result["seconds_total"] + 0.5
    out = tmp_path / "smoke_out"
    assert json.loads((out / "smoke.json").read_text())["passed"] and "readiness smoke test" in (out / "smoke.md").read_text()
    tables, rows = [], []                                                       # cells per row, table by table
    for line in (out / "smoke.md").read_text().splitlines() + [""]:
        if line.startswith("|"):
            rows.append(len(re.split(r"(?<!\\)\|", line)) - 2)                  # an escaped \| stays inside its cell
        elif rows:
            tables.append(rows)
            rows = []
    assert len(tables) == 2 and all(len(set(t)) == 1 for t in tables), tables  # the rules' "|diff|" break no row
