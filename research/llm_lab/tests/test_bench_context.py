"""
The context preflight (bench/context.py): a model must see the whole prompt
and have room for its answer, or the scenario is blocked before generation.

These are the regression tests for the Phase 3.6 root cause: the Phase 3.5
solver gave every model the last 64 characters of the prompt, which are the
same answer-format lines in all 28 scenarios.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_context.py
"""

from __future__ import annotations

import copy
from dataclasses import asdict

import pytest
import torch

from research.llm_lab.bench import context, runner, schema, solvers
from research.llm_lab.bench.context import ContextOverflow, audit, require_fit, spans
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.bpe import BPETokenizer
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer

SCENARIOS = schema.load_scenarios()
BY_ID = {s.id: s for s in SCENARIOS}


@pytest.fixture(scope="module")
def chars():
    """A character tokenizer that knows every character of every prompt (so no <unk> blurs the tests)."""
    return CharTokenizer.train("".join(schema.render_prompt(s) for s in SCENARIOS) + "\n")


def _variant(view, **changes):
    other = copy.deepcopy(view)
    for name, value in changes.items():
        if name == "value":                                       # change one financial figure, nothing else
            row = other.tables[0]["rows"][0]
            row["value"] = value
        else:
            setattr(other, name, value)
    return other


# ------------------------------------------------------------- the spans
def test_spans_tile_the_prompt_exactly_and_name_every_row():
    for view in SCENARIOS:
        text = schema.render_prompt(view).encode("utf-8")
        parts = spans(view)
        assert parts[0].start == 0 and parts[-1].end == len(text) and parts[-1].kind == "contract"
        for a, b in zip(parts, parts[1:]):
            assert b.start in (a.end + 1, a.end + 2)              # one newline inside a table, a blank line between parts
        rows = [p for p in parts if p.kind == "row"]
        assert [p.ref for p in rows] == [r["id"] for t in view.tables for r in t["rows"]]
        for p in rows:
            assert text[p.start:p.end].decode().lstrip().startswith(p.ref + " ")       # the id is the first cell of its line
        question = next(p for p in parts if p.kind == "question")
        assert view.question in text[question.start:question.end].decode()


# -------------------------------------------------------- the boundary
def test_exact_boundary_fits_and_one_token_more_is_blocked(chars):
    view = BY_ID["QMB-023"]
    n = len(chars.encode(schema.render_prompt(view) + "\n\n"))
    ids = require_fit(view, chars, capacity=n + 160, reserve=160)              # n + 160 <= n + 160
    assert len(ids) == n
    with pytest.raises(ContextOverflow) as error:
        require_fit(view, chars, capacity=n + 159, reserve=160)                # n + 160 > n + 159: one token over
    assert str(error.value) == f"context_overflow: {n:,} prompt tokens + 160 reserved for the answer > window of {n + 159:,}"
    assert error.value.audit.visible == 0 and error.value.audit.input_sha is None


def test_a_prefix_token_counts_against_the_window(chars):
    view = BY_ID["QMB-001"]
    n = len(chars.encode(schema.render_prompt(view) + "\n\n"))
    assert require_fit(view, chars, n + 10, 10)
    with pytest.raises(ContextOverflow):
        require_fit(view, chars, n + 10, 10, prefix=(0,))                       # one start-of-text id: now one over


# ----------------------------------------------- the Phase 3.5 defect
def test_different_questions_with_the_same_ending_give_one_input_under_truncation(chars):
    """QMB-001, 010, 023 and 028 ask different things; the last 64 characters are the same."""
    views = [BY_ID[i] for i in context.FIRST]
    assert len({v.question for v in views}) == 4
    cut = [audit(v, chars, 64, 160, "truncate")[0] for v in views]
    assert len({a.input_sha for a in cut}) == 1                                 # one input tensor for four questions
    assert not any(a.question_visible or a.rows_visible or a.contract_visible for a in cut)
    assert all(a.status == "truncated" and a.visible == 64 for a in cut)
    whole = [audit(v, chars, 4096, 160, "strict")[0] for v in views]
    assert len({a.input_sha for a in whole}) == 4 and all(a.question_visible and a.evidence_visible for a in whole)
    assert {a.status for a in [audit(v, chars, 64, 160, "strict")[0] for v in views]} == {"context_overflow"}


def test_every_one_of_the_28_prompts_ends_the_same_way(chars):
    cut = {audit(v, chars, 64, 160, "truncate")[0].input_sha for v in SCENARIOS}
    assert len(cut) == 1
    assert len({audit(v, chars, 4096, 160, "strict")[0].input_sha for v in SCENARIOS}) == len(SCENARIOS)


def test_prompts_that_differ_only_in_a_figure_or_a_cutoff(chars):
    view = BY_ID["QMB-023"]
    for other in (_variant(view, value=1.0), _variant(view, as_of="2020-02-14")):
        a, b = (audit(x, chars, 4096, 160, "strict")[0] for x in (view, other))
        assert a.input_sha != b.input_sha and a.evidence_visible and b.evidence_visible
        a, b = (audit(x, chars, 64, 160, "truncate")[0] for x in (view, other))
        assert a.input_sha == b.input_sha                                       # the difference was cut away


def test_appending_a_unique_identifier_alone_cannot_pass(chars):
    """The naive fix: make the inputs differ by putting the id last. They differ; the model still sees no question."""
    view = BY_ID["QMB-023"]
    other = _variant(view, value=1.0)
    a, wa = audit(view, chars, 64, 160, "truncate", suffix="\n\n" + view.id)
    b, wb = audit(other, chars, 64, 160, "truncate", suffix="\n\n" + view.id + "x")
    assert wa != wb and a.input_sha != b.input_sha                              # distinct inputs ...
    assert not a.question_visible and a.rows_visible == 0                       # ... and still nothing to answer from
    with pytest.raises(ContextOverflow):
        require_fit(view, chars, 64, 160, suffix="\n\n" + view.id)              # strict mode refuses it


# ------------------------------------------------------------ BPE spans
def test_bpe_offsets_cover_the_bytes_and_visibility_follows_tokens():
    tok = BPETokenizer.train([schema.render_prompt(s) for s in SCENARIOS[:6]], vocab_size=300)
    view = BY_ID["QMB-023"]
    text = schema.render_prompt(view) + "\n\n"
    ids = tok.encode(text)
    starts = context.token_starts(tok, text, ids)
    assert starts[0] == 0 and all(a < b for a, b in zip(starts, starts[1:]))
    assert b"".join(tok.token_bytes[i] for i in ids) == text.encode("utf-8")
    full = audit(view, tok, len(ids), 0, "strict")[0]
    assert full.fits and full.question_visible and full.evidence_visible and full.status == "ok"
    minus = audit(view, tok, len(ids) - 1, 0, "truncate")[0]                   # one token cut from the front: the header
    assert minus.status == "truncated" and minus.question_visible and minus.evidence_visible
    assert audit(view, tok, len(ids) - 1, 0, "strict")[0].status == "context_overflow"


def test_unknown_characters_are_counted(chars):
    small = CharTokenizer.train("abc ")
    a = audit(BY_ID["QMB-001"], small, 10_000, 0, "strict")[0]
    assert a.unknown == sum(1 for ch in schema.render_prompt(BY_ID["QMB-001"]) + "\n\n" if ch not in "abc ")
    assert audit(BY_ID["QMB-001"], chars, 10_000, 0, "strict")[0].unknown == 0


# ------------------------------------------- the real solver code path
def _tiny(tmp_path, block_size):
    tok = CharTokenizer.train("".join(schema.render_prompt(s) for s in SCENARIOS) + "\n")
    tok.save(tmp_path / "tokenizers" / "tiny.json")
    (tmp_path / "checkpoints" / "tiny").mkdir(parents=True)
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=block_size, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.0)
    torch.save({"state_dict": QuantMindNanoGPT(cfg).state_dict(), "model_config": asdict(cfg)}, tmp_path / "checkpoints" / "tiny" / "best.pt")
    return solvers.checkpoint_paths(tmp_path)["tiny:best"]


def test_the_solver_reproduces_the_defect_under_truncation_and_blocks_it_under_strict(tmp_path):
    weights, tok = _tiny(tmp_path, block_size=64)
    vault = schema.Vault()
    historical = runner.run(solvers.model_solver("t", weights, tok, new_chars=8, policy="truncate"), SCENARIOS, vault)
    s = runner.summarize(historical, SCENARIOS)
    assert s["distinct_inputs"] == 1 and s["distinct_outputs"] == 1 and s["question_visible"] == 0 and s["blocked"] == 0
    strict = runner.run(solvers.model_solver("t", weights, tok, new_chars=8), SCENARIOS, vault)
    s = runner.summarize(strict, SCENARIOS)
    assert (s["attempted"], s["blocked"], s["failed"], s["passed"], s["n"]) == (0, 28, 0, 0, 28)
    assert s["codes"] == {"context_overflow": 28} and s["distinct_inputs"] is not None and s["distinct_inputs"] == 0


def test_with_a_window_that_fits_every_question_reaches_the_model(tmp_path):
    weights, tok = _tiny(tmp_path, block_size=2304)
    solver = solvers.model_solver("t", weights, tok, new_chars=4)
    picked = [BY_ID[i] for i in context.FIRST]
    run = runner.run(solver, picked, schema.Vault())
    s = runner.summarize(run, picked)
    assert (s["attempted"], s["blocked"]) == (4, 0) and s["distinct_inputs"] == 4 and s["question_visible"] == 4
    assert all(len(out) == 4 for out in run.outputs.values())


def test_the_model_itself_refuses_more_than_its_window(tmp_path):
    """The cut was in the solver, not the network: QuantMindNanoGPT raises on a sequence longer than block_size."""
    weights, tok = _tiny(tmp_path, block_size=64)
    model, _, window = solvers.load_model(weights, tok)
    assert model.training is False and window == 64 and model.position_embedding.weight.shape[0] == 64
    with pytest.raises(ValueError, match="exceeds block_size"):
        model(torch.zeros((1, 65), dtype=torch.long))
