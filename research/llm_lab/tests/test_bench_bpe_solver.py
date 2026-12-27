"""
bench/solvers.py with a pretraining checkpoint: a BPE-tokenized GPT saved by training/pretrain.py is
found, gets the whole prompt or is blocked before generation, and stops at end-of-text.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_bpe_solver.py
"""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

from research.llm_lab.bench import context, schema, solvers
from research.llm_lab.bench.schema import render_prompt
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.bpe import bytes_tokenizer
from research.llm_lab.training import checkpointing as ck


def save_run(root, block_size: int, run: str = "pretrain_nano_2048") -> None:
    """<root>/checkpoints/<run>/{best,step_000008}.pt and the dataset's tokenizer, as the driver leaves them."""
    tok_path = root / "datasets" / "pretrain" / "v1" / "tokenizers" / "bpe4096.json"
    bytes_tokenizer().save(tok_path)                                              # a byte-level BPE file with no merges
    cfg = GPTConfig(vocab_size=257, block_size=block_size, n_embd=16, n_head=2, n_layer=1, ff_dim=32)
    for name, step in (("best.pt", 4), ("step_000008.pt", 8)):
        torch.manual_seed(step)
        ck.save(root / "checkpoints" / run / name, model=QuantMindNanoGPT(cfg), model_config=asdict(cfg),
                step=step, metrics={}, tokenizer=ck.tokenizer_identity(tok_path, 257), dataset={"path": "tiny"})


@pytest.fixture(scope="module")
def suite():
    return schema.load_suite()


def test_a_pretraining_run_offers_best_and_final(tmp_path):
    save_run(tmp_path, 16)
    found = solvers.checkpoint_paths(tmp_path)
    run = tmp_path / "checkpoints" / "pretrain_nano_2048"
    assert found["pretrain_nano_2048:best"][0] == run / "best.pt"
    assert found["pretrain_nano_2048:final"][0] == run / "step_000008.pt"                 # the highest kept step
    (run / "latest.pt").write_bytes((run / "step_000008.pt").read_bytes())
    found = solvers.checkpoint_paths(tmp_path)
    assert found["pretrain_nano_2048:final"][0] == run / "latest.pt"                      # the most recent state, when saved
    assert "pretrain_nano_2048:final@truncate" in solvers.available(tmp_path, historical=True)


def test_both_pretraining_runs_are_offered_side_by_side(tmp_path):
    save_run(tmp_path, 16)
    save_run(tmp_path, 16, "pretrain_nano_2048_b1")                              # Phase 4C, its own folder
    found = solvers.checkpoint_paths(tmp_path)
    for run in ("pretrain_nano_2048", "pretrain_nano_2048_b1"):
        assert found[f"{run}:best"][0] == tmp_path / "checkpoints" / run / "best.pt"
        assert found[f"{run}:final"][0] == tmp_path / "checkpoints" / run / "step_000008.pt"


def test_a_prompt_that_does_not_fit_is_blocked_before_generation(tmp_path, suite):
    save_run(tmp_path, 16)
    weights, tokenizer = solvers.checkpoint_paths(tmp_path)["pretrain_nano_2048:best"]
    solver = solvers.model_solver("bpe", weights, tokenizer)
    assert "128 kept for the answer" in solver.about and "token(s)" in solver.about and "no instruction tuning" in solver.about
    with pytest.raises(context.ContextOverflow):
        solver.solve(suite[0][0])


def test_the_whole_prompt_goes_in_and_generation_stops_at_end_of_text(tmp_path, suite, monkeypatch):
    scenarios, _ = suite
    view = min(scenarios, key=lambda s: len(render_prompt(s)))
    need = len(render_prompt(view).encode("utf-8")) + 2 + solvers.NEW_TOKENS_BPE              # bytes = byte tokens, "\n\n"
    save_run(tmp_path, need + 8)
    weights, tokenizer = solvers.checkpoint_paths(tmp_path)["pretrain_nano_2048:best"]
    solver = solvers.model_solver("bpe", weights, tokenizer)
    audit = solver.inspect(view)
    assert audit.fits and solver.shown(view).startswith(render_prompt(view))                  # nothing cut
    calls = []
    original = QuantMindNanoGPT.forward

    def ends_after_three(self, idx, targets=None):                               # the 4th token it writes is end-of-text
        logits, loss = original(self, idx, targets)
        calls.append(idx.shape[1])
        if len(calls) == 4:
            logits = logits.clone()
            logits[0, -1, 256] = 1e9
        return logits, loss

    monkeypatch.setattr(QuantMindNanoGPT, "forward", ends_after_three)
    answer = solver.solve(view)
    assert len(calls) == 4 and len(answer.encode("utf-8", errors="ignore")) <= 3
    assert calls[0] == len(render_prompt(view).encode("utf-8")) + 2                         # the full prompt, uncut


def test_the_forbid_diagnostic_never_chooses_end_of_text(tmp_path, suite, monkeypatch):
    """A model whose most probable token is always end-of-text: "stop" answers nothing, "forbid" writes every token."""
    scenarios, _ = suite
    view = min(scenarios, key=lambda s: len(render_prompt(s)))
    save_run(tmp_path, len(render_prompt(view).encode("utf-8")) + 2 + solvers.NEW_TOKENS_BPE + 8)
    weights, tokenizer = solvers.checkpoint_paths(tmp_path)["pretrain_nano_2048:best"]
    original = QuantMindNanoGPT.forward

    def always_end(self, idx, targets=None):
        logits, loss = original(self, idx, targets)
        logits = logits.clone()
        logits[..., 256] = 1e9                                                    # end-of-text far ahead of every byte
        return logits, loss

    monkeypatch.setattr(QuantMindNanoGPT, "forward", always_end)
    stop = solvers.model_solver("bpe", weights, tokenizer)
    forbid = solvers.model_solver("bpe", weights, tokenizer, end_of_text="forbid")
    assert stop.solve(view) == ""
    written = forbid.solve(view)
    assert len(written.encode("utf-8", errors="replace")) >= solvers.NEW_TOKENS_BPE // 2      # 128 byte tokens, some not valid UTF-8 alone
    assert "DIAGNOSTIC" in forbid.about and "DIAGNOSTIC" not in stop.about
    with pytest.raises(ValueError):
        solvers.model_solver("bpe", weights, tokenizer, end_of_text="sometimes")


def test_first_token_reads_the_whole_prompt_and_blocks_what_does_not_fit(tmp_path, suite, monkeypatch):
    """eval/pretrain_eval.first_token: p(end-of-text) after the solver's own ids, from one forward pass."""
    from research.llm_lab.eval import pretrain_eval as pe
    scenarios, vault = suite
    short, long_ = min(scenarios, key=lambda s: len(render_prompt(s))), max(scenarios, key=lambda s: len(render_prompt(s)))
    prompt = len(render_prompt(short).encode("utf-8")) + 2                                    # byte tokens, then "\n\n"
    save_run(tmp_path, prompt + solvers.NEW_TOKENS_BPE + 8)
    assert len(render_prompt(long_).encode("utf-8")) + 2 + solvers.NEW_TOKENS_BPE > prompt + solvers.NEW_TOKENS_BPE + 8
    model, tok, window = solvers.load_model(*solvers.checkpoint_paths(tmp_path)["pretrain_nano_2048:best"])
    rows = pe.first_token(model, tok, window, [short, long_], vault, solvers.NEW_TOKENS_BPE)
    assert rows[1] == {"scenario": long_.id, "blocked": True}
    assert rows[0]["prompt_tokens"] == prompt                                                 # the whole prompt, nothing cut
    ids = context.require_fit(short, tok, window, solvers.NEW_TOKENS_BPE)
    with torch.no_grad():
        p = torch.softmax(model(torch.tensor([ids]))[0][0, -1].double(), dim=-1)              # (V,) by hand
    assert rows[0]["p_end_of_text"] == round(float(p[256]), 4)
    assert [t[1] for t in rows[0]["top"]] == sorted((t[1] for t in rows[0]["top"]), reverse=True)
    original = QuantMindNanoGPT.forward

    def always_end(self, idx, targets=None):
        logits, loss = original(self, idx, targets)
        logits = logits.clone()
        logits[..., 256] = 1e9
        return logits, loss

    monkeypatch.setattr(QuantMindNanoGPT, "forward", always_end)
    row = pe.first_token(model, tok, window, [short], vault, solvers.NEW_TOKENS_BPE)[0]
    assert row["p_end_of_text"] == 1.0 and row["top"][0] == ["<end of text>", 1.0]
