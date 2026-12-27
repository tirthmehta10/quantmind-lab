"""
demos/playground_bpe.py: the playground for pretrained BPE checkpoints, on the CPU with a tiny model
saved in the format of training/pretrain.py.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_playground_bpe.py
"""

from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from research.llm_lab.demos import playground
from research.llm_lab.demos import playground_bpe as pb
from research.llm_lab.eval import corpus_eval as ce
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.bpe import bytes_tokenizer
from research.llm_lab.training import checkpointing as ck

CFG = GPTConfig(vocab_size=257, block_size=16, n_embd=16, n_head=2, n_layer=1, ff_dim=32)


@pytest.fixture()
def run(tmp_path):
    """<tmp>/run with best.pt (step 4) and step_000008.pt (step 8), and the byte tokenizer they name."""
    tok_path = tmp_path / "bytes.json"
    bytes_tokenizer().save(tok_path)
    identity = {"tokenizer": ck.tokenizer_identity(tok_path, 257), "dataset": {"path": "tiny"}}
    for name, step, seed in (("best.pt", 4, 0), ("step_000008.pt", 8, 1)):
        torch.manual_seed(seed)
        ck.save(tmp_path / "run" / name, model=QuantMindNanoGPT(CFG), model_config=asdict(CFG), step=step,
                metrics={"dev": {"step": step, "dev_loss": 5.0 + step, "dev_bits_per_byte": 7.0}}, **identity)
    return tmp_path / "run", tok_path


@pytest.fixture()
def session(run):
    return pb.load_session(pb.checkpoint_paths(run[0]), run[1])


def test_load_reads_both_checkpoints_and_their_dev_scores(run, session):
    assert pb.checkpoint_paths(run[0]) == {"best": run[0] / "best.pt", "final": run[0] / "step_000008.pt"}
    assert [session.info[n]["step"] for n in ("best", "final")] == [4, 8] and session.info["best"]["dev_loss"] == 9.0
    assert session.active == "best" and all(not m.training for m in session.models.values())


def test_final_is_latest_when_the_run_saved_one(run):
    (run[0] / "latest.pt").write_bytes((run[0] / "step_000008.pt").read_bytes())       # e.g. a run stopped after step 8
    assert pb.checkpoint_paths(run[0])["final"] == run[0] / "latest.pt"


def test_a_tokenizer_other_than_the_runs_is_refused(run, tmp_path):
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**json.loads(run[1].read_text()), "note": "another file"}))
    with pytest.raises(ck.CheckpointError):
        pb.load_session(pb.checkpoint_paths(run[0]), other)


def test_a_seed_repeats_a_completion_and_top_k_1_is_greedy(session):
    model, ids = session.models["best"], list(b"Net sales")
    a, b = pb.sample(model, ids, 12, 1.0, None, seed=3), pb.sample(model, ids, 12, 1.0, None, seed=3)
    assert a == b and len(a[0]) == 12 and a[1] is False
    greedy = ce.greedy_continue(model, torch.tensor([ids]), 12)[0].tolist()
    assert pb.sample(model, ids, 12, 1.0, 1, seed=None)[0] == greedy
    with pytest.raises(ValueError, match="above 0"):
        pb.sample(model, ids, 1, 0.0, None, None)


def test_top_k_never_draws_outside_the_k_most_likely(session):
    model, ids = session.models["best"], list(b"Net")
    with torch.no_grad():
        allowed = set(torch.topk(model(torch.tensor([ids]))[0][0, -1], 5).indices.tolist())
    firsts = {pb.sample(model, ids, 1, 2.0, 5, seed=s)[0][0] for s in range(40)}
    assert firsts <= allowed and len(firsts) > 1


def test_generation_stops_at_end_of_text():
    class AlwaysEnd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.cfg = SimpleNamespace(block_size=8)

        def forward(self, idx, targets=None):
            logits = torch.full((*idx.shape, 257), -30.0)
            logits[..., 256] = 30.0
            return logits, None

    assert pb.sample(AlwaysEnd(), [1, 2], 5, 1.0, None, 0, stop=256) == ([], True)


def test_next_tokens_are_the_models_own_last_position_probabilities(session):
    got = pb.next_tokens(session, "Net sales", k=3)
    with torch.no_grad():
        probs = F.softmax(session.models["best"](torch.tensor([list(b"Net sales")]))[0][0, -1], dim=-1)
    top = torch.topk(probs, 3)
    assert [g[0] for g in got] == top.indices.tolist() and [g[2] for g in got] == pytest.approx(top.values.tolist())


def test_tokenize_shows_every_piece(session):
    t = pb.tokenize(session, "Net income")
    assert "".join(t["pieces"]) == "Net income" and t["tokens"] == 10 == t["bytes"] and t["bytes_per_token"] == 1.0


def test_numbers_are_labelled_as_unverified():
    text = "Revenue rose 12.5% to $1,181.3 million in 2019, up 3 points."
    assert pb.numbers_in(text) == ["12.5%", "$1,181.3 million", "2019", "3"]
    assert "unverified model generation" in pb.label(text) and "$1,181.3 million" in pb.label(text)
    assert pb.label("no figures here") == "  [unverified model generation, not a statement of fact]"


def test_the_loop_runs_every_command(session):
    lines = iter(["/topk 1", "/temp 0.5", "/tokens 4", "/seed 2", "Net", "/next Net", "/tokenize Net", "/compare Net",
                  "/use final", "/use nope", "/topk x", "/info", "/help", "/quit"])
    out = []
    pb.repl(session, read=lambda _: next(lines), write=out.append)
    text = "\n".join(out)
    assert "no API is called" in text and "top-k 1" in text and "temperature 0.5" in text and "4 new tokens" in text
    assert text.count("unverified model generation") == 3                       # the completion and the two compared
    assert "most likely next tokens" in text and "3 tokens for 3 bytes" in text and "--- final (step 8)" in text
    assert "using final" in text and "no checkpoint named 'nope'" in text and "needs a number" in text
    assert session.active == "final" and session.top_k == 1


def test_the_command_line_modes(run, capsys):
    base = ["--pretrained", "--run-dir", str(run[0]), "--tokenizer", str(run[1]), "--prompt", "Net", "--tokens", "5", "--seed", "0"]
    for extra, expected in (([], "unverified model generation"), (["--next"], "most likely next tokens"),
                            (["--tokenize"], "3 tokens for 3 bytes"), (["--compare"], "--- best (step 4)")):
        assert playground.main(base + extra) == 0
        assert expected in capsys.readouterr().out
    assert playground.main(["--pretrained", "--run-dir", str(run[0] / "missing"), "--tokenizer", str(run[1])]) == 1
    assert "not found" in capsys.readouterr().out
