"""
Tests for the terminal playground (demos/playground.py).

Run from the repository root:  .venv-research/bin/python -m pytest

The playground must only LOAD: a saved checkpoint and its tokenizer go in,
text comes out, and no training code runs.
"""

from __future__ import annotations

import json
import pickle

import pytest
import torch
import torch.nn.functional as F

from research.llm_lab.demos import playground
from research.llm_lab.demos.playground import (
    complete,
    copied_span,
    default_paths,
    load_session,
    next_chars,
    repl,
    tokenizer_beside,
    unknown_characters,
)
from research.llm_lab.models.gpt import GPTConfig
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer
from research.llm_lab.training import train_gpt
from research.llm_lab.training.train_gpt import TrainConfig, train

BLOCK = 16


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    """A small GPT trained for a few steps and saved exactly the way train_gpt saves every run."""
    out = tmp_path_factory.mktemp("playground")
    model_cfg = GPTConfig(vocab_size=65, block_size=BLOCK, n_embd=32, n_head=4, n_layer=2, ff_dim=64, dropout=0.1)
    cfg = TrainConfig(steps=40, eval_interval=20, warmup_steps=2, learning_rate=5e-3, device="cpu",
                      run_name="toy", sample_tokens=0)
    train(model_cfg, cfg, verbose=False, save=True, artifacts_dir=out)
    return out


@pytest.fixture()
def session(artifacts):
    return load_session(*default_paths("toy", "best", artifacts))


def test_session_is_loaded_from_disk_without_any_training(artifacts, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the playground must not train")

    for name in ("train", "run_training", "training_step"):
        monkeypatch.setattr(train_gpt, name, forbidden)
    checkpoint, tokenizer_path = default_paths("toy", "best", artifacts)
    session = load_session(checkpoint, tokenizer_path)

    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    metrics = json.loads((artifacts / "eval" / "toy_metrics.json").read_text())
    assert session.step == metrics["best"]["step"] and session.val_loss == metrics["best"]["val_loss"]
    assert not session.model.training                                   # eval mode: dropout off
    assert all(torch.equal(v, saved["state_dict"][k]) for k, v in session.model.state_dict().items())
    assert session.tokenizer.chars == CharTokenizer.load(tokenizer_path).chars
    assert len(session.train_text) == 3192                              # the training part of the corpus only
    assert complete(session, "The ", tokens=5, seed=0)                  # and it generates with training forbidden


def test_default_paths_and_the_tokenizer_beside_a_checkpoint(artifacts):
    checkpoint, tokenizer_path = default_paths("toy", "last", artifacts)
    assert checkpoint == artifacts / "checkpoints" / "toy" / "last.pt" and checkpoint.exists()
    assert tokenizer_beside(checkpoint) == tokenizer_path.resolve() and tokenizer_path.exists()


def test_completion_is_only_the_new_text_and_a_seed_repeats_it(session):
    first = complete(session, "The ", tokens=30, temperature=0.8, seed=3)
    assert len(first) == 30
    assert first == complete(session, "The ", tokens=30, temperature=0.8, seed=3)
    assert first != complete(session, "The ", tokens=30, temperature=0.8, seed=4)

    ids = torch.tensor([session.tokenizer.encode("The ")])               # the same thing by hand
    out = session.model.generate(ids, 30, 0.8, torch.Generator().manual_seed(3))
    assert first == session.tokenizer.decode(out[0, 4:].tolist())


def test_completion_uses_the_session_settings_unless_told_otherwise(session):
    session.tokens, session.temperature, session.seed = 7, 0.5, 11
    assert complete(session, "Gold ") == complete(session, "Gold ", tokens=7, temperature=0.5, seed=11)
    assert len(complete(session, "Gold ", tokens=3)) == 3


def test_an_empty_prompt_starts_a_new_line(session):
    assert complete(session, "", tokens=8, seed=0) == complete(session, "\n", tokens=8, seed=0)


def test_a_prompt_longer_than_the_context_is_allowed(session):
    long_prompt = "Investors rotated out of growth stocks and into defensive sectors."
    assert len(long_prompt) > BLOCK
    assert len(complete(session, long_prompt, tokens=5, seed=0)) == 5
    assert next_chars(session, long_prompt) == next_chars(session, long_prompt[-BLOCK:])   # only the newest block is read


def test_next_chars_are_the_models_own_top_probabilities(session):
    table = next_chars(session, "The ", k=5)
    logits, _ = session.model(torch.tensor([session.tokenizer.encode("The ")]))
    probs = F.softmax(logits[0, -1], dim=-1)                             # (V,)
    top = torch.topk(probs, 5)
    assert [c for c, _ in table] == [session.tokenizer.decode([i]) for i in top.indices.tolist()]
    assert [p for _, p in table] == pytest.approx(top.values.tolist())
    assert [p for _, p in table] == sorted((p for _, p in table), reverse=True)
    assert 0 < sum(p for _, p in table) <= 1 + 1e-6


def test_unknown_characters_are_reported(session):
    assert unknown_characters(session, "prix en € é") == ["é", "€"]
    assert unknown_characters(session, "The VIX jumped 12%.") == []


def test_copied_span_measures_recitation(session):
    line = session.train_text.split("\n")[5]
    assert copied_span(session, line) == len(line)                       # a training line is copied in full
    assert copied_span(session, "zzqqxxjjzzqq") < 4                      # nonsense is not


def _drive(session, lines):
    """Run the interactive loop on scripted input; return everything it wrote."""
    feed, written = iter(lines), []

    def read(prompt):
        try:
            return next(feed)
        except StopIteration:
            raise EOFError from None

    repl(session, read=read, write=written.append)
    return written


def test_repl_changes_settings_and_completes_prompts(session):
    written = _drive(session, ["/temp 0.5", "/tokens 12", "/seed 1", "Gold ", "/quit", "never read"])
    assert (session.temperature, session.tokens, session.seed) == (0.5, 12, 1)
    completion = next(line for line in written if line.startswith("Gold "))
    assert completion == "Gold " + complete(session, "Gold ", tokens=12, temperature=0.5, seed=1)
    assert any("12 of 12" in line or "of 12 new characters" in line for line in written)
    assert not any("never read" in line for line in written)             # /quit stopped the loop


def test_repl_survives_bad_input_and_ends_at_end_of_input(session):
    before = (session.temperature, session.tokens, session.seed)
    written = _drive(session, ["/temp 0", "/temp abc", "/tokens 0", "/seed x", "/wat", "/seed off", "/next The ", "/help", "/info"])
    text = "\n".join(written)
    assert (session.temperature, session.tokens, session.seed) == before  # nothing invalid was accepted
    assert "temperature must be above 0" in text and "/temp needs a number" in text
    assert "tokens must be at least 1" in text and "/seed needs a number" in text
    assert "unknown command '/wat'" in text
    assert "most likely next characters after 'The '" in text
    assert "/next TEXT" in text                                           # the help text
    assert text.count("checkpoint") >= 2                                  # banner and /info


def test_seed_off_goes_back_to_a_new_sample_each_time(session):
    written = _drive(session, ["/seed 5", "/seed off"])
    assert session.seed is None and [line.strip() for line in written[-3:-1]] == ["seed 5", "seed off"]
    assert complete(session, "The ", tokens=30) != complete(session, "The ", tokens=30)


def test_repl_reports_characters_outside_the_vocabulary(session):
    session.tokens, session.seed = 5, 0
    written = _drive(session, ["prix en €"])
    assert any("not in the vocabulary" in line and "'€'" in line for line in written)


def test_command_line_prints_one_completion_and_exits(artifacts, capsys):
    checkpoint = str(artifacts / "checkpoints" / "toy" / "best.pt")
    assert playground.main(["--checkpoint", checkpoint, "--prompt", "The ", "--tokens", "20", "--seed", "0"]) == 0
    out = capsys.readouterr().out.split("\n")
    session = load_session(*default_paths("toy", "best", artifacts))
    expected = ("The " + complete(session, "The ", tokens=20, temperature=0.8, seed=0)).split("\n")
    assert out[: len(expected)] == expected
    assert "of 20 new characters" in out[len(expected)]

    assert playground.main(["--checkpoint", checkpoint, "--prompt", "The ", "--next"]) == 0
    assert capsys.readouterr().out.count("%") == 5


def test_a_missing_checkpoint_is_explained_not_a_traceback(tmp_path, capsys):
    assert playground.main(["--checkpoint", str(tmp_path / "runs" / "none" / "best.pt"), "--prompt", "x"]) == 1
    out = capsys.readouterr().out
    assert "checkpoint not found" in out and "train_gpt" in out


def test_a_tokenizer_from_another_run_is_refused(artifacts, tmp_path):
    other = tmp_path / "other.json"
    CharTokenizer.train("abc").save(other)
    with pytest.raises(ValueError, match="different runs"):
        load_session(default_paths("toy", "best", artifacts)[0], other)



class _NotPlainData:
    """Stands in for anything that is not a tensor or a plain value: unpickling it means running code."""


def test_a_checkpoint_that_is_not_plain_data_is_refused(artifacts, tmp_path):
    checkpoint, tokenizer_path = default_paths("toy", "best", artifacts)
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    ckpt["extra"] = _NotPlainData()
    torch.save(ckpt, tmp_path / "unsafe.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_session(tmp_path / "unsafe.pt", tokenizer_path)
