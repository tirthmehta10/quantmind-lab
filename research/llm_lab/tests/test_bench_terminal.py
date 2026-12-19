"""
The terminal of QuantMind Bench, driven without a terminal: what is typed
comes from a list, what is printed goes to a list.

The checkpoints used here are made in a temporary folder by this file (a few
thousand random weights, never trained), so the tests need nothing from
artifacts/ and say nothing about the lab's real models.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_terminal.py
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

import pytest
import torch

from research.llm_lab.bench import schema, solvers
from research.llm_lab.bench.terminal import Desk
from research.llm_lab.models.bigram import BigramLanguageModel
from research.llm_lab.models.gpt import GPTConfig, QuantMindNanoGPT
from research.llm_lab.tokenizer.char_tokenizer import CharTokenizer


class Session:
    """A desk whose keyboard is a list of lines and whose screen is a string."""

    def __init__(self, tmp_path, artifacts=None) -> None:
        self.scenarios, self.vault = schema.load_suite()
        self.typed: list[str] = []
        self.printed: list[str] = []
        self.desk = Desk(self.scenarios, self.vault, solvers.available(artifacts or tmp_path / "no_checkpoints_here"),
                         read=lambda prompt: self.typed.pop(0), write=self.printed.append, reports=tmp_path / "reports")

    def do(self, line: str, *typed: str) -> str:
        self.typed, self.printed[:] = list(typed), []
        assert self.desk.execute(line) is True
        return "\n".join(self.printed)


@pytest.fixture()
def session(tmp_path):
    return Session(tmp_path)


def test_show_prints_exactly_the_solvers_text_and_reads_no_key(session):
    s23 = session.scenarios[22]
    shown = session.do("open 23")
    assert schema.render_prompt(s23) in shown and "point_in_time" in shown           # the category is for the reader, outside the prompt
    assert session.vault.get(s23.id, "test").explanation not in shown
    assert session.do("QMB-019") == session.do("show 19") and session.desk.current.id == "QMB-019"
    assert session.vault.reads() == 1                                                # only the read this test made itself


def test_key_shows_the_expected_answer_on_request_and_the_read_is_logged(session):
    shown = session.do("key 23")
    for part in ("64,661 USD millions", "must cite   r2", "r3 (future_evidence)", "future_leak", "stale_value", "Evidence: r2"):
        assert part in shown, part
    assert session.vault.log == [("inspect", "QMB-023")]
    assert "no scenario is open" in session.do("key") and len(session.vault.log) == 1                 # nothing open: it asks which one, and reads nothing


def test_run_scores_and_why_explain_a_failure(session):
    assert "passed 0 of 28" in session.do("run newest_row")
    scores = session.do("scores")                                                    # the run just made
    assert scores.count("FAIL") == 28 and "QMB-023  FAIL" in scores and "future_leak" in scores
    why = session.do("why newest_row 23")
    assert "Answer: 67,161" in why and "future_leak" in why and "only filed on 2020-02-13" in why and "Expected 64,661" in why
    assert "every check that applies was met" in session.do("why rules 23")
    one = session.do("run always_abstain 19")                                        # one scenario, without running the other 27
    assert "QMB-019  PASS" in one and "always_abstain" not in session.desk.runs


def test_try_scores_what_the_reader_types(session):
    session.do("open 23")
    wrong = session.do("try", "Answer: 67,161", "Evidence: r3", "")
    assert "FAIL" in wrong and "future_leak" in wrong and "future_evidence" in wrong
    right = session.do("try", "Answer: $64.661 billion", "Evidence: r2", "")
    assert "PASS  score 1.000" in right and "64.661 in USD billions" in right


def test_compare_counts_the_scenarios_where_two_solvers_differ(session):
    shown = session.do("compare rules always_abstain")
    assert "both pass 3, only rules 25, only always_abstain 0, neither 0" in shown and "McNemar" in shown
    assert shown.count("\n") >= 28                                                   # one line for every scenario
    assert "nothing separates them" in session.do("5 silent silent")


def test_report_writes_every_solver_to_markdown_and_json(session, tmp_path):
    shown = session.do("report")
    judged = re.search(r"verifier's own test: (\d+) of (\d+) right", shown)
    assert judged and judged[1] == judged[2] and int(judged[2]) > 400                # every damaged answer judged correctly
    text = (tmp_path / "reports" / "report.md").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "reports" / "report.json").read_text(encoding="utf-8"))
    assert [(s["solver"], s["passed"]) for s in data["summaries"]] == [("reference", 28), ("rules", 28), ("silent", 0), ("always_abstain", 3),
                                                                       ("first_number", 1), ("newest_row", 0)]
    assert data["mutations"]["misses"] == [] and data["choice"] == []                # no checkpoint in this session, so no model rows
    assert data["runs"][5]["verdicts"]["QMB-023"]["reasons"][0]["code"] == "future_leak"
    for heading in ("## Results", "## Every scenario", "## Why answers failed", "## Does the verifier catch wrong answers?", "## Key isolation"):
        assert heading in text
    assert "Keys read while a solver was running: 0" in text and "Multiple choice" not in text


def test_numbers_work_as_commands_and_mistakes_do_not_end_the_session(session):
    assert "28 of 28 scenarios" in session.do("1") and "2 of 28 scenarios" in session.do("1 ratio")
    assert "no scenario is open" in session.do("2")
    for line, reply in (("nonsense", "unknown command"), ("open 99", "no scenario QMB-099"), ("run nobody", "no solver 'nobody'"),
                        ("list weather", "no category contains"), ("scores", "no run yet"), ("compare rules", "compare needs two names"),
                        ("choice", "no saved checkpoint found")):
        assert reply in session.do(line, ""), line
    assert session.do("") == "" and session.desk.execute("quit") is False
    session.typed = ["help", "open 1"]                                               # then the input ends, as with Ctrl-D
    session.desk.read = lambda prompt: session.typed.pop(0) if session.typed else (_ for _ in ()).throw(EOFError())
    session.printed[:] = []
    session.desk.repl()
    assert "(LII)" in "\n".join(session.printed) and session.desk.current.id == "QMB-001"


def _save_checkpoints(root):
    """Two untrained tiny GPTs and one untrained bigram model, in the layout the training scripts use."""
    tokenizer = CharTokenizer.train("Answer: 0123456789.,-% cannot be determined conflict Evidence r\n")
    for name in ("tiny", "tiny_bigram"):
        tokenizer.save(root / "tokenizers" / f"{name}.json")
        (root / "checkpoints" / name).mkdir(parents=True)
    cfg = GPTConfig(vocab_size=tokenizer.vocab_size, block_size=16, n_embd=16, n_head=2, n_layer=1, ff_dim=32, dropout=0.0)
    for seed, stem in ((0, "best"), (1, "last")):
        torch.manual_seed(seed)
        torch.save({"state_dict": QuantMindNanoGPT(cfg).state_dict(), "model_config": asdict(cfg)}, root / "checkpoints" / "tiny" / f"{stem}.pt")
    torch.manual_seed(2)
    bigram = BigramLanguageModel(tokenizer.vocab_size, 8)
    torch.save({"state_dict": bigram.state_dict(), "config": {"embed_dim": 8}, "vocab_size": tokenizer.vocab_size},
               root / "checkpoints" / "tiny_bigram" / "model.pt")


def test_saved_checkpoints_are_found_run_compared_and_never_handed_a_key(tmp_path):
    _save_checkpoints(tmp_path / "artifacts")
    session = Session(tmp_path, tmp_path / "artifacts")
    assert session.desk.models() == ["tiny:best", "tiny:last", "tiny_bigram:model"]
    ran = session.do("run tiny:best")
    assert "passed 0 of 28" in ran and "reads the last 16 character(s)" in ran       # untrained: it writes no answer line at all
    first = dict(session.desk.runs["tiny:best"].outputs)
    assert all(len(text) == 160 for text in first.values())                          # only what the model wrote: nothing is put in its mouth
    session.desk.runs.clear()
    session.do("run tiny:best")
    assert session.desk.runs["tiny:best"].outputs == first                           # greedy decoding: the same text every time
    assert set(p for p, _ in session.vault.log) == {"score"}                         # keys were read for scoring only, after the answers
    compared = session.do("compare tiny:best tiny:last")
    assert "neither 28" in compared and "tiny:last" in compared
    assert "reads the last 1 character(s)" in session.do("run tiny_bigram:model")    # a bigram model sees one character of the prompt
    chosen = session.do("choice tiny:best tiny:last")
    assert chosen.count("of 28 right") == 2 and "chance 28%" in chosen and "McNemar" in chosen
    for run in session.desk.choice_runs.values():
        assert all(0.0 <= c["credit"] <= 1.0 and 0 <= c["picked"] < c["options"] for c in run.choices.values())
    assert set(p for p, _ in session.vault.log) == {"score", "options"}              # options are prepared before the model is asked
