"""
Tests for the Phase 3.6 hybrid demo (research/llm_lab/hybrid.py). They read the reference dataset on disk and
skip when it is not there (artifacts are git-ignored).

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_hybrid.py
"""

from __future__ import annotations

import random

import pytest

from research.llm_lab import hybrid

pytestmark = pytest.mark.skipif(not (hybrid.REFERENCE / "fundamentals.parquet").exists(), reason="reference dataset not built here")


@pytest.fixture(scope="module")
def ref():
    return hybrid.Reference()


def fact_of(result):
    return next(s for s in result.stages if s.name == "calculate")


@pytest.mark.parametrize("text, ticker, as_of", [("PEP 2020-02-13 12:00", "PEP", "2020-02-13 12:00:00"),
                                                 ("latest annual revenue of PEP as of 2020-02-03", "PEP", "2020-02-03"),
                                                 ("AVB on 2025-03-01T09:30:15", "AVB", "2025-03-01 09:30:15")])
def test_interpret_reads_a_ticker_and_a_moment(text, ticker, as_of):
    stage = hybrid.interpret(text)
    assert stage.status == "ok" and stage.data == {"ticker": ticker, "as_of": as_of}


def test_a_question_without_a_date_is_refused_not_guessed():
    assert hybrid.interpret("what is PEP revenue").status == "failed"


@pytest.mark.parametrize("question, millions, accession", [
    ("PEP 2019-01-01", "63,525.0", "0000077476-18-000012"),          # FY2017, the deprecated SalesRevenueNet tag
    ("PEP 2020-02-03", "64,661.0", "0000077476-19-000017"),          # FY2018
    ("PEP 2020-02-13 11:09:22", "64,661.0", "0000077476-19-000017"), # one second before the FY2019 10-K was accepted
    ("PEP 2020-02-13 11:09:23", "67,161.0", "0000077476-20-000015"), # the second it was accepted
    ("PEP 2020-02-13", "67,161.0", "0000077476-20-000015"),          # a date alone means the whole day
])
def test_the_moment_decides_the_answer(ref, question, millions, accession):
    result = hybrid.ask(question, ref, neural=False)
    assert result.status == "ok", hybrid.show(result)
    assert f"USD {millions} million" in result.rules and accession in result.rules
    assert next(s for s in result.stages if s.name == "verify").status == "ok"


def test_disagreeing_tags_are_reported_as_a_conflict_not_resolved(ref):
    result = hybrid.ask("AVB 2025-03-01", ref, neural=False)
    assert result.status == "conflict" and result.rules.startswith("conflict:")
    assert "2,913,757,000" in result.rules and "7,081,000" in result.rules and "USD" not in result.rules.split(":")[0]


def test_an_old_figure_far_from_the_moment_is_flagged_stale(ref):
    result = hybrid.ask("PEP 2031-01-01", ref, neural=False)
    assert result.status == "stale" and "WARNING: stale" in result.rules


def test_an_unknown_ticker_stops_the_pipeline_with_no_answer(ref):
    result = hybrid.ask("ZZZZ 2020-01-01", ref)
    assert (result.status, result.rules, result.neural, result.hybrid) == ("missing", None, None, None)
    assert [row[1] for row in result.table()] == ["missing", "not run", "not run"]


def test_the_neural_stage_is_blocked_and_never_replaced_by_the_rules_answer(ref):
    from research.llm_lab.bench import solvers
    if not any(n.startswith("nano_gpt") for n in solvers.checkpoint_paths()):
        pytest.skip("no GPT checkpoint here")
    result = hybrid.ask("PEP 2020-02-13 12:00", ref)
    neural = next(s for s in result.stages if s.source == "neural")
    assert neural.status == "blocked" and "context_overflow" in neural.detail and neural.data["tokens"] > neural.data["window"]
    assert result.neural is None and result.hybrid is None
    rows = dict((who, text) for who, _, text in result.table())
    assert rows["rules"] == result.rules and result.rules not in (rows["neural"], rows["hybrid"])


def test_the_final_check_catches_a_wrong_number_and_a_future_filing(ref):
    result = hybrid.ask("PEP 2020-02-03", ref, neural=False)
    facts = ref.revenue_facts(77476)
    chosen = next(f for f in facts if f["accession"] == "0000077476-19-000017" and f["tag"] == "Revenues" and f["value"] == 64_661_000_000)
    assert hybrid.verify_answer(result.rules, chosen, "2020-02-03", ref, facts) == []
    assert hybrid.verify_answer(result.rules.replace("64,661.0", "64,662.0"), chosen, "2020-02-03", ref, facts)
    future = next(f for f in facts if f["accession"] == "0000077476-20-000015" and f["value"] == 67_161_000_000)
    told = hybrid.sentence("PEPSICO INC", "PEP", "2020-02-03", future)
    problems = hybrid.verify_answer(told, future, "2020-02-03", ref, facts)
    assert any("after 2020-02-03" in p for p in problems)


class Shuffled(hybrid.Reference):
    """The same facts in a random order, with every figure that was not yet public multiplied by 10."""

    as_of = "2020-02-03"

    def revenue_facts(self, cik):
        facts = super().revenue_facts(cik)
        for f in facts:
            if hybrid.after(f["known_at"], self.as_of):
                f["value"] *= 10
        random.Random(7).shuffle(facts)
        return facts


def test_reordering_the_rows_and_changing_future_values_changes_nothing(ref):
    plain = hybrid.ask("PEP 2020-02-03", ref, neural=False)
    edited = hybrid.ask("PEP 2020-02-03", Shuffled(), neural=False)
    assert edited.rules == plain.rules and edited.status == "ok"
