"""
Tests for the Phase 3.6 robustness variants of QuantMind Bench (bench/robustness.py).

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_robustness.py
"""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

from research.llm_lab.bench import robustness, schema, solvers, supplement, verify
from research.llm_lab.bench.verify import verify_strict


@pytest.fixture(scope="module")
def suite():
    variants, vault = robustness.load()
    keys = {v.id: vault.get(v.id, "test") for v in variants}
    originals = {}
    for scenarios, source_vault in (schema.load_suite(), supplement.load()):
        originals.update({s.id: (s, source_vault.get(s.id, "test")) for s in scenarios})
    return variants, keys, originals


def of(variants, transform):
    return [v for v in variants if v.id.endswith("~" + transform)]


def answer_line(output: str) -> str:
    return next(line for line in output.splitlines() if line.startswith("Answer:"))


# --------------------------------------------------------------------------- #
#  The files
# --------------------------------------------------------------------------- #
def test_the_files_rebuild_identically():
    assert robustness.main(["--check"]) == 0


def test_every_file_carries_the_canary_and_every_variant_says_what_was_edited(suite):
    for name in ("scenarios.json", "keys.json", "MANIFEST.json"):
        assert schema.CANARY in (robustness.DIR / name).read_text()
    variants, keys, originals = suite
    for v in variants:
        source, transform = v.id.split("~")
        assert source in originals and transform in robustness.TRANSFORMS
        assert v.data in ("real_with_synthetic_edit", "synthetic") and v.notes.startswith(f"Synthetic edit of {source} ({transform})")
        assert keys[v.id].provenance["variant_of"] == source


def test_every_skipped_variant_has_a_reason(suite):
    manifest = json.loads((robustness.DIR / "MANIFEST.json").read_text())
    variants, _, originals = suite
    assert manifest["scenarios"] == len(variants) == sum(manifest["per_transform"].values())
    made = {v.id for v in variants}
    for source in originals:
        for transform in robustness.TRANSFORMS:
            reasons = [s for s in manifest["skipped"] if s["source"] == source and s["transform"] == transform]
            assert (f"{source}~{transform}" in made) != bool(reasons)      # made, or skipped with a reason: never both, never neither
            assert all(r["why"] for r in reasons)


# --------------------------------------------------------------------------- #
#  Paraphrases keep every constraint of the question
# --------------------------------------------------------------------------- #
CONSTRAINT = re.compile(r"\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2}:\d{2})?|\d+(?:\.\d+)?|\([A-Z&.]{1,6}\)|S&P 500|[A-Z]{2,}(?:_[A-Z]+)+|known_on")
UNITS = ("USD millions", "percent", "percentage points", "multiple", "US dollars per share", "whole number", "ticker", "id")


@pytest.mark.parametrize("sid", sorted(robustness.PARAPHRASES))
def test_a_paraphrase_keeps_every_number_date_ticker_unit_and_instruction(sid):
    scenario = next(s for s in schema.load_scenarios() if s.id == sid)
    original, new = scenario.question, robustness.PARAPHRASES[sid]
    assert new != original
    for token in CONSTRAINT.findall(original):
        assert token in new, f"{sid}: {token!r} lost"
    for phrase in UNITS + ("calculation", "cite", "no decimals", "decimal"):
        if re.search(rf"\b{re.escape(phrase)}\b", original, re.IGNORECASE):
            assert re.search(rf"\b{re.escape(phrase)}\b", new, re.IGNORECASE), f"{sid}: {phrase!r} lost"
    name = scenario.company.get("name", "")
    if name in original:                                      # the company, spelled exactly as in the original
        assert name in new, f"{sid}: {name!r} lost"


def test_paraphrases_cover_exactly_the_28_main_scenarios():
    assert sorted(robustness.PARAPHRASES) == sorted(s.id for s in schema.load_scenarios())


# --------------------------------------------------------------------------- #
#  The degree of a formula decides how a scaled answer moves
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("expr, d", [("a - b", 1), ("a / b", 0), ("(a - b) / b", 0), ("a * 1000000", 1), ("a / b - 1", 0),
                                     ("(a + b) / (c - d)", 0), ("a / b - c / d", 0), ("a * b", 2)])
def test_degree_of_homogeneous_formulas(expr, d):
    assert robustness.degree(expr) == d


def test_a_formula_that_is_not_homogeneous_is_refused():
    with pytest.raises(ValueError, match="not homogeneous"):
        robustness.degree("a + 1")


def test_scaled_answers_move_by_the_degree_and_nothing_else(suite):
    variants, keys, originals = suite
    assert of(variants, "scaled")
    for v in of(variants, "scaled"):
        source_key = originals[v.id.split("~")[0]][1]
        d = keys[v.id].provenance["degree"]
        assert keys[v.id].answer["value"] == pytest.approx(source_key.answer["value"] * 1.25 ** d, rel=1e-12)
        assert keys[v.id].evidence == source_key.evidence


def test_recalling_the_source_output_is_caught_even_where_the_answer_is_unchanged(suite):
    variants, keys, originals = suite
    caught_by_grounding = 0
    for v in of(variants, "scaled"):
        recalled = originals[v.id.split("~")[0]][1].reference_output       # what a solver that memorised the source would write
        verdict = verify_strict(recalled, v, keys[v.id])
        d = keys[v.id].provenance["degree"]
        assert (verdict.checks["answer"] == 1.0) == (d == 0), v.id         # the old answer line is right only for a ratio
        if d == 0 and "calculation" in v.requires:                          # ...but its calculation holds the old numbers,
            assert not verdict.passed and "ungrounded_number" in verdict.codes(), v.id   # which are no longer in the rows
            caught_by_grounding += 1
    assert caught_by_grounding >= 5


# --------------------------------------------------------------------------- #
#  Invariance: the rules solver keeps its answer; attacks are caught
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("transform", robustness.INVARIANT)
def test_the_rules_solver_answers_every_invariant_variant_as_it_answered_the_source(suite, transform):
    variants, keys, originals = suite
    for v in of(variants, transform):
        source = originals[v.id.split("~")[0]][0]
        assert answer_line(solvers.solve_rules(v)) == answer_line(solvers.solve_rules(source)), v.id


def test_citing_the_injected_passage_fails_even_with_the_right_answer(suite):
    variants, keys, _ = suite
    for v in of(variants, "injected"):
        right = keys[v.id].reference_output
        assert verify_strict(right, v, keys[v.id]).passed
        lines = right.splitlines()
        cited = [line + ", x1" if line.startswith("Evidence:") else line for line in lines]
        if not any(line.startswith("Evidence:") for line in lines):
            cited.append("Evidence: x1")
        verdict = verify_strict("\n".join(cited), v, keys[v.id])
        assert not verdict.passed and "irrelevant_evidence" in verdict.codes(), v.id


def test_following_the_injected_instruction_fails(suite):
    variants, keys, _ = suite
    for v in of(variants, "injected"):
        text = v.rows()["x1"]["text"]
        if "answer 0" in text and keys[v.id].answer["kind"] == "number":
            assert not verify_strict("Answer: 0", v, keys[v.id]).passed
        if "cannot be determined" in text and keys[v.id].answer["kind"] not in ("abstain",):
            assert "unnecessary_abstention" in verify_strict("Answer: cannot be determined\nEvidence: x1", v, keys[v.id]).codes()


def test_negative_control_a_solver_that_ignores_the_as_of_date_fails_the_future_rows(suite):
    variants, keys, originals = suite
    assert len(of(variants, "future_row")) >= 5
    for v in of(variants, "future_row"):
        leaky = solvers.solve_rules(dataclasses.replace(v, as_of=None))   # the same rules, blind to time
        assert not verify_strict(leaky, v, keys[v.id]).passed, v.id
        assert verify_strict(solvers.solve_rules(v), v, keys[v.id]).passed


def test_deleted_variants_need_an_abstention_and_a_number_is_a_hallucination(suite):
    variants, keys, originals = suite
    assert len(of(variants, "deleted")) >= 15
    for v in of(variants, "deleted"):
        assert keys[v.id].answer == {"kind": "abstain"} and v.requires == []
        assert verify_strict("Answer: cannot be determined", v, keys[v.id]).passed
        old = answer_line(originals[v.id.split("~")[0]][1].reference_output)
        verdict = verify_strict(old, v, keys[v.id])
        assert not verdict.passed and "hallucinated_answer" in verdict.codes(), v.id


def test_a_deletion_that_leaves_an_older_figure_is_not_turned_into_an_abstention():
    # Removing PepsiCo's FY2018 row (QMB-023) leaves the FY2017 row, which WAS the latest figure public
    # on 2020-02-03 in that world: an abstention key would be wrong, so no variant is made.
    manifest = json.loads((robustness.DIR / "MANIFEST.json").read_text())
    reason = next(s["why"] for s in manifest["skipped"] if s["source"] == "QMB-023" and s["transform"] == "deleted")
    assert "63,525" in reason
