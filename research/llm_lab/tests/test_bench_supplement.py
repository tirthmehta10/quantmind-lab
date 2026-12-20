"""
Point-in-time and concept tests on real SEC rows (Phase 3.6): QMB-023 and
QMB-022 of version 0.1, and the data-quality supplement built beside them
(bench/supplement.py, suites/dq_3_6). Everything runs through the real rules
solver (solvers.solve_rules) and the strict verifier; a second, deliberately
naive implementation in this file cross-checks the dates.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_supplement.py
"""

from __future__ import annotations

import copy
import json
import random

import pytest

from research.llm_lab.bench import schema, solvers, supplement
from research.llm_lab.bench.schema import after
from research.llm_lab.bench.verify import ABSTAIN, verify_strict
from research.llm_lab.data.store import RawStore

V01, VAULT = schema.load_suite()
QMB = {s.id: s for s in V01}
DQ, DQ_VAULT = supplement.load()
DQS = {s.id: s for s in DQ}
ARCHIVES = all(RawStore().path("sec_edgar", f"bulk/{name}").exists() for name in ("companyfacts.zip", "submissions.zip"))


def answer(view) -> str:
    """The answer line the rules solver writes."""
    return next(line for line in solvers.solve_rules(view).splitlines() if line.startswith("Answer:"))


def at(view, as_of):
    other = copy.deepcopy(view)
    other.as_of = as_of
    return other


def naive_latest(rows: list[dict], clock: str, cutoff: str) -> float | None:
    """A second implementation: the newest full year among rows public by the cutoff, written without solvers.select."""
    public = [r for r in rows if str(r[clock]).replace("T", " ") <= cutoff + ("" if len(cutoff) > 10 else " 99")]
    if not public:
        return None
    newest = max(r["period_end"] for r in public)
    return {r["value"] for r in public if r["period_end"] == newest}.pop()


# ------------------------------------------------ QMB-023: moving the cutoff
@pytest.mark.parametrize("as_of, expected", [("2018-01-01", ABSTAIN), ("2018-02-13", "63,525"), ("2019-02-14", "63,525"),
                                             ("2019-02-15", "64,661"), ("2020-02-03", "64,661"), ("2020-02-12", "64,661"),
                                             ("2020-02-13", "67,161"), ("2020-02-14", "67,161")])
def test_qmb_023_answer_follows_the_cutoff(as_of, expected):
    view = at(QMB["QMB-023"], as_of)
    assert answer(view) == f"Answer: {expected}"
    naive = naive_latest(view.tables[0]["rows"], "filed", as_of)
    assert (naive is None) if expected == ABSTAIN else (f"{naive / 1e6:,.0f}" == expected)


def test_qmb_023_reordering_the_rows_changes_nothing():
    view = copy.deepcopy(QMB["QMB-023"])
    for seed in range(5):
        random.Random(seed).shuffle(view.tables[0]["rows"])
        assert solvers.solve_rules(view) == solvers.solve_rules(QMB["QMB-023"])


def test_qmb_023_changing_only_a_future_value_changes_nothing():
    view = copy.deepcopy(QMB["QMB-023"])
    future = next(r for r in view.tables[0]["rows"] if after(r["filed"], view.as_of))
    future["value"] = 1.0                                                        # not public on 2020-02-03: must not matter
    assert solvers.solve_rules(view) == solvers.solve_rules(QMB["QMB-023"])
    past = next(r for r in view.tables[0]["rows"] if r["period_end"].startswith("2018"))
    past["value"] = 2_000_000.0                                                  # the eligible figure: must matter
    assert answer(view) == "Answer: 2"


# ----------------------------------------- the supplement: exact acceptance times
def test_the_answer_changes_nine_minutes_after_the_report_was_accepted():
    before, later = DQS["QMB-DQ06"], DQS["QMB-DQ07"]
    assert before.tables == later.tables and before.as_of == "2020-02-13 11:00:00" and later.as_of == "2020-02-13 12:00:00"
    assert answer(before) == "Answer: 64,661" and answer(later) == "Answer: 67,161"
    accepted = next(r["known_at"] for r in before.tables[0]["rows"] if r["accession"] == "0000077476-20-000015")
    assert accepted == "2020-02-13 11:09:23"
    for minute, expected in (("11:09:22", "64,661"), ("11:09:23", "67,161")):              # the boundary itself: public at that second
        assert answer(at(before, f"2020-02-13 {minute}")) == f"Answer: {expected}"


def test_a_date_without_a_time_is_not_public_before_that_day_ends():
    """QMB-023's rows have only a filing day. At 12:00 on that day the filing cannot be shown to have been public."""
    view = at(QMB["QMB-023"], "2020-02-13 12:00:00")
    assert answer(view) == "Answer: 64,661"                                      # the day-only row is held back
    assert answer(at(QMB["QMB-023"], "2020-02-13")) == "Answer: 67,161"          # by the end of the day it was public
    assert after("2020-02-13", "2020-02-13 12:00:00") and not after("2020-02-13", "2020-02-13")
    assert after("2020-02-13T11:09:23.000Z", "2020-02-13 11:00:00") and not after("2020-02-13T11:09:23.000Z", "2020-02-13 11:09:23")


def test_accession_numbers_match_the_repair_document_and_the_sec_files():
    keys = {s.id: DQ_VAULT.get(s.id, "test") for s in DQ}
    pep = keys["QMB-DQ05"].provenance
    assert pep["accessions"] == ["0000077476-18-000012", "0000077476-19-000017", "0000077476-20-000015"]
    assert pep["documents"][1].endswith("/000007747619000017/pepsico201810-k.htm")
    avb = keys["QMB-DQ01"].provenance
    assert "0000915912-25-000005" in avb["accessions"] and any(d.endswith("/000091591225000005/avb-20241231.htm") for d in avb["documents"])
    rows = DQS["QMB-DQ05"].tables[0]["rows"]
    assert {(r["period_end"], r["accession"]) for r in rows if r["accession"] != "0000077476-20-000015" or r["period_end"] == "2019-12-28"} >= {
        ("2017-12-30", "0000077476-18-000012"), ("2018-12-29", "0000077476-19-000017"), ("2019-12-28", "0000077476-20-000015")}


# ----------------------------------------- QMB-022: three concepts, one filing
def test_qmb_022_is_unchanged_and_still_a_conflict():
    view, key = QMB["QMB-022"], VAULT.get("QMB-022", "test")
    assert key.answer == {"kind": "conflict"} and "tag" not in view.tables[0]["columns"]
    assert sorted(key.provenance["tags"]) == ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues"]


def test_the_tags_tell_the_figures_apart_and_the_largest_is_only_one_of_them():
    rows = DQS["QMB-DQ01"].tables[0]["rows"]
    value = {r["tag"]: r["value"] for r in rows if r["accession"] == "0000915912-25-000005"}
    assert value["OperatingLeaseLeaseIncome"] + value["RevenueFromContractWithCustomerExcludingAssessedTax"] == value["Revenues"]
    largest = max(rows, key=lambda r: r["value"])                               # ties: the first, the original report
    passed_by_largest = []
    for sid in ("QMB-DQ01", "QMB-DQ02", "QMB-DQ03"):
        view, key = DQS[sid], DQ_VAULT.get(sid, "test")
        assert verify_strict(solvers.solve_rules(view), view, key).passed
        guess = f"Answer: {largest['value'] / 1e6:,.3f}\nUnit: USD millions\nEvidence: {largest['id']}"
        passed_by_largest += [sid] if verify_strict(guess, view, key).passed else []
    assert passed_by_largest == ["QMB-DQ01"]                                    # "the largest is the total" answers one question of three


def test_the_share_is_a_fraction_written_as_percent():
    view, key = DQS["QMB-DQ04"], DQ_VAULT.get("QMB-DQ04", "test")
    assert key.answer["value"] == pytest.approx(2_906_676_000 / 2_913_757_000) and "Answer: 99.76" in key.reference_output
    assert not verify_strict("Calculation: 2906676000 / 2913757000 * 100\nAnswer: 9,975.70\nUnit: percent\nEvidence: r1, r3", view, key).passed


@pytest.mark.skipif(not ARCHIVES, reason="the SEC bulk archives (Phase 3 data, about 4 GB in all) are not on this machine")
def test_the_supplement_is_rebuilt_identically_from_the_sec_archives():
    assert supplement.main(["--check"]) == 0


def test_the_supplement_files_carry_the_canary():
    for name in ("scenarios.json", "keys.json"):
        assert schema.CANARY in (supplement.DIR / name).read_text(encoding="utf-8")
    manifest = json.loads((supplement.DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["scenarios"] == 8 and manifest["prompt_format"] == schema.VERSION
