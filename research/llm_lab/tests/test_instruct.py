"""Tests for data/instruct.py: the quantmind-instruct/1 record format and its validator (Phase 3.7, part 5)."""

import copy

from research.llm_lab.data import instruct

FY24 = {"start": "2023-10-01", "end": "2024-09-28", "fiscal_year": 2024, "fiscal_period": "FY"}
FY23 = {"start": "2022-10-02", "end": "2023-09-30", "fiscal_year": 2023, "fiscal_period": "FY"}


def record(**changes):
    base = {"schema": instruct.SCHEMA, "id": "qi-test-0001", "task": "revenue_growth", "synthetic": False, "split": "train",
            "as_of": "2024-11-08T00:00:00Z", "question": "By how much did revenue grow in fiscal 2024?",
            "evidence": [{"id": "E1", "kind": "fact", "entity": {"ticker": "ABC", "name": "Example Co"}, "field": "revenue", "value": 391.035e9,
                          "unit": "USD", "period": FY24, "known_at": "2024-11-01T10:01:36Z", "source_id": "sec:0000000000-24-000123"},
                         {"id": "E2", "kind": "fact", "entity": {"ticker": "ABC", "name": "Example Co"}, "field": "revenue", "value": 383.285e9,
                          "unit": "USD", "period": FY23, "known_at": "2023-11-03T10:04:28Z", "source_id": "sec:0000000000-23-000106"}],
            "turns": [], "expected": {"answer": 0.020220, "unit": "fraction", "display": "2.02%", "abstain": False, "reason": None},
            "program": "subtract(E1, E2), divide(#0, E2)",
            "answer_text": "Revenue grew from $383,285 million [E2] to $391,035 million [E1].\nProgram: subtract(E1, E2), divide(#0, E2)\nAnswer: 2.02%",
            "validation": {"status": "verified", "checks": [], "verified_against": "test"},
            "provenance": {"builder": "test", "built_at": None, "sources": ["sec_edgar"], "licence": "public domain (SEC)"}}
    base.update(changes)
    return base


def test_a_complete_record_is_valid_and_its_program_is_re_executed():
    assert instruct.validate(record()) == []
    assert abs(instruct.execute("subtract(E1, E2), divide(#0, E2)", record()["evidence"]) - 0.020220) < 1e-5


def test_missing_keys_schema_task_and_ids_are_reported():
    r = record()
    del r["provenance"]
    assert instruct.validate(r) == ["missing provenance"]
    assert any("schema" in p for p in instruct.validate(record(schema="other/1")))
    assert any("unknown task" in p for p in instruct.validate(record(task="poetry")))
    dup = record()
    dup["evidence"][1]["id"] = "E1"
    assert any("unique" in p for p in instruct.validate(dup, ground=False))


def test_evidence_published_after_as_of_is_future_leakage():
    assert any("future leakage" in p for p in instruct.validate(record(as_of="2024-10-01T00:00:00Z"), ground=False))


def test_synthetic_records_use_synthetic_sources_and_digit_tickers():
    assert any("synthetic records use synthetic: sources" in p for p in instruct.validate(record(synthetic=True), ground=False))
    fake = record(synthetic=True)
    for e in fake["evidence"]:
        e["source_id"] = "synthetic:test"
    assert any("must contain a digit" in p for p in instruct.validate(fake, ground=False))


def test_a_program_that_disagrees_or_does_not_run_is_reported():
    assert any("program gives" in p for p in instruct.validate(record(program="divide(E1, E2)"), ground=False))
    assert any("does not run" in p for p in instruct.validate(record(program="subtract(E1, E9)"), ground=False))


def test_abstentions_have_no_answer_a_reason_and_say_so():
    abstain = {"answer": None, "unit": None, "display": None, "abstain": True, "reason": "FY2025 revenue is not in the evidence"}
    ok = record(task="abstention", expected=abstain, program=None, question="What will revenue be in fiscal 2025?",
                answer_text="Insufficient information: the evidence has no fiscal 2025 revenue, and a forecast is not evidence.")
    assert instruct.validate(ok) == []
    silent = copy.deepcopy(ok)
    silent["answer_text"] = "Revenue data is limited."
    assert any("must say so" in p for p in instruct.validate(silent))
    assert any("states its reason" in p for p in instruct.validate(record(expected={**abstain, "answer": 1.0}, program=None), ground=False))


def test_the_reference_answer_must_pass_grounding():
    wrong = record(answer_text="Revenue grew 3.10% [E1, E2].\nAnswer: 3.10%")
    assert any("fails grounding" in p for p in instruct.validate(wrong))


def test_later_turns_are_checked_too():
    turns = [{"question": "And the change in dollars?", "expected": {"answer": 7.75e9, "unit": "USD"}, "program": "subtract(E1, E2)",
              "answer_text": "Program: subtract(E1, E2)\nAnswer: $7,750 million"}]
    assert instruct.validate(record(task="multi_turn", turns=turns)) == []
    turns[0]["expected"]["answer"] = 9.0e9
    assert any("turn 1" in p for p in instruct.validate(record(task="multi_turn", turns=turns), ground=False))


def test_messages_carry_the_rules_the_evidence_and_the_answer():
    messages = instruct.to_messages(record())
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert "[E1] Example Co (ABC) | revenue | FY2024" in messages[1]["content"] and "$391,035 million" in messages[1]["content"]
    assert messages[2]["content"].endswith("Answer: 2.02%")


def test_human_formatting_is_exact():
    assert instruct.human(391.035e9, "USD") == "$391,035 million"
    assert instruct.human(6_794_342_000, "USD") == "$6,794.342 million" and instruct.human(-2.5e6, "EUR") == "-€2.5 million"
    assert instruct.human(0.0202, "fraction") == "2.02%" and instruct.human(0.023284, "fraction") == "2.3284%"
    assert instruct.human(6.08, "USD/share") == "$6.08 per share" and instruct.human(0.455, "USD/share") == "$0.455 per share"
    assert instruct.human(12_345_678, "shares") == "12,345,678 shares"


def test_an_answer_may_not_print_a_figure_more_precisely_than_the_prompt(monkeypatch):
    rec = record()
    assert instruct.validate(rec) == []
    monkeypatch.setattr(instruct, "human", lambda value, unit: f"${value / 1e9:,.0f} billion")   # a prompt that rounds
    assert any("more precisely than the prompt" in p for p in instruct.validate(rec))


def sft(dataset, year, answer, user="Revenue | 1,200 | 1,000\nQuestion: What was the growth?"):
    return {"id": f"{dataset}:X/2019/page_1.pdf-1", "dataset": dataset, "official_split": "train", "company": "X", "year": year,
            "answer_type": "number", "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]}


def test_sft_records_convert_with_their_program_and_publication_rule():
    rec = instruct.from_sft(sft("finqa", 2019, "Program: subtract(1200, 1000), divide(#0, 1000)\nAnswer: 0.2"), built_at="2026-12-20T00:00:00Z")
    assert rec["as_of"] == "2020-03-31T00:00:00Z" and rec["evidence"][0]["kind"] == "document"
    assert "program reproduces the answer" in rec["validation"]["checks"] and rec["validation"]["status"] == "converted"
    assert instruct.validate(rec) == []
    undated = instruct.from_sft(sft("tatqa", None, "Answer: 1,200"), built_at="2026-12-20T00:00:00Z")
    assert undated["as_of"] == "2026-12-20T00:00:00Z" and "publication date not recorded" in undated["validation"]["checks"][0]
