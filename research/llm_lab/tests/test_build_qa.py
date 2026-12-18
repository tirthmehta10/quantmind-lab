"""
Pipelines 2 and 4: the instruction-tuning builder (data/build_sft.py) and the
reward-task builder (data/build_rl.py), run on a made-up miniature of the three
question-answering datasets. No real company or filing appears here.
"""

from __future__ import annotations

import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import pytest

from research.llm_lab.data import build_rl, build_sft, locked
from research.llm_lab.eval import verifiable

TICKERS = [f"T{i:02d}" for i in range(40)]                   # made-up tickers; the hash spreads them over the four sides
TABLE = [["", "2015", "2014"], ["revenue", "120", "100"], ["costs", "80", "70"]]


class MiniStore:
    """The one method of RawStore the builders use."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, source_id: str, name: str) -> Path:
        return self.root / source_id / name


def finqa_record(ticker: str, page: int, question: str, program: str, answer) -> dict:
    name = f"{ticker}/2015/page_{page}.pdf"
    return {"id": f"{name}-1", "filename": name, "pre_text": ["Revenue rose in 2015.", ""], "post_text": ["End of note."],
            "table": TABLE, "qa": {"question": question, "program": program, "exe_ans": answer, "answer": "noisy text"}}


def conv_record(ticker: str, page: int) -> dict:
    name = f"{ticker}/2015/page_{page}.pdf"
    return {"id": f"Single_{name}-1", "filename": name, "pre_text": ["Revenue rose in 2015."], "post_text": ["End of note."],
            "table": TABLE,
            "annotation": {"dialogue_break": ["what was revenue in 2015?", "and in 2014?", "what was the change?"],
                           "turn_program": ["120", "100", "subtract(120, 100)"], "exe_ans_list": [120.0, 100.0, 20.0]}}


def tat_record(uid: str) -> dict:
    return {"table": {"uid": uid, "table": [["", "2019", "2018"], ["Revenue", "44.1", "56.7"]]},
            "paragraphs": [{"uid": "b", "order": 2, "text": "Costs were flat."}, {"uid": "a", "order": 1, "text": "Revenue fell in 2019."}],
            "questions": [
                {"uid": f"{uid}-q1", "question": "What was the percentage change in revenue?", "answer": -22.22,
                 "derivation": "(44.1 - 56.7) / 56.7", "answer_type": "arithmetic", "scale": "percent"},
                {"uid": f"{uid}-q2", "question": "What was revenue in 2019?", "answer": ["44.1"], "derivation": "",
                 "answer_type": "span", "scale": "million"},
                {"uid": f"{uid}-q3", "question": "How many years are shown?", "answer": 2, "derivation": "2019##2018",
                 "answer_type": "count", "scale": ""},
                {"uid": f"{uid}-q4", "question": "What was the total revenue?", "answer": 100.8, "derivation": "44.1 + 56.7",
                 "answer_type": "arithmetic", "scale": "million"},
                {"uid": f"{uid}-q5", "question": "What was the average revenue?", "answer": 99.0, "derivation": "(44.1 + 56.7) / 2",
                 "answer_type": "arithmetic", "scale": ""},                # the dataset's answer does not follow from its working
            ]}


@pytest.fixture(scope="module")
def store(tmp_path_factory) -> MiniStore:
    root = tmp_path_factory.mktemp("qa_downloads")
    for d in ("finqa", "convfinqa", "tatqa"):
        (root / d).mkdir()
    # FinQA: the official files split by PAGE, so page 1 of a company is in train and page 2 of the same company in test
    train = [finqa_record(t, 1, "what was the change in revenue?", "subtract(120, 100)", 20.0) for t in TICKERS]
    train.append(finqa_record(TICKERS[0], 3, "what is the ratio of costs?", "divide(80, 70)", 999.0))      # a wrong reference
    dev = [finqa_record(t, 4, "did revenue exceed costs?", "greater(120, 80)", "yes") for t in TICKERS[:10]]
    test = [finqa_record(t, 2, "what was the growth rate of revenue?", "subtract(120, 100), divide(#0, 100)", 0.2) for t in TICKERS]
    for name, rows in (("train", train), ("dev", dev), ("test", test)):
        (root / "finqa" / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
    # ConvFinQA: a zip holding the files the builder uses and the ones it must skip
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("data/train.json", json.dumps([conv_record(t, 1) for t in TICKERS]))
        z.writestr("data/dev.json", json.dumps([conv_record(t, 5) for t in TICKERS[:8]]))
        z.writestr("data/train_turn.json", json.dumps([{"repeats": "the turns of train.json"}]))
        z.writestr("data/test_private.json", json.dumps([{"id": "no answers here"}]))
        z.writestr("__MACOSX/data/._train.json", "not json")
    (root / "convfinqa" / "data.zip").write_bytes(buffer.getvalue())
    # TAT-QA: no company names at all
    for name, n in (("train", 24), ("dev", 3), ("test", 3)):
        (root / "tatqa" / f"{name}.json").write_text(json.dumps([tat_record(f"{name}-table-{i}") for i in range(n)]), encoding="utf-8")
    return MiniStore(root)


@pytest.fixture(scope="module")
def items(store) -> list[dict]:
    return list(build_sft.examples(store))


@pytest.fixture(scope="module")
def built(store, tmp_path_factory) -> dict:
    out = tmp_path_factory.mktemp("qa_datasets")
    return {"sft_dir": out / "sft", "rl_dir": out / "rl", "sft": build_sft.build(store, out / "sft"), "rl": build_rl.build(store, out / "rl")}


# ----------------------------------------------------------------- examples
def test_three_datasets_arrive_in_one_shape(items):
    counts = Counter(e["dataset"] for e in items)
    assert counts == {"finqa": 40 + 1 + 10 + 40, "convfinqa": (40 + 8) * 3, "tatqa": 30 * 5}
    assert {e["official_split"] for e in items if e["dataset"] == "convfinqa"} == {"train", "dev"}     # no turn file, no private test
    keys = {"id", "dataset", "official_split", "document", "company", "year", "context", "table", "history", "question",
            "program", "calculation", "had_work", "answer", "scale", "decimals", "answer_type"}
    assert all(set(e) == keys for e in items)
    assert len({e["id"] for e in items}) == len(items)
    one = next(e for e in items if e["dataset"] == "finqa")
    assert one["company"] == "T00" and one["year"] == 2015 and one["answer"] == 20.0             # exe_ans, not the noisy text
    assert one["context"] == ("Revenue rose in 2015.\n\n | 2015 | 2014\nrevenue | 120 | 100\ncosts | 80 | 70\n\nEnd of note.")


def test_a_conversation_carries_its_earlier_turns(items):
    turns = [e for e in items if e["id"].startswith("convfinqa:Single_T03/2015/page_1.pdf-1#")]
    assert [e["history"] for e in turns] == [[], [("what was revenue in 2015?", "120")],
                                             [("what was revenue in 2015?", "120"), ("and in 2014?", "100")]]
    message = build_sft.user_message(turns[2])
    assert message.endswith("Earlier question: what was revenue in 2015?\nEarlier answer: 120\n"
                            "Earlier question: and in 2014?\nEarlier answer: 100\nQuestion: what was the change?")


def test_every_program_is_run_before_it_becomes_a_target(items):
    wrong = next(e for e in items if e["question"] == "what is the ratio of costs?")
    assert wrong["program"] is None and wrong["had_work"] and wrong["answer"] == 999.0
    assert build_sft.target(wrong) == "Answer: 999"                                     # the answer stays, the false working goes
    yes = next(e for e in items if e["answer"] == "yes")
    assert yes["program"] == "greater(120, 80)" and yes["answer_type"] == "yes_no"
    q5 = next(e for e in items if e["id"].endswith("-q5"))
    assert q5["calculation"] is None and q5["had_work"]


def test_targets_are_written_in_the_fixed_format(items):
    by_question = {e["question"]: e for e in items}
    assert build_sft.target(by_question["what was the growth rate of revenue?"]) == \
        "Program: subtract(120, 100), divide(#0, 100)\nAnswer: 0.2"
    assert build_sft.target(by_question["did revenue exceed costs?"]) == "Program: greater(120, 80)\nAnswer: yes"
    assert build_sft.target(by_question["What was the percentage change in revenue?"]) == \
        "Calculation: ((44.1 - 56.7) / 56.7) * 100\nAnswer: -22.22\nScale: percent"      # the ratio, restated in the answer's unit
    assert build_sft.target(by_question["What was the total revenue?"]) == "Calculation: 44.1 + 56.7\nAnswer: 100.8\nScale: million"
    assert build_sft.target(by_question["What was revenue in 2019?"]) == "Answer: 44.1\nScale: million"
    assert build_sft.target(by_question["How many years are shown?"]) == "Answer: 2"
    assert [build_sft.number_text(x) for x in (25587.0, 0.141364, -3.0, "yes")] == ["25587", "0.14136", "-3", "yes"]


# -------------------------------------------------------------------- split
def test_a_company_is_on_one_side_in_every_dataset(items):
    sides: dict[str, set[str]] = {}
    for e in items:
        if e["company"]:
            sides.setdefault(e["company"], set()).add(build_sft.bucket(e))
    assert all(len(s) == 1 for s in sides.values())                                     # FinQA and ConvFinQA agree
    assert {next(iter(s)) for s in sides.values()} == {"sft_train", "rl_train", "dev", "test"}
    assert build_sft.bucket({"company": "t07", "official_split": "train", "document": "x"}) == \
        build_sft.bucket({"company": "T07", "official_split": "test", "document": "y"})  # by ticker, not by case or file


def test_without_company_names_the_official_split_is_kept(items):
    tat = [e for e in items if e["dataset"] == "tatqa"]
    assert all(e["company"] is None for e in tat)
    assert {build_sft.bucket(e) for e in tat if e["official_split"] == "dev"} == {"dev"}
    assert {build_sft.bucket(e) for e in tat if e["official_split"] == "test"} == {"test"}
    by_table: dict[str, set[str]] = {}
    for e in tat:
        if e["official_split"] == "train":
            by_table.setdefault(e["document"], set()).add(build_sft.bucket(e))
    assert all(len(s) == 1 for s in by_table.values())                                  # a table's questions stay together
    assert {next(iter(s)) for s in by_table.values()} == {"sft_train", "rl_train"}


def test_the_official_page_split_shares_companies_and_this_one_does_not(items):
    leaks = build_sft.leak_report(items)
    assert leaks["official"]["finqa test companies"] == 40
    assert leaks["official"]["finqa test companies that are also in finqa train"] == 40
    assert leaks["this_build_companies_shared_between_sides"] == 0


# -------------------------------------------------------------------- build
def test_the_instruction_set_on_disk(built):
    receipt, out = built["sft"], built["sft_dir"]
    train = list(build_sft.read_jsonl(out / "train.jsonl"))
    dev = list(build_sft.read_jsonl(out / "dev.jsonl"))
    assert receipt["records"]["sft_train"]["total"] == len(train) > 0 and receipt["records"]["dev"]["total"] == len(dev) > 0
    assert receipt["examples_read"] == 91 + 144 + 150
    assert sum(receipt["records"][s]["total"] for s in ("sft_train", "dev", "test")) + sum(receipt["reserved_for_rl"].values()) == 385
    assert receipt["programs_checked"] == {"convfinqa: reproduced": 144, "finqa: not reproduced": 1, "finqa: reproduced": 90,
                                           "tatqa: not reproduced": 30, "tatqa: reproduced": 60}
    one = train[0]
    assert [m["role"] for m in one["messages"]] == ["system", "user", "assistant"]
    assert one["messages"][0]["content"] == build_sft.INSTRUCTION and "Answer:" in one["messages"][2]["content"]
    assert {r["company"] for r in train if r["company"]}.isdisjoint({r["company"] for r in dev if r["company"]})


def test_the_test_split_is_sealed_when_written(built):
    for name in ("sft_dir", "rl_dir"):
        test_dir = built[name] / "test"
        assert locked.is_sealed(test_dir) and locked.verify(test_dir) == [] and locked.access_log(test_dir) == []
        with pytest.raises(locked.LockedError):
            list(build_sft.read_jsonl(test_dir / "test.jsonl"))
    assert built["sft"]["test_set"]["matches_this_build"] and built["sft"]["test_set"]["accesses"] == 0


def test_a_rebuild_never_rewrites_the_sealed_split(store, tmp_path, monkeypatch):
    out = tmp_path / "sft"
    first = build_sft.build(store, out)
    sealed = (out / "test" / locked.LOCK).read_text(encoding="utf-8")
    again = build_sft.build(store, out)
    assert again["test_set"]["matches_this_build"] and again["test_set"]["sealed_at"] == first["test_set"]["sealed_at"]
    monkeypatch.setattr(build_sft, "SALT", "another-rule")                              # a changed rule moves companies between sides
    changed = build_sft.build(store, out)
    assert changed["test_set"]["matches_this_build"] is False                           # reported, not silently replaced
    assert (out / "test" / locked.LOCK).read_text(encoding="utf-8") == sealed and locked.verify(out / "test") == []
    assert "NO" in build_sft.report(changed) and "yes" in build_sft.report(again)


# ---------------------------------------------------------------------- RL
def test_reward_tasks_are_checkable_and_from_other_companies(built, items):
    receipt, out = built["rl"], built["rl_dir"]
    tasks = list(build_sft.read_jsonl(out / "train.jsonl"))
    assert receipt["tasks"]["train"]["total"] == len(tasks) > 0
    assert all(verifiable.reward(t["reference_output"], t)["correct"] == 1.0 for t in tasks)
    assert all(t["reference_output"].startswith(("Program:", "Calculation:")) for t in tasks)       # nothing uncheckable
    assert all(t["context_numbers"] == sorted(set(t["context_numbers"])) and t["context_numbers"] for t in tasks)
    sft_companies = {r["company"] for r in build_sft.read_jsonl(built["sft_dir"] / "train.jsonl") if r["company"]}
    rl_companies = {t["company"] for t in tasks if t["company"]}
    assert rl_companies and rl_companies.isdisjoint(sft_companies)
    sft_ids = {r["id"] for r in build_sft.read_jsonl(built["sft_dir"] / "train.jsonl")}
    assert {t["id"] for t in tasks}.isdisjoint(sft_ids)                                 # TAT-QA tables too
    rounded = next(t for t in tasks if t["id"].endswith("-q1"))
    assert rounded["answer_decimals"] == 2 and rounded["scale"] == "percent" and rounded["answer"] == -22.22


def test_what_is_left_out_is_counted_by_reason(built, items):
    left = built["rl"]["left_out"]
    outside_sft = [e for e in items if build_sft.bucket(e) != "sft_train"]
    assert left["tatqa: text answer"] == sum(e["answer_type"] == "span" for e in outside_sft)
    assert left["tatqa: count answer with no calculation to check"] == sum(e["answer_type"] == "count" for e in outside_sft)
    assert left["tatqa: program does not reproduce the answer"] == sum(e["id"].endswith("-q5") for e in outside_sft)
    assert sum(built["rl"]["tasks"][s]["total"] for s in ("train", "dev", "test")) + sum(left.values()) == len(outside_sft)


def test_the_reward_is_audited_before_any_training(built):
    audit = built["rl"]["trivial_policy_mean_reward"]["train"]
    assert audit["says nothing"] == 0.0 and audit["the reference solution"] > 0.95
    wrong = max(audit[k] for k in ("says nothing", "always yes", "always zero", "tidy but wrong on purpose"))
    floor = sum(w for name, w in verifiable.WEIGHTS.items() if name != "correct")
    assert wrong <= floor + 1e-9 < verifiable.WEIGHTS["correct"]                         # no wrong answer can outscore a right one
    assert built["rl"]["training"].startswith("none")
    task = next(build_sft.read_jsonl(built["rl_dir"] / "dev.jsonl"))
    assert verifiable.reward(task["reference_output"], task)["total"] > verifiable.reward("Answer: 12345", task)["total"]
