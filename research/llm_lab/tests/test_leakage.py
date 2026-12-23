"""
Tests for data/leakage.py (Phase 3.7): 13-word-run hashing, shared fractions, QA record parsing, the split
re-assignment and parent checks, and the selection-exclusion file. Tiny hand-made inputs; no dataset is read.
"""
import itertools
import json
import string

from research.llm_lab.data import build_sft, leakage as L, splits

WORDS = "the company reported higher revenue in the fourth quarter because shipments of its main product grew strongly".split()


def text(words):
    return " ".join(words)


def test_runs_of_13_words_are_hashed_case_and_punctuation_blind():
    g = L.Grams()
    a = g.hashes("The Company reported, higher revenue in the fourth quarter because shipments of its main product grew strongly.")
    b = g.hashes(text(WORDS))
    assert len(a) == len(WORDS) - 12 and (a == b).all()
    assert len(g.hashes(text(WORDS[:12]))) == 0                       # fewer than 13 words: no run
    assert len(set(g.hashes(text(WORDS + ["again"])).tolist()) - set(b.tolist())) == 1


def test_shared_fraction_of_a_dev_text_against_the_training_stream():
    g = L.Grams()
    probe = L.Probe(g)
    probe.add("copy", text(WORDS))
    probe.add("half", text(WORDS[:13] + "totally different words follow here and none of them were in training at all today".split()))
    probe.add("new", "nothing here appears anywhere in the training side of this little test at all ok fine")
    probe.freeze()
    probe.scan("preamble " + text(WORDS) + " postscript")
    shared = probe.shared()
    assert shared["copy"] == 1.0 and shared["new"] == 0.0 and 0 < shared["half"] < 0.5
    summary = L.summarise(shared, {"copy"})
    assert (summary["fully_contained"], summary["exact_copies"], summary[f"near_duplicates_ge_{L.NEAR}"]) == (1, 1, 1)


def test_contains_is_a_binary_search_membership():
    import numpy as np
    s = np.array([3, 7, 9], dtype=np.uint64)
    assert L.contains(s, np.array([7, 8, 9, 1], dtype=np.uint64)).tolist() == [True, False, True, False]
    assert L.contains(np.empty(0, dtype=np.uint64), np.array([1], dtype=np.uint64)).tolist() == [False]


def test_qa_parts_and_page_ids():
    record = {"messages": [{"role": "system", "content": "rules"},
                           {"role": "user", "content": "excerpt | table\n\nQuestion: what was revenue?"},
                           {"role": "assistant", "content": "Answer: 5"},
                           {"role": "user", "content": "Question: what is the percent change?"}]}
    evidence, question = L.qa_parts(record)
    assert evidence.strip() == "excerpt | table" and question == "what was revenue? || what is the percent change?"
    task = {"prompt": repr([{"role": "user", "content": "ctx\nQuestion: q1"}]), "answer": "1"}
    assert L.qa_parts(task) == ("ctx\n", "q1")
    assert L.page_of("finqa:JPM/2010/page_144.pdf-2") == "JPM/2010/page_144.pdf"
    assert L.page_of("convfinqa:Double_JPM/2010/page_144.pdf#1") == "JPM/2010/page_144.pdf"
    assert L.page_of("tatqa:23801627-ff77") is None


def ticker_in(bucket):
    for letters in itertools.product(string.ascii_uppercase, repeat=3):
        t = "".join(letters)
        u = splits.key_fraction(t, build_sft.SALT)
        if next(name for name, edge in build_sft.EDGES if u < edge) == bucket:
            return t


def qa_record(rid, company, evidence, question, answer="Answer: 1", dataset="finqa"):
    return {"id": rid, "dataset": dataset, "company": company, "year": 2015,
            "messages": [{"role": "user", "content": f"{evidence}\nQuestion: {question}"}, {"role": "assistant", "content": answer}]}


def test_qa_checks_exclude_shared_evidence_but_not_a_generic_question():
    t_train, t_dev, t_rl = ticker_in("sft_train"), ticker_in("dev"), ticker_in("rl_train")
    long_a = text(WORDS) + " and the board approved a new buyback programme worth two billion dollars over three years"
    long_b = "an entirely separate page about pension obligations discount rates and the funded status of the plans at year end"
    qa = {"sft_train": [qa_record(f"finqa:{t_train}/2015/page_1.pdf-1", t_train, long_a, "what is the percent change?")],
          "sft_dev": [qa_record(f"finqa:{t_dev}/2015/page_2.pdf-1", t_dev, long_a, "what was the buyback size?"),
                      qa_record(f"finqa:{t_dev}/2015/page_3.pdf-1", t_dev, long_b, "what is the percent change?")],
          "rl_train": [{"id": f"finqa:{t_rl}/2015/page_4.pdf-1", "dataset": "finqa", "company": t_rl, "year": 2015,
                        "prompt": [{"role": "user", "content": "other\nQuestion: q"}], "answer": "2", "reference_output": "Answer: 2"}],
          "rl_dev": []}
    qa["rl_dev"] = list(qa["sft_dev"])
    got = L.qa_checks(qa, L.Grams())
    excluded = got["_exclude"]
    assert excluded == [f"finqa:{t_dev}/2015/page_2.pdf-1"]             # shared evidence, different question
    assert got["dev_questions_also_in_train"] == 1                         # the generic question is counted, not excluded
    assert got["split_reassignment_mismatches"] == {"sft_train": 0, "sft_dev": 0, "rl_train": 0, "rl_dev": 0}
    qa["sft_train"].append(qa_record(f"finqa:{t_dev}/2015/page_9.pdf-1", t_dev, "x", "y"))      # a dev company on the train side
    assert L.qa_checks(qa, L.Grams())["split_reassignment_mismatches"]["sft_train"] == 1


def test_parent_check_reports_a_page_split_across_splits():
    qa = {"sft_train": [{"id": "finqa:ABC/2015/page_5.pdf-1", "dataset": "finqa"}],
          "sft_dev": [{"id": "convfinqa:Single_ABC/2015/page_5.pdf-1#0", "dataset": "convfinqa"}],
          "rl_train": [], "rl_dev": [{"id": "convfinqa:Single_ABC/2015/page_5.pdf-1#0", "dataset": "convfinqa"}]}
    got = L.parent_checks(qa)
    assert got["pages_in_more_than_one_split"] == 1 and got["convfinqa_pages_with_a_finqa_parent_in_these_splits"] == 1
    assert got["examples"]["ABC/2015/page_5.pdf"] == ["sft_dev", "sft_train"]


def test_the_exclusion_file_is_the_union_of_its_reasons(tmp_path):
    result = {"exclusions": {"pretrain_dev_ciks": [1], "pretrain_dev_chunk_ids": ["1_2019.htm#00001"],
                             "qa_dev_ids_bench_company": ["a", "b"], "qa_dev_ids_overlapping_train": ["b", "c"], "qa_dev_ids_in_pretrain_train": ["d"]}}
    receipt = L.write_exclusions(result, tmp_path)
    doc = json.loads((tmp_path / "selection_exclusions.json").read_text())
    assert doc["qa_dev"]["ids"] == ["a", "b", "c", "d"] and doc["pretrain_dev"] == {"ciks": [1], "chunk_ids": ["1_2019.htm#00001"]}
    assert receipt["sealed_sets_opened"] == 0 and receipt["counts"] == {"pretrain_dev_ciks": 1, "pretrain_dev_chunk_ids": 1, "qa_dev_ids": 4}
