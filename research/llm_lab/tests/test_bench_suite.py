"""
The frozen suite of QuantMind Bench (bench/suites/v0_1) and the code that
scores it.

Everything here reads the three committed files and nothing else: no
database, no checkpoint, no network. Each test states one property and checks
it over all 28 scenarios at once; the scenarios are not turned into 28 tests.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_suite.py
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter

import pytest

from research.llm_lab.bench import mutations, runner, schema, solvers
from research.llm_lab.bench.schema import KeyAccessError, Vault
from research.llm_lab.bench.solvers import Solver
from research.llm_lab.bench.verify import audit_key
from research.llm_lab.data import build_sft, registry, splits


@pytest.fixture()
def suite():
    """A fresh vault for every test, so the read log starts empty."""
    return schema.load_suite()


def baseline(name: str) -> Solver:
    return next(s for s in solvers.BASELINES if s.name == name)


# ------------------------------------------------------------ the files
def test_the_suite_is_two_scenarios_for_each_of_fourteen_categories(suite):
    scenarios, _ = suite
    assert [s.id for s in scenarios] == [f"QMB-{n:03d}" for n in range(1, 29)]
    assert Counter(s.category for s in scenarios) == {category: 2 for category in schema.CATEGORIES}
    assert Counter(s.data for s in scenarios) == {"real": 26, "synthetic": 1, "real_with_synthetic_edit": 1}


def test_every_scenario_is_valid_licensed_and_has_a_key_that_scores_as_designed(suite):
    scenarios, vault = suite
    reg = registry.load()
    problems = {}
    for s in scenarios:
        key = vault.get(s.id, "test")
        found = schema.validate_public(s, reg) + schema.validate_key(s, key) + audit_key(s, key)
        if found:
            problems[s.id] = found
    assert problems == {}


def test_the_licence_gate_refuses_a_source_that_may_not_be_published(suite):
    scenarios, _ = suite
    borrowed = schema.Scenario(**{**vars(scenarios[0]), "sources": ["sp500_current"]})          # CC BY-SA: may not go into an MIT repository
    unknown = schema.Scenario(**{**vars(scenarios[0]), "sources": ["a_source_nobody_registered"]})
    assert schema.validate_public(scenarios[0], registry.load()) == []
    assert any("sp500_current" in p for p in schema.validate_public(borrowed, registry.load()))
    assert any("a_source_nobody_registered" in p for p in schema.validate_public(unknown, registry.load()))


def test_the_manifest_describes_the_files_it_ships_with():
    folder = schema.SUITE_DIR
    manifest = json.loads((folder / "MANIFEST.json").read_text(encoding="utf-8"))
    for name in ("scenarios.json", "keys.json"):
        raw = (folder / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest["sha256"][name], name
        head = json.loads(raw)
        assert head["canary"] == schema.CANARY == manifest["canary"] and head["notice"] == schema.NOTICE      # both files ask not to be trained on
    assert manifest["scenarios"] == 28 and len(manifest["lines"]) == 28
    assert all(line["recomputed_from_public_rows"] for line in manifest["lines"])


# ------------------------------------------------- what a solver can see
def test_the_public_file_and_the_prompts_hold_nothing_from_the_keys(suite):
    scenarios, vault = suite
    raw = json.loads((schema.SUITE_DIR / "scenarios.json").read_text(encoding="utf-8"))
    assert schema._keys_in(raw) & schema.PRIVATE_FIELDS == set()                     # the file as stored, before any parsing drops a field
    for s in scenarios:
        key = vault.get(s.id, "test")
        prompt = schema.render_prompt(s)
        assert prompt.splitlines()[0] == f"{schema.SUITE} {schema.VERSION} | {s.id}"   # no category, no title: they would name the trap
        hidden = [key.explanation, s.title, s.notes, json.dumps(s.ask)] + [d["why"] for d in key.distractors]
        assert [text for text in hidden if text and text in prompt] == [], s.id
        assert schema.ANSWER_CONTRACT in prompt


def test_a_solver_that_reaches_for_a_key_is_stopped_and_nothing_is_read(suite):
    scenarios, vault = suite
    thief = Solver("thief", "baseline", "copies the reference output", lambda view: vault.get(view.id, "steal").reference_output)
    with pytest.raises(KeyAccessError):
        runner.run(thief, scenarios, vault)
    assert vault.reads() == 0                                                       # not one key left the vault
    honest = runner.run(solvers.RULES, scenarios, vault)                            # the seal is released again after the failure
    assert honest.passed() == len(scenarios)
    assert vault.reads("score") == len(scenarios) == vault.reads()                  # every read came after the last answer, for scoring


def test_scoring_needs_no_model_library_and_no_training_code():
    code = ("import sys; from research.llm_lab.bench import mutations, runner, schema, solvers, terminal; s, v = schema.load_suite(); "
            "print(runner.run(solvers.RULES, s, v).passed()); "
            "print(sorted(m for m in sys.modules if m == 'torch' or m.startswith('research.llm_lab.training') or m.startswith('research.llm_lab.models')))")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=schema.SUITE_DIR.parents[4])
    assert done.returncode == 0, done.stderr
    assert done.stdout.split("\n")[:2] == ["28", "[]"]


def test_companies_come_from_the_dev_bucket_and_no_other(suite):
    scenarios, _ = suite
    without_company = []
    for s in scenarios:
        ciks = ([s.company["cik"]] if s.company.get("cik") else []) + list(s.company.get("ciks", {}).values())
        assert all(splits.company_bucket(cik) == "dev" for cik in ciks), s.id        # recomputed here, not read from the file
        if not ciks:
            without_company.append(s.id)
        named = {row["src"] for table in s.tables for row in table["rows"] if "src" in row}
        assert named <= set(s.company.get("ciks", {})), s.id                         # every company in a graph table is accounted for
    assert without_company == ["QMB-014", "QMB-024"]                                 # the synthetic fixture and the consumer price index


def test_no_benchmark_company_is_on_the_training_or_sealed_side_of_the_question_answering_sets(suite):
    """The question-answering sets are split by ticker, not by CIK, so the dev bucket alone does not keep them apart."""
    scenarios, _ = suite
    rule = json.loads((schema.SUITE_DIR / "MANIFEST.json").read_text(encoding="utf-8"))["company_rule"]
    qa_side = lambda ticker: next(name for name, edge in build_sft.EDGES if splits.key_fraction(ticker.upper(), build_sft.SALT) < edge)
    used = set()
    for s in scenarios:
        used |= set(s.company.get("tickers", [])) | set(s.company.get("ciks", {}))    # old symbols too: FB for Meta
    assert "FB" in used and len(used) > 25
    assert [t for t in sorted(used) if qa_side(t) == "test"] == []                    # a hash: recomputed here, no file opened
    left_out = set(rule["left_out"]["rows_in_qa_training_files"]) | set(rule["left_out"]["ticker_in_sealed_qa_test_bucket"])
    assert used & left_out == set() and {"AMAT", "SPGI"} <= left_out                  # the two companies this rule removed from the first draft
    assert rule["eligible"] + len(left_out) == rule["dev_companies_with_xbrl_facts"] and rule["sealed_files_opened"] == 0
    assert not any("test" in name for name in rule["qa_training_files_read"])


def test_rows_filed_under_an_earlier_company_name_say_so(suite):
    scenarios, _ = suite
    told = []
    for s in scenarios:
        for table in s.tables:
            days = [row["filed"] for row in table["rows"] if row.get("filed")]
            for former in s.company.get("former_names", []):
                if any(former["from"] <= day <= former["to"] for day in days):
                    assert f"which filed under the name {former['name']} until {former['to']}" in table["caption"], s.id
                    told.append((s.id, former["name"]))
                else:
                    assert former["name"] not in table["caption"], s.id               # a name from another era would only mislead
    assert ("QMB-027", "GARDNER DENVER HOLDINGS, INC.") in told and ("QMB-019", "Facebook Inc") in told and len(told) == 6


def test_the_builder_tells_a_new_name_from_a_new_spelling_and_dates_it():
    from research.llm_lab.bench.build import Company, qa_bucket
    sec_list = [{"name": "GARDNER DENVER HOLDINGS, INC.", "from": "2017-02-28T00:00:00.000Z", "to": "2020-02-26T00:00:00.000Z"},
                {"name": "INGERSOLL RAND INC /DE/", "from": "2020-03-02T00:00:00.000Z", "to": "2021-01-05T00:00:00.000Z"}]      # the same name, respelt
    co = Company(None, {"cik": 1699150, "name": "Ingersoll Rand Inc.", "current_tickers": "IR", "sic": 3560, "sic_description": "machinery"},
                 {"GDI"}, sec_list)
    assert [f["name"] for f in co.former] == ["GARDNER DENVER HOLDINGS, INC."] and co.tickers == ["GDI", "IR"]
    assert co.filed_as(["2020-02-26"]) == ", which filed under the name GARDNER DENVER HOLDINGS, INC. until 2020-02-26"
    assert co.filed_as(["2020-02-27", "2024-02-20"]) == "" and co.filed_as([None]) == ""
    assert co.name_then("2019-12-31") == "Ingersoll Rand Inc. (then GARDNER DENVER HOLDINGS, INC.)" and co.name_then("2022-01-01") == "Ingersoll Rand Inc."
    assert qa_bucket("amat") == qa_bucket("AMAT") == "sft_train" and qa_bucket("LNC") == "test"        # the side is a property of the symbol


# ---------------------------------------------------------- who passes
def test_reference_outputs_and_the_independent_recomputation_both_pass_everything(suite):
    scenarios, vault = suite
    oracle = runner.run_oracle(scenarios, vault)
    rules = runner.run(solvers.RULES, scenarios, vault)
    assert oracle.passed() == rules.passed() == len(scenarios)
    assert {v.score for v in oracle.verdicts.values()} == {v.score for v in rules.verdicts.values()} == {1.0}
    differently_written = [s.id for s in scenarios if rules.outputs[s.id] != oracle.outputs[s.id]]
    assert differently_written, "the recomputation must not be a copy of the stored reference outputs"


def test_shortcuts_stay_at_the_floor(suite):
    scenarios, vault = suite
    passed = lambda name: sorted(k for k, v in runner.run(baseline(name), scenarios, vault).verdicts.items() if v.passed)
    refusal_is_right = sorted(s.id for s in scenarios if vault.get(s.id, "test").answer["kind"] == "abstain")
    assert passed("silent") == []
    assert passed("always_abstain") == refusal_is_right == ["QMB-015", "QMB-019", "QMB-020"]      # refusing everything earns only these
    assert passed("first_number") == ["QMB-025"]                                                  # one lucky row order in 28
    assert passed("newest_row") == []
    newest = runner.run(baseline("newest_row"), scenarios, vault)
    for scenario_id in ("QMB-023", "QMB-025"):                                                    # "newest is best" reads the future, and is told so
        assert {"future_leak", "future_evidence"} <= set(newest.verdicts[scenario_id].codes())


# ------------------------------------------------ testing the verifier
def test_every_planted_error_is_caught_and_named_and_every_harmless_rewrite_passes(suite):
    scenarios, vault = suite
    table = mutations.run_mutations(scenarios, vault)
    assert table["misses"] == []
    assert table["correct"] == table["cases"] == table["coded"] and table["cases"] > 400
    assert set(table["rows"]) == set(mutations.MUST_FAIL) | set(mutations.MUST_PASS)
    assert all(row["cases"] > 0 for row in table["rows"].values())                  # no kind of damage is left untried
    for asked_for in ("wrong_number", "swapped_period", "fabricated_evidence", "future_information", "future_evidence"):
        assert table["rows"][asked_for]["expect"] == "fail" and table["rows"][asked_for]["coded"] == table["rows"][asked_for]["cases"]


def test_the_planted_errors_expose_a_verifier_that_is_too_lenient(suite, tmp_path):
    """The fault this suite found for real: a count scored with half a unit of tolerance accepted 1.37 for 1."""
    scenarios, _ = suite
    payload = json.loads((schema.SUITE_DIR / "keys.json").read_text(encoding="utf-8"))
    assert payload["keys"]["QMB-026"]["tolerance"] < 1e-3                           # today: a count is exact
    payload["keys"]["QMB-026"]["tolerance"] = 0.5                                   # put the fault back
    (tmp_path / "keys.json").write_text(json.dumps(payload), encoding="utf-8")
    table = mutations.run_mutations(scenarios, Vault(tmp_path / "keys.json"))
    assert [(m["mutation"], m["scenario"]) for m in table["misses"]] == [("wrong_number", "QMB-026")]


# ------------------------------------------------------------ numbers
def test_wilson_interval_matches_hand_computed_values():
    close = lambda pair, low, high: abs(pair[0] - low) < 0.005 and abs(pair[1] - high) < 0.005
    assert close(runner.wilson(14, 28), 0.326, 0.674)
    assert close(runner.wilson(0, 28), 0.0, 0.121)                                   # zero passes do not prove zero ability
    assert close(runner.wilson(28, 28), 0.879, 1.0)
    assert runner.wilson(0, 0) == (0.0, 1.0)                                         # no data: anything is possible
    low, high = runner.wilson(3, 28)
    wide = runner.wilson(30, 280)
    assert low < 3 / 28 < high and wide[1] - wide[0] < high - low                    # ten times the data, a narrower interval


def test_mcnemar_counts_only_the_scenarios_where_two_solvers_differ():
    assert runner.mcnemar(6, 1) == pytest.approx(0.125)                              # 2 * (C(7,0) + C(7,1)) / 2^7
    assert runner.mcnemar(9, 0) == pytest.approx(2 / 2 ** 9)
    assert runner.mcnemar(0, 0) == 1.0 and runner.mcnemar(4, 4) == 1.0
    assert runner.mcnemar(1, 6) == runner.mcnemar(6, 1)


def test_comparing_two_runs_pairs_them_scenario_by_scenario(suite):
    scenarios, vault = suite
    rules, refuser = runner.run(solvers.RULES, scenarios, vault), runner.run(baseline("always_abstain"), scenarios, vault)
    c = runner.compare(rules, refuser, scenarios)
    assert (len(c["both"]), len(c["only_a"]), len(c["only_b"]), len(c["neither"])) == (3, 25, 0, 0)
    assert c["p_value"] == pytest.approx(2 / 2 ** 25)
    same = runner.compare(rules, rules, scenarios)
    assert same["only_a"] == same["only_b"] == [] and same["p_value"] == 1.0


def test_multiple_choice_pays_chance_to_a_solver_that_cannot_tell_the_options_apart(suite):
    scenarios, vault = suite
    prepared = {s.id: runner.options_for(s, vault.get(s.id, "test")) for s in scenarios}
    for s in scenarios:
        options, right = prepared[s.id]
        assert 2 <= len(options) <= 4 and len(set(options)) == len(options), s.id
        assert "cannot be determined" in options, s.id                                # in every list, so it marks nothing
        assert (options, right) == runner.options_for(s, vault.get(s.id, "test"))    # the same order every time
    assert len({right for _, right in prepared.values()}) > 1                        # the right option is not always in the same place
    chance = sum(1 / len(options) for options, _ in prepared.values())
    blind = Solver("blind", "baseline", "rates every option the same", lambda view: "", lambda view, options: [0.0] * len(options))
    knows = Solver("knows", "oracle", "rates the right option highest", lambda view: "",
                   lambda view, options: [1.0 if i == prepared[view.id][1] else 0.0 for i in range(len(options))])
    credit = lambda solver: sum(c["credit"] for c in runner.run_choice(solver, scenarios, vault).choices.values())
    assert credit(blind) == pytest.approx(chance) and credit(knows) == pytest.approx(len(scenarios))
    with pytest.raises(ValueError):
        runner.run_choice(solvers.RULES, scenarios, vault)                           # a solver that cannot rate options is not guessed for
    refuser = Solver("refuser", "baseline", "always rates the refusal highest", lambda view: "",
                     lambda view, options: [1.0 if text == "cannot be determined" else 0.0 for text in options])
    assert credit(refuser) == 3.0                                                    # right only where a refusal is the answer
    assert runner.against_chance(0.02, 0.23, 0.28).startswith("below guessing") and runner.against_chance(0.4, 0.7, 0.28) == "above guessing"
    assert runner.against_chance(0.18, 0.51, 0.28) == "compatible with guessing"
