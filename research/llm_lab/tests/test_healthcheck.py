"""
Tests for the healthcheck (research/llm_lab/healthcheck.py), Phase 3.6 rows and the Phase 3.7 and 4A additions.

    .venv-research/bin/python -m pytest research/llm_lab/tests/test_healthcheck.py
"""

from __future__ import annotations

import json
import os
import stat

import pytest

from research.llm_lab import healthcheck as hc


def test_a_check_that_crashes_is_a_failure_with_its_reason():
    def broken():
        raise RuntimeError("disk on fire")
    c = hc._run("area", "broken", broken)
    assert c.status == "FAIL" and "RuntimeError: disk on fire" in c.detail


def test_capabilities_that_were_not_run_are_never_reported_as_passing():
    assert hc.neural_accuracy()[0] == "BLOCKED"
    assert hc.missing()[0] == "NOT TESTED"


def test_isolation_passes_here_and_fails_when_production_imports_the_lab(tmp_path, monkeypatch):
    assert hc.isolation()[0] == "PASS"
    (tmp_path / "bot.py").write_text("import os\nfrom research.llm_lab import hybrid\n")
    (tmp_path / "requirements.txt").write_text("requests\nnumpy\n")
    monkeypatch.setattr(hc, "ROOT", tmp_path)
    status, detail, _ = hc.isolation()
    assert status == "FAIL" and "bot.py" in detail
    (tmp_path / "bot.py").write_text("import os\n")
    (tmp_path / "requirements.txt").write_text("requests\nnumpy\ntorch>=2\n")   # numpy is allowed, torch is not
    status, detail, _ = hc.isolation()
    assert status == "FAIL" and "torch" in detail and "numpy" not in detail.split("requirements.txt:")[1]


def _sealed(root, size_ok=True, writable=False, reads=0):
    d = root / "sft" / "v1" / "test"
    d.mkdir(parents=True)
    (d / "test.jsonl").write_text("x" * 10)
    (d / "LOCK.json").write_text(json.dumps({"files": {"test.jsonl": {"sha256": "-", "bytes": 10 if size_ok else 11}}}))
    os.chmod(d / "test.jsonl", stat.S_IRUSR | (stat.S_IWUSR if writable else 0))
    if reads:
        (d / "ACCESS_LOG.jsonl").write_text('{"reason": "final evaluation"}\n' * reads)
    return root


@pytest.mark.parametrize("kw, status", [({}, "PASS"), ({"size_ok": False}, "FAIL"), ({"writable": True}, "FAIL"), ({"reads": 2}, "WARNING")])
def test_seals_are_checked_by_size_permission_and_log_never_by_reading(tmp_path, monkeypatch, kw, status):
    monkeypatch.setattr(hc, "DATASETS", _sealed(tmp_path, **kw))
    import builtins, io, pathlib
    opened = []
    def watch(owner, name):
        real = getattr(owner, name)
        def spy(first, *a, **k):
            opened.append(str(first))
            return real(first, *a, **k)
        monkeypatch.setattr(owner, name, spy)
    for owner, name in ((builtins, "open"), (io, "open"), (pathlib.Path, "open"), (pathlib.Path, "read_text"), (pathlib.Path, "read_bytes")):
        watch(owner, name)
    assert hc.seals()[0] == status
    assert any(p.endswith("LOCK.json") for p in opened)               # the spies do see file reads...
    assert not any(p.endswith("test.jsonl") for p in opened)          # ...and the sealed file itself is never opened


def test_the_exit_code_is_one_only_when_something_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(hc, "CHECKS", [("a", "fine", lambda: ("PASS", "ok", {})), ("a", "later", lambda: ("NOT TESTED", "-", {}))])
    assert hc.main(["--save", str(tmp_path / "h.json")]) == 0
    monkeypatch.setattr(hc, "CHECKS", [("a", "broken", lambda: ("FAIL", "no", {}))])
    assert hc.main(["--save", str(tmp_path / "h.json")]) == 1
    assert json.loads((tmp_path / "h.json").read_text())["checks"][0]["status"] == "FAIL"


def test_phase_3_7_rows_are_not_tested_without_their_measurements(tmp_path, monkeypatch):
    monkeypatch.setattr(hc, "EVAL37", tmp_path)
    for fn in (hc.reward_v2, hc.smoke_test, hc.audits):
        assert fn()[0] == "NOT TESTED"


def test_reward_v2_row_warns_when_the_held_out_rates_miss_their_limits(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(hc, "EVAL37", tmp_path)
    (tmp_path / "reward" / "first_pass_train").mkdir(parents=True)
    def save(far, frr):
        summary = {"outputs": 100, "false_acceptance": {"v1": 0.8, "v2": far}, "false_rejection": {"v1": 0.0, "v2": frr}}
        (tmp_path / "reward" / "first_pass_train" / "rl_train_held_out.json").write_text(json.dumps({"summary": summary}))
    save(0.004, 0.01)
    assert hc.reward_v2()[0] == "PASS"
    save(0.05, 0.01)
    assert hc.reward_v2()[0] == "WARNING"
    later = {"outputs": 100, "false_acceptance": {"v1": 0.8, "v2": 0.0}, "false_rejection": {"v1": 0.0, "v2": 0.0}}
    (tmp_path / "reward" / "report.json").write_text(json.dumps({"sets": {"rl_train_seen": {"summary": later}}}))
    status, detail, _ = hc.reward_v2()
    assert status == "WARNING" and "no longer held out" in detail          # a re-run after a fix cannot replace the held-out figure


def test_a_pretraining_dev_split_is_not_a_train_split(tmp_path, monkeypatch):
    """'pretrain dev' contains the letters 'train': a substring test failed the audit for bench pages that sit in dev, by design."""
    import json
    monkeypatch.setattr(hc, "EVAL37", tmp_path)
    for name in ("quality", "leakage"):
        (tmp_path / name).mkdir()
    (tmp_path / "quality" / "quality.json").write_text("{}")
    def save(records, overlap):
        (tmp_path / "leakage" / "leakage.json").write_text(json.dumps({
            "qa": {"company_overlap": overlap}, "future": {"quant_rows_known_after_their_date": 0},
            "bench": {"company_records": records}}))
    save({"QMB-002": {"pretrain dev": 68}, "QMB-016": {"sft dev": 283, "rl dev": 283}}, {"sft_dev & sft_train": 0, "rl_dev & sft_dev": 10})
    assert hc.audits()[0] == "PASS"
    save({"QMB-002": {"pretrain train": 3}}, {"sft_dev & sft_train": 0})
    assert hc.audits()[0] == "FAIL"
    save({}, {"rl_train & sft_dev": 2})
    assert hc.audits()[0] == "FAIL"


def test_reward_rates_are_counted_not_read_from_the_rounded_summary(tmp_path, monkeypatch):
    """The summary stores 28 of 80,974 as 0.0003; printed as a rate that reads 0.030%, not the measured 0.0346%."""
    import json
    monkeypatch.setattr(hc, "EVAL37", tmp_path)
    (tmp_path / "reward" / "first_pass_train").mkdir(parents=True)
    cases = {"unsupported_cause": {"kind": "corruption", "n": 80_974, "v1_accepted": 71_502, "v2_accepted": 28},
             "reference": {"kind": "reference", "n": 18_149, "v1_accepted": 18_149, "v2_accepted": 18_149}}
    summary = {"outputs": 99_123, "false_acceptance": {"v1": 0.883, "v2": 0.0003}, "false_rejection": {"v1": 0.0, "v2": 0.0},
               "cases": cases}
    (tmp_path / "reward" / "first_pass_train" / "rl_train_held_out.json").write_text(json.dumps({"summary": summary}))
    status, detail, data = hc.reward_v2()
    assert status == "PASS" and "28 (0.0346%)" in detail and "71,502 of 80,974 (88.30%)" in detail
    assert abs(data["false_acceptance"]["v2"] - 28 / 80_974) < 1e-12


def test_the_validator_row_counts_fixed_and_remaining_false_rejections_from_the_rows(tmp_path, monkeypatch):
    """'Fixed since' must not hide the false rejections that remain; a tuning-sample row is not held out."""
    import json
    monkeypatch.setattr(hc, "EVAL37", tmp_path)
    (tmp_path / "convert").mkdir()
    rows = [{"class": "verifier defect fixed: a", "now": None, "tuning_sample": False},
            {"class": "verifier defect fixed: b", "now": None, "tuning_sample": False},
            {"class": "verifier limitation: c", "now": "unsupported_number", "tuning_sample": False},
            {"class": "correct: d", "now": "unsupported_number", "tuning_sample": False},
            {"class": "verifier defect fixed: e", "now": None, "tuning_sample": True}]
    def write(false_rejections):
        held = {"records": 1_000, "verifier false rejection": false_rejections, "verifier_false_rejection_rate": 0.003}
        (tmp_path / "convert" / "first_pass_rejections.json").write_text(json.dumps({"summary": {"held out": held}, "rows": rows}))
    write(3)
    status, detail, _ = hc.validator()
    assert status == "PASS" and "falsely rejected 3 (0.30%)" in detail and "2 fixed since, 1 remains (verifier limitation)" in detail
    write(4)
    status, detail, _ = hc.validator()
    assert status == "WARNING" and "the rows hold 3 false rejections, the summary 4" in detail


def test_the_throughput_row_needs_a_measurement_awake_on_mains_power_that_holds_its_speed(tmp_path, monkeypatch):
    monkeypatch.setattr(hc, "EVAL4A", tmp_path)
    assert hc.training_throughput()[0] == "NOT TESTED"

    def save(power="Now drawing from 'AC Power'", sleep_prevented=True, share=0.97, finite=True):
        result = {"conditions_start": {"time": "t", "power": power, "sleep_prevented": sleep_prevented, "low_power_mode": "0"},
                  "real": {"tokens_per_second": 40_000, "updates": 50, "losses_finite": finite},
                  "sustained": {"ok": True, "thermal": [[0.0, 0], [30.0, 1]],
                                "summary": {"early_tokens_per_second": 40_000, "late_tokens_per_second": round(40_000 * share),
                                            "late_over_early": share, "seconds": 900.0}},
                  "budget": {"at the late (hot) sustained speed": {"total_minutes": 12.5}}}
        (tmp_path / "throughput.json").write_text(json.dumps(result))

    save()
    status, detail, data = hc.training_throughput()
    assert status == "PASS" and "40,000 tokens/s" in detail and "12.5 min" in detail and data["late_over_early"] == 0.97
    save(power="Now drawing from 'Battery Power'")
    assert hc.training_throughput()[0] == "WARNING"                              # the Phase 3.7 smoke test's conditions
    save(sleep_prevented=False)
    assert hc.training_throughput()[0] == "WARNING"
    save(share=0.85)
    assert hc.training_throughput()[0] == "WARNING"                              # throttled by more than 10% over the run
    save(finite=False)
    assert hc.training_throughput()[0] == "FAIL"
    save()
    result = json.loads((tmp_path / "throughput.json").read_text())
    result["budget"]["along the sustained curve, from a cool start"] = {"total_minutes": 11.9}
    (tmp_path / "throughput.json").write_text(json.dumps(result))
    status, detail, data = hc.training_throughput()
    assert "11.9 min from a cool start, 12.5 min at the hot speed" in detail and data["full_run_minutes"] == 11.9
