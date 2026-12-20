"""
Tests for the Phase 3.6 healthcheck (research/llm_lab/healthcheck.py).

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
