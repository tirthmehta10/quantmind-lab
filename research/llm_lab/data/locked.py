"""
Locked test sets.

A test set answers one question: "how good is the finished model on data that
played no part in building it?" It can answer that only once. Every time a
number from the test set influences a decision (which checkpoint, which size,
which learning rate, whether to keep going), a little of the test set leaks
into the model, and the final number becomes too good to be true. Phase 2
measured this effect on a small scale: the validation loss of a checkpoint
CHOSEN on that same validation text was optimistic.

So the test set is sealed the moment it is built:

  seal(dir)          hash every file into LOCK.json and make the files read-only
  guard(path)        called by the lab's training-side loaders: raises if the
                     path is inside a sealed directory
  open_locked(dir, reason=..., who=...)
                     the only sanctioned way in: checks the hashes, appends a
                     line to ACCESS_LOG.jsonl, returns the file paths
  verify(dir)        do the files still match the hashes taken at sealing?

This is an audit trail and a guard against accidents, not a security system:
anyone can still open the files by hand. What it guarantees is that normal lab
code cannot read the test set silently, and that every sanctioned read leaves
a dated reason behind. An empty access log is the evidence that the reported
validation numbers were not tuned on the test set.
"""

from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

from research.llm_lab.data.store import sha256_file

LOCK = "LOCK.json"
LOG = "ACCESS_LOG.jsonl"


class LockedError(PermissionError):
    """Something tried to read a sealed test set without going through open_locked()."""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.name not in (LOCK, LOG))


def seal(directory: str | Path, *, note: str) -> dict:
    """Record a SHA-256 for every file under `directory` and make the files read-only."""
    directory = Path(directory)
    if (directory / LOCK).exists():
        raise LockedError(f"{directory} is already sealed; a sealed set is never re-sealed or rebuilt in place")
    files = _files(directory)
    if not files:
        raise ValueError(f"{directory}: nothing to seal")
    lock = {"sealed_at": _now(), "note": note,
            "files": {str(p.relative_to(directory)): {"sha256": sha256_file(p), "bytes": p.stat().st_size} for p in files}}
    for p in files:
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)             # read-only for everyone
    (directory / LOCK).write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    return lock


def is_sealed(directory: str | Path) -> bool:
    return (Path(directory) / LOCK).exists()


def sealed_root(path: str | Path) -> Path | None:
    """The sealed directory that contains `path`, if any."""
    path = Path(path).resolve()
    for candidate in (path, *path.parents):
        if (candidate / LOCK).exists():
            return candidate
    return None


def guard(path: str | Path) -> Path:
    """Return `path` unchanged, or raise if it lies inside a sealed test set."""
    root = sealed_root(path)
    if root is not None:
        raise LockedError(f"{path} is inside the sealed test set {root}. Training and tuning code must not read it; "
                          "a final evaluation goes through data.locked.open_locked(reason=...).")
    return Path(path)


def verify(directory: str | Path) -> list[str]:
    """Problems found when comparing the files with LOCK.json. An empty list means untouched."""
    directory = Path(directory)
    lock = json.loads((directory / LOCK).read_text(encoding="utf-8"))
    problems = []
    for name, expected in lock["files"].items():
        p = directory / name
        if not p.exists():
            problems.append(f"{name}: missing")
        elif p.stat().st_size != expected["bytes"] or sha256_file(p) != expected["sha256"]:
            problems.append(f"{name}: content changed since sealing")
    for p in _files(directory):
        if str(p.relative_to(directory)) not in lock["files"]:
            problems.append(f"{p.relative_to(directory)}: added after sealing")
    return problems


def access_log(directory: str | Path) -> list[dict]:
    p = Path(directory) / LOG
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def open_locked(directory: str | Path, *, reason: str, who: str) -> list[Path]:
    """
    The one sanctioned way to read a sealed test set. Refuses without a real
    reason, refuses if the files no longer match their hashes, and writes the
    access to ACCESS_LOG.jsonl BEFORE handing out the paths.
    """
    directory = Path(directory)
    if not is_sealed(directory):
        raise LockedError(f"{directory} is not a sealed test set")
    if len(reason.strip()) < 20:
        raise LockedError("give a reason of at least 20 characters: what is evaluated, and why now")
    if not who.strip():
        raise LockedError("say who is opening the test set")
    problems = verify(directory)
    if problems:
        raise LockedError(f"{directory} no longer matches its seal: {problems}")
    entry = {"opened_at": _now(), "who": who.strip(), "reason": reason.strip(),
             "previous_accesses": len(access_log(directory))}
    with open(directory / LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return _files(directory)
