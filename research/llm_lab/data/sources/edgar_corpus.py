"""
10-K text from EDGAR-CORPUS (Loukas et al., 2021; Apache-2.0).

A 10-K is the annual report every US-listed company files with the SEC. The
corpus has one JSON line per filing, already cut into the standard items:

    {"filename": "320193_2019.htm", "cik": "320193", "year": "2019",
     "section_1": "Item 1. Business ...", "section_1A": "Item 1A. Risk Factors ...", ...}

Upstream publishes each year as three files: train (80% of that year's
filings), validate (10%) and test (10%), split at random. The lab does NOT use
those names as its own splits; it treats a file as "a random tenth of the
year" and makes its own splits by company and by year (data/splits.py).

Files are several hundred megabytes, so they are read one line at a time:
memory use is one filing, whatever the file size.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from research.llm_lab.data.store import Fetched, RawStore

REVISION = "7e90f0f342569b35213445f809cfaf3b91f9964f"
BASE = f"https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/{REVISION}"

# (year, part) -> (bytes, SHA-256), as listed by the Hugging Face API on 2026-12-13.
# A download whose hash differs is rejected, so what trains the model is exactly what upstream published.
FILES: dict[tuple[int, str], tuple[int, str]] = {
    (2016, "validate"): (180118209, "e86aa38970eaa742727088e108387ab9b478790e4a0cb053eda98229191db2bb"),
    (2017, "validate"): (176157743, "c231c1c1113cf2fd15a14b686163790c3afeb84aa98f88a1621446d48ada8285"),
    (2018, "validate"): (183294040, "f0c62c3cec722a9e7f1e92ceb81e7b213bd6dacbd8b7ab4869207109ac56666e"),
    (2019, "validate"): (177385006, "9b220d29c23341cc9fa528dd81bdd06484aa246ad478231f57bb0097dd03b07e"),
    (2020, "validate"): (195364788, "89bba2f87645bf0e6639204987fe71434fcf6d63222cee7d92f85e192a2d9f59"),
    (2016, "test"): (179298844, "3d3be96ec83b9b10dad8c192ab55156cc8d410572666ce276a240cb0d26b4d9d"),
    (2017, "test"): (186275822, "05c200ed50a40d59f800fcbaa1f2b19128bd32aeb19a92f92d9b7f34a7534967"),
    (2018, "test"): (184475611, "f66ce0755e86fed09b986905c59962cfed9b28a523cdce57723075157c9c44c7"),
    (2019, "test"): (178112607, "abb9947646fbc32a48dcb56f35f668fcef2f628307f6d7c14cc5c2fc14466042"),
    (2020, "test"): (194501145, "5409efc829acfde7e1f96b93ff52be0b55e22dd47e2495986ce765f556538f72"),
    (2016, "train"): (1486550439, "172a381312ae474a066d3f985b3ad1f001389f1bcc6304c20daff4f0e128ed07"),
    (2017, "train"): (1473872843, "0705d6c70db3109869c11ac3dedbfc61461d5b6da1c08596b105257b9a8c20fb"),
    (2018, "train"): (1448040916, "e81d3d4d380f00a5bc965f5f1d55a882d5f5c7bfdc905530b0b183a6124968ef"),
    (2019, "train"): (1435739542, "9f05959fe52a99536c474c8cf61f2197e9bbce6c16b2a1c2dd4a81622e0a8d91"),
    (2020, "train"): (1557050199, "ee605e79b4ac9f91d6571228b3ad4c4db4509e741efba4438c679433a104f2bc"),
}

# The items of a 10-K in filing order. Item 7 (management's discussion) and
# 1A (risk factors) hold most of the prose; item 8 holds the statements.
SECTIONS = ("1", "1A", "1B", "2", "3", "4", "5", "6", "7", "7A", "8", "9", "9A", "9B",
            "10", "11", "12", "13", "14", "15")

_SPACES = re.compile(r"[ \t  ​]+")
_BLANK_LINES = re.compile(r"\n{3,}")


def fetch(store: RawStore, year: int, part: str = "validate") -> Fetched:
    size, sha = FILES[(year, part)]
    return store.fetch("edgar_corpus", f"{year}_{part}.jsonl", f"{BASE}/{year}/{part}.jsonl",
                       purpose="pretraining", max_bytes=size, expect_sha256=sha)


def iter_filings(path: str | Path) -> Iterator[dict]:
    """One dict per filing, read line by line."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def clean(text: str) -> str:
    """Whitespace only: no words are added, removed or changed."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    return _BLANK_LINES.sub("\n\n", text).strip()


def filing_text(row: dict) -> str:
    """The filing as one document: its non-empty items in filing order, separated by a blank line."""
    parts = [clean(row.get(f"section_{s}") or "") for s in SECTIONS]
    return "\n\n".join(p for p in parts if p)


def section_sizes(row: dict) -> dict[str, int]:
    return {s: len(row.get(f"section_{s}") or "") for s in SECTIONS}
