"""
Financial question-answering sets: FinQA, ConvFinQA and TAT-QA.

All three ask questions about real pages of company reports (a table plus the
text around it) and, unlike most QA data, record HOW the answer is computed:

  FinQA       a small program per question, e.g.  subtract(5829, 5735), divide(#0, 5735)
  ConvFinQA   a chain of questions about one page, with a program per turn
  TAT-QA      a derivation string (e.g. "(4.2 - 3.9) / 3.9"), the answer type and its scale

That is what makes them usable twice: as (question -> answer) pairs for
supervised fine-tuning, and as tasks whose answer a program can CHECK, which
is what a reinforcement-learning reward needs.

This module only downloads the files (pinned to a commit) and hands out the
raw records. Turning them into training examples is data/build_sft.py and
data/build_rl.py.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Iterator

from research.llm_lab.data.store import Fetched, RawStore

FINQA_REVISION = "0f16e2867befa6840783e58be38c9efb9229d742"
CONVFINQA_REVISION = "cf3eed2d5984960bf06bb8145bcea5e80b0222a6"
TATQA_REVISION = "870accc41953dcde885aabeb963d94aabdc0fbc3"

# split -> (address, the most bytes expected). The limits are the sizes GitHub listed on 2026-12-13, rounded up.
FINQA_FILES = {
    split: (f"https://raw.githubusercontent.com/czyssrs/FinQA/{FINQA_REVISION}/dataset/{split}.json", limit)
    for split, limit in (("train", 80_000_000), ("dev", 12_000_000), ("test", 15_000_000))
}
CONVFINQA_ZIP = (f"https://raw.githubusercontent.com/czyssrs/ConvFinQA/{CONVFINQA_REVISION}/data.zip", 18_000_000)
TATQA_FILES = {
    split: (f"https://raw.githubusercontent.com/NExTplusplus/TAT-QA/{TATQA_REVISION}/dataset_raw/tatqa_dataset_{name}.json", limit)
    for split, name, limit in (("train", "train", 13_500_000), ("dev", "dev", 2_000_000), ("test", "test_gold", 2_500_000))
}


def fetch_all(store: RawStore) -> list[Fetched]:
    """Download every file of the three sets (about 138 MB together). Files already stored are not fetched again."""
    got = []
    for split, (url, limit) in FINQA_FILES.items():
        got.append(store.fetch("finqa", f"{split}.json", url, purpose="sft", max_bytes=limit))
    got.append(store.fetch("convfinqa", "data.zip", CONVFINQA_ZIP[0], purpose="sft", max_bytes=CONVFINQA_ZIP[1]))
    for split, (url, limit) in TATQA_FILES.items():
        got.append(store.fetch("tatqa", f"{split}.json", url, purpose="sft", max_bytes=limit))
    return got


def finqa_records(store: RawStore, split: str) -> list[dict]:
    """Raw FinQA records of one split ("train", "dev" or "test")."""
    return json.loads(store.path("finqa", f"{split}.json").read_text(encoding="utf-8"))


def tatqa_records(store: RawStore, split: str) -> list[dict]:
    """Raw TAT-QA records of one split. One record is one table with its paragraphs and several questions."""
    return json.loads(store.path("tatqa", f"{split}.json").read_text(encoding="utf-8"))


def convfinqa_members(store: RawStore) -> list[str]:
    with zipfile.ZipFile(store.path("convfinqa", "data.zip")) as z:
        return [i.filename for i in z.infolist() if not i.is_dir()]


def convfinqa_records(store: RawStore, member: str) -> list[dict]:
    """Raw ConvFinQA records from one file inside data.zip, read without unpacking the archive to disk."""
    with zipfile.ZipFile(store.path("convfinqa", "data.zip")) as z:
        with z.open(member) as f:
            return json.loads(f.read().decode("utf-8"))


def iter_all(store: RawStore) -> Iterator[tuple[str, str, dict]]:
    """(dataset, split, raw record) for everything that is stored."""
    for split in FINQA_FILES:
        for r in finqa_records(store, split):
            yield "finqa", split, r
    for split in TATQA_FILES:
        for r in tatqa_records(store, split):
            yield "tatqa", split, r
    for member in convfinqa_members(store):
        if member.endswith(".json") and "turn" not in Path(member).name and "__MACOSX" not in member:
            split = Path(member).stem
            for r in convfinqa_records(store, member):
                yield "convfinqa", split, r
