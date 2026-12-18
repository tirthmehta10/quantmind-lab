"""
Who goes where: splits by company AND by time.

A random split of financial text is nearly worthless as a test of
generalisation, for two reasons that are specific to this kind of data.

1. A company repeats itself. Most of a 10-K is carried over from last year's
   10-K. If the 2017 report is in the training set and the 2018 report of the
   same company is in the validation set, a low validation loss mostly shows
   that the model remembers the company. So a company's reports must all sit
   on one side: the split is made on the company (its SEC number, the CIK).

2. Time runs one way. A model that will be used tomorrow is always trained on
   the past and asked about the future. Validating on text from the same
   years as the training text hides the cost of new events and new wording.
   So evaluation years come strictly after training years.

Both rules at once give this table (years are filing years):

                     2016-2018      2019            2020
    train companies  TRAIN          val_seen (*)    not used
    dev companies    not used       DEV             not used
    val companies    not used       VAL             not used
    test companies   not used       not used        TEST (sealed)

    (*) only companies that really have a report in TRAIN

  TRAIN     what the model learns from
  DEV       unseen companies, later year: used to choose things (when to stop,
            which size, which learning rate). Because choices are made on it,
            its loss is slightly optimistic.
  VAL       unseen companies, later year, never used for choices: the number
            that is reported as "generalisation"
  val_seen  companies the model HAS read, one year later. VAL minus val_seen
            is how much of the model's skill is memory of specific companies.
  TEST      unseen companies, latest year, sealed (data/locked.py) until a
            final model exists.

The cells marked "not used" are the price of a clean split: about half the
filings are set aside so that no company and no year can leak.

The company's side is decided by a hash of its CIK, not by a random number
generator: the answer for a company never changes when more data is added
later, and it needs no stored list.

    u = first 8 bytes of SHA-256("salt:CIK") as a fraction in [0, 1)
    u < 0.70 train | < 0.80 dev | < 0.90 val | else test
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass

BUCKETS = ("train", "dev", "val", "test")
SPLITS = ("train", "dev", "val", "val_seen", "test")


@dataclass(frozen=True)
class SplitPolicy:
    salt: str = "quantmind-company-split-v1"
    fractions: tuple[float, float, float, float] = (0.70, 0.10, 0.10, 0.10)   # train, dev, val, test companies
    train_years: tuple[int, ...] = (2016, 2017, 2018)
    select_years: tuple[int, ...] = (2019,)                                     # dev, val and val_seen
    test_years: tuple[int, ...] = (2020,)

    def __post_init__(self) -> None:
        if abs(sum(self.fractions) - 1.0) > 1e-9 or min(self.fractions) <= 0:
            raise ValueError("fractions must be positive and sum to 1")
        if not (max(self.train_years) < min(self.select_years) and max(self.select_years) < min(self.test_years)):
            raise ValueError("years must be ordered: training, then selection, then test")


DEFAULT_POLICY = SplitPolicy()


def key_fraction(key: str, salt: str) -> float:
    """A fixed pseudo-random number in [0, 1) for any identifying string (a CIK, a ticker, a document id)."""
    digest = hashlib.sha256(f"{salt}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def company_fraction(cik: int | str, salt: str) -> float:
    """A fixed pseudo-random number in [0, 1) for this company."""
    return key_fraction(str(int(cik)), salt)


def company_bucket(cik: int | str, policy: SplitPolicy = DEFAULT_POLICY) -> str:
    u, edge = company_fraction(cik, policy.salt), 0.0
    for name, fraction in zip(BUCKETS, policy.fractions):
        edge += fraction
        if u < edge:
            return name
    return BUCKETS[-1]


def assign(cik: int | str, year: int, policy: SplitPolicy = DEFAULT_POLICY) -> str | None:
    """
    The split a filing belongs to, or None if it is set aside.
    "val_seen" is provisional: the builder keeps it only when the company also has a filing in "train".
    """
    bucket, year = company_bucket(cik, policy), int(year)
    if bucket == "train":
        if year in policy.train_years:
            return "train"
        return "val_seen" if year in policy.select_years else None
    if bucket in ("dev", "val"):
        return bucket if year in policy.select_years else None
    return "test" if year in policy.test_years else None


def audit(rows: list[tuple[int, int, str]], policy: SplitPolicy = DEFAULT_POLICY) -> dict:
    """
    Check a finished assignment. rows: (cik, year, split) for every kept filing.
    Returns counts per split and a list of problems (empty when the split is clean).
    """
    companies: dict[str, set[int]] = {s: set() for s in SPLITS}
    years: dict[str, set[int]] = {s: set() for s in SPLITS}
    for cik, year, split in rows:
        companies[split].add(int(cik))
        years[split].add(int(year))
    problems = []
    for a in ("dev", "val", "test"):
        for b in SPLITS:
            if a != b and companies[a] & companies[b]:
                problems.append(f"{len(companies[a] & companies[b])} companies are in both {a} and {b}")
    if companies["val_seen"] - companies["train"]:
        problems.append("val_seen holds companies that are not in train")
    last_train = max(policy.train_years)                         # the policy's years, not just the years present
    if years["train"] and max(years["train"]) > last_train:
        problems.append("train holds a year after the training years")
    for s in ("dev", "val", "val_seen", "test"):
        if years[s] and min(years[s]) <= last_train:
            problems.append(f"{s} holds a year that is not after the training years")
    return {"filings": dict(Counter(split for _, _, split in rows)),
            "companies": {s: len(c) for s, c in companies.items()},
            "years": {s: sorted(y) for s, y in years.items()}, "problems": problems}
