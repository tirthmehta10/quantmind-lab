"""
SEC EDGAR, directly from the SEC.

Per-company interfaces (free, no key):

  company_tickers    www.sec.gov/files/company_tickers.json       ticker -> CIK, current listings
  submissions        data.sec.gov/submissions/CIK##########.json   every filing a company made, with dates
  company facts      data.sec.gov/api/xbrl/companyfacts/...        every number tagged in its financial statements

Bulk archives (rebuilt by the SEC every night; one request instead of thousands):

  companyfacts.zip   the company-facts file of EVERY filer
  submissions.zip    the submissions file of EVERY filer

For history at scale the bulk archives are the polite choice: the SEC asks
clients to "download only what you need" with few requests, and one archive
replaces one request per company. Members are read straight out of the zip, so
nothing is unpacked to disk.

Why company facts matter for a model that must not see the future: each fact
comes with `filed`, the day the SEC received it. Revenue for the quarter that
ended on 30 June is not knowable on 30 June; it becomes knowable on the filing
day some weeks later. Joining on `filed` instead of on the period end is what
makes a fundamentals table "point in time".

Identity. The SEC asks automated clients to declare who they are (a name and
a contact address) and to stay under 10 requests a second. A request under a
generic client name was refused with HTTP 403 on 2026-12-13. The lab never
invents or guesses a contact: SecClient reads SEC_USER_AGENT from the
environment, or from that one line of the repository's .env file, and refuses
to start without it. The contact is sent to sec.gov only; it is never written
to a manifest or a log, and a redirect to any other site is refused.

Rate. sources.json sets 0.5 s between requests to sec.gov (2 a second, a fifth
of what the SEC allows). The store enforces it across every process on this
machine, keeps what it has downloaded, and gives up after a bounded number of
retries.
"""

from __future__ import annotations

import json
import zipfile
from datetime import date
from pathlib import Path

from research.llm_lab.data import registry
from research.llm_lab.data.store import Fetched, RawStore, env_value

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
BULK_FACTS_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
BULK_SUBMISSIONS_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
# One small file per business day listing every filing the SEC published that day: CIK|Company Name|Form Type|Date Filed|File Name
DAILY_INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{quarter}/master.{stamp}.idx"
# One file of one filing's folder: FilingSummary.xml lists the rendered statements (R1.htm, R2.htm, ...) of an XBRL filing.
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{folder}/{filename}"


def archive_url(cik: int, accession: str, filename: str) -> str:
    """'0000915912-25-000005' -> .../edgar/data/915912/000091591225000005/<filename> (the folder drops the dashes)."""
    return ARCHIVE_URL.format(cik=int(cik), folder=accession.replace("-", ""), filename=filename)

# A small, widely reported set of US-GAAP tags. Companies choose their own
# tags, so one concept can appear under several names (revenue has three here).
DEFAULT_TAGS = (
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
    "NetIncomeLoss", "OperatingIncomeLoss", "EarningsPerShareDiluted",
    "Assets", "Liabilities", "StockholdersEquity", "CashAndCashEquivalentsAtCarryingValue",
    "NetCashProvidedByUsedInOperatingActivities", "CommonStockSharesOutstanding",
)


class IdentityRequired(PermissionError):
    """No contact string is set, and the SEC does not serve clients without one."""


class SecClient:
    def __init__(self, store: RawStore, user_agent: str | None = None) -> None:
        access = registry.load()["sources"]["sec_edgar"]["access"]
        self.user_agent = user_agent or env_value(access["identity_env"])
        if not self.user_agent:
            raise IdentityRequired(
                "The SEC serves automated clients only if they declare a contact. Put a contact string of your "
                'choice in the environment or in .env, for example:  SEC_USER_AGENT="Your Name your.address@example.com"')
        self.store = store
        self.store.min_interval = max(self.store.min_interval, access["min_seconds_between_requests"])

    def _get(self, name: str, url: str, max_bytes: int, refresh: bool = False, purpose: str = "quant") -> Fetched:
        return self.store.fetch("sec_edgar", name, url, purpose=purpose, max_bytes=max_bytes, refresh=refresh,
                                headers={"User-Agent": self.user_agent}, private_headers=True)

    def size_of(self, url: str) -> dict:
        """How big a file is, without downloading it."""
        return self.store.probe("sec_edgar", url, purpose="quant", headers={"User-Agent": self.user_agent},
                                private_headers=True)

    def company_tickers(self, refresh: bool = False) -> dict[str, int]:
        got = self._get("company_tickers.json", TICKERS_URL, 5_000_000, refresh, purpose="lookup")
        return parse_tickers(json.loads(got.path.read_text(encoding="utf-8")))

    def submissions(self, cik: int, refresh: bool = False) -> dict:
        got = self._get(f"submissions/CIK{cik:010d}.json", SUBMISSIONS_URL.format(cik=cik), 20_000_000, refresh)
        return json.loads(got.path.read_text(encoding="utf-8"))

    def company_facts(self, cik: int, refresh: bool = False) -> dict:
        got = self._get(f"companyfacts/CIK{cik:010d}.json", FACTS_URL.format(cik=cik), 60_000_000, refresh)
        return json.loads(got.path.read_text(encoding="utf-8"))

    def daily_index(self, day: date) -> list[dict]:
        """Every filing published on one business day. Raises FetchError where the SEC has no index (holidays, today)."""
        url = DAILY_INDEX_URL.format(year=day.year, quarter=(day.month - 1) // 3 + 1, stamp=day.strftime("%Y%m%d"))
        got = self._get(f"daily_index/master.{day.strftime('%Y%m%d')}.idx", url, 20_000_000)
        return parse_daily_index(got.path.read_text(encoding="latin-1"))

    def bulk_company_facts(self, max_bytes: int, refresh: bool = False) -> Fetched:
        """The nightly archive of every filer's company facts. State its size (size_of) before calling."""
        return self._get("bulk/companyfacts.zip", BULK_FACTS_URL, max_bytes, refresh)

    def bulk_submissions(self, max_bytes: int, refresh: bool = False) -> Fetched:
        """The nightly archive of every filer's submissions index."""
        return self._get("bulk/submissions.zip", BULK_SUBMISSIONS_URL, max_bytes, refresh)

    def archive_file(self, cik: int, accession: str, filename: str, max_bytes: int = 5_000_000) -> Fetched:
        """One small file of one filing (Phase 3.7: FilingSummary.xml and a rendered statement page, to check a tag rule)."""
        name = f"archives/{int(cik)}/{accession.replace('-', '')}/{filename}"
        return self._get(name, archive_url(cik, accession, filename), max_bytes, purpose="lookup")


class BulkArchive:
    """
    Read single companies out of a bulk archive without unpacking it.

    overlay: {cik: path of a per-company file downloaded AFTER the archive}.
    The nightly archive is the base; a daily run fetches fresh files only for
    the companies that filed something, and those take precedence here. The
    caller decides which files are fresher (data/build_reference.py compares
    download times): an older per-company file must never hide newer archive
    content.
    """

    def __init__(self, path: str | Path, overlay: dict[int, Path] | None = None) -> None:
        self._zip = zipfile.ZipFile(path)
        self._names = set(self._zip.namelist())
        self.overlay = dict(overlay or {})

    def __len__(self) -> int:
        return len(self._names)

    def has(self, cik: int) -> bool:
        return cik in self.overlay or f"CIK{cik:010d}.json" in self._names

    def archived(self, cik: int) -> dict | None:
        """The company's document as it is inside the archive, ignoring the overlay."""
        name = f"CIK{cik:010d}.json"
        if name not in self._names:
            return None
        with self._zip.open(name) as f:
            return json.loads(f.read().decode("utf-8"))

    def read(self, cik: int) -> dict | None:
        """The company's newest JSON document (overlay first), or None if there is none for this CIK."""
        if cik in self.overlay:
            return json.loads(Path(self.overlay[cik]).read_text(encoding="utf-8"))
        return self.archived(cik)

    def read_name(self, name: str) -> dict:
        """Any member by its file name (the overflow files of a long filing history are named in the main file)."""
        with self._zip.open(name) as f:
            return json.loads(f.read().decode("utf-8"))

    def ciks(self) -> set[int]:
        """Every company that has a main file in the archive."""
        return {int(n[3:13]) for n in self._names if len(n) == 18 and n.startswith("CIK") and n.endswith(".json")} | set(self.overlay)

    def close(self) -> None:
        self._zip.close()


def parse_daily_index(text: str) -> list[dict]:
    """
    'CIK|Company Name|Form Type|Date Filed|File Name' lines -> rows. Everything before the dashed line is a
    header. The date is written 20261215 in the daily files and 2026-12-15 in the quarterly ones; both are read.
    """
    rows, started = [], False
    for line in text.splitlines():
        if not started:
            started = line.startswith("-----")
            continue
        parts = line.split("|")
        if len(parts) != 5 or not parts[0].strip().isdigit():
            continue
        stamp = parts[3].strip().replace("-", "")
        rows.append({"cik": int(parts[0]), "name": parts[1].strip(), "form": parts[2].strip(),
                     "filed": date(int(stamp[:4]), int(stamp[4:6]), int(stamp[6:8])), "file": parts[4].strip()})
    return rows


def parse_tickers(doc: dict) -> dict[str, int]:
    """{"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...} -> {"AAPL": 320193}"""
    return {row["ticker"].upper(): int(row["cik_str"]) for row in doc.values()}


def _filing_rows(cik: int, columns: dict) -> list[dict]:
    """The SEC stores a list of filings as parallel lists, one list per column. Turn them into one dict per filing."""
    rows = []
    for i, accession in enumerate(columns["accessionNumber"]):
        rows.append({
            "cik": cik,
            "accession": accession,
            "form": columns["form"][i],
            "filed": date.fromisoformat(columns["filingDate"][i]),
            "accepted": (columns.get("acceptanceDateTime") or [""] * (i + 1))[i],     # UTC, e.g. 2020-10-29T22:01:36.000Z
            "period": columns["reportDate"][i] or None,
            "items": [x for x in columns["items"][i].split(",") if x] if columns.get("items") else [],
            "document": columns["primaryDocument"][i],
            "size": (columns.get("size") or [None] * (i + 1))[i],
        })
    return rows


def filing_index(submissions: dict) -> list[dict]:
    """The company's most recent filings (the main file holds about the last 1,000), one row each, oldest first."""
    rows = _filing_rows(int(submissions["cik"]), submissions["filings"]["recent"])
    return sorted(rows, key=lambda r: (r["filed"], r["accession"]))


def full_filing_index(archive: "BulkArchive", cik: int, since: date, forms: frozenset[str] | None = None) -> list[dict]:
    """
    Every filing of the company from `since` on, oldest first, read from the
    bulk archive: the main file plus the overflow files that reach that far
    back. A bank that files thousands of prospectuses a year has only a few
    weeks in its main file; its 2016 annual report is in an overflow file.
    """
    documents = [archive.read(cik)] + ([archive.archived(cik)] if cik in archive.overlay else [])
    rows, seen = [], set()
    for main in documents:                             # a fresh per-company file first, then the archive's own copy:
        if main is None:                               # the fresh file adds the new filings, the archive keeps the old ones
            continue
        found = _filing_rows(cik, main["filings"]["recent"])
        for extra in main["filings"].get("files", []):
            if extra.get("filingTo", "9999") >= since.isoformat() and extra["name"] in archive._names:
                found.extend(_filing_rows(cik, archive.read_name(extra["name"])))
        for r in found:
            if r["accession"] not in seen:
                seen.add(r["accession"])
                rows.append(r)
    keep = [r for r in rows if r["filed"] >= since and (forms is None or r["form"] in forms)]
    return sorted(keep, key=lambda r: (r["filed"], r["accession"]))


def earnings_releases(index: list[dict]) -> list[dict]:
    """8-K filings with item 2.02, 'Results of Operations and Financial Condition': the earnings announcements."""
    return [r for r in index if r["form"] == "8-K" and "2.02" in r["items"]]


def fundamentals(facts: dict, tags: tuple[str, ...] = DEFAULT_TAGS) -> list[dict]:
    """
    Point-in-time facts: one row per (tag, period, filing). The same period
    usually appears several times, because later filings repeat or restate
    earlier numbers. All versions are kept; known() picks the right one.
    """
    rows = []
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        for unit, observations in gaap.get(tag, {}).get("units", {}).items():
            for o in observations:
                if "filed" not in o or "end" not in o:
                    continue
                rows.append({
                    "cik": int(facts["cik"]), "tag": tag, "unit": unit,
                    "start": o.get("start"), "end": o["end"], "value": o["val"],
                    "fiscal_year": o.get("fy"), "fiscal_period": o.get("fp"), "form": o.get("form"),
                    "filed": date.fromisoformat(o["filed"]), "accession": o.get("accn"),
                })
    return sorted(rows, key=lambda r: (r["tag"], r["end"], r["filed"]))


def known(rows: list[dict], tag: str, day: date, annual: bool | None = None) -> dict | None:
    """
    The newest period of `tag` that had been FILED by `day`, in the version
    filed last before `day`. annual=True keeps only periods of about a year,
    annual=False only quarters, None takes either (use it for balance-sheet
    tags, which describe a single day and have no start).
    """
    best = None
    for r in rows:
        if r["tag"] != tag or r["filed"] > day:
            continue
        if annual is not None:
            if not r["start"]:
                continue
            days = (date.fromisoformat(r["end"]) - date.fromisoformat(r["start"])).days
            if (days > 300) != annual:
                continue
        if best is None or (r["end"], r["filed"]) > (best["end"], best["filed"]):
            best = r
    return best
