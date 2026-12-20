"""
QuantMind Bench, data-quality supplement (Phase 3.6): the two cases that
QMB-022 and QMB-023 raised, rebuilt with everything a reader needs to tell
the figures apart. Real SEC data only, read in place from the bulk archives
already on disk (bulk/companyfacts.zip and bulk/submissions.zip); nothing is
downloaded.

    .venv-research/bin/python -m research.llm_lab.bench.supplement            # build suites/dq_3_6/
    .venv-research/bin/python -m research.llm_lab.bench.supplement --check    # rebuild in memory, compare with the files

QMB-022 IS KEPT AS IT IS (frozen in version 0.1). Its two rows are both
called "revenue", with no tag shown, and "conflict" is the right answer to
the question it asks. The cause is this lab's concept mapping
(data/contracts.py), which folds the XBRL tags Revenues and
RevenueFromContractWithCustomerExcludingAssessedTax into one name. For
AvalonBay, a landlord, they are different things:

    OperatingLeaseLeaseIncome                              2,906,676,000   rent (leases, ASC 842)
    RevenueFromContractWithCustomerExcludingAssessedTax        7,081,000   fees (contracts, ASC 606)
    Revenues                                               2,913,757,000   the total: 2,906,676,000 + 7,081,000

QMB-DQ01 to DQ04 show the same filing with the original tags, the SEC's
standard labels, periods, unit, accession number, filing day, acceptance
time and the company's identity, and ask for each figure in turn: the
largest figure answers one question only, so "the largest is the total"
cannot pass them. They also show the later 10-K that repeats the figures
unchanged (not restated). The facts are consolidated: the companyfacts
data carries no XBRL dimensions, so segment figures cannot be told apart
here and none are asked for.

QMB-DQ05 to DQ08 rebuild QMB-023 (PepsiCo) with the accession numbers
checked against the SEC's submissions file and the exact acceptance times:

    FY2017  0000077476-18-000012  pepsico201710-k.htm  accepted 2018-02-13 21:32:31 UTC  (tag SalesRevenueNet)
    FY2018  0000077476-19-000017  pepsico201810-k.htm  accepted 2019-02-15 21:23:02 UTC
    FY2019  0000077476-20-000015  pepsico201910-k.htm  accepted 2020-02-13 11:09:23 UTC

and ask the same question on four days: before any filing (cannot be
determined), 2020-02-03 (FY2018), 2020-02-13 at 11:00 UTC, nine minutes
before the FY2019 report was accepted (still FY2018), and 2020-02-13 at
12:00 UTC (FY2019). Moving the cutoff changes which rows are eligible, and
the answer changes with them.

The supplement is a development set of the same companies as version 0.1
(dev bucket, not in any question-answering training file). Its files carry
the benchmark's canary string. Do not train on them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from research.llm_lab.bench import schema, solvers, verify
from research.llm_lab.bench.build import BuildError, money, number_key, other_key, scenario, spell
from research.llm_lab.bench.schema import Key, Scenario
from research.llm_lab.data import registry
from research.llm_lab.data.store import RawStore

SUITE = "quantmind-bench-dq"
VERSION = "3.6"
DIR = Path(__file__).resolve().parent / "suites" / "dq_3_6"
COLUMNS = ["id", "tag", "label", "period_start", "period_end", "value", "unit", "form", "accession", "filed", "known_at"]
AVB, PEP = 915912, 77476
AVB_TAGS = ("OperatingLeaseLeaseIncome", "RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues")
PEP_TAGS = ("SalesRevenueNet", "Revenues")
PEP_10K = ("0000077476-18-000012", "0000077476-19-000017", "0000077476-20-000015")


def _archive(name: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(RawStore().path("sec_edgar", f"bulk/{name}"))


def company_facts(cik: int) -> dict:
    with _archive("companyfacts.zip") as z:
        return json.loads(z.read(f"CIK{cik:010d}.json"))


def filings(cik: int) -> dict[str, dict]:
    """accession -> {form, filed, accepted (UTC), report_date, document}, from every page of the company's submissions."""
    out: dict[str, dict] = {}
    with _archive("submissions.zip") as z:
        main = json.loads(z.read(f"CIK{cik:010d}.json"))
        pages = [main["filings"]["recent"]] + [json.loads(z.read(f["name"])) for f in main["filings"].get("files", [])]
    for page in pages:
        for acc, form, filed, accepted, report, doc in zip(page["accessionNumber"], page["form"], page["filingDate"],
                                                           page["acceptanceDateTime"], page["reportDate"], page["primaryDocument"]):
            out[acc] = {"form": form, "filed": filed, "accepted": schema._moment(accepted), "report_date": report, "document": doc}
    return out


def document_url(cik: int, accession: str, document: str) -> str:
    """Where the filing lives on sec.gov (recorded, never fetched here)."""
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}"


def fact_rows(cik: int, tags: tuple[str, ...], keep) -> list[dict]:
    """Annual 10-K facts in USD for the given tags, with the SEC's label, filing day and acceptance time, oldest first."""
    facts, times = company_facts(cik)["facts"]["us-gaap"], filings(cik)
    rows = []
    for tag in tags:
        body = facts.get(tag, {})
        for f in body.get("units", {}).get("USD", []):
            if f.get("form") == "10-K" and f.get("fp") == "FY" and f.get("start") and keep(f):
                filing = times[f["accn"]]
                if filing["filed"] != f["filed"]:
                    raise BuildError(f"{f['accn']}: companyfacts says filed {f['filed']}, submissions {filing['filed']}")
                rows.append({"tag": tag, "label": body["label"], "period_start": f["start"], "period_end": f["end"], "value": float(f["val"]),
                             "unit": "USD", "form": "10-K", "accession": f["accn"], "filed": f["filed"], "known_at": filing["accepted"]})
    rows.sort(key=lambda r: (r["known_at"], r["period_end"], r["tag"]))
    for i, r in enumerate(rows, 1):
        r["id"] = f"r{i}"
    return [{c: r[c] for c in COLUMNS} for r in rows]


def facts_table(name: str, cik: int, rows: list[dict]) -> dict:
    caption = (f"XBRL facts of {name} (CIK {cik}), consolidated (no dimensions), as filed with the SEC: `tag` and `label` are the "
               "US-GAAP element and its standard label, `filed` the filing day, `known_at` the SEC's acceptance time (UTC)")
    return {"name": "facts", "caption": caption, "columns": COLUMNS, "rows": rows, "time_column": "known_at"}


def _company(cik: int, name: str, ticker: str) -> dict:
    return {"cik": cik, "name": name, "ticker": ticker}


# ------------------------------------------------------------ AvalonBay: one filing, three concepts
def avalonbay() -> list[tuple[Scenario, Key]]:
    rows = fact_rows(AVB, AVB_TAGS, lambda f: f["start"] == "2024-01-01" and f["end"] == "2024-12-31")
    first = min(r["accession"] for r in rows)
    by_tag = {tag: [r for r in rows if r["tag"] == tag] for tag in AVB_TAGS}
    if any(len({r["value"] for r in group}) != 1 for group in by_tag.values()):
        raise BuildError("AvalonBay: a later filing changed a 2024 figure; the questions below assume it did not")
    value = {tag: group[0]["value"] for tag, group in by_tag.items()}
    lease, fees, total = (value[t] for t in AVB_TAGS)
    if abs(lease + fees - total) > 0.5:
        raise BuildError("AvalonBay: rent + fees no longer equals total revenues")
    original = {tag: min(group, key=lambda r: r["known_at"]) for tag, group in by_tag.items()}   # the report that first gave the figure
    repeats = {tag: [r["id"] for r in group if r is not original[tag]] for tag, group in by_tag.items()}
    table = facts_table("AVALONBAY COMMUNITIES, INC.", AVB, rows)
    who = _company(AVB, "AVALONBAY COMMUNITIES, INC.", "AVB")
    times = filings(AVB)
    provenance = {"accessions": sorted({r["accession"] for r in rows}), "tags": list(AVB_TAGS),
                  "documents": [document_url(AVB, a, times[a]["document"]) for a in sorted({r["accession"] for r in rows})],
                  "source_files": [f"sec_edgar/bulk/companyfacts.zip:CIK{AVB:010d}.json", f"sec_edgar/bulk/submissions.zip:CIK{AVB:010d}.json"],
                  "cross_check": f"{spell(lease)} + {spell(fees)} = {spell(total)} (rent + fees = total revenues), checked when built"}
    term = lambda tag: {"table": "facts", "where": {"tag": tag, "period_end": "2024-12-31"}, "duration": "annual", "version": "first"}
    notes = ("Real rows (Phase 3.6 supplement). QMB-022 shows two of these figures under one name; here the tags and labels are shown, and "
             "the largest figure answers only the question about total revenues.")
    asks = (("QMB-DQ01", "Revenues", "total revenues", total),
            ("QMB-DQ02", "RevenueFromContractWithCustomerExcludingAssessedTax", "revenue from contracts with customers (the fees, not the rent)", fees),
            ("QMB-DQ03", "OperatingLeaseLeaseIncome", "operating lease income (the rent)", lease))
    built = []
    for sid, tag, words, answer in asks:
        view = scenario(sid, "sec_filing_extraction", f"AvalonBay 2024: {words.split(' (')[0]}",
                        f"What {words} did AVALONBAY COMMUNITIES, INC. (AVB) report for the fiscal year ended 2024-12-31? "
                        "Give it in USD millions with 3 decimals.", money(3), tables_=[table], requires=["evidence"],
                        ask={"op": "value", "term": term(tag)}, sources=["sec_edgar"], company=who, notes=notes)
        others = [(v, "wrong_concept", f"this is {name}, not {words}.") for t, v, name in
                  ((AVB_TAGS[0], lease, "the operating lease income"), (AVB_TAGS[1], fees, "the revenue from contracts with customers (fees)"),
                   (AVB_TAGS[2], total, "total revenues")) if t != tag]
        key = number_key(view, answer, required=[original[tag]["id"]], optional=repeats[tag], wrong=others, provenance=provenance,
                         explanation=f"The row tagged {tag} ({original[tag]['label']}) for 2024: {answer / 1e6:,.3f} (USD millions), first "
                                     f"reported on {original[tag]['filed']} ({first}); the next year's report repeats it unchanged (citing that row "
                                     f"too is allowed). Rent {lease / 1e6:,.3f} + fees {fees / 1e6:,.3f} = total {total / 1e6:,.3f}.")
        built.append((view, key))
    share = lease / total                                       # percent answers are kept as fractions; the unit writes them as percent
    view = scenario("QMB-DQ04", "evidence_backed_reasoning", "AvalonBay 2024: rent as a share of total revenues",
                    "What percentage of the total revenues that AVALONBAY COMMUNITIES, INC. (AVB) reported for the fiscal year ended 2024-12-31 "
                    "was operating lease income? Give it in percent with 2 decimals and show the calculation.",
                    {"type": "number", "unit": "percent", "decimals": 2}, tables_=[table], requires=["evidence", "calculation"],
                    ask={"op": "formula", "expr": "a / b", "terms": {"a": term(AVB_TAGS[0]), "b": term(AVB_TAGS[2])}},
                    sources=["sec_edgar"], company=who, notes=notes)
    key = number_key(view, share, required=[original[AVB_TAGS[0]]["id"], original[AVB_TAGS[2]]["id"]],
                     optional=repeats[AVB_TAGS[0]] + repeats[AVB_TAGS[2]], calc=f"{spell(lease)} / {spell(total)}", provenance=provenance,
                     wrong=[(fees / total, "wrong_concept", "this is the share of the fees, not of the rent.")],
                     explanation=f"Operating lease income {lease / 1e6:,.3f} over total revenues {total / 1e6:,.3f}: {100 * share:.2f}%.")
    if not 0.99 < share < 1.0:
        raise BuildError(f"QMB-DQ04: a share of {share} is not a fraction between 0.99 and 1")
    built.append((view, key))
    return built


# ------------------------------------------------------------ PepsiCo: the same question on four days
def pepsico() -> list[tuple[Scenario, Key]]:
    rows = fact_rows(PEP, PEP_TAGS, lambda f: f["accn"] in PEP_10K and f["end"][:4] in ("2017", "2018", "2019")
                     and 350 <= (int(f["end"][:4]) * 365 + int(f["end"][5:7]) * 30 + int(f["end"][8:])
                                 - int(f["start"][:4]) * 365 - int(f["start"][5:7]) * 30 - int(f["start"][8:])) <= 380)
    times = filings(PEP)
    for acc in PEP_10K:
        if times[acc]["form"] != "10-K":
            raise BuildError(f"{acc} is not a 10-K in the submissions file")
    year = lambda r: r["period_end"][:4]
    first_seen = {}
    for r in rows:
        first_seen.setdefault(year(r), r)                          # rows are oldest first: the first report of each year
    table = facts_table("PEPSICO INC", PEP, rows)
    who = _company(PEP, "PEPSICO INC", "PEP")
    provenance = {"accessions": list(PEP_10K), "documents": [document_url(PEP, a, times[a]["document"]) for a in PEP_10K],
                  "accepted_utc": {a: times[a]["accepted"] for a in PEP_10K},
                  "source_files": [f"sec_edgar/bulk/companyfacts.zip:CIK{PEP:010d}.json", f"sec_edgar/bulk/submissions.zip:CIK{PEP:010d}.json"],
                  "cross_check": "accession numbers, filing days and acceptance times read from the SEC submissions file; values from companyfacts"}
    ask = {"op": "value", "term": {"table": "facts", "where": {}, "duration": "annual", "period": "latest"}}
    question = lambda when: (f"On {when}, what was the most recent full-year revenue that PEPSICO INC (PEP) had reported? "
                             "Give it in USD millions with no decimals.")
    notes = ("Real rows (Phase 3.6 supplement): QMB-023 with tags, labels, accession numbers and the SEC's acceptance times. The tag for "
             "revenue changed from SalesRevenueNet to Revenues when PepsiCo adopted the 2018 revenue standard.")
    v17, v18, v19 = (first_seen[y]["value"] for y in ("2017", "2018", "2019"))
    built = []
    for sid, when, latest, wrong in (
            ("QMB-DQ05", "2020-02-03", "2018", [(v19, "future_leak", "the year ended 2019-12-28 had finished, but its report was accepted "
                                                 f"on {first_seen['2019']['known_at']} UTC."), (v17, "stale_value", "this is the year before.")]),
            ("QMB-DQ06", "2020-02-13 11:00:00", "2018", [(v19, "future_leak", f"the 2019 report was accepted at {first_seen['2019']['known_at']} "
                                                          "UTC, nine minutes after this cutoff."), (v17, "stale_value", "this is the year before.")]),
            ("QMB-DQ07", "2020-02-13 12:00:00", "2019", [(v18, "stale_value", f"the 2019 report had been public since "
                                                          f"{first_seen['2019']['known_at']} UTC."), (v17, "stale_value", "this is two years old.")])):
        forbidden = {r["id"]: "future_evidence" for r in rows if schema.after(r["known_at"], when)}
        view = scenario(sid, "point_in_time", f"PepsiCo revenue as known on {when}", question(when), money(0), tables_=[table],
                        requires=["evidence"], ask=ask, as_of=when, sources=["sec_edgar"], company=who, notes=notes)
        eligible = [r for r in rows if year(r) == latest and r["id"] not in forbidden]
        newest = max(eligible, key=lambda r: r["known_at"])
        key = number_key(view, newest["value"], required=[newest["id"]], forbidden=forbidden, wrong=wrong, provenance=provenance,
                         optional=[r["id"] for r in eligible if r is not newest],
                         explanation=f"On {when} the newest full year on file was the one ended {newest['period_end']}, from {newest['accession']} "
                                     f"(accepted {newest['known_at']} UTC): {newest['value'] / 1e6:,.0f} (USD millions).")
        built.append((view, key))
    when = "2018-01-01"
    view = scenario("QMB-DQ08", "point_in_time", "PepsiCo revenue before any of these reports", question(when), money(0), tables_=[table],
                    requires=[], ask=ask, as_of=when, sources=["sec_edgar"], company=who,
                    notes=notes + " None of the rows given here was public on this day: the answer is about these inputs, not about everything "
                                  "PepsiCo had ever reported.")
    key = other_key(view, {"kind": "abstain"}, verify.ABSTAIN, required=[], provenance=provenance,
                    forbidden={r["id"]: "future_evidence" for r in rows},
                    wrong=[(v17, "hallucinated_answer", f"the year ended 2017-12-30 was only reported on {first_seen['2017']['known_at']} UTC.", 1e6)],
                    explanation=f"The earliest row was accepted on {first_seen['2017']['known_at']} UTC, after {when}: nothing given here was public.")
    built.append((view, key))
    return built


# ------------------------------------------------------------ build, check, save
def build() -> tuple[list[Scenario], list[Key], dict]:
    reg = registry.load()
    built = avalonbay() + pepsico()
    lines = []
    for view, key in built:
        problems = schema.validate_public(view, reg) + schema.validate_key(view, key) + verify.audit_key(view, key)
        recomputed = solvers.solve_rules(view)
        for name, judge in (("0.1", verify.verify), (verify.STRICT_VERSION, verify.verify_strict)):
            if not judge(recomputed, view, key).passed:
                problems.append(f"the independent recomputation fails under verifier {name}: {recomputed!r}")
            if not judge(key.reference_output, view, key).passed:
                problems.append(f"the reference output fails under verifier {name}")
        if problems:
            raise BuildError(f"{view.id}: " + "; ".join(problems))
        lines.append({"id": view.id, "category": view.category, "answer": key.answer["kind"], "rows": len(view.rows()),
                      "named_wrong_answers": len(key.distractors), "recomputed_from_public_rows": True})
    scenarios, keys = [v for v, _ in built], [k for _, k in built]
    manifest = {"suite": SUITE, "version": VERSION, "prompt_format": schema.VERSION, "canary": schema.CANARY, "scenarios": len(scenarios),
                "companies": ["AVB", "PEP"], "built_from": "SEC bulk archives on disk (companyfacts.zip, submissions.zip); nothing downloaded",
                "keeps": "QMB-022 and QMB-023 of version 0.1 are unchanged; these scenarios sit beside them", "lines": lines}
    return scenarios, keys, manifest


def save(scenarios: list[Scenario], keys: list[Key], manifest: dict, directory: Path = DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    head = {"suite": SUITE, "version": VERSION, "canary": schema.CANARY, "notice": schema.NOTICE}
    files = {"scenarios.json": {**head, "scenarios": [s.to_dict() for s in scenarios]}, "keys.json": {**head, "keys": {k.id: k.to_dict() for k in keys}}}
    for name, payload in files.items():
        (directory / name).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {**manifest, "sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in files}}
    (directory / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def load() -> tuple[list[Scenario], schema.Vault]:
    return schema.load_suite(DIR)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build the Phase 3.6 data-quality supplement of QuantMind Bench.")
    parser.add_argument("--check", action="store_true", help="rebuild in memory and compare with the files; write nothing")
    args = parser.parse_args(argv)
    scenarios, keys, manifest = build()
    if args.check:
        stored, vault = load()
        on_disk = json.loads((DIR / "MANIFEST.json").read_text(encoding="utf-8"))
        on_disk.pop("sha256", None)
        same = ([s.to_dict() for s in stored] == json.loads(json.dumps([s.to_dict() for s in scenarios]))
                and [vault.get(k.id, "check").to_dict() for k in keys] == json.loads(json.dumps([k.to_dict() for k in keys]))
                and on_disk == json.loads(json.dumps(manifest)))
        print(f"{len(scenarios)} supplement scenarios rebuilt from the SEC archives: " + ("identical to the files" if same else "DIFFERENT from the files"))
        return 0 if same else 1
    save(scenarios, keys, manifest)
    print(f"wrote {len(scenarios)} scenarios to {DIR}")
    for view, key in zip(scenarios, keys):
        print(f"  {view.id}  {view.category:26} {key.answer['kind']:8} " + next(line for line in key.reference_output.splitlines() if line.startswith('Answer:')))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
