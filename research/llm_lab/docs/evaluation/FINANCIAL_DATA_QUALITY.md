# Financial data quality (Phase 3.6, corrected and extended in Phase 3.7)

A model can only be as right as the figures it is graded against. This document reviews how the lab maps
SEC XBRL tags to concepts, re-examines two bench scenarios against the filings themselves (QMB-022
AvalonBay and QMB-023 PepsiCo), and records what was learned about filing timestamps.

Rules for this phase:

- Nothing was fabricated, and nothing was downloaded.
- Every figure below comes from the SEC bulk archives already on disk (`companyfacts.zip`,
  `submissions.zip`), or from the reference dataset built from them.
- The frozen datasets were not rebuilt. A change of rule belongs to a new dataset version.

**Corrected in Phase 3.7.** Phase 3.7 recomputed every figure here with `data/quality.py`. The Phase 3.6
queries were not kept.

- **Reproduced:** 26,480 groups, 3,960 with more than one tag, 2,544 that disagree in 154 companies, and 641
  where the smaller value is under half the larger.
- **Replaced:** three figures matched no query, and are replaced by measured ones. They are marked
  "corrected" below:
  - the 364 groups where another tag is larger than `Revenues`, and its table;
  - the two counts of the timestamp test;
  - the clock-check counts (a transcription error: both reference receipts give other figures).
- **Tested:** the proposed rule was checked against 194 income statements. The result is published as a
  separate corrections dataset (Section 1a). The frozen v1 data are unchanged.
- **Downloaded:** Phase 3.7 fetched 435 public files from SEC EDGAR for that check (38.1 MB). Section 1a
  has the details.

## 1. The concept mapping: one figure per concept, but which one?

`data/contracts.py` maps several XBRL tags to one concept. For `revenue`:

- `RevenueFromContractWithCustomerExcludingAssessedTax`
- `Revenues`
- `SalesRevenueNet` (deprecated in 2018)
- `RevenueFromContractWithCustomerIncludingAssessedTax`
- `RevenuesNetOfInterestExpense`

When one filing tags the same period twice, the factor builder (`data/build_quant.py`) has to choose. For
revenue it takes **the largest value**; the comment in `contracts.py` gives the reason as "it is the total".
For every other concept it follows the order in the contract. This phase measured that assumption.

### What the data say (10-K annual revenue facts)

| Measure | Count |
|---|---|
| (company, period, filing) groups | 26,480 |
| groups with more than one revenue tag | 3,960 |
| groups where the tags disagree | 2,544, in 154 companies |
| groups where the smaller value is under half the larger | 641 |
| groups where `Revenues` exists but another tag is larger | **340** (corrected; Phase 3.6 gave 364) |

Those 340 groups, by the tag that wins under "largest" (corrected in Phase 3.7, `data/quality.py`):

| Larger tag | Groups | Companies | `Revenues` = 0 | Median larger / Revenues, where `Revenues` > 0 | What it usually means |
|---|---|---|---|---|---|
| RevenueFromContract…Excluding… | 199 | 27 | 24 | 1.064 (175 groups) | a different scope from the total; the larger is not reliably the total |
| SalesRevenueNet | 98 | 19 | 48 | 2.254 (50 groups) | in 48 groups `Revenues` was tagged 0.0, so any positive value is larger and "largest" is right; the other 50 need the statement |
| …IncludingAssessedTax | 31 | 4 | 0 | 1.039 (31 groups) | includes taxes collected for governments |
| RevenuesNetOfInterestExpense | 12 | 1 | 0 | 5.084 (12 groups) | a financial company's net revenue line |

Phase 3.6 gave 211 groups in 29 companies, 43 in 6, and medians that cannot be reproduced. The examples
below were re-checked against the reference data in Phase 3.7, and every row is unchanged.

Examples, from the same query (USD):

| Company, fiscal year | `Revenues` | Larger tag | Its value |
|---|---|---|---|
| Williams Companies, 2025 | 11,950,000,000 | contract revenue, excluding tax | 14,899,000,000 |
| Ares Management, 2025 | 4,755,618,000 | contract revenue, excluding tax | 5,601,482,000 |
| NetApp, year ended 2026-04-24 | 6,237,000,000 | contract revenue, excluding tax | 6,925,000,000 |
| Public Service Enterprise Group, 2022 | 9,800,000,000 | contract revenue, including tax | 11,231,000,000 |
| Southern Company, 2024 | 26,724,000,000 | contract revenue, including tax | 26,764,000,000 |
| Alaska Air Group, 2017 | 0.0 | SalesRevenueNet | 7,933,000,000 |
| Flowserve, 2016 and 2017 | 0.0 | SalesRevenueNet | 3,990,487,000 and 3,660,831,000 |
| Dentsply Sirona, 2016 | 0.0 | SalesRevenueNet | 3,745,300,000 |

The table cannot say which figure each company meant as its total: that needs the filing's own income
statement. It shows that "largest" chooses by size, not by meaning. In the first five rows it does not pick
`Revenues`, the tag for total revenues. In the last three it picks the only positive figure, which is right,
and a rule that trusted `Revenues` blindly would have answered 0.

### Net income, for comparison

`net_income` maps `NetIncomeLoss` (attributable to the parent) first and `ProfitLoss` (including minority
owners) second.

- In 19,156 of 64,685 10-K groups, from 420 companies, both are tagged with different values.
- `build_quant.py` applies the contract order there (`tag_rank`), so the parent's figure wins, as
  documented.
- No defect: the precedence rule exists and is applied. Revenue is the exception, because it has no
  reliable order among its tags.

### Proposal for dataset v2 (not applied)

1. Use `Revenues` when it is present and greater than 0.
2. Otherwise, use the value the remaining tags agree on.
3. Otherwise, record a **conflict**, and do not guess.

The rule names no company. Before it is adopted, it should be tested on AvalonBay (Section 2) and on the
340 groups above, with a sample checked against the filings' income statements. Phase 3.7 did that test
(Section 1a).

### 1a. The rules tested against income statements, and corrections v1 (Phase 3.7)

`data/quality.py` downloaded the rendered statements (`FilingSummary.xml` and its R pages) of 215 filings:
435 public files from SEC EDGAR, 38,113,160 bytes. It read an income statement for 194 of them, and compared
each rule with the revenue line the statement presents (`artifacts/eval/phase_3_7/quality/quality.md`).

| Stratum | Confirmed against the statement | "Largest" right | "Revenues first" right |
|---|---|---|---|
| `Revenues` smaller than another tag | 212 groups | 79 | 133 |
| no `Revenues`, other tags disagree | 57 groups | 50 | abstains in all 57 |
| only `Revenues`, tagged 0 | 6 groups | 6 (the statement shows 0) | abstains in all 6 |
| controls: `Revenues` tagged 0, another tag positive, the rules agree | 4 groups | 4 | 4 |

These 279 confirmed groups are 279 of the 424 checked (420 where the rules differ, and the 4 controls). Of
the other 145, 69 show sales with and without excise taxes and are settled by a convention (the net line,
below). The other 76 are settled by no statement: 47 statements not read, 16 unclear, 12 with two totals,
and 1 where the value is not shown.

A label to read with care. In `quality.json`, and in the `kind` field of `revenue_resolution.jsonl`, the 14
groups whose only tag is `Revenues` = 0 are labelled `rules_agree`. The rules do not agree on them: v1
gives 0.0 and "Revenues first" gives no figure. `kind_of()` gives that label to any group outside the other
strata. It is kept so that corrections v1 rebuilds identically, and is to be renamed in the next version.
The `corrected_how` field is not affected: it is `rules_agree` only where the two figures are equal.

Neither rule is reliable where they disagree. "Revenues first" is right in 63% of the confirmed groups
where `Revenues` is smaller, and "largest" in 37%. So the correction does not adopt either rule. It records,
for every group, the figure the statement presents, and no figure where nothing settles it.

**Corrections v1** (`artifacts/datasets/corrections/v1/`, built 2026-12-20, reads reference v1 unchanged).
Its evidence covers the 420 groups where the two rules give different figures. A statement was found
for 190 of their filings. The 194 above also count the filings of the control groups, where the rules
agree.

| File | Contents |
|---|---|
| `revenue_resolution.jsonl` | 26,480 groups. Both rules agree: 26,060. The presented total is used: 275. The net line, where the statement shows sales with and without excise taxes: 69. Conflict, no figure (statement not found, unclear, or value not shown): 76. It differs from v1's figure in 285 groups. |
| `fact_flags.parquet` | 1,381 flagged facts. Period end after the filing date: 84. Unexpected unit (EPS in "pure" or "shares", a debt figure in EUR, ...): 549. `Revenues` tagged 0: 165. A flow concept without a period start: 583. |

A dataset built after this reads the corrections next to v1. Nothing in v1, or in the datasets already
built from it, was edited.

## 2. QMB-022: AvalonBay, fiscal 2024

The original scenario gives two revenue figures and accepts `conflict` as the answer, because nothing in
its inputs says which is the total. The original is kept unchanged.

### The figures, from the filing

From `companyfacts.zip` and `submissions.zip`: accession `0000915912-25-000005`, document
`avb-20241231.htm`, accepted 2025-02-27 20:35:29 UTC.

| Tag | SEC standard label | What it is here | Value |
|---|---|---|---|
| OperatingLeaseLeaseIncome | Operating Lease, Lease Income | rent (leases, ASC 842) | 2,906,676,000 |
| RevenueFromContractWithCustomerExcludingAssessedTax | Revenue from Contract with Customer, Excluding Assessed Tax | fees (contracts, ASC 606) | 7,081,000 |
| Revenues | Revenues | the total | 2,913,757,000 |

2,906,676,000 + 7,081,000 = 2,913,757,000. The parts add up to the total exactly; a test asserts it. The
lab's mapping folds the second and third tags into one name, `revenue`, which is why QMB-022 shows two
"revenue" rows that look like a conflict. The same three values
were repeated, unchanged, in the next 10-K (`0000915912-26-000004`, accepted 2026-02-27 15:32:32 UTC).

### The supplement scenarios (bench suite `quantmind-bench-dq` 3.6)

Each scenario carries the full metadata: tag, label, period, value, unit, form, accession, filing date and
exact acceptance time.

| Scenario | Question | Answer | Required row | Optional row |
|---|---|---|---|---|
| QMB-DQ01 | total revenues | 2,913.757 M | the original filing | the repeat a year later |
| QMB-DQ02 | revenue from contracts (the fees) | 7.081 M | | |
| QMB-DQ03 | operating lease income (the rent) | 2,906.676 M | | |
| QMB-DQ04 | rent as a share of total revenues | 99.76% | | |

- **DQ04** is stored as the fraction 0.99757, because percentages are fractions in this bench, and written
  as 99.76 in the answer. A first draft got this wrong (see Section 5).
- **Restatement information.** Terms marked `version: first` read the original filing. The repeat is
  optional evidence, not a second answer.
- **Consolidated or segment.** These are consolidated figures. `companyfacts.zip` carries no segment
  dimension, so segment figures cannot enter these tables by mistake.

What the scenarios test: answering every question with the largest figure passes DQ01 and fails DQ02 and
DQ03. A test asserts exactly that, and that the rules solver passes all three.

## 3. QMB-023: PepsiCo, and why the moment matters

QMB-023 asks for the latest full-year revenue PepsiCo had reported on 2020-02-03. The three 10-Ks involved,
from `submissions.zip` and `companyfacts.zip`:

| Fiscal year | Accession | Document | Accepted (UTC) | Tag | Revenue |
|---|---|---|---|---|---|
| 2017 | 0000077476-18-000012 | pepsico201710-k.htm | 2018-02-13 21:32:31 | SalesRevenueNet, "Revenue, Net (Deprecated 2018-01-31)" | 63,525 M |
| 2018 | 0000077476-19-000017 | pepsico201810-k.htm | 2019-02-15 21:23:02 | Revenues | 64,661 M |
| 2019 | 0000077476-20-000015 | pepsico201910-k.htm | 2020-02-13 11:09:23 | Revenues | 67,161 M |

The accession numbers named in the repair brief match these, checked locally without fetching anything.
On 2020-02-03 the fiscal 2019 report did not exist yet, so the answer is 64,661: QMB-023's key is
confirmed. DQ05 asks the same question with every row of the fiscal 2019 report marked as future evidence.

### The date decides the answer

These moments are tested in the supplement (DQ05 to DQ08) and in the hybrid demo:

| Moment (UTC) | Latest annual revenue public | Why |
|---|---|---|
| 2018-01-01 | the scenario: "cannot be determined"; the full data: 62,799 M (fiscal 2016, 0000077476-17-000010) | the scenario's table starts with the fiscal 2017 filing, accepted on 2018-02-13 |
| 2019-01-01 | 63,525 M (fiscal 2017) | hybrid demo, full data |
| 2020-02-03 | 64,661 M (fiscal 2018) | QMB-023, DQ05 |
| 2020-02-13 11:00:00 | 64,661 M | DQ06: 9 minutes before the 10-K was accepted |
| 2020-02-13 11:09:22 | 64,661 M | one second before |
| 2020-02-13 11:09:23 | 67,161 M | the second it was accepted |
| 2020-02-13 12:00:00 | 67,161 M (fiscal 2019) | DQ07 |

Tests on QMB-023 also check that:

- reordering the rows changes nothing;
- changing only a value that is not yet public changes nothing;
- at eight cutoffs from 2018-01-01 to 2020-02-14, the rules answer equals a second implementation written
  without the solver's code.

## 4. Filing timestamps are UTC (checked, not assumed)

EDGAR gives each filing a **filing date** and an **acceptance time**. A filing accepted after 17:30 New York
time is dated the next business day. That rule makes it possible to test the timezone of the acceptance
times, across all 7,235 10-Ks in the reference data:

| If acceptance times are | Filing date predicted exactly |
|---|---|
| UTC | 7,155 (98.9%) (corrected) |
| New York time | 2,266 (31.3%) (corrected) |

They are UTC.

- The counts above use the rule as implemented in `data/quality.predicted_filing_date`: weekends are
  skipped, and holidays are not known. Without the weekend skip, the counts are 7,067 and 2,177.
- Phase 3.6 reported 7,046 and 2,171. Its query was not kept, and neither variant reproduces those figures,
  so they are replaced.
- The 80 misses under UTC were not examined. Holidays are one possible cause, because the rule does not know
  them.
- The reference build runs a consistency check on all 129,124 filings: 128,771 consistent under the UTC
  reading, 353 not. This is corrected: Phase 3.6 wrote 128,766 of 129,119, which matches neither reference
  receipt (2026-12-17 and 2026-12-18).

Example: PepsiCo's fiscal 2018 10-K was accepted at 21:23:02 and dated 2019-02-15. That is consistent only
as 16:23 New York time, before the 17:30 cutoff.

## 5. A conservative rule for date-only stamps (`schema.after`)

Some rows carry only a date, such as a `filed` column. Before Phase 3.6, a row filed on 2020-02-13 counted
as public at 2020-02-13 00:00:01: the date-only stamp compared as earlier than every moment of its own day.
Now a date-only stamp counts as public only **after** that day, whenever it is compared with a moment on
the same day:

```python
def after(stamp, as_of):
    stamp, as_of = _moment(stamp), _moment(as_of)
    if len(stamp) < len(as_of) and as_of.startswith(stamp):   # date-only stamp, same day, intraday cutoff
        return True                                          # not yet public: we do not know the hour
    return stamp[:len(as_of)] > as_of
```

| Stamp | Cutoff | Before | After |
|---|---|---|---|
| 2020-02-13 | 2020-02-13 12:00:00 | public | not yet public |
| 2020-02-13 | 2020-02-14 | public | public |
| 2020-02-13 11:09:23 | 2020-02-13 11:09:23 | public | public (the exact second counts) |

All 28 scenarios of version 0.1 rebuild identically under the new rule (`bench.build --check`).

**A mistake caught while building, kept as a lesson.** The first draft of DQ04 multiplied the share by 100
in its formula. This bench stores a percentage as a fraction and multiplies by 100 only when it writes the
answer, so the key read 9,975.70 percent. It was caught by reading the built key, not by a check.

Now:

- the formula is `a / b`;
- the build refuses any share outside 0.99 to 1 for this scenario;
- a test pins the reference answer at 99.76 and rejects 9,975.70.

## 6. Commands

```bash
.venv-research/bin/python -m research.llm_lab.bench.supplement --check        # the 8 scenarios rebuild identically from the SEC archives
.venv-research/bin/python -m research.llm_lab.bench.build --check             # the 28 scenarios rebuild identically
.venv-research/bin/python -m research.llm_lab.hybrid --demo                   # the moment changes the answer
.venv-research/bin/python -m pytest research/llm_lab/tests/test_bench_supplement.py research/llm_lab/tests/test_hybrid.py
```

## 7. Interview questions

1. **A company tags revenue twice in one filing, with different values. Which do you use?** Neither, until
   you know why they differ. Check whether one is a component of the other (here: rent + fees = total), and
   whether the tags have a documented order. If nothing settles it, report a conflict. "Take the largest"
   passed over the `Revenues` tag in 340 groups of this dataset. Checked against 212 income statements, it was
   right in 79 of them.
2. **What is the difference between a filing date and an acceptance time, and which do you use for
   point-in-time data?** The acceptance time, when you have it. The filing date can be the next business
   day, after the market has already seen the filing. Without a time, treat a date as known only at the end
   of that day.
3. **How would you check the timezone of a timestamp column without documentation?** Find a rule that links
   it to another column. Here, the 17:30 cutoff links acceptance time to filing date. Then test each
   hypothesis on every row.
4. **Why keep the original ambiguous scenario when you add better ones?** Because "the inputs do not
   settle it" is itself a skill to test, and because changing a published scenario would silently change
   every past score.
