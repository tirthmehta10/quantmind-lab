# Learning guide: dataset engineering

Code: `data/splits.py` (splits), `data/quality.py` (quality rules), `data/registry.py` with `data/sources.json`
(licences), `data/locked.py` (sealed test sets). Tests: `tests/test_quality.py`, `tests/test_data_sources.py`.
Related documents: [DATASET_INVENTORY.md](../data/DATASET_INVENTORY.md),
[LICENSING_AUDIT.md](../data/LICENSING_AUDIT.md),
[FINANCIAL_DATA_QUALITY.md](../evaluation/FINANCIAL_DATA_QUALITY.md).

Every `python run` block below is executed by `tests/test_guides.py`. The blocks of one guide run in order, in
one namespace, from the repository root, and must print exactly the text block that follows them. They read no
downloaded or generated file, so they run on a fresh clone.

---

## 1. Intuition

A language model is a compressed copy of its training data. It cannot be more correct than that data, and an
evaluation cannot be more honest than its split. Dataset engineering is the work that makes data trustworthy
before any model sees it:

- **Where it came from.** A registry entry with a licence decision, made before anything is downloaded.
- **What it is.** A schema with units, periods and the moment each fact became public.
- **How it is split.** Evaluation must measure what the model does on data it has not seen.
- **How it changes.** A built dataset is frozen with a receipt. A fix is a new version, never an edit.

The lab follows four rules:

1. No source is used without a registry decision (Section 4.5).
2. A split is a pure function of an identifier (the company, then the year), never the result of a shuffle.
3. A built dataset has a receipt: row counts and SHA-256 hashes of every file. Sealed test sets are checked
   against theirs and never opened.
4. A quality problem is measured and recorded per row, as a flag or a correction, not silently dropped.

## 2. The maths

### A split from a hash

Each key (a company's CIK, a ticker, a document id) is mapped to a number in [0, 1):

$$u(\text{key}) = \frac{\text{the first 8 bytes of SHA-256}(\text{salt} : \text{key})}{2^{64}}$$

A good hash makes u uniform and independent across keys. The bucket is the first one whose cumulative fraction
exceeds u. With fractions (train 0.70, dev 0.10, val 0.10, test 0.10), u = 0.8279 falls in val, because
0.80 ≤ 0.8279 < 0.90.

Over n keys, the count in a bucket of fraction f is binomial:

$$N_f \sim \text{Binomial}(n, f), \qquad \mathbb{E}[N_f] = nf, \qquad \text{sd}(N_f) = \sqrt{nf(1-f)}$$

Three properties follow, and a seeded shuffle has none of them:

- **Stable.** Adding a company never moves another one.
- **Reproducible.** Nothing needs to be stored; anyone can recompute any assignment.
- **Independent.** A new salt gives a new split that is independent of the old one.

### Company and time together

`splits.assign(cik, year)` combines both:

| Company bucket | Its filings for 2016–2018 | Its 2019 filing | Its 2020 filing |
|---|---|---|---|
| train | train | val_seen (known company, later year) | set aside |
| dev, val | set aside | dev, val | set aside |
| test | set aside | set aside | test |

A test row differs from every training row in both company and year. A model cannot pass it by remembering a
company's figures, or by knowing what happened later.

### Resolving conflicting values is an estimation problem

A filing may tag revenue under several XBRL concepts with different values. A rule must choose one, and its
error rate is measured against the statement the company actually presented. The Phase 3.7 resolution of
26,480 company-year groups found:

| Outcome | Groups |
|---|---|
| the rules agree | 26,060 |
| the presented total is used | 275 |
| revenue net of assessed tax | 69 |
| a conflict, left empty | 76 |

([FINANCIAL_DATA_QUALITY.md](../evaluation/FINANCIAL_DATA_QUALITY.md)). Leaving a value empty is a result: a
missing figure is better than a wrong one.

## 3. A numerical example by hand

Take 500 companies and a 10% test bucket:

$$\mathbb{E}[N] = 500 \times 0.1 = 50, \qquad \text{sd} = \sqrt{500 \times 0.1 \times 0.9} = 6.71$$

About 95% of salts give between 50 − 2(6.71) ≈ 37 and 50 + 2(6.71) ≈ 63 test companies. A split with 44 test
companies is not broken. A split with 20 is: that is 4.5 standard deviations below 50.

## 4. Run it

### 4.1 Where five companies land

```python run
from research.llm_lab.data import splits

for cik in (320193, 789019, 1652044, 1018724, 1045810):
    u = splits.company_fraction(cik, splits.DEFAULT_POLICY.salt)
    print(f"CIK {cik:>8}  u = {u:.4f}  bucket = {splits.company_bucket(cik)}")
```

```text
CIK   320193  u = 0.8279  bucket = val
CIK   789019  u = 0.9086  bucket = test
CIK  1652044  u = 0.3675  bucket = train
CIK  1018724  u = 0.8796  bucket = val
CIK  1045810  u = 0.6222  bucket = train
```

### 4.2 Bucket sizes are binomial

```python run
import math
from collections import Counter

n = 2000
counts = Counter(splits.company_bucket(cik) for cik in range(1, n + 1))
for name, p in zip(splits.BUCKETS, splits.DEFAULT_POLICY.fractions):
    sd = math.sqrt(n * p * (1 - p))
    print(f"{name:5} {counts[name]:5}  expected {n * p:6.0f} ± {sd:4.1f}   z = {(counts[name] - n * p) / sd:+.2f}")
```

```text
train  1371  expected   1400 ± 20.5   z = -1.42
dev     209  expected    200 ± 13.4   z = +0.67
val     203  expected    200 ± 13.4   z = +0.22
test    217  expected    200 ± 13.4   z = +1.27
```

Every z is between −2 and +2. This is what a uniform hash gives, and it is the check to run when a split
"looks uneven".

### 4.3 Company and year together

```python run
for cik in (320193, 789019, 1652044):
    years = "  ".join(f"{y} {splits.assign(cik, y) or '-'}" for y in range(2015, 2022))
    print(f"CIK {cik:>8} ({splits.company_bucket(cik):5}): {years}")
```

```text
CIK   320193 (val  ): 2015 -  2016 -  2017 -  2018 -  2019 val  2020 -  2021 -
CIK   789019 (test ): 2015 -  2016 -  2017 -  2018 -  2019 -  2020 test  2021 -
CIK  1652044 (train): 2015 -  2016 train  2017 train  2018 train  2019 val_seen  2020 -  2021 -
```

The train company contributes three years to train and its 2019 filing to `val_seen`. That set measures a
later year of a known company, which is a different question from an unseen company. No company appears in
two of train, dev, val and test.

### 4.4 Two rules for one revenue figure

```python run
from research.llm_lab.data import quality

def shown(result):
    value, how = result
    return "none" if value is None else f"${value / 1e9:.1f} bn ({how})"

cases = {"one total": {"Revenues": 391.035e9},
         "total and a with-tax tag": {"Revenues": 10.2e9, "RevenueFromContractWithCustomerIncludingAssessedTax": 11.9e9},
         "total tagged as zero": {"Revenues": 0.0, "SalesRevenueNet": 5.4e9},
         "two tags disagree, no total": {"SalesRevenueNet": 5.4e9, "RevenueFromContractWithCustomerExcludingAssessedTax": 5.1e9}}
for name, values in cases.items():
    print(f"{name:28} {quality.kind_of(values):34} v1 {shown(quality.resolve(values, 'v1_largest')):22} "
          f"v2 {shown(quality.resolve(values, 'v2_total_first'))}")
```

```text
one total                    rules_agree                        v1 $391.0 bn (largest)    v2 $391.0 bn (revenues)
total and a with-tax tag     revenues_smaller_than_another_tag  v1 $11.9 bn (largest)     v2 $10.2 bn (revenues)
total tagged as zero         revenues_zero                      v1 $5.4 bn (largest)      v2 $5.4 bn (single)
two tags disagree, no total  no_revenues_tags_disagree          v1 $5.4 bn (largest)      v2 none
```

The v1 rule takes the largest tag. For a company that reports revenue both with and without excise taxes, it
takes the figure that includes them, which is not the revenue on the income statement. The v2 rule prefers the
total, and when two tags disagree with no total it returns nothing.

Neither rule is proven. Each was measured against presented statements. The v1 dataset stays frozen, and v2 is
published as a corrections table next to it.

### 4.5 A licence decision before a download

```python run
from research.llm_lab.data import registry

sources = registry.load()["sources"]
for key in ("sec_edgar", "financial_phrasebank", "kl3m_edgar", "yahoo_finance", "fintabnet"):
    s = sources[key]
    print(f"{key:22} {registry.decision(s):18} training={s['training']:14} redistribution={s['redistribution']}")
```

```text
sec_edgar              ALREADY_AVAILABLE  training=allowed        redistribution=allowed
financial_phrasebank   RESEARCH_ONLY      training=research_only  redistribution=share_alike
kl3m_edgar             DEFERRED           training=allowed        redistribution=attribution
yahoo_finance          DEFERRED           training=unclear        redistribution=prohibited
fintabnet              NOT_A_DATA_SOURCE  training=allowed        redistribution=attribution
```

The decision is computed from the entry, and `LICENSING_AUDIT.md` is tested against it.

- **kl3m_edgar** is CC BY 4.0, but it is **DEFERRED** because of its 31 GB size, not its licence.
- **fintabnet** has a permissive licence, but it is not a data source the lab uses (**NOT_A_DATA_SOURCE**).
- The licence of a repository's code does not cover the documents inside it.

### 4.6 Exact duplicates, and what a hash cannot see

```python run
import hashlib

filing = "Item 7. Revenue grew 6% to $1,200 million, driven by higher volumes."
copies = {"original": filing, "co-registrant copy": filing, "re-filed, one figure changed": filing.replace("6%", "7%")}
seen = {}
for name, text in copies.items():
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    print(f"{name:29} {digest}  {'duplicate of ' + seen[digest] if digest in seen else 'new'}")
    seen.setdefault(digest, name)
```

```text
original                      cfe4d679ea9d0cd6  new
co-registrant copy            cfe4d679ea9d0cd6  duplicate of original
re-filed, one figure changed  3642b7699e333f3e  new
```

An exact hash finds the copy that two co-registrants filed under two CIKs. It does not find the near duplicate,
which differs in one character. That needs the 13-word overlap of the [data leakage guide](data_leakage.md).

## 5. Limitations

- **Balance is by company, not by size.** Buckets balance the number of companies, not rows or tokens. One
  large filer can give a bucket twice its share of text.
- **Identity is the CIK.** Co-registrants file one document under two CIKs, and a reorganised company can get a
  new CIK. Both break "one company, one bucket". The contamination audit found two such cases and excludes
  them from checkpoint selection.
- **The calendar is shared.** Every company in 2020 lived through the same year. The time split keeps test in
  a later year, but a model can still learn macro facts that all companies repeat.
- **Rules are measured, not proven.** A resolution rule is checked against a sample of presented statements.
  Its error rate outside that sample is an estimate.

## 6. Common mistakes

- Splitting rows at random, then reporting dev accuracy as generalisation.
- Fixing a value inside a frozen dataset. Every earlier result then describes data that no longer exists.
- Dropping rows that fail a check without counting them. The dataset then looks cleaner than its source.
- Treating "free to download" as "free to train on and redistribute".

## 7. Interview questions

1. **Why split financial data by company rather than by row?** A company's rows share wording, segments and
   figures from year to year. A row split puts near-copies on both sides, so dev measures recall.
2. **Why a salted hash rather than `random.shuffle` with a seed?** It is stable when data is added, it needs no
   stored list, and it does not depend on row order. A new salt gives an independent split.
3. **Your test bucket has 217 of 2,000 companies instead of 200. Is the split broken?** No: the sd is 13.4, so
   z = +1.27.
4. **A frozen dataset has a scale error in some rows. What do you do?** Publish a corrections table or a new
   version, with each row id and the reason, and keep the old version and its receipt. Every result names the
   version it used.
5. **Two revenue tags disagree and there is no total. What should the dataset contain?** Nothing, with a
   conflict flag. A confident wrong figure would be learned as a fact.
6. **A repository is MIT-licensed. May you train on the filings it contains?** Not on that basis. The software
   licence, the dataset licence and the rights in the underlying documents are three different layers.
