# Learning guide: data leakage

Code: `data/leakage.py` (the contamination audit), `data/splits.py` (company and time splits),
`data/contracts.py` and `data/sources/macro.py` (point-in-time data), `data/locked.py` (sealed test sets).
Tests: `tests/test_leakage.py`. Results: [CONTAMINATION_AUDIT.md](../data/CONTAMINATION_AUDIT.md).

The `python run` blocks are executed by `tests/test_guides.py`, in order, in one namespace. Each must print
exactly the text block after it.

---

## 1. Intuition

An evaluation score estimates how a model will do on data it has never seen. Leakage is any path by which the
evaluation data, or the future, reached the model or the people choosing it. The score then measures memory or
hindsight instead. Leakage rarely announces itself: it shows up as results that are too good. In finance a
leaked backtest is worse than none, because it looks like evidence.

The paths, roughly from most to least obvious:

| Path | Example in this lab |
|---|---|
| exact duplicate | one 10-K filed by two co-registrants under two CIKs, one in train and one in dev |
| near duplicate | a re-filed exhibit with one figure changed |
| company overlap | the same company in train and dev: its wording and segments repeat every year |
| QA overlap | two questions about the same report page, one on each side |
| parent overlap | a ConvFinQA conversation built from the FinQA questions on its page |
| cross-dataset | a QA passage that is also in the pretraining text |
| benchmark | the bench's own passages inside training or dev text |
| look-ahead | a row that uses a value published after the moment it describes |
| selection | choosing rules, prompts or checkpoints by looking at the "held-out" set |

The last one has no text overlap at all, and this phase hit it. A reward rule was fixed after reading the
misses of the held-out RL train pass, so every later figure on that set is labelled "no longer held out"
([REWARD_ENGINEERING.md](../evaluation/REWARD_ENGINEERING.md)).

## 2. The maths

**Overlap of 13-word runs.** Text is lower-cased and cut into words ("1,181.3" is one word). A text of W words
has W − 12 runs of 13 consecutive words. For a dev text d and the training side T:

$$\text{shared}(d) = \frac{|G_{13}(d) \cap G_{13}(T)|}{|G_{13}(d)|}, \qquad \text{near duplicate} \iff \text{shared}(d) \ge 0.5$$

13 words is the threshold of the GPT-3 contamination study (Brown et al., 2020). That is long enough that a
shared run is not a common phrase.

**What one edit does.** A changed word removes every run that contains it, up to 13 of them. With k edits at
least 13 words apart:

$$\text{shared} = \frac{(W - 12) - 13k}{W - 12}$$

**Hash collisions.** Runs are hashed with a rolling polynomial modulo 2⁶⁴. With N training runs, a dev run
collides with one of them by chance with probability about N / 2⁶⁴. For N = 10⁸ that is 5 × 10⁻¹².

**Company overlap under a random row split.** A company with k rows, split at random with a dev fraction f: a
dev row has its company somewhere in train unless all k − 1 other rows are in dev too.

$$P(\text{company also in train}) = 1 - f^{\,k-1}$$

**Point in time.** An as-of join for day D takes, for each series, the newest row with known_at ≤ D. It never
takes the newest row with date ≤ D, because what a number is about and when it was known are different dates.
Revenue for a quarter ending 30 June is about June and is known in August.

## 3. A numerical example by hand

A 56-word paragraph has 56 − 12 = 44 runs. One changed figure leaves (44 − 13) / 44 = 31 / 44 = 0.70 of
them shared, so it is a near duplicate. Two changed figures, far apart, leave (44 − 26) / 44 = 18 / 44 = 0.41,
which is below the threshold. The audit would not call that a near duplicate, although a reader would.

With five years per company and a 20% dev fraction, 1 − 0.2⁴ = 99.84% of dev rows have their company in
train under a random row split.

## 4. Run it

### 4.1 Overlap of 13-word runs

The paragraph below is invented for the example. It quotes no filing.

```python run
import numpy as np
from research.llm_lab.data import leakage

train_text = ("Net sales increased 6% to $1,200 million in fiscal 2019 compared with $1,132 million in fiscal 2018, "
              "primarily due to higher volumes in the industrial segment and favourable pricing in every region. "
              "Gross margin improved to 38.2% from 37.5%, reflecting lower freight costs and a richer product mix, "
              "while operating expenses grew more slowly than sales.")
dev = {"exact copy": train_text,
       "re-filed, one figure changed": train_text.replace("38.2%", "38.4%"),
       "two figures changed": train_text.replace("38.2%", "38.4%").replace("$1,132", "$1,131"),
       "same facts, new words": "Sales rose six percent to 1.2 billion dollars as industrial volumes grew and prices went "
                                "up everywhere; gross margin widened by seventy basis points on cheaper freight and a better mix.",
       "a short phrase": "net sales increased 6%"}

grams = leakage.Grams()
seen = np.unique(grams.hashes(train_text))          # sorted, unique: what contains() searches
for name, text in dev.items():
    h = grams.hashes(text)
    shared = leakage.contains(seen, h).mean() if len(h) else 0.0
    words = len(leakage.WORD.findall(text.lower()))
    print(f"{name:29} words {words:3}  runs {len(h):3}  shared {shared:.2f}  near duplicate: {bool(len(h)) and shared >= leakage.NEAR}")
```

```text
exact copy                    words  56  runs  44  shared 1.00  near duplicate: True
re-filed, one figure changed  words  56  runs  44  shared 0.70  near duplicate: True
two figures changed           words  56  runs  44  shared 0.41  near duplicate: False
same facts, new words         words  31  runs  19  shared 0.00  near duplicate: False
a short phrase                words   4  runs   0  shared 0.00  near duplicate: False
```

The measure works as designed, and its blind spots are visible. A paraphrase that states the same facts in new
words shares nothing. A phrase shorter than 13 words cannot be measured at all.

### 4.2 A random row split against a company and time split

```python run
from research.llm_lab.data import splits

rows = [(company, year) for company in range(1, 401) for year in range(2016, 2021)]

def leaks(assignment, held_out):
    train = [r for r, s in assignment.items() if s == "train"]
    held = [r for r, s in assignment.items() if s in held_out]
    companies = {c for c, _ in train}
    later = {}
    for c, y in train:
        later[c] = max(later.get(c, 0), y)
    return (len(held), sum(c in companies for c, _ in held), sum(later.get(c, 0) > y for c, y in held))

random_rows = {r: "dev" if splits.key_fraction(f"{r[0]}:{r[1]}", "guide-row-split") < 0.2 else "train" for r in rows}
company_time = {r: splits.assign(*r) for r in rows}
for name, assignment, held_out in (("random rows", random_rows, ("dev",)),
                                   ("company and time", company_time, ("dev", "val", "test"))):
    n, same_company, train_has_later = leaks(assignment, held_out)
    print(f"{name:17} held-out rows {n:4}  company also in train {same_company:4}  "
          f"a later year of the company in train {train_has_later:4}")
```

```text
random rows       held-out rows  404  company also in train  404  a later year of the company in train  302
company and time  held-out rows  115  company also in train    0  a later year of the company in train    0
```

Under the random split, every dev row's company is in train. For most rows, train even holds a later year of
the same company: the model has read that company's future. Under the lab's split, no held-out company
appears in train, and no held-out row is older than the training years. The price is fewer rows: the lab's
split sets aside a train company's 2020 filing, and a held-out company's other years.

### 4.3 Point in time: what was known on the day

```python run
from datetime import date
from research.llm_lab.data.sources.macro import PointInTime

observations = [  # a synthetic monthly series: the value for a month is published in the middle of the next
    {"series": "synthetic_rate", "date": date(2029, 12, 1), "value": 3.1, "known_on": date(2030, 1, 15)},
    {"series": "synthetic_rate", "date": date(2030, 1, 1), "value": 3.4, "known_on": date(2030, 2, 14)},
    {"series": "synthetic_rate", "date": date(2030, 2, 1), "value": 3.2, "known_on": date(2030, 3, 13)},
]
pit = PointInTime(observations)
for day in (date(2030, 2, 10), date(2030, 2, 14), date(2030, 3, 31)):
    known = pit.as_of("synthetic_rate", day)
    naive = max((o for o in observations if o["date"] <= day), key=lambda o: o["date"])
    print(f"on {day}: as-of join {known['date']:%b %Y} = {known['value']};  latest by date {naive['date']:%b %Y} = {naive['value']}")
```

```text
on 2030-02-10: as-of join Dec 2029 = 3.1;  latest by date Feb 2030 = 3.2
on 2030-02-14: as-of join Jan 2030 = 3.4;  latest by date Feb 2030 = 3.2
on 2030-03-31: as-of join Feb 2030 = 3.2;  latest by date Feb 2030 = 3.2
```

On 10 February the "latest by date" join uses the February value. It is not published until 13 March: a model
trained this way learns from a number nobody had yet. The two joins agree only once publication has caught up.

## 5. What the lab does about each path

| Path | Defence | Where |
|---|---|---|
| duplicates, near duplicates | 13-word audit of dev against train; listed chunks are never used to choose a checkpoint | `data/leakage.py`, `selection_exclusions.json` |
| company overlap | the split is a function of the company | `data/splits.py`, `build_sft.bucket` |
| QA and parent overlap | the QA split is a function of the ticker, so a page and its conversations share a split | `data/leakage.py` (parent check) |
| benchmark | bench passages are searched for in train and dev | `bench/contamination.py` |
| look-ahead | every row has `known_at`; joins are as-of; records with evidence after `as_of` are refused | `data/contracts.py`, `instruct.validate` |
| sealed test sets | checked against their receipts, never opened | `data/locked.py` |
| selection | first passes kept unchanged; a set read while fixing rules is labelled "seen" | `artifacts/eval/phase_3_7/reward/first_pass*/` |

## 6. Limitations

- **Paraphrase is invisible to word runs.** Semantic overlap (the same facts in new words) is not measured. A
  model can still learn a dev answer from a training text that says it differently.
- **The threshold is a choice.** 0.5 catches one edit in a paragraph but not two. A lower threshold flags more
  ordinary boilerplate.
- **Sealed sets are bounded by construction, not measured.** Their leakage is limited because the split is a
  pure function of the ticker. Their text is never scanned.
- **Selection leakage cannot be measured after the fact.** Only the protocol prevents it: archive the first
  pass, and label later passes honestly.

## 7. Interview questions

1. **A model scores 95% on a dev set made of random rows from the same companies. What do you suspect?**
   Company overlap. Split by company, and by time for anything that changes over time, then measure again.
2. **Why 13-word runs, and not single words or whole documents?** Single words are always shared, and whole
   documents miss partial copies. 13 consecutive words are rarely shared by chance.
3. **What is the difference between contamination and look-ahead?** Contamination puts evaluation items in
   the training data. Look-ahead uses information that was not yet known at the moment a row describes. A
   dataset can have either without the other.
4. **Revenue for the quarter ending 30 June: which date do you join on?** The date it became known, typically
   the filing date in August. 30 June is what the number is about.
5. **How can a held-out set stop being held out without any text reaching the model?** When it is used to make
   decisions: rules, thresholds, prompts or checkpoints. After that it measures the decisions, not
   generalisation.
6. **Why must a ConvFinQA conversation sit in the same split as its FinQA parent?** They are built from the
   same page and questions. Training on one teaches the other's answers.
