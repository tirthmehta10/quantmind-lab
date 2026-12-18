# Phase 3: the financial data platform

Phase 2 ended with a model that worked and a diagnosis: on our 3.5 KB of text a count 3-gram beat the GPT
on unseen characters (2.18 against 2.42 nats). The model was not the bottleneck. The data was. Phase 3 therefore builds no new model. It builds the
thing every later model stands on: a way to collect financial data that is legal to use, honest about time,
and too large to fit in memory, and four separate training sets made from it.

Every number in this guide was produced by the code and can be re-read with
`.venv-research/bin/python -m research.llm_lab.data.inventory` or from a `RECEIPT.json`. Companion
documents: [the paper analysis](research/PAPER_ANALYSIS.md) and
[the architecture and roadmap](research/ARCHITECTURE_AND_ROADMAP.md).

Most sections follow the same order: why it is needed, the idea and its maths, a worked example with real
figures, how it differs from what we built before, common mistakes, and an experiment to run.

---

## 0. The map

```
sources ─► licence gate ─► raw store ─► reference tables ─► four datasets + a graph ─► models (later phases)
           registry.py     store.py     build_reference.py   build_pretrain / build_sft / build_quant / build_rl
                                                             graph/kg.py
           ingest.py keeps the reference tables current: collect → stage → verify → promote
```

| What | Size on disk | Headline |
|---|---|---|
| Downloads | 4.08 GB, 31 files, 9 sources | SEC bulk archives 3.0 GB; filing text 0.9 GB; question sets 138 MB |
| Reference tables | 15.5 MB (Parquet) | 129,124 filings · 123,432 events · 2,230,035 statement figures · 664 companies |
| 1 Pretraining set | 921 MB | 369.6 MB of training text from 1,451 filings; test split sealed |
| 2 Instruction set | 123 MB | 24,312 train · 3,106 dev · 3,375 test (sealed) |
| 3 Quant set | 1.6 MB | 388,488 factor values over 131 month ends; no labels yet |
| 4 Reward tasks | 49 MB | 4,731 train · 2,153 dev · 2,409 test (sealed) |
| Knowledge graph | 1.5 MB | 1,793 nodes · 124,761 edges, each with evidence |

All three sealed test splits have been opened 0 times.

---

## 1. The licence gate

**Why.** A model trained on data we had no right to use cannot be shared, published or built on. Finding
that out after training wastes the training. So the check comes first and is enforced by code: the raw store
refuses to fetch from a source that `data/sources.json` does not approve for the stated purpose.

**What we found** (34 sources reviewed; the evidence for each is quoted in the file):

| Finding | Consequence |
|---|---|
| FRED and ALFRED terms forbid machine-learning use and caching | Macro data comes straight from the publishers: Federal Reserve H.15 (yields) and the BLS (prices, employment) |
| Every news, tweet and transcript dataset we checked was non-commercial only, had no licence, or carried a licence tag its uploader had no right to grant (the articles belong to their publishers) | No news in any training set; the `news_items` table has a shape and no rows |
| Stooq now blocks automated downloads | Rejected, and the block is not worked around. The production bot's Stooq fallback therefore returns nothing (it fails safely) |
| Yahoo Finance's terms grant personal use and say nothing that permits training; delisted companies are missing | Not used for training data |
| SEC content is free to reuse, but the SEC only serves clients that declare a contact | The contact lives in `.env`, is sent to sec.gov only and is never logged |
| FinQA's official test companies: 99 of 100 also appear in its training file | We re-split by company (section 9) |

**Common mistake.** Reading "open dataset" as "free to train on". A dataset on a public hub inherits the
terms of wherever its rows came from.

**Experiment.** `.venv-research/bin/python -m research.llm_lab.data.registry` prints the table. Change one
source's status to `rejected` in a copy of the file and watch `registry.require` refuse it.

---

## 2. Point-in-time data

**Why.** The most common way to fool yourself in finance is to train on something that was not yet known.
A company's revenue for the quarter ending 30 June is *about* June and *known* in August. If a model sees
it on 1 July, the backtest is fiction.

**The idea.** Every table has one column, `known_at`, that answers: "on the morning of day D, could anyone
have known this row?" Every join into a training set is an AS-OF join: for day D take the newest row with
`known_at` before D.

```
period_end  = what the number is about
known_at    = when the world learned it          never mix the two
```

**Worked example, from our tables.** Apple's annual revenue *as known on a given day*:

| Asked on the morning of | Newest annual report filed before that day | Revenue |
|---|---|---|
| Friday 2020-10-30 | filed 2019-10-31 | $260.174 billion |
| Monday 2020-11-02 | filed 2020-10-30 | $274.515 billion |

One trading day apart, a different answer, and both are correct. A table with only the latest value would
say $274.5 billion for both and leak the future into 30 October.

The rule is strict on purpose: `filed < day`, never `<=`. A report filed on the 30th may have arrived after
the close, so the 30th itself does not get it. (Apple's press release gave the figure a day before the
report. We use the report because it carries the structured figures. That makes us late by a day, and late
is safe where early is a leak.)

**A second trap: the clock.** The SEC stamps the minute it publishes each filing. An earnings release
accepted at 16:05 New York time is public *after* that day's close. Of 30,587 earnings releases in our
table, 15,545 came before the open, 13,565 after the close and 1,477 during trading. We store the session.
We also checked the timestamps themselves: the SEC dates a filing accepted after 17:30 to the next business
day, and 128,771 of 129,124 filings are consistent with reading the stamp as UTC.

**Common mistakes.** Joining on the period end. Using a "restated" history that silently replaces old
values. Treating a filing date as a time of day.

**Experiment.** `.venv-research/bin/python -m research.llm_lab.data.contracts` prints every table's shape
and its `known_at` column.

---

## 3. The universe: survivorship and identity

**Why.** If the universe is "today's S&P 500", every company that went bankrupt, was acquired or was
dropped has already been removed. A model trained on survivors learns that companies survive.

**The idea.** Membership is stored as intervals. A company is in the universe on day D if
`start <= D < end`, whether or not it exists today.

**The hard part is identity.** The membership history gives *tickers*. The SEC files by a permanent company
number (CIK). Tickers are reused and renamed: FB became META; DOW in 2016 is not the Dow of 2019. The SEC's
ticker file lists only companies trading today, so "TWTR" is not in it. We link by evidence a person can
check:

| Method | What counts as evidence | Links |
|---|---|---|
| `current_list` | The current index list names the company | 498 |
| `document_prefix` | The company's own report files are named after the ticker (`twtr-10q_20150930.htm`) during the interval | 188 |
| `sec_ticker_file` | The SEC's ticker file | 13 |
| none | No evidence found: **left unlinked**, never guessed | 54 |

Two tie-breakers settle a parent and the subsidiary it files with: agreement with the SEC ticker file, and
which of them sent proxy statements to shareholders (only a listed company does).

**Result.** 745 tickers in 753 membership intervals since 2016 → 664 companies. Spot checks: FB and META
both resolve to Meta Platforms; DOW from 2019 resolves to Dow Inc. while DOW until 2017 stays unlinked.

| Year | Share of member-days linked to a company |
|---|---|
| 2016 | 91.9% |
| 2018 | 95.7% |
| 2020 | 98.7% |
| 2026 | 99.8% |

**What this means honestly.** The 54 tickers we could not link are mostly companies that disappeared
early: 16 left the index in 2016 and 46 had left by the end of 2019. So the early years still carry some
survivorship bias: 8% of member-days are missing in 2016, and they are not a random 8%.

**Common mistake.** Matching tickers as text across years.

---

## 4. Splits by company and time, and the sealed test set

**Why.** A random split of filing *paragraphs* puts paragraph 12 of Apple's 2018 report in training and
paragraph 13 in validation. The model then looks good at "new" text it has in effect already read.

**The idea.** Two cuts at once:

```
u = first 8 bytes of SHA-256("quantmind-company-split-v1:" + CIK) / 2^64        a fixed number in [0, 1) per company

u < 0.70  train company     filings of 2016–2018  ─► train
                            filings of 2019       ─► val_seen   (companies seen in training, a later year)
u < 0.80  dev company       filings of 2019       ─► dev        (used to stop training)
u < 0.90  val company       filings of 2019       ─► val        (reported; never used for a decision)
else      test company      filings of 2020       ─► test       (sealed)
```

A hash instead of a random shuffle means a company's side never changes when more data arrives.

`val` against `val_seen` separates two kinds of difficulty: `val_seen` is a new year of familiar companies,
`val` is a new year of unfamiliar ones. The gap between them is how much the model relies on knowing the
company.

**The sealed test set** (`data/locked.py`). The moment a test split is written, its files are hashed and
made read-only. Lab loaders refuse to read inside it. The one sanctioned door, `open_locked(reason=...)`,
writes a log line first. An empty log is the evidence that no reported number was tuned on the test set.

**Common mistakes.** Choosing a checkpoint on the same split you report. "Just peeking" at test.

**Experiment.** `python -m pytest research/llm_lab/tests/test_stream.py -k sealed` shows the refusal.

---

## 5. The tokenizer: byte-pair encoding

**Why.** Phase 2 used one token per character. "impairment" cost 10 predictions. A subword tokenizer makes
it one, so the same 64-token window sees about four times more text.

**The algorithm.** Start with 256 tokens, one per byte. Then repeat: count every adjacent pair of tokens in
the training text, merge the most frequent pair into a new token. Nothing is learned by gradient descent;
the "parameters" are the ordered list of merges.

**A toy run** (the lab's own trainer on the text `low low low lower lowest`, asked for four merges):

```
count pairs:  (l,o) x5  (o,w) x5  (␣,l) x4  (w,e) x2 ...     merge 1: l + o     → "lo"
              (lo,w) x5 (␣,lo) x4 ...                        merge 2: lo + w    → "low"
              (␣,low) x4 (low,e) x2 ...                      merge 3: ␣ + low   → " low"
              (␣low,e) x2 ...                                merge 4: " low" + e → " lowe"

" lowest" → [" lowe"][s][t]        3 tokens instead of 7 bytes
" slow"   → [" "][s][low]          a word never seen, built from known pieces
```

A word keeps its leading space, so " low" and "low" are different tokens. That is why a sentence's first
word often costs more tokens than the same word in the middle.

**Real numbers.** 3,839 merges learned from the first 10 MB of *training* text only, giving
256 + 3,839 + 1 end-of-text = 4,096 tokens. The first merges were `(' ', 'a')`, `(' ', 't')`, `('i', 'n')`,
`(' ', 'o')`, `('r', 'e')`. Among the last: `' South'`, `' Audit'`.

```
"Net revenue increased 12% to $4.2 billion."            42 bytes → 12 tokens
 Net | revenue | increased | 12 | % | to | $ | 4 | . | 2 | billion | .

"Zyxqv"                                                  5 bytes →  5 tokens   (unknown text falls back to bytes)
```

Because the base is bytes, no input can be "out of vocabulary", and decoding is exact. Average on the
training text: 4.37 bytes per token.

**The problem this creates, and the fix.** Loss per token can no longer be compared between tokenizers: a
model that predicts long tokens has an easier-looking loss per character and a harder-looking loss per
token. The unit that survives is **bits per byte**:

```
bits per byte = (total loss in nats over the text) / (ln 2 × bytes in the text)

1 MB run, byte tokens:   1.0639 nats/token × 1,997,655 tokens / (0.6931 × 1,997,103 bytes) = 1.535 bits/byte
BPE run, one check:      4.970 nats/token ÷ (0.6931 × about 4.32 bytes/token)              = 1.66  bits/byte
```

A loss of 4.97 looks five times worse than 1.06. In bits per byte they are neighbours.

**Common mistakes.** Learning the merges from validation or test text. Comparing per-token losses across
tokenizers. Forgetting to count end-of-text tokens in the total.

**Experiment.** `tests/test_bpe.py` checks the fast trainer against a slow obvious one.

---

## 6. Streaming: data larger than memory

**Why.** 370 MB of training text is small. The plan is for tens of gigabytes. Nothing in the pipeline may
assume the data fits in memory.

**Three pieces.**

1. **Chunking** (`data/stream.py`). Filings are cut into pieces of about 4,096 bytes at paragraph, then
   line, then space boundaries. The cut is lossless: joined chunks give back the document.
2. **Shuffling without loading.** Each chunk gets a sort key, `blake2b(seed + chunk id)` as a 64-bit number.
   Chunks are written to 16 bucket files by the top bits of the key, each bucket is sorted in memory, and
   buckets are read in order. Reading the result front to back is a uniform shuffle. Two bonuses: it is
   reproducible, and it is *nested*: the first 100 KB is a subset of the first 1 MB, which is a subset of the
   first 10 MB. The scaling study depends on that.
3. **Token shards.** Tokens are stored as 16-bit integers in files that are memory-mapped: the operating
   system pages in only the part being read. Layout: `[EOT] chunk [EOT] chunk ...`. So far the first 120 MB
   of the shuffled training text is tokenized (27.5 million BPE tokens); the rest of the 369.6 MB waits as
   text until an experiment needs it.

**Measured.** The pretraining build read 0.9 GB and peaked at 0.86 GB of memory in 34.5 seconds. That peak
is set by buffers and the largest single filing, not by the total. (Not yet demonstrated on an input larger
than RAM; the design allows it.)

**How it differs from Phase 2.** There `get_batch` indexed one big tensor in memory. Here `TokenStream.batch`
draws windows from memory-mapped files: same shapes, x and y both (B, T), y shifted by one.

**Common mistake.** Shuffling with a random number generator whose state depends on the order of arrival:
adding one file then reshuffles everything, and yesterday's "first 1 MB" is no longer today's.

---

## 7. A stronger baseline: Kneser-Ney n-grams

**Why.** The bigram floor of Phase 1 is too easy to beat on real text. A fair question for a transformer is
whether it beats the best *counting* model.

**The idea.** An n-gram model predicts the next token from the previous n−1 by counting. The difficulty is
unseen contexts. Kneser-Ney smoothing subtracts a small discount D from every count and gives the freed
probability to a lower-order model:

```
P(w | context) = max(count(context, w) − D, 0) / count(context)
               + (D × number of different tokens seen after context / count(context)) × P(w | shorter context)
```

The lower orders use *continuation counts*: not "how often did w occur" but "after how many different
contexts did w occur". "Francisco" is frequent but follows only "San", so it gets little weight as a guess
after an unknown word.

**A numerical example** (the lab's model, order 2, D = 0.5, on the eight tokens `a b a b a c a b`).

```
counts after "a":   b x3, c x1                 so count(a) = 4, and 2 different tokens follow "a"
continuation:       a follows 2 different tokens (b and c); b follows 1 (a); c follows 1 (a)
fallback P:         a 0.50   b 0.25   c 0.25    (b occurs three times but only ever after "a",
                                                 so as a guess after something new it rates no
                                                 higher than c, which occurs once)

P(b | a) = (3 − 0.5)/4 + (0.5 × 2/4) × 0.25 = 0.625 + 0.0625 = 0.6875
P(c | a) = (1 − 0.5)/4 + (0.5 × 2/4) × 0.25 = 0.125 + 0.0625 = 0.1875
P(a | a) =      0      + (0.5 × 2/4) × 0.50 =                  0.1250        never seen, still not zero
                                                         sum = 1.0000
```

**Ours** (`models/ngram_sparse.py`) stores only the contexts that occurred, each reduced to a 64-bit hash
and kept in sorted arrays searched by bisection, so that order 16 on bytes fits in memory (385 MB of tables
for 1 MB of text). It picks the order and discount on the dev split. On 1 MB of bytes the dev loss fell
with every order up to 14 (1.031 nats per byte) and rose after: longer contexts stop helping when they have
almost never been seen.

**How it differs from our GPT.** No gradient descent, no generalisation between similar contexts ("revenue
increased" teaches it nothing about "sales rose"). It is pure memory with a clever fallback, which is why
it wins on small data and, as section 8 measures, loses once there is enough.

---

## 8. The scaling study

**The question.** Phase 2 ended with a count model beating our GPT on 3.5 KB of text. Does that change
with real amounts of financial text, and what decides it: the amount of text, the tokenizer or the model
size?

**The design** (`training/scaling_study.py`, every setting in `configs/scaling_study.json`).

| Choice | Values |
|---|---|
| Training text | the first 100 KB, 1 MB and 10 MB of the shuffled training stream (27, 271 and 2,739 chunks); each contains the one before |
| Tokenizer | bytes (257 tokens) · BPE (4,096 tokens) |
| Model | **nano**: 4 blocks, width 128, 4 heads, context 64 tokens (0.87 M parameters on bytes, 1.85 M on BPE) · **small**: 6 blocks, width 256, 8 heads, context 256 (4.93 M and 6.90 M) |
| Training budget | nano 8,000 steps, small 3,000 steps, 32 windows per step; stop early when a 150 KB slice of dev has not improved for 4 checks |
| Baselines | uniform, unigram, bigram, and Kneser-Ney with its order and discount chosen on dev |
| Scored on | 2 MB each of **dev** (66 companies, used for every choice), **val** (59 companies never trained on, a later year: the number we report) and **val_seen** (95 training companies, a later year) |
| Error bars | bootstrap over companies; a GPT and an n-gram are compared as a *paired* difference on the same text |
| Not touched | the test split: sealed, opened 0 times |

The BPE models have more parameters than the byte models of the same shape because the two tables at the
ends of the network (token → vector, vector → scores) have 4,096 rows instead of 257.

**Results: bits per byte on val (lower is better).**

| Training text | Kneser-Ney, bytes | Kneser-Ney, BPE | GPT nano, bytes | GPT small, bytes | GPT nano, BPE | GPT small, BPE |
|---|---|---|---|---|---|---|
| 100 KB | 1.977 (order 12) | **1.961** (order 8) | 2.220 | 2.366 | 2.531 | 2.193 |
| 1 MB | 1.492 (order 14) | **1.488** (order 8) | 1.593 † | 1.535 † | 1.549 | 1.547 |
| 10 MB | 1.215 (order 16) | 1.162 (order 8) | 1.542 † | 1.431 † | 1.132 † | **1.095** † |

† stopped by the step budget while the loss was still falling: the number is a bound on that
configuration, not its best. For scale: guessing every byte equally is 8.008; the bigram model on bytes is
about 3.5 at every size.

**GPT minus the best n-gram of the same size, paired on val.**

| Training text | Best GPT | Difference | 95% interval | Verdict |
|---|---|---|---|---|
| 100 KB | small, BPE | +0.232 | +0.222 to +0.242 | n-gram better |
| 1 MB | small, bytes | +0.048 | +0.036 to +0.060 | n-gram better |
| 10 MB | nano, BPE | −0.030 | −0.041 to −0.019 | **GPT better** |
| 10 MB | small, BPE | −0.068 | −0.077 to −0.058 | **GPT better** |
| 10 MB | small, bytes | +0.269 | +0.252 to +0.286 | n-gram better |

**What the numbers say.**

1. **The crossover happened between 1 MB and 10 MB.** For the first time in this project a transformer
   beats a count model on text it has not seen, and the text is from companies it never read, in a later
   year. Both BPE models do it, with intervals that exclude zero. Follow-up 2 below shows what this
   depends on: with the same minutes of training on 100 MB, the count model is ahead again.
2. **The tokenizer decided it, through the budget.** The byte models lose at 10 MB by 0.27 to 0.38. They are
   not worse in principle; they are more expensive per byte. In 8,000 steps the nano model reads 16.4 million
   tokens: as bytes that is 1.6 passes over 10 MB, as BPE tokens (4.37 bytes each) it is 7.2 passes. Its
   64-token context also spans about 280 bytes of text instead of 64.
3. **What limits a run changes with size.** The gap between val and the training text:

   | Training text | val − train (bits per byte) | How the runs ended |
   |---|---|---|
   | 100 KB | 0.83 to 2.18 | all four by patience, after 94 to 453 passes over the text: memorising |
   | 1 MB | 0.23 to 0.56 | two by patience, two by budget |
   | 10 MB | 0.07 to 0.19 | all four by budget, still improving |

   At 100 KB the model runs out of text. At 10 MB it runs out of training time. More text cannot help a
   model that has not finished learning from the text it has; more steps can.
4. **Knowing the company is worth 0.06 to 0.10 bits per byte, for every method.** val is harder than
   val_seen by 0.06 to 0.10 for all twelve GPT runs, and by 0.08 for the n-gram at 10 MB (1.162 against
   1.081). Companies repeat themselves from year to year. Because the n-gram shows the same gap, it is a
   property of the text, not a sign that a model overfitted. (On 100 MB the n-gram's gap grows to 0.19
   while the GPT's stays at 0.06; Follow-up 3 shows why.)
5. **The models are not copying.** Of the 50-byte windows in text the models generated, at most 0.8% also
   occur in the training text. Real held-out text shares 0.7% (100 KB), 3.2% (1 MB) and 7.2% (10 MB) of its
   windows with the training text, because filings are full of standard wording. Asked to continue a training
   chunk from its first tokens, no model reproduced one (0 of the 27 or 32 tried in every run), and at 10 MB
   the small BPE model matched 1.7% of the next tokens on training chunks against 2.4% on unseen ones.
6. **The n-gram's price is memory.** It improves steadily (1.96 → 1.49 → 1.16) and at 10 MB it chose the
   longest context it was allowed (order 16 of 16 on bytes, 8 of 8 on BPE; the last step still gained 0.001
   to 0.002 nats per token). Its tables took 2.3 GB for 10 MB of bytes and 0.6 GB for BPE, and grow almost
   in step with the text: at 100 MB the byte tables (about 20 GB) cannot fit this 16 GB machine; the BPE
   tables still do (4.3 GB, measured in Follow-up 2). The GPT's memory does not depend on the amount of
   text at all.

**Time and hardware** (MacBook Air M5, 16 GB, no fan; Apple GPU through PyTorch MPS, chosen by measurement:
2.1 to 2.5 times faster than CPU for nano, 3.0 to 3.2 times for small).

| Model | Steps per second | Tokens per second | Process memory | GPU-side memory | A full run |
|---|---|---|---|---|---|
| nano, bytes | 49 to 73 | 100,000 to 149,000 | 0.5 to 0.9 GB | 1.3 GB | 8,000 steps in 2 to 3 minutes |
| nano, BPE | 35 to 48 | 72,000 to 98,000 | 0.5 to 0.8 GB | 1.3 GB | 8,000 steps in 4 minutes |
| small, bytes | 2.7 to 3.2 | 22,000 to 26,000 | 0.6 GB | 3.5 GB | 3,000 steps in 16 minutes |
| small, BPE | 2.5 to 3.2 | 20,000 to 26,000 | 0.6 GB | 3.6 to 4.6 GB | 3,000 steps in 16 minutes |

Eleven of the twelve training runs took 85 minutes in all, training and scoring included; the twelfth is
the second caveat below. Two timing caveats, neither of which affects a loss figure: the 1 MB runs shared
the machine with dataset builds, and the 10 MB small-bytes run was caught by the laptop sleeping on battery
(its recorded 1.73 steps per second and 19.8 hours of wall time are not measurements of the model).

**A sample** from the small BPE model trained on 10 MB (prompted with nothing):

> The design compensation (see Note 4) Interest earned by the Samples of time to time (see Note 19),
> respectively, on the Company's 2018 operating decision to convert such awards under the Setturn Index Note

The form of a filing (notes, defined terms, years), and no meaning yet. At 1.09 bits per byte the model
compresses this text about seven times better than no model at all, and it still knows nothing a reader
would call finance.

**Limits of this study.** One training seed per run in the main table (the replicate is reported below).
Budgets of minutes: every 10 MB figure is a bound. Two model sizes, one vocabulary size. One kind of text
(annual reports, 2016 to 2019). The three follow-ups take on the first two limits in part: a second seed,
three times the steps, ten times the text.

**Follow-up 1: a second seed** (`configs/scaling_study_seed2.json`). The headline rests on one training
run, so the nano BPE run on 10 MB was repeated with another seed.

| Seed | val, bits per byte | GPT minus n-gram, paired | 95% interval |
|---|---|---|---|
| 1337 | 1.132 | −0.030 | −0.041 to −0.019 |
| 2024 | 1.131 | −0.031 | −0.043 to −0.020 |

The two runs differ by 0.001. The advantage over the n-gram is about thirty times larger than the
difference between seeds.

**Follow-up 2: three times the steps, then ten times the text** (`configs/scaling_study_100mb.json`,
`configs/scaling_study_100mb_small.json`; results in `artifacts/eval/scaling_study_100mb/`). Every 10 MB
run above was cut off while it was still improving, and 100 MB had not been tried. Three more runs with BPE
tokens, each changing one thing:

| Run | Model | Training text | Steps | Passes over the text | Training time |
|---|---|---|---|---|---|
| A | nano | 10 MB | 24,000 (three times the main study) | 21.5 | 10.6 minutes |
| B | nano | 100 MB (27,449 chunks, 1,272 companies) | 24,000 | 2.15 | 10.8 minutes |
| C | small | 100 MB | 3,000 (as in the main study) | 1.07 | 22.4 minutes |

A against the main study's nano run isolates training time. B against A isolates the amount of text. C
against the main study's small run isolates the amount of text for the larger model. The Kneser-Ney model
was fitted again on the 100 MB.

Bits per byte. All five GPT runs ended at their step budget, still improving (†).

| Model | Training text | train | val | 95% interval | val_seen | val − train |
|---|---|---|---|---|---|---|
| Kneser-Ney, order 8 | 10 MB | 0.217 | 1.162 | 1.116 to 1.210 | 1.081 | |
| GPT nano, 8,000 steps † (main study) | 10 MB | 0.979 | 1.132 | 1.084 to 1.182 | 1.071 | 0.152 |
| GPT small, 3,000 steps † (main study) | 10 MB | 0.901 | 1.095 | 1.047 to 1.144 | 1.032 | 0.194 |
| GPT nano, 24,000 steps † (A) | 10 MB | 0.843 | 1.055 | 1.006 to 1.107 | 0.990 | 0.212 |
| Kneser-Ney, order 8 | 100 MB | 0.218 | **0.954** | 0.906 to 0.997 | 0.762 | |
| GPT nano, 24,000 steps † (B) | 100 MB | 0.925 | 1.001 | 0.955 to 1.050 | 0.943 | 0.077 |
| GPT small, 3,000 steps † (C) | 100 MB | 0.986 | 1.057 | 1.011 to 1.106 | 1.000 | 0.071 |

The count model scores 0.22 on its own training text because it has stored it. That column says nothing
about new text for any model, which is why val is the one to compare.

Paired differences on val (negative = the first one is better):

| Comparison | What it isolates | Difference | 95% interval |
|---|---|---|---|
| A − nano at 8,000 steps | three times the steps, same 10 MB | −0.076 | −0.079 to −0.074 |
| A − small at 3,000 steps | the smaller model for 11 minutes against the larger for 16 | −0.039 | −0.042 to −0.036 |
| A − n-gram on 10 MB | | −0.107 | −0.117 to −0.096 |
| B − A | ten times the text, same model and steps | −0.054 | −0.059 to −0.049 |
| C − small at 3,000 steps on 10 MB | ten times the text, same model and steps | −0.038 | −0.041 to −0.035 |
| n-gram on 100 MB − n-gram on 10 MB | ten times the text | −0.208 | −0.225 to −0.192 |
| B − n-gram on 100 MB | | **+0.047** | +0.026 to +0.071 |
| C − n-gram on 100 MB | | +0.103 | +0.081 to +0.127 |
| C − B | the larger model for 22 minutes against the smaller for 11 | +0.056 | +0.054 to +0.058 |

What these say:

1. **Time was the limit at 10 MB.** Three times the steps took the nano model from 1.132 to 1.055 and its
   lead over the n-gram from 0.030 to 0.107.
2. **The cost of those steps is visible too.** After 21.5 passes the gap between val and the training text
   has grown from 0.152 to 0.212. Val still improved, but the model is beginning to learn its 10 MB
   instead of the language.
3. **More text helps the GPT even when it can read it only twice.** Same model, same 24,000 steps: 1.055
   becomes 1.001 and the gap to the training text falls from 0.212 to 0.077. On the 150 KB dev slice the
   100 MB run was ahead at every checkpoint from step 1,000 on.
4. **The same text helps the count model four times as much** (−0.208 against −0.054). The n-gram reads
   all 100 MB once, in two minutes, and is finished. The GPT, after eleven minutes, has read each token
   twice and is still improving. So on 100 MB the n-gram is ahead again, by 0.047. The crossover of the
   main study is not a property of a corpus size. It is the point where a given training budget stops
   keeping up with the text.
5. **A larger model did not pay at these budgets.** Run C took twice the time of B and is 0.056 worse; it
   is no better than nano on a tenth of the text (C − A = +0.002, interval −0.003 to +0.007). Per token
   read the two models have learned equally fast so far: on the dev slice after 24.6 million tokens, nano
   is at 1.101 and small at 1.099. But nano reads four times as many tokens per minute (76,000 a second
   against 18,300).
6. **The count model pays in memory.** At order 8 on 100 MB it stores 72.1 million (context, next token)
   pairs in 4.3 GB, 5.5 GB at its peak: seven times its tables for 10 MB. The nano GPT is 1.85 million
   numbers, 7.4 MB, whatever the amount of text. Extrapolating the measured growth, order 8 on the full
   370 MB training split would need about 13 GB of tables and no longer fit this machine.

Hardware in these runs: nano ran at 37 to 38 steps per second (76,000 to 77,000 tokens per second) with
1.3 GB on the GPU side, as before. small ran at 2.2 steps per second, below the 2.5 to 3.2 of the main
study. The cause was not isolated: the laptop was on battery during that run, it has no fan, and it had
been training for 25 minutes already. Process memory was about 3 GB on 100 MB against 0.6 to 0.8 GB on
10 MB. The difference is the table of training windows that the copy check builds (80.7 million distinct
ones), not the training, which reads its tokens from disk through a memory map (46 MB for this text).

**A mistake in an estimate, kept on record.** The first 100 MB run capped the n-gram at order 6, because a
worst-case estimate made beforehand said order 8 would need 10 GB at its peak. Measured afterwards: 5.5 GB.
The cap had cost the baseline 0.008 bits per byte on val (0.962 against 0.954;
`configs/scaling_study_100mb_order6.json` keeps that result). That is small, but a baseline handicapped by
an unchecked estimate is the Phase 2 mistake in a new form, so every 100 MB figure here uses order 8. The
better habit: fit a smaller case, measure it, and scale from the measurement. (Dev loss by order on 100 MB:
2.821, 2.799, 2.788 nats per token for orders 6, 7, 8. It is still falling, so a longer context would gain
a little more; order 8 is the main study's cap and is kept.)

**Follow-up 3: where each model wins** (`scaling_study --repetition`). Annual reports repeat one another:
accounting policies, legal wording, a company's own text from the year before. A count model is built for
exactly that. Section 7's formula again:

```
P(w | context) = max(count(context, w) − D, 0) / count(context)
               + (D × number of different tokens seen after context / count(context)) × P(w | shorter context)
```

With D = 0.9 (the value dev chose at both sizes), a context that occurred five times in training and was
always followed by the same token gives that token at least (5 − 0.9) / 5 = 0.82. That costs at most
−log2(0.82) = 0.29 bits for a token of 4.4 bytes: under 0.07 bits per byte, on text the model has in effect
stored. The nano GPT cannot store its text: it is 7.4 MB of numbers against 100 MB.

So one average over val can hide two different results. Every val chunk was put into one of three groups
by the share of its 50-byte windows that also occur somewhere in the 100 MB of training text. The
thresholds, 5% and 50%, were fixed before any model was looked at. The same 552 chunks in the same groups,
for five models (best in each row of each training size in bold):

| Windows also in the 100 MB | Chunks | Share of val | n-gram, 10 MB | GPT nano (A), 10 MB | n-gram, 100 MB | GPT nano (B), 100 MB | GPT small (C), 100 MB |
|---|---|---|---|---|---|---|---|
| under 5%: new text | 227 | 41.6% | 1.419 | **1.275** | 1.243 | **1.207** | 1.259 |
| 5% to 50%: partly repeated | 282 | 51.1% | 1.032 | **0.932** | **0.803** | 0.887 | 0.945 |
| 50% or more: mostly repeated | 43 | 7.3% | **0.609** | 0.667 | **0.361** | 0.628 | 0.688 |
| all of val | 552 | 100% | 1.162 | **1.055** | **0.954** | 1.001 | 1.057 |

GPT nano minus the n-gram trained on the same text, paired, inside each group:

| Group | Both trained on 10 MB (A) | 95% interval | Both trained on 100 MB (B) | 95% interval |
|---|---|---|---|---|
| new text | −0.143 | −0.154 to −0.133 | −0.036 | −0.051 to −0.018 |
| partly repeated | −0.100 | −0.109 to −0.092 | +0.084 | +0.064 to +0.103 |
| mostly repeated | +0.058 | +0.013 to +0.106 | +0.267 | +0.181 to +0.362 |

What these say:

1. **On text that barely repeats the training set, the GPT is ahead at both sizes**, with intervals that
   exclude zero. The count model's win on 100 MB comes from the other 58% of val.
2. **The larger the training set, the more of val has been seen before.** Measured against the 10 MB of
   training text, about 30% of val lies in partly or mostly repeated chunks; against the 100 MB, 58%. The
   validation text did not change; the training set grew until more of val was already in it. These are
   companies the models never trained on, so the repeats are wording that companies share.
3. **Ten times more text improved both models in every group**, the count model by 0.18, 0.23 and 0.25
   from the top row down, the GPT by 0.07, 0.05 and 0.04. The count model gains most where text repeats;
   the GPT gains most where it does not. (The n-gram gains even on "new" text because new means no shared
   50-byte window; its own context is 7 tokens, about 30 bytes, and shorter repeats are everywhere.)
4. **The GPT's lead on new text shrank from 0.143 to 0.036.** In eleven minutes it read the 100 MB twice,
   while the n-gram used all of it. Whether more training restores the lead is the first question for
   Phase 4; nothing here answers it.
5. **This is why val_seen moved apart for the n-gram.** On 100 MB the n-gram's val − val_seen is 0.19 and
   the GPT's stays at 0.06. Of val_seen, 23.0% lies in mostly repeated chunks (7.3% of val): a training
   company's next report repeats its earlier ones. There the n-gram scores 0.37 and the nano GPT 0.81.
6. **The small model (C) is behind in every group**, including new text (+0.016 against the n-gram,
   interval +0.001 to +0.032). After one pass it is simply undertrained.

What to take from it: on 100 MB, "bits per byte on all of val" partly measures recall of standard wording,
and a count model with 4.3 GB of tables is hard to beat at recall. What we want from a language model that
will later be fine-tuned on questions it has not seen is closer to the first row. From Phase 4 on, both are
reported: all of val as the total, and the new-text group next to it.

Copying, checked again on 100 MB: of the 50-byte windows in generated text, 2.5% (nano) and 0.8% (small)
occur in the training text, against 15.1% for real val text. No model reproduced a training chunk (0 of
32). Continuing training chunks, nano matched 8.0% of the next 32 tokens against 3.0% on val chunks, with
1.2 correct tokens on average before its first error; small matched 1.6% of the next 128 against 1.5%.
That probe is small (32 chunks a side), so the nano difference is a reason to keep watching, not a finding.

A sample from run B, the best GPT so far:

> The design of the accompanying Partnership common stock is for years of at least 24 months, expires and
> unless the closing price of an indicated unit are acquired.

Still the form of a filing, and no meaning.

Limits of the follow-ups: one seed each. One window length (50 bytes) and one pair of thresholds define
the groups. The groups are relative to a training set, so "new text" is a different set of chunks for
every training size; the table above avoids that by using the 100 MB groups for all five models.

To repeat them (26 and 24 minutes of training and scoring, then seconds):

```bash
.venv-research/bin/python -m research.llm_lab.training.scaling_study --config research/llm_lab/configs/scaling_study_100mb.json --all
.venv-research/bin/python -m research.llm_lab.training.scaling_study --config research/llm_lab/configs/scaling_study_100mb_small.json --all
.venv-research/bin/python -m research.llm_lab.training.scaling_study --config research/llm_lab/configs/scaling_study_100mb.json --repetition bpe4096:100000000
.venv-research/bin/python -m research.llm_lab.training.scaling_study --config research/llm_lab/configs/scaling_study_100mb.json --repetition bpe4096:10000000:100000000
```

The last command scores the 10 MB models on the groups defined by the 100 MB text (the third number).

### What the study decides for Phase 4

| Question | Decision | Evidence |
|---|---|---|
| Tokenizer | BPE with 4,096 entries | On 10 MB the byte models lost by 0.27 to 0.38 under the same budgets. Not tested: other vocabulary sizes |
| Corpus | Work on 100 MB. Keep the full 369.6 MB for the last, longest run. Download nothing more | B read its text 2.15 times, was still improving, and its val − train gap is 0.08: time is the limit, not text. Run A shows what running out of text looks like (0.21 after 21.5 passes). 270 MB of training text already on disk is unused |
| Model | Start from nano and train it longer before making it larger | A beat the larger model in less time (−0.039); on 100 MB the larger model was 0.056 worse in twice the time; per token read they are level |
| First run | nano, 72,000 steps on 100 MB: 6.4 passes, a little over half an hour, saved at intervals so it can resume | Nano reads 100 MB in 5.0 minutes. The laptop has no fan and went to sleep on battery during this study |
| Second run | nano with a 256-token context, for the same half hour | nano and small differ in size and in context length at once (64 against 256 tokens); this separates the two. Time is what this machine limits, so models are compared at equal time |
| Target | Beat Kneser-Ney order 8 on 100 MB: 0.954 on val, with a paired interval that excludes zero. Report the three repetition groups with it | Today: +0.047 overall; −0.036 on new text, +0.084 and +0.267 on repeated text |
| Outside reference | Score one small open pretrained model on the same val text before training anything larger | Bits per byte does not depend on the tokenizer, so the comparison is direct and costs no training. Its download size is stated first |
| Money | None | Nano-sized runs take minutes here. A rented GPU is worth proposing, with a price, only if the half-hour runs show a larger model still improving. Spent so far: $0 |
| Test split | Stays sealed (opened 0 times) | It is for the final evaluation in Phase 7 |

---

## 9. Pipeline 2: instruction fine-tuning data

**Objective: imitation.** A record is a conversation whose last message is a human-written answer.

```
system     the fixed instruction and output format
user       a report excerpt (text + table), earlier turns if any, the question
assistant  Program: subtract(206588, 181001), divide(#0, 181001)
           Answer: 0.14136
```

**Three things the raw datasets do not do.**

1. **Split by company, across datasets.** Measured: FinQA's official test set holds 100 companies and 99 of
   them also have pages in its training file. A model can score well on that "test" by knowing the company.
   We put each company on one side for FinQA and ConvFinQA together. (We had expected the two to share
   *pages* across their train and test files. Measured: 0. The leak is companies, not pages.)
2. **A pool held back for RL.** A fifth of the companies, and a quarter of TAT-QA's training tables, are
   kept out of fine-tuning and reserved as RL training tasks.
3. **Checked targets.** Every reference program is run by our executor and compared with the dataset's
   answer: 12,594 of 12,594 ConvFinQA programs reproduce, 8,279 of 8,281 FinQA, 6,904 of 6,960 TAT-QA. A
   record whose working does not give its answer keeps the answer and loses the working.

No target was written by a language model.

**Limit.** TAT-QA has no company names, so it keeps its official split; we cannot verify that it shares no
company with the other two.

---

## 10. Pipeline 4: tasks with verifiable rewards

**Objective: maximise a reward.** A record is a task plus everything a program needs to score any answer.

**The reward** (`eval/verifiable.py`):

```
total = 0.05 × format + 0.05 × executes + 0.10 × grounded + 0.10 × consistent + 0.70 × correct

format      the answer has the required lines
executes    the stated program runs
grounded    every number it uses appears in the excerpt (exact match)
consistent  the stated answer equals what the program computes
correct     the final answer equals the reference
```

The weights are chosen so that **no wrong answer can outscore a right one**: everything except `correct`
sums to 0.30, and `correct` alone is 0.70.

**The audit, on all 4,731 training tasks.** Before any training, policies that know nothing are scored:

| Policy | Mean reward |
|---|---|
| says nothing | 0.000 |
| repeats the first number in the excerpt | 0.027 |
| always "yes" | 0.028 |
| always zero | 0.266 |
| tidy program, wrong on purpose | 0.302 |
| right answer, unrelated program | 0.166 |
| right answer, no working | 0.555 |
| the reference solution | 0.999 |

The 0.30 for a tidy wrong answer is the price of rewarding good form at all, and it is the number to
watch: an RL run whose reward settles near 0.30 has learned the format and nothing else.

We found two holes while testing and closed them: a 0.1% tolerance let 999 pass for 1,000 in the grounding
check (now exact), and a program made only of constants earned 0.40 (grounding now needs a figure from the
excerpt).

**Why no RL training yet.** Without a supervised model's reward on these same tasks, an RL gain cannot be
told apart from what fine-tuning alone would give.

---

## 11. Pipeline 3: point-in-time factors for stock prediction

**Objective: predict a number from numbers.** Rows are companies on dates.

**Trailing twelve months.** Companies report a full year once and "the year so far" each quarter. A fresh
twelve-month total has to be assembled:

```
TTM = last full fiscal year + this year so far − the same part of last year

Apple, as known on 2020-08-15 (revenue, $ billions):   260.174 + 209.817 − 196.134 = 273.857
```

Each piece is the version filed before the date. Our table gives Apple, on 2020-08-31: revenue growth
5.72%, gross margin 38.2%, operating margin 24.5%, each stamped with the day it became knowable
(2020-07-31).

**Three rules.** The universe is the index of that day. Figures are the newest version filed before the
day. A factor that cannot be computed exactly is absent, never filled in.

**What exists.** 388,488 values, 131 month-end dates from 2016-01 to 2026-11. Rows dated before their own
inputs were public: 0. The three market-wide factors (yield-curve slope, inflation over twelve months,
three-month change in unemployment) are stored once per date and cover 99 to 100% of dates.

| Factor | Coverage of company-dates | Median |
|---|---|---|
| leverage (1 − equity / assets) | 99.1% | 0.66 |
| days since earnings release | 99.2% | 41 |
| accruals | 97.0% | −0.034 |
| revenue growth, year over year | 92.2% | 6.1% |
| return on equity | 91.9% | 15.2% |
| operating margin | 72.4% | 16.5% |
| gross margin | 53.9% | 43.9% |

**A lesson from building it.** The first build had accruals at 56% coverage in 2016 (77% overall). The
cause was not missing data but tags: in those years many companies reported operating cash flow, or net
income, under a second XBRL tag. Adding three such tags (each a *total*, never a part) raised accruals to
94% in 2016 and 97% overall. Gross and operating margin stay lower for a real reason: banks, insurers and
utilities do not report those lines.

**The label, and why it is not built.**

```
y[t, i] = (close[t+h, i] / close[t, i] − 1) − (benchmark[t+h] / benchmark[t] − 1)       h = 1, 5, 20 days
```

No licensed price source is connected, so no label exists. The label code, the validation and the metrics
are written and tested on simulated prices only. That is stated in the dataset's receipt.

**Validation that respects time.** With a 20-day label, the label of day t uses prices up to t+20. A
training day just before the test block shares most of its label with the first test days. *Purging*
removes those days:

```
days:    0 .............. 99 | 100 ..... 119 | 120 ........ 180
         <──── train ───────> <── purged ───> <──── test ───>        h = 20
```

**The metric that matters: rank IC.** For each day, the rank correlation (Spearman) between forecasts and
outcomes across stocks, then the mean over days.

```
one day, five stocks      A       B       C       D       E
forecast                +2.0%   −1.0%    0.0%   +3.0%   −2.0%        ranks 4 2 3 5 1
what happened           +1.0%   −3.0%   +2.0%   +1.5%   −0.5%        ranks 3 1 5 4 2
rank differences d                                                     1 1 −2 1 −1      sum of d² = 8

rank IC = 1 − 6 × 8 / (5 × (5² − 1)) = 1 − 48/120 = 0.60
```

Ranks ignore *how big* a forecast is and ask only whether the ordering was right, which is what choosing
stocks needs. Directional accuracy on the same day is 4 of 4 (stock C's forecast of zero takes no side).

Then over many days: `t = mean IC / (standard deviation of daily IC / sqrt(days))`. We planted a weak
signal in simulated data (outcome = 0.03 × signal + noise, 400 stocks, 250 days) and measured mean IC 0.030
with t = 9.1; a forecast with no information measured 0.001 with t = 0.3. An IC of 0.03 looks like nothing
on any single day and is unmistakable over a year. In this field 0.02–0.05 sustained for years is strong.
(With overlapping labels, such as 20-day returns sampled daily, neighbouring days are not independent and
the t-value must be discounted.)

**The trap the StockGenie paper fell into.** On simulated prices with no pattern at all, "tomorrow's price
= today's price" scores 99.0% on price-level accuracy and takes no side on direction. See the paper
analysis for the table.

**Experiment.** `python -m pytest research/llm_lab/tests/test_quant.py -k accurate_and_know_nothing`.

---

## 12. The knowledge graph

**What it is.** Nodes are things; edges are statements about two things.

```
security:FB ──ISSUED_BY──► company:1326801 ──MEMBER_OF──► index:sp500
                                  └──AFFECTED_BY──► event:impairment
```

DuckDB stores and filters the edges; NetworkX walks them.

**Three rules.** No edge without evidence. Two kinds of time on every edge (when it held, when it was
knowable). Every edge says how far it was checked.

| Relation | Edges | Evidence |
|---|---|---|
| AFFECTED_BY | 121,591 | the company's own 8-K |
| MEMBER_OF | 699 | index membership snapshots |
| ISSUED_BY | 699 | the ticker link and what supports it |
| OPERATES_IN | 1,646 | SEC industry code; S&P sector and sub-industry |
| PART_OF | 126 | the index list pairs sub-industry with sector |
| SUPPLIES_TO, CUSTOMER_OF, COMPETES_WITH, EXPOSED_TO | **0** | need quoted sentences from filings; not built |

**An honest weakness.** Industry and sector labels come from today's lists. A graph "as of 2019" hides
them unless the caller passes `assume_static=True`, and then each such edge is marked `assumed`.

**How it differs from a model.** Nothing is learned. Graph neural networks are deferred until there are
validated relationship edges to learn from.

**Experiment.**
`.venv-research/bin/python -m research.llm_lab.graph.kg --about security:FB --as-of 2019-06-28`
prints: *FB ISSUED_BY Meta Platforms, Inc. from 2013-12-23 until 2022-06-09. Evidence: document_prefix:
27 report files named 'fb-...' in the interval; 31 periodic reports in the interval (unverified)*.
The separate guide goes further: [the financial knowledge graph](guides/financial_knowledge_graph.md).

---

## 13. Incremental ingestion

**Why.** A dataset built once is stale the next morning; a dataset updated carelessly is worse.

**Four steps; the tables change only in the last.**

1. **Collect.** One small SEC index per business day says who filed. Fresh files are fetched for those
   companies only and laid over the nightly archive.
2. **Stage.** The reference tables are rebuilt in a separate folder.
3. **Verify.** History must not shrink; no recorded filing may disappear; no checked company link may
   change; nothing may be dated in the future.
4. **Promote.** Swap folders; keep the old one for one step back.

**The pilot (2026-12-17 UTC).** Three daily indices read; 71 universe companies had filed; 5 fetched (the
pilot's cap); 8 of 8 checks passed; promoted with +5 filings, +4 events, +33 macro points. Because the pilot
was capped, the cursor deliberately did not move.

**A failure it caught (2026-12-18 UTC).** A refresh of the Federal Reserve's yield file came back with
status 200 and an empty body. Two things happened. The good: the staged build failed on the empty file,
so nothing was promoted and the live tables were never touched. The bad: the raw store had already put the
empty file in place of the good copy. The store now treats an empty body as a failed download: it retries,
then refuses, and the stored copy stays (`test_an_empty_answer_is_retried_and_never_replaces_a_stored_file`).
The second attempt returned the full file and the rebuild was promoted with 8 of 8 checks passed and 5,618
more macro points (history now starts in 2014, so year-over-year inflation exists on the first date).
The lesson is the design rule itself: a status code says the server answered, not that the answer is data.

**What ingestion never does.** It never trains a model and never rebuilds a training set. A test checks
that the module does not even import the training code.

---

## 14. What is missing, unavailable or biased

| Gap | Effect | Way out |
|---|---|---|
| No daily prices | No labels, six factor families empty, no regimes, no simulator | A licensed source: a free account or a purchase (roadmap, section 9) |
| 54 tickers unlinked, mostly early leavers | Survivorship bias in 2016–2017 | SEC Financial Statement Data Sets (about 0.6 GB) |
| No news, no analyst estimates | No sentiment or revision factors | 8-K press releases from the SEC as the first text |
| Industry labels are today's | Hidden from past dates by default | A dated classification source |
| The hour at which daily Treasury yields are posted was not confirmed | A yield is stamped usable from the second weekday after its day, which is safe under either reading; US holidays are not modelled | Confirm the posting hour; add a holiday calendar with prices |
| BLS figures are today's version | Small revisions leak into past dates | Vintage data is not licensed for training |
| Filing text covers 2016–2020 only | Pretraining text ends in 2020 | Fetch and clean filings from the SEC directly |
| Supplier, customer, competitor edges | Empty | An extraction step that quotes its evidence |
| Month-end dates | Not a trading calendar | Comes with prices |

---

## 15. Questions to test your understanding

1. Revenue for the quarter ending 31 March is filed on 5 May. On which of these days may a model use it:
   31 March, 4 May, 5 May, 6 May? Why is the answer for 5 May not obvious?
2. Why does a hash of the company number make a better split than a random shuffle of companies?
3. Two models report losses of 1.06 and 4.97. What must you know before saying which is better?
4. Why is the first 100 KB of our shuffled stream a fair sample of the whole, and why does it matter that it
   is contained in the first 1 MB?
5. A tidy but wrong answer earns 0.30 reward. An RL run plateaus at 0.31. What has the model learned?
6. With a 5-day label, how many training days before a test block must be purged, and why?
7. Why is an n-gram model strong on 100 KB, and why did the GPT pass it at 10 MB only with BPE tokens?
8. What would go wrong if the graph's sector labels were used as features in a 2018 backtest?
9. On 100 MB the n-gram beats the GPT on val by 0.047, yet the GPT beats the n-gram on 42% of val. How can
   both be true, and which of the two numbers matters more for a model we want to fine-tune later?
10. Run A has a val − train gap of 0.21 and run B of 0.08, with the same model and the same number of
    steps. What does each gap tell you to change next: the text, the steps or the model?
