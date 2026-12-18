# Learning guide: the financial knowledge graph

Code: `graph/kg.py`. Tests: `tests/test_graph.py`. Tables: `kg_entities` and `kg_edges` in
`data/contracts.py`. Every number below was printed by the code on the graph as built on 2026-12-18 (UTC).

This is the first of the per-component guides. The others (ARIMA, LSTM, market regimes, portfolio risk,
reinforcement learning) will be written when those components exist.

---

## 1. Why a graph at all

A table answers a question about one thing: *what was Apple's revenue?* A graph answers a question about
connections: *what is Apple connected to, and through what?*

Three uses we have in mind, in the order we will need them:

1. **Retrieval for a language model.** Before answering "who are Apple's peers?", fetch the edges and hand
   them to the model as sentences, each with its evidence. The model then quotes instead of recalling.
2. **Features for the ranking model.** "Did a company in my sub-industry report an impairment this month?"
   is a number per company and date, computed by walking two edges.
3. **Later, learning on the graph itself.** Only when there are enough checked relationship edges.

---

## 2. The maths

A knowledge graph is a set of nodes V and a set of labelled, directed edges

```
E ⊆ V × R × V            an edge is (source, relation, destination)
R = {MEMBER_OF, ISSUED_BY, OPERATES_IN, PART_OF, AFFECTED_BY, ...}
```

Ours is a *multigraph*: two nodes may be joined by several edges (Apple has 49 separate AFFECTED_BY edges
to the node "earnings release", one per release day). Each edge also carries attributes:

```
valid_from, valid_to     when the statement was true
known_at                 when the world could know it
evidence                 the document or data row that states it
validation               validated | unverified | conflict | rejected
```

**The graph on a day.** There is not one graph but one per day. `load(as_of=D)` keeps edge e when

```
date(known_at) <= D                                  it was public by the END of day D
(valid_from is empty or valid_from <= D)             it had started
(valid_to is empty or valid_to > D)                  it had not ended
validation is "validated" or "unverified"            conflicts and rejections are left out
```

Note the first line says *end* of day D. The factor tables use "strictly before D". For a forecast made
before the market opens on D, ask the graph for D − 1.

**Degree.** The number of edges at a node. In-degree counts arriving edges, out-degree leaving ones.

**Path.** A chain of edges joining two nodes. The shortest one is found by breadth-first search: visit all
nodes one step away, then all nodes two steps away, and so on. Each node and edge is looked at once at most,
so the cost is O(|V| + |E|).

**A worked example with six real nodes.**

```
security:AAPL ──ISSUED_BY──► Apple ──OPERATES_IN──► sector:Information Technology ◄──OPERATES_IN── Microsoft
                               │                                                                       │
                               └──────────MEMBER_OF──────────► index:sp500 ◄────────MEMBER_OF──────────┘
                                                                    ▲
                                                 Exxon ──MEMBER_OF──┘
```

Adjacency, ignoring direction (1 = joined):

|  | AAPL | Apple | Microsoft | Exxon | IT sector | S&P 500 |
|---|---|---|---|---|---|---|
| AAPL | 0 | 1 | 0 | 0 | 0 | 0 |
| Apple | 1 | 0 | 0 | 0 | 1 | 1 |
| Microsoft | 0 | 0 | 0 | 0 | 1 | 1 |
| Exxon | 0 | 0 | 0 | 0 | 0 | 1 |
| IT sector | 0 | 1 | 1 | 0 | 0 | 0 |
| S&P 500 | 0 | 1 | 1 | 1 | 0 | 0 |

Degrees are the row sums: Apple 3, Microsoft 2, Exxon 1, S&P 500 3. Breadth-first search from Apple:

```
distance 0   Apple
distance 1   AAPL, IT sector, S&P 500
distance 2   Microsoft (through the sector or the index), Exxon (through the index only)
```

So Apple and Exxon are two steps apart, and the only thing joining them is index membership. Apple and
Microsoft are also two steps apart, joined twice. *How many* different short paths join two companies is
itself a measure of how related they are.

---

## 3. What goes in and what comes out

**Stored** (Parquet files, read by DuckDB):

| Table | One row is | Rows |
|---|---|---|
| `kg_entities` | a node: `entity_id` (`company:320193`), `type`, `name`, `source` | 1,793 |
| `kg_edges` | an edge: `src`, `relation`, `dst`, `valid_from`, `valid_to`, `known_at`, `evidence`, `validation`, `source` | 124,761 |

Nodes by type: 745 securities, 664 companies, 342 industries, 15 economic indicators, 15 kinds of event,
11 sectors, 1 index. There are no product nodes: nothing in our sources names products.

**In memory** (NetworkX): `load()` returns a `MultiDiGraph`. Loading all 124,761 edges takes 0.6 seconds.

| Function | Give it | Get back |
|---|---|---|
| `load(as_of, relations, checked, assume_static)` | filters | the graph of that day |
| `neighbours(g, entity, relation, direction)` | a node | a list of edges, each a dict with the other end, dates and evidence |
| `peers(g, company)` | a company | `{label node: [other companies]}`, narrowest label first |
| `path(g, a, b, max_hops)` | two nodes | the shortest chain of edges with the evidence for every hop, or `None` |
| `describe(g, entity)` | a node | sentences ending in their evidence, ready to hand to a language model |

**Why two tools.** DuckDB filters 124,761 rows by date and relation without loading them. NetworkX walks
what is left. Filtering in Python after loading everything would work today and stop working at ten
million edges.

---

## 4. How the parameters are learned

They are not. **This component has no parameters.** Every edge is copied from a source row by a rule, and
the rule is in `kg.edges()`:

| Relation | Rule | Edges | Checked |
|---|---|---|---|
| AFFECTED_BY | one edge per company, kind of 8-K event and day; evidence is the filing's accession number | 121,591 | all validated |
| MEMBER_OF | one edge per company and index-membership interval | 699 | 576 validated |
| ISSUED_BY | one edge per ticker interval; evidence is whatever made the link | 699 | 576 validated |
| OPERATES_IN | the SEC's industry code, and the index list's sector and sub-industry | 1,646 | 0 (each has one source) |
| PART_OF | a sub-industry belongs to a sector when the index list pairs them | 126 | 96 (pairs seen for more than one company) |
| SUPPLIES_TO, CUSTOMER_OF, COMPETES_WITH, EXPOSED_TO | none: they need quoted sentences from filings | 0 | |

"Validated" has a narrow meaning: two independent pieces of evidence agree. An unverified edge is not
wrong, it is single-sourced.

**What learning on a graph would look like (not built).** A graph neural network gives every node a vector
and repeatedly replaces it with a mix of its neighbours' vectors:

```
h_v(next) = activation( W_self · h_v  +  W_nbr · mean of h_u over the neighbours u of v )
```

`W_self` and `W_nbr` are the learned parameters, trained by gradient descent exactly like our GPT's
weights, on a task such as "predict the edge I hid" or "predict next month's relative return". After k
rounds a node's vector depends on everything within k steps.

**Why we deferred it.** Today's edges are index membership, sector labels and event kinds. A network
trained on those can learn nothing a tree model does not already get from a "sector" column. The edges
that would carry new information (who supplies whom) number zero. Build the data first.

---

## 5. Real behaviour, with numbers

**A ticker is not a company.** Ask who "FB" was on 28 June 2019:

```
.venv-research/bin/python -m research.llm_lab.graph.kg --about security:FB --as-of 2019-06-28

FB ISSUED_BY Meta Platforms, Inc. from 2013-12-23 until 2022-06-09. Evidence: document_prefix: 27 report
files named 'fb-...' in the interval; 31 periodic reports in the interval (unverified)
```

**Time changes the graph.**

| Graph | Edges |
|---|---|
| Today, everything | 124,761 |
| As of 2019-06-28 | 47,485 (events 46,501 · membership 492 · ticker links 492 · **no industry labels**) |
| As of 2019-06-28, `assume_static=True` | 49,257 (the 1,772 label edges come back, each marked `assumed`) |

The industry labels vanish from the past because we only have today's lists. Nobody recorded here what
Apple's sub-industry was called in 2019. Passing `assume_static=True` is how a caller says "I accept that
labels did not change", and the output says so on every such line:

```
Apple Inc. OPERATES_IN Information Technology [assumed unchanged]. Evidence: S&P 500 list: GICS sector
Information Technology (unverified)
```

**Peers.** Apple shares its SEC industry code with 2 companies, its sub-industry with 8 and its sector
with 72. Narrow labels give few, close peers; wide labels give many, loose ones.

**Hubs ruin shortest paths.** Ask for the path from Apple to Microsoft on the full graph and you get:

```
Apple ──AFFECTED_BY──► event:other_event ◄──AFFECTED_BY── Microsoft
```

True and useless: both once filed an 8-K under "other events". The node "earnings release" has 30,348
arriving edges; almost every company is two steps from every other through it. Restrict the relations and
the answer becomes meaningful:

```python
s = kg.load(relations=("OPERATES_IN", "PART_OF", "MEMBER_OF"))      # 2,471 edges
kg.path(s, "company:320193", "company:789019")    # Apple → sector:Information Technology ← Microsoft
kg.path(s, "company:320193", "company:34088")     # Apple → index:sp500 ← Exxon
```

---

## 6. Experiments to run

```bash
.venv-research/bin/python -m research.llm_lab.graph.kg --report                  # sizes, by relation
.venv-research/bin/python -m research.llm_lab.graph.kg --about company:320193 --as-of 2020-06-30
.venv-research/bin/python -m research.llm_lab.graph.kg --about company:320193 --as-of 2020-06-30 --assume-static
.venv-research/bin/python -m pytest research/llm_lab/tests/test_graph.py
```

Then, in `.venv-research/bin/python`:

```python
from datetime import date
from research.llm_lab.graph import kg

g = kg.load()
apple = "company:320193"
print({label: len(others) for label, others in kg.peers(g, apple).items()})

# 1. How many edges did the graph have at the end of each year?
for year in range(2016, 2027):
    print(year, kg.load(as_of=date(year, 12, 31)).number_of_edges())

# 2. Which nodes are hubs?
print(sorted(((g.in_degree(n), n) for n in g.nodes), reverse=True)[:5])

# 3. Apple's own events, counted by kind
from collections import Counter
print(Counter(e["node"] for e in kg.neighbours(g, apple, "AFFECTED_BY")).most_common(5))
```

Things to try: predict the answer to (1) before running it and explain the shape. Find two companies whose
only connection is the index. Load with `checked=("validated",)` and see which relations shrink.

---

## 7. How this differs from our GPT

| | Our GPT | The knowledge graph |
|---|---|---|
| Where knowledge lives | spread across 0.9–7 million weights | one row per fact |
| How it got there | gradient descent on text | a rule copied it from a source |
| Can it say where a fact came from? | no | yes, every edge has evidence |
| Can it answer "as of 2019"? | no, it mixes all the text it read | yes, by filtering on dates |
| Can it be wrong? | yes, fluently | only where a source or a rule is wrong, and the row shows which |
| Can it generalise? | yes, that is its purpose | no, it knows only what is written in it |

They are complements. The plan is retrieval: `describe()` turns edges into sentences with evidence, the
language model writes the answer from those sentences, and the reward function of pipeline 4 can check
that every figure in the answer was in what it was given.

---

## 8. Limitations, stated plainly

1. **The relationships that matter most are empty.** No supplier, customer or competitor edge exists. They
   need an extraction step that quotes the sentence it relied on. Not built.
2. **Industry labels are today's.** Hidden from past dates unless the caller assumes they did not change.
3. **Events link to kinds, not to shared events.** Two companies hit by the same strike are not joined;
   each is joined to "other event". There is no node for the strike itself.
4. **Hubs.** Shortest paths on the full graph are meaningless (section 5).
5. **54 tickers could not be linked to a company**, mostly early leavers of the index. 52 security nodes
   therefore have no edge at all (the other two, DOW and SNDK, are linked in a later interval only).
6. **15 economic-indicator nodes have no edge.** EXPOSED_TO would need measured sensitivities, which need
   prices.
7. **An 8-K's item number is the company's own label.** "Other events" holds whatever the company chose to
   put there.
8. **Scale.** NetworkX holds the graph in Python dictionaries: fine at 10^5 edges, slow at 10^7.

---

## 9. Common mistakes

- Treating a ticker as the company. Tickers are reused and renamed; the company number is permanent.
- Using today's sector for a 2017 backtest without saying so.
- Reading "unverified" as "doubtful". It means one source.
- Adding an edge because it is obviously true. If no document states it, it does not go in.
- Counting paths through hub nodes as evidence of a relationship.
- Using `as_of=D` for a forecast made on the morning of D. It includes what was published during D.

---

## 10. Questions to test your understanding

1. Why is this a *multi*graph? Give an example from our data where two nodes need more than one edge.
2. An edge has `valid_from = 2013-12-23`, `valid_to = 2022-06-09`, `known_at = 2013-12-23`. Is it in the
   graph as of 2022-06-09? As of 2022-06-08?
3. Why do the industry labels disappear from the graph as of 2019, and what exactly do you assert by
   passing `assume_static=True`?
4. Breadth-first search finds a shortest path in O(|V| + |E|). Why is the shortest path between two
   companies on our full graph almost never informative?
5. What are the learned parameters of a graph neural network, and what would ours learn from today's edges?
6. A language model says "Apple's main competitor is Samsung". Which of our rules stops that sentence from
   becoming an edge, and what would have to exist for it to become one?
7. Why does the graph use DuckDB for filtering and NetworkX for walking, instead of one tool for both?

<details>
<summary>Short answers</summary>

1. Several statements can hold between the same two things: Apple has 49 AFFECTED_BY edges to "earnings
   release", one per day, and three OPERATES_IN edges to three different labels.
2. Not on 2022-06-09 (`valid_to > D` fails: the interval's end is exclusive). Yes on 2022-06-08.
3. Their `known_at` is the day we took the snapshot (2026). The assumption is that the label today is the
   label then.
4. Hub nodes (event kinds, the index) put nearly every pair two steps apart.
5. The weight matrices that mix a node's vector with its neighbours'. From today's edges: sector and index
   membership, which a column in a table already gives.
6. Rule 1, no edge without evidence. A quoted sentence from a filing, with its date, stored in `evidence`.
7. Filtering is a scan over a table on disk, which a database does without loading it; walking needs the
   neighbours of a node instantly, which an in-memory adjacency structure gives.

</details>
