"""
A small financial knowledge graph.

    .venv-research/bin/python -m research.llm_lab.graph.kg             # build from the reference tables
    .venv-research/bin/python -m research.llm_lab.graph.kg --report
    .venv-research/bin/python -m research.llm_lab.graph.kg --about company:320193 --as-of 2020-06-30

WHAT A KNOWLEDGE GRAPH IS

Nodes are things (a company, a sector, an index, a kind of event) and edges
are statements about two things:

    company:320193 --MEMBER_OF--> index:sp500
    company:320193 --OPERATES_IN--> sector:Information Technology
    security:FB    --ISSUED_BY--> company:1326801

A table answers "what is Apple's revenue?". A graph answers "what is Apple
connected to, and through what?": which companies share its industry, which
of them reported an impairment last quarter. Those answers come from walking
edges, which is what NetworkX does. DuckDB keeps the edges on disk and filters
them (by date, by relationship, by how well each is checked) before anything
is loaded into memory.

THREE RULES, enforced by the kg_edges contract (data/contracts.py)

  1. No edge without evidence. Every edge names the document or data row that
     states it. Supplier, customer and competitor edges are DEFINED but not
     built: they need sentences from filings, quoted, and that extraction step
     does not exist yet. An empty relation is better than a guessed one.
  2. Every edge has two kinds of time. valid_from/valid_to say when the
     relationship held; known_at says when the world could know it.
     load(as_of=D) returns the graph as it could have been drawn on day D.
  3. Every edge says how far it was checked (validated / unverified).

One honest weakness: industry and sector labels come from TODAY's lists (the
S&P 500 list and the SEC's company record). Nobody recorded here what Apple's
sub-industry was called in 2017. Such edges carry known_at = the snapshot
date, so a past as_of does not see them, unless the caller passes
assume_static=True and thereby states the assumption "labels did not change".
Edges admitted that way are marked assumed=True.

Nothing here is learned. Graph neural networks are deferred until there are
validated relationship edges worth learning from.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator

import networkx as nx

from research.llm_lab.data import contracts, tables

LAB = Path(__file__).resolve().parents[1]
VERSION = "v1"
OUT = LAB / "artifacts" / "datasets" / "graph" / VERSION
SNAPSHOT_RELATIONS = ("OPERATES_IN", "PART_OF")              # read from today's lists: see the module text
INDEX = "index:sp500"


def node(kind: str, key) -> str:
    return f"{kind}:{key}"


def _stamp(day) -> str:
    return f"{day} 00:00:00"


def edges(con) -> Iterator[dict]:
    """Every edge the reference tables support, in the kg_edges contract's shape."""
    q = lambda sql: tables.query(con, sql)
    edge = lambda src, relation, dst, start, end, known, evidence, validation, source: {
        "src": src, "relation": relation, "dst": dst, "valid_from": start, "valid_to": end, "known_at": known,
        "evidence": evidence, "validation": validation, "confidence": None, "source": source}

    # MEMBER_OF: one edge per company and membership interval (two share classes of one company make one edge)
    for r in q("""SELECT m.cik, m.start, string_agg(DISTINCT m.ticker, ', ' ORDER BY m.ticker) AS tickers,
                         CASE WHEN count(*) = count(m."end") THEN max(m."end") END AS finish,
                         bool_and(coalesce(l.validation, '') = 'validated') AS checked, min(m.source) AS source
                  FROM index_membership m LEFT JOIN ticker_links l ON l.ticker = m.ticker AND l.valid_from = m.start
                  WHERE m.index_id = 'sp500' AND m.cik IS NOT NULL GROUP BY m.cik, m.start"""):
        yield edge(node("company", r["cik"]), "MEMBER_OF", INDEX, r["start"], r["finish"], _stamp(r["start"]),
                   f"index_membership: {r['tickers']} in the S&P 500 from {r['start']}", "validated" if r["checked"] else "unverified", r["source"])

    # ISSUED_BY: which company a ticker meant during an interval, with the evidence the link was made on
    for r in q("SELECT * FROM ticker_links WHERE cik IS NOT NULL"):
        yield edge(node("security", r["ticker"]), "ISSUED_BY", node("company", r["cik"]), r["valid_from"], r["valid_to"],
                   _stamp(r["valid_from"]), f"{r['method']}: {r['evidence']}", r["validation"], r["source"])

    # OPERATES_IN and PART_OF: labels from today's lists (snapshot: no valid_from, known_at = the snapshot date)
    for r in q("SELECT cik, sic, sic_description, gics_sector, gics_sub_industry, as_of FROM security_master"):
        company, known = node("company", r["cik"]), _stamp(r["as_of"])
        if r["sic"] is not None:
            yield edge(company, "OPERATES_IN", node("industry", f"sic:{r['sic']}"), None, None, known,
                       f"SEC company record: SIC {r['sic']} ({r['sic_description'] or 'no description'})", "unverified", "sec_edgar")
        if r["gics_sector"]:
            yield edge(company, "OPERATES_IN", node("sector", r["gics_sector"]), None, None, known,
                       f"S&P 500 list: GICS sector {r['gics_sector']}", "unverified", "sp500_current")
        if r["gics_sub_industry"]:
            yield edge(company, "OPERATES_IN", node("industry", r["gics_sub_industry"]), None, None, known,
                       f"S&P 500 list: GICS sub-industry {r['gics_sub_industry']}", "unverified", "sp500_current")
    pairs = q("""SELECT gics_sub_industry AS industry, gics_sector AS sector, count(*) AS n, max(as_of) AS as_of,
                        count(*) OVER (PARTITION BY gics_sub_industry) AS sectors
                 FROM security_master WHERE gics_sub_industry <> '' AND gics_sector <> '' GROUP BY 1, 2""")
    for r in pairs:
        state = "conflict" if r["sectors"] > 1 else "validated" if r["n"] > 1 else "unverified"
        yield edge(node("industry", r["industry"]), "PART_OF", node("sector", r["sector"]), None, None, _stamp(r["as_of"]),
                   f"S&P 500 list: {r['n']} companies carry this pair", state, "sp500_current")

    # AFFECTED_BY: the company's own 8-K says so. One edge per company, kind of event and day.
    for r in q("""SELECT cik, event_type, coalesce(occurred_on, CAST(known_at AS DATE)) AS day, min(known_at) AS known,
                         arg_min(evidence, known_at) AS first, count(*) AS n,
                         CASE WHEN bool_and(validation = 'validated') THEN 'validated' ELSE 'unverified' END AS state, min(source) AS source
                  FROM events GROUP BY 1, 2, 3"""):
        more = f" (+{r['n'] - 1} more that day)" if r["n"] > 1 else ""
        yield edge(node("company", r["cik"]), "AFFECTED_BY", node("event", r["event_type"]), r["day"], None,
                   r["known"].strftime("%Y-%m-%d %H:%M:%S"), f"8-K {r['first']}{more}", r["state"], r["source"])


def entities(con) -> Iterator[dict]:
    """Every node: the things the reference tables name, whether or not an edge touches them yet."""
    q = lambda sql: tables.query(con, sql)
    row = lambda kind, key, name, source: {"entity_id": node(kind, key), "type": kind, "name": name, "source": source}
    yield row("index", "sp500", "S&P 500", "sp500_membership")
    master = q("SELECT * FROM security_master")
    for r in master:
        yield row("company", r["cik"], r["name"], "sec_edgar")
    for sic, text in sorted({(r["sic"], r["sic_description"]) for r in master if r["sic"] is not None}, key=lambda x: x[0]):
        yield row("industry", f"sic:{sic}", text or f"SIC {sic}", "sec_edgar")
    for name in sorted({r["gics_sub_industry"] for r in master if r["gics_sub_industry"]}):
        yield row("industry", name, name, "sp500_current")
    for name in sorted({r["gics_sector"] for r in master if r["gics_sector"]}):
        yield row("sector", name, name, "sp500_current")
    for r in q("SELECT ticker, min(source) AS source FROM ticker_links GROUP BY 1 ORDER BY 1"):
        yield row("security", r["ticker"], r["ticker"], r["source"])
    for kind in sorted(set(contracts.EIGHT_K_EVENTS.values())):
        yield row("event", kind, kind.replace("_", " "), "sec_edgar")
    for r in q("SELECT series, min(source) AS source FROM macro_series GROUP BY 1 ORDER BY 1"):
        yield row("economic_indicator", r["series"], r["series"], r["source"])


def build(reference: str | Path = tables.REFERENCE, out: str | Path = OUT) -> dict:
    started = time.time()
    out = Path(out)
    con = tables.connect(reference)
    written = [tables.write("kg_entities", entities(con), out), tables.write("kg_edges", edges(con), out)]
    con.close()
    con = tables.connect(out)
    q = lambda sql: tables.query(con, sql)
    receipt = {
        "dataset": "graph", "version": VERSION, "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seconds": round(time.time() - started, 1), "tables": {w["table"]: {"rows": w["rows"], "bytes": w["bytes"]} for w in written},
        "entities_by_type": {r["type"]: r["n"] for r in q("SELECT type, count(*) AS n FROM kg_entities GROUP BY 1 ORDER BY 1")},
        "edges_by_relation": {r["relation"]: {"edges": r["n"], "validated": r["ok"], "first": str(r["lo"]), "last": str(r["hi"])}
                              for r in q("""SELECT relation, count(*) AS n, count(*) FILTER (WHERE validation = 'validated') AS ok,
                                            min(coalesce(valid_from, CAST(known_at AS DATE))) AS lo,
                                            max(coalesce(valid_from, CAST(known_at AS DATE))) AS hi FROM kg_edges GROUP BY 1 ORDER BY 1""")},
        "edges_with_unknown_endpoint": tables.scalar(con, """SELECT count(*) FROM kg_edges e WHERE e.src NOT IN (SELECT entity_id FROM kg_entities)
                                                             OR e.dst NOT IN (SELECT entity_id FROM kg_entities)"""),
        "edges_without_evidence": tables.scalar(con, "SELECT count(*) FROM kg_edges WHERE evidence IS NULL OR evidence = ''"),
        "entities_without_any_edge": {r["type"]: r["n"] for r in q("""SELECT type, count(*) AS n FROM kg_entities WHERE entity_id NOT IN
            (SELECT src FROM kg_edges UNION SELECT dst FROM kg_edges) GROUP BY 1 ORDER BY 1""")},
        "relations_defined_but_not_built": {name: spec["evidence"] for name, spec in contracts.RELATIONS.items() if not spec["collected"]},
        "entity_types_with_no_rows": [],
        "limits": ["industry and sector labels are today's (snapshot): hidden from past dates unless assume_static=True",
                   "GICS labels exist only for current index members",
                   "an 8-K item says THAT something of a kind happened, not what or how large"],
    }
    receipt["entity_types_with_no_rows"] = [t for t in contracts.ENTITY_TYPES if t not in receipt["entities_by_type"]]
    con.close()
    (out / "RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8")
    return json.loads((out / "RECEIPT.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ reading
def load(directory: str | Path = OUT, as_of: date | None = None, relations: tuple[str, ...] | None = None,
         checked: tuple[str, ...] = ("validated", "unverified"), assume_static: bool = False) -> nx.MultiDiGraph:
    """
    The graph as a NetworkX MultiDiGraph (several edges may join the same two nodes).
    as_of=D keeps the edges that held on D and were public by the end of D. Edges marked "conflict" or
    "rejected" are left out unless `checked` asks for them.
    """
    con = tables.connect(directory)
    where = [f"validation IN ({', '.join(repr(v) for v in checked)})"]
    if relations:
        where.append(f"relation IN ({', '.join(repr(r) for r in relations)})")
    assumed = "false"
    if as_of is not None:
        snapshot = f"(valid_from IS NULL AND relation IN ({', '.join(repr(r) for r in SNAPSHOT_RELATIONS)}))"
        public = f"CAST(known_at AS DATE) <= DATE '{as_of}'"
        where.append(f"({public} OR {snapshot})" if assume_static else public)
        where.append(f"(valid_from IS NULL OR valid_from <= DATE '{as_of}') AND (valid_to IS NULL OR valid_to > DATE '{as_of}')")
        assumed = f"(NOT {public})"
    g = nx.MultiDiGraph(as_of=as_of, assume_static=assume_static)
    for r in tables.query(con, "SELECT entity_id, type, name FROM kg_entities"):
        g.add_node(r["entity_id"], type=r["type"], name=r["name"])
    for r in tables.query(con, f"SELECT *, {assumed} AS assumed FROM kg_edges WHERE {' AND '.join(where)}"):
        g.add_edge(r["src"], r["dst"], relation=r["relation"], valid_from=r["valid_from"], valid_to=r["valid_to"],
                   known_at=r["known_at"], evidence=r["evidence"], validation=r["validation"], source=r["source"], assumed=r["assumed"])
    con.close()
    return g


def neighbours(g: nx.MultiDiGraph, entity: str, relation: str | None = None, direction: str = "out") -> list[dict]:
    """The edges leaving ("out") or entering ("in") a node, each with the other end, its name and the evidence."""
    if entity not in g:
        raise KeyError(f"{entity} is not in the graph")
    found = []
    if direction in ("out", "both"):
        found += [(dst, data, "out") for _, dst, data in g.out_edges(entity, data=True)]
    if direction in ("in", "both"):
        found += [(src, data, "in") for src, _, data in g.in_edges(entity, data=True)]
    rows = [{"node": other, "name": g.nodes[other].get("name"), "direction": way, **data}
            for other, data, way in found if relation is None or data["relation"] == relation]
    return sorted(rows, key=lambda r: (r["relation"], str(r["valid_from"] or ""), r["node"]))


def peers(g: nx.MultiDiGraph, company: str, relation: str = "OPERATES_IN") -> dict[str, list[str]]:
    """Companies that share a label with this one: {label node: [other companies]}, the narrowest label first."""
    groups = {}
    for edge in neighbours(g, company, relation):
        others = sorted({src for src, _, data in g.in_edges(edge["node"], data=True) if data["relation"] == relation and src != company})
        groups[edge["node"]] = others
    return dict(sorted(groups.items(), key=lambda kv: (len(kv[1]), kv[0])))


def path(g: nx.MultiDiGraph, a: str, b: str, max_hops: int = 4) -> list[dict] | None:
    """The shortest chain of edges joining two nodes (direction ignored), with the evidence for every hop; None if there is none."""
    try:
        nodes = nx.shortest_path(g.to_undirected(as_view=True), a, b)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return None
    if len(nodes) - 1 > max_hops:
        return None
    hops = []
    for u, v in zip(nodes, nodes[1:]):
        forward = g.get_edge_data(u, v)
        data = next(iter((forward or g.get_edge_data(v, u)).values()))
        hops.append({"from": u if forward else v, "relation": data["relation"], "to": v if forward else u,
                     "evidence": data["evidence"], "assumed": data["assumed"]})
    return hops


def describe(g: nx.MultiDiGraph, entity: str, limit: int = 20) -> list[str]:
    """Sentences about a node, each ending with its evidence: the form a retrieval step hands to a language model."""
    lines = []
    for e in neighbours(g, entity, direction="both")[-limit:]:
        a, b = (entity, e["node"]) if e["direction"] == "out" else (e["node"], entity)
        when = f" from {e['valid_from']}" if e["valid_from"] else ""
        until = f" until {e['valid_to']}" if e["valid_to"] else ""
        flag = " [assumed unchanged]" if e["assumed"] else ""
        lines.append(f"{g.nodes[a].get('name') or a} {e['relation']} {g.nodes[b].get('name') or b}{when}{until}{flag}. "
                     f"Evidence: {e['evidence']} ({e['validation']})")
    return lines


def report(receipt: dict) -> str:
    lines = [f"graph {receipt['version']}  built {receipt['built_at']} in {receipt['seconds']} s",
             "  nodes: " + ", ".join(f"{k} {v:,}" for k, v in receipt["entities_by_type"].items()),
             f"  node types with no rows: {receipt['entity_types_with_no_rows']}", "",
             f"  {'relation':<14}{'edges':>9}{'validated':>11}   dates"]
    for name, r in receipt["edges_by_relation"].items():
        lines.append(f"  {name:<14}{r['edges']:>9,}{r['validated']:>11,}   {r['first']} to {r['last']}")
    lines += ["", f"  edges with an unknown end: {receipt['edges_with_unknown_endpoint']}   edges without evidence: {receipt['edges_without_evidence']}",
              f"  nodes with no edge yet: {receipt['entities_without_any_edge']}",
              "  defined, not built (the evidence each needs):"]
    lines += [f"    {name}: {need}" for name, need in receipt["relations_defined_but_not_built"].items()]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Build or query the knowledge graph.")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--about", help="an entity id such as company:320193 or security:FB")
    parser.add_argument("--as-of", type=date.fromisoformat)
    parser.add_argument("--assume-static", action="store_true", help="let today's industry labels stand for the past")
    args = parser.parse_args(argv)
    if args.about:
        g = load(OUT, as_of=args.as_of, assume_static=args.assume_static)
        print("\n".join(describe(g, args.about)) or "no edges")
        return 0
    receipt = json.loads((OUT / "RECEIPT.json").read_text(encoding="utf-8")) if args.report else build()
    print(report(receipt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
