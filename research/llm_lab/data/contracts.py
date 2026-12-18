"""
Data contracts: the shape of every table, and WHEN each row became knowable.

A contract is a promise about a table: its columns and types, what makes a row
unique, which licensed sources may feed it, which pipelines may read it, and
the one column that answers the question every financial dataset must be able
to answer:

    "On the morning of day D, could anyone have known this row?"

That column is `known_at`. A model trained on rows that were not yet public
has seen the future ("look-ahead"), and its backtest is fiction. Every join
into a training set is therefore an AS-OF join: for day D, take the newest row
with known_at <= D. Two different dates must never be confused:

    period_end / date / occurred_on   what the number is ABOUT
    known_at                          when the world learned it

  Revenue for the quarter ending 30 June is about June, and known in August.
  CPI for June is about June, and known in mid July.
  An 8-K accepted at 16:05 New York time is known after that day's close.

Status of a contract:
    collected     rows exist now (built by data/build_reference.py or graph/)
    schema_only   the shape is fixed so that collection can start later
                  without redesign; no rows yet, and the reason is stated

    .venv-research/bin/python -m research.llm_lab.data.contracts     # print all contracts as Markdown
"""

from __future__ import annotations

from dataclasses import dataclass

PIPELINES = ("pretraining", "sft", "quant", "rl", "graph", "retrieval")
VALIDATION = ("validated", "unverified", "conflict", "rejected")


@dataclass(frozen=True)
class Column:
    name: str
    type: str                 # DuckDB type: BIGINT, INTEGER, DOUBLE, VARCHAR, DATE, TIMESTAMP, BOOLEAN
    doc: str
    required: bool = True


@dataclass(frozen=True)
class Contract:
    name: str
    doc: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]
    known_at: str | None      # None only for snapshot/reference tables, which say so in their doc
    sources: tuple[str, ...]  # ids in data/sources.json allowed to feed the table
    pipelines: tuple[str, ...]
    status: str = "collected"
    blocked_by: str = ""

    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.columns)


def C(name: str, type: str, doc: str, required: bool = True) -> Column:
    return Column(name, type, doc, required)


SOURCE = C("source", "VARCHAR", "id of the source in data/sources.json: the row's licence and provenance")

CONTRACTS: tuple[Contract, ...] = (
    Contract(
        "security_master",
        "One row per company (SEC registrant). A SNAPSHOT: name, industry code and tickers are as they stand in the "
        "SEC archive of `as_of`, not as they were in the past. Use ticker_links and index_membership for history.",
        (C("cik", "BIGINT", "SEC Central Index Key: the company's permanent number"),
         C("name", "VARCHAR", "current conformed name at the SEC"),
         C("sic", "INTEGER", "Standard Industrial Classification code", False),
         C("sic_description", "VARCHAR", "the code in words", False),
         C("fiscal_year_end", "VARCHAR", "MMDD", False),
         C("current_tickers", "VARCHAR", "comma-separated; empty for companies no longer listed", False),
         C("gics_sector", "VARCHAR", "from the current S&P 500 list; empty for former members", False),
         C("gics_sub_industry", "VARCHAR", "from the current S&P 500 list; empty for former members", False),
         C("has_xbrl_facts", "BOOLEAN", "the company-facts archive holds a file for this company"),
         C("as_of", "DATE", "date of the archive this snapshot was read from"), SOURCE),
        ("cik",), None, ("sec_edgar", "sp500_current"), ("quant", "graph", "retrieval", "sft", "rl")),
    Contract(
        "ticker_links",
        "Which company a ticker meant during an interval. A ticker is not an identity: tickers are renamed and "
        "reused, and a delisted company loses its ticker at the SEC. Each link names its evidence.",
        (C("ticker", "VARCHAR", "as written in the membership source"),
         C("cik", "BIGINT", "the linked company; empty when the link could not be established", False),
         C("valid_from", "DATE", "start of the interval the link was needed for"),
         C("valid_to", "DATE", "end of that interval; empty = still open", False),
         C("method", "VARCHAR", "current_list | document_prefix | sec_ticker_file | none"),
         C("evidence", "VARCHAR", "what supports the link, in words a person can check"),
         C("validation", "VARCHAR", "validated (two agreeing kinds of evidence) | unverified (one) | conflict | unresolved"),
         SOURCE),
        ("ticker", "valid_from"), "valid_from", ("sec_edgar", "sp500_current", "sp500_membership"), ("quant", "graph")),
    Contract(
        "index_membership",
        "Membership of an index as intervals. The survivorship-free universe: a company is in the universe on day D "
        "if start <= D < end, whether or not it still exists today.",
        (C("index_id", "VARCHAR", "sp500"), C("ticker", "VARCHAR", "as written in the source"),
         C("cik", "BIGINT", "from ticker_links; empty when unresolved", False),
         C("start", "DATE", "first snapshot date on which the ticker is a member"),
         C("end", "DATE", "first snapshot date on which it no longer is; empty = member in the newest snapshot", False),
         SOURCE),
        ("index_id", "ticker", "start"), "start", ("sp500_membership",), ("quant", "graph")),
    Contract(
        "filings",
        "Every 10-K, 10-Q and 8-K (with amendments) of universe companies. accepted_at is the instant the SEC "
        "published the filing, in UTC: the earliest moment its content could move a price.",
        (C("cik", "BIGINT", "company"), C("accession", "VARCHAR", "the filing's permanent id at the SEC"),
         C("form", "VARCHAR", "10-K, 10-Q, 8-K, 10-K/A, ..."), C("filed", "DATE", "official filing date"),
         C("accepted_at", "TIMESTAMP", "acceptance time, UTC"),
         C("period", "DATE", "period of report (fiscal period end, or event date for an 8-K)", False),
         C("items", "VARCHAR", "8-K item numbers, comma-separated", False),
         C("primary_document", "VARCHAR", "file name of the main document", False),
         C("size", "BIGINT", "bytes", False), SOURCE),
        ("cik", "accession"), "accepted_at", ("sec_edgar",), ("quant", "graph", "retrieval", "pretraining")),
    Contract(
        "events",
        "Dated things that happened to a company. Rows collected now come from 8-K item numbers, which the company "
        "itself assigns: the filing is the evidence. Types that need text or news are defined but not collected.",
        (C("event_id", "VARCHAR", "cik:accession:item for 8-K events (one 8-K can be filed jointly by two companies)"), C("cik", "BIGINT", "company"),
         C("event_type", "VARCHAR", "see EVENT_TYPES"), C("occurred_on", "DATE", "date of the event itself", False),
         C("known_at", "TIMESTAMP", "when it became public, UTC"),
         C("session", "VARCHAR", "before_open | market_hours | after_close, New York time, by the clock only", False),
         C("evidence", "VARCHAR", "accession number, or URL for future sources"),
         C("validation", "VARCHAR", "validated | unverified | conflict | rejected"), SOURCE),
        ("event_id",), "known_at", ("sec_edgar",), ("quant", "graph", "rl", "retrieval")),
    Contract(
        "fundamentals",
        "Numbers from financial statements, one row per (company, tag, period, filing). The same period appears "
        "again whenever a later filing repeats or restates it; every version is kept and `filed` tells them apart. "
        "filing_fiscal_year and filing_fiscal_period describe the FILING the number came in, not the number's own "
        "period: a 2020 annual report also carries 2018 and 2019 figures. Use period_start/period_end.",
        (C("cik", "BIGINT", "company"), C("concept", "VARCHAR", "lab name, e.g. revenue; see CONCEPTS"),
         C("tag", "VARCHAR", "the US-GAAP or DEI tag the company used"), C("unit", "VARCHAR", "USD, shares, USD/shares"),
         C("period_start", "DATE", "empty for balance-sheet items, which describe one day", False),
         C("period_end", "DATE", "what the number is about"), C("value", "DOUBLE", "as reported"),
         C("filing_fiscal_year", "INTEGER", "fiscal year of the filing", False),
         C("filing_fiscal_period", "VARCHAR", "FY, Q1, Q2, Q3 of the filing", False),
         C("form", "VARCHAR", "10-K, 10-Q, ...", False), C("filed", "DATE", "when this version became public"),
         C("accession", "VARCHAR", "the filing it came from", False), SOURCE),
        ("cik", "tag", "unit", "period_start", "period_end", "accession"), "filed", ("sec_edgar",), ("quant", "graph", "rl", "sft")),
    Contract(
        "macro_series",
        "Economic series. known_on follows each publisher's release practice (data/sources/macro.py): a Treasury "
        "yield is usable from the second weekday after its day, a monthly BLS figure from the end of the following month (safe bounds).",
        (C("series", "VARCHAR", "tsy_10y, cpi_all_nsa, ..."), C("date", "DATE", "the day or month the value is about"),
         C("value", "DOUBLE", "as published"), C("known_on", "DATE", "first day the value may be used"), SOURCE),
        ("series", "date"), "known_on", ("frb_h15", "bls_api"), ("quant", "graph", "rl")),
    Contract(
        "kg_entities",
        "Nodes of the knowledge graph. An id is type:key, for example company:320193, sector:Energy, index:sp500.",
        (C("entity_id", "VARCHAR", "type:key"), C("type", "VARCHAR", "see ENTITY_TYPES"),
         C("name", "VARCHAR", "display name"), SOURCE),
        ("entity_id",), None, ("sec_edgar", "sp500_current", "sp500_membership", "frb_h15", "bls_api"), ("graph", "retrieval", "quant")),
    Contract(
        "kg_edges",
        "Relationships of the knowledge graph. No edge without evidence: `evidence` names the document or data row "
        "that states the relationship, `known_at` says when that became public, and `validation` says how far the "
        "edge has been checked. Relationship types that need reading text (suppliers, customers, competitors) are "
        "defined in RELATIONS and stay empty until an extraction step with human-checkable evidence exists.",
        (C("src", "VARCHAR", "entity_id"), C("relation", "VARCHAR", "see RELATIONS"), C("dst", "VARCHAR", "entity_id"),
         C("valid_from", "DATE", "first day the relationship held, as far as the evidence says", False),
         C("valid_to", "DATE", "first day it no longer held; empty = still holds or unknown", False),
         C("known_at", "TIMESTAMP", "when the evidence became public, UTC"),
         C("evidence", "VARCHAR", "document id / data row and, for text, the quoted sentence"),
         C("validation", "VARCHAR", "validated | unverified | conflict | rejected"),
         C("confidence", "DOUBLE", "only for extracted edges; empty for edges read directly from structured data", False),
         SOURCE),
        ("src", "relation", "dst", "valid_from"), "known_at",
        ("sec_edgar", "sp500_current", "sp500_membership"), ("graph", "retrieval", "quant")),
    # ------------------------------------------------------------ not collected yet
    Contract(
        "prices_daily",
        "Daily bars, unadjusted, one row per security and trading day. Adjustments are applied at read time from "
        "corporate_actions, so the raw record never changes when a split happens later.",
        (C("ticker", "VARCHAR", "as traded on that day"), C("cik", "BIGINT", "from ticker_links", False),
         C("date", "DATE", "trading day"), C("open", "DOUBLE", ""), C("high", "DOUBLE", ""), C("low", "DOUBLE", ""),
         C("close", "DOUBLE", ""), C("volume", "DOUBLE", "shares"), SOURCE),
        ("ticker", "date", "source"), "date", ("alpaca",), ("quant", "rl", "graph"), "schema_only",
        "No free source may be used without the user's own account (Alpaca) or a purchase; see docs/03."),
    Contract(
        "corporate_actions",
        "Splits, dividends, spin-offs, mergers, delistings, renames.",
        (C("ticker", "VARCHAR", ""), C("cik", "BIGINT", "", False), C("action", "VARCHAR", "split | cash_dividend | stock_dividend | spin_off | merger | delisting | rename"),
         C("ex_date", "DATE", "first day the price reflects it"), C("ratio", "DOUBLE", "new shares per old share", False),
         C("amount", "DOUBLE", "cash per share", False), C("announced_on", "DATE", "when it became public", False), SOURCE),
        ("ticker", "action", "ex_date"), "announced_on", ("alpaca",), ("quant", "rl"), "schema_only",
        "Comes with the price source."),
    Contract(
        "news_items",
        "News and press releases. The text itself is stored only where the source's licence allows; otherwise the "
        "row keeps the headline metadata and a hash. published_at and ingested_at are both kept: a backtest uses "
        "published_at, a live system can only act after ingested_at.",
        (C("news_id", "VARCHAR", "hash of source and url"), C("published_at", "TIMESTAMP", "publisher's time, UTC"),
         C("ingested_at", "TIMESTAMP", "when the lab fetched it, UTC"), C("publisher", "VARCHAR", ""),
         C("url", "VARCHAR", ""), C("title", "VARCHAR", ""), C("body_sha256", "VARCHAR", "", False),
         C("ciks", "VARCHAR", "companies named, comma-separated", False),
         C("licence", "VARCHAR", "licence text id copied from the registry at ingestion"), SOURCE),
        ("news_id",), "published_at", (), ("pretraining", "sft", "quant", "graph", "retrieval"), "schema_only",
        "Every news dataset checked so far forbids training or redistribution (see sources.json); 8-K press "
        "releases from the SEC are the planned first source."),
    Contract(
        "sentiment_scores",
        "A model's reading of a text. Sentiment is an opinion about wording, not a measured financial impact; impact "
        "is measured separately from prices after known_at. model_released_on guards a subtle leak: a sentiment "
        "model trained on text from after the item's date has seen the future.",
        (C("item_id", "VARCHAR", "news_id or accession:section"), C("model", "VARCHAR", "name and version"),
         C("model_released_on", "DATE", "scores for items before this date are flagged in backtests"),
         C("label", "VARCHAR", "positive | neutral | negative"), C("score", "DOUBLE", "probability of the label"),
         C("known_at", "TIMESTAMP", "the item's published_at"), SOURCE),
        ("item_id", "model"), "known_at", (), ("quant", "graph"), "schema_only", "Needs news_items or filing sections; FinBERT is the planned baseline."),
    Contract(
        "factor_values",
        "The multi-factor store, long format: one row per company, day and factor. Each factor is defined in "
        "FACTORS with its family and the tables it reads. Built by data/build_quant.py for the families whose inputs "
        "are collected (fundamental, earnings timing, macro); every price-based family waits for prices_daily. "
        "A factor that cannot be computed exactly has NO row: absence means missing, never zero.",
        (C("cik", "BIGINT", "company; 0 = the whole market (macro factors are the same for every company)"),
         C("date", "DATE", "the day the value is FOR (computed from data public before it)"),
         C("factor", "VARCHAR", "see FACTORS"), C("value", "DOUBLE", "", False),
         C("known_at", "TIMESTAMP", "newest known_at among its inputs"), C("version", "VARCHAR", "definition version")),
        ("cik", "date", "factor", "version"), "known_at", (), ("quant", "rl")),
    Contract(
        "forecast_targets",
        "Labels for supervised forecasting: the return of the stock minus the return of the benchmark over the next "
        "h trading days. label_end is stored because it decides which training rows must be purged around a test window.",
        (C("cik", "BIGINT", ""), C("date", "DATE", "prediction day t (features use data known by the close of t)"),
         C("horizon", "INTEGER", "h in trading days: 1, 5 or 20"), C("forward_return", "DOUBLE", "close[t+h] / close[t] - 1"),
         C("benchmark_return", "DOUBLE", "the same for the benchmark"), C("excess_return", "DOUBLE", "forward minus benchmark"),
         C("label_end", "DATE", "t+h: the label uses prices up to this day")),
        ("cik", "date", "horizon"), "label_end", (), ("quant", "rl"), "schema_only", "Needs prices_daily."),
)

BY_NAME = {c.name: c for c in CONTRACTS}

# Lab names for financial-statement items, each with the tags companies use for it (first match wins when a
# single series is needed). Companies choose their tags, and the standard itself changed in 2018 (revenue).
CONCEPTS: dict[str, tuple[str, ...]] = {
    # Exception for revenue: the LARGEST of these in one filing wins (it is the total; measured in docs/03).
    # Tags for one kind of revenue only (goods, services, leases) are left out on purpose: taken alone they understate.
    "revenue": ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "RevenuesNetOfInterestExpense"),
    "cost_of_revenue": ("CostOfRevenue", "CostOfGoodsAndServicesSold"),
    "gross_profit": ("GrossProfit",),
    "research_and_development": ("ResearchAndDevelopmentExpense",),
    "operating_income": ("OperatingIncomeLoss",),
    "net_income": ("NetIncomeLoss", "ProfitLoss"),        # ProfitLoss includes minority owners' share: used only where the first is not tagged
    "eps_diluted": ("EarningsPerShareDiluted",),
    "eps_basic": ("EarningsPerShareBasic",),
    "assets": ("Assets",),
    "current_assets": ("AssetsCurrent",),
    "liabilities": ("Liabilities",),
    "current_liabilities": ("LiabilitiesCurrent",),
    "equity": ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
    "cash": ("CashAndCashEquivalentsAtCarryingValue",),
    "long_term_debt": ("LongTermDebtNoncurrent", "LongTermDebt"),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",
                            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),   # the usual tag before 2018
    "capital_expenditure": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "dividends_paid": ("PaymentsOfDividends", "PaymentsOfDividendsCommonStock"),
    "buybacks": ("PaymentsForRepurchaseOfCommonStock",),
    "shares_outstanding": ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"),
    "shares_diluted": ("WeightedAverageNumberOfDilutedSharesOutstanding",),
}

# 8-K item number -> event type. The company chooses the item; the SEC's form defines what each means.
EIGHT_K_EVENTS: dict[str, str] = {
    "1.01": "material_agreement", "1.02": "agreement_terminated", "1.03": "bankruptcy",
    "2.01": "acquisition_or_disposal_completed", "2.02": "earnings_release", "2.03": "new_debt_obligation",
    "2.05": "restructuring", "2.06": "impairment", "3.01": "listing_notice", "4.01": "auditor_change",
    "4.02": "restatement_warning", "5.02": "executive_or_director_change", "5.07": "shareholder_vote",
    "7.01": "regulation_fd_disclosure", "8.01": "other_event",
}
EVENT_TYPES_NOT_YET_COLLECTED = ("guidance_change", "interest_rate_decision", "product_announcement", "regulatory_action",
                                 "merger_announced", "analyst_revision")

ENTITY_TYPES = ("company", "security", "industry", "sector", "index", "product", "economic_indicator", "event")
RELATIONS: dict[str, dict] = {
    "OPERATES_IN": {"from": "company", "to": "industry or sector", "collected": True,
                    "evidence": "SIC code in the SEC record; GICS sector and sub-industry in the S&P 500 list"},
    "PART_OF": {"from": "industry", "to": "sector", "collected": True, "evidence": "the S&P 500 list pairs each sub-industry with its sector"},
    "MEMBER_OF": {"from": "company", "to": "index", "collected": True, "evidence": "index membership snapshots"},
    "AFFECTED_BY": {"from": "company", "to": "event", "collected": True, "evidence": "the company's own 8-K"},
    "ISSUED_BY": {"from": "security", "to": "company", "collected": True,
                  "evidence": "ticker_links: the current list, report file names carrying the ticker, or the SEC ticker file"},
    "SUPPLIES_TO": {"from": "company", "to": "company", "collected": False, "evidence": "a filing sentence naming the customer; quoted"},
    "CUSTOMER_OF": {"from": "company", "to": "company", "collected": False, "evidence": "a filing sentence naming the supplier; quoted"},
    "COMPETES_WITH": {"from": "company", "to": "company", "collected": False, "evidence": "the Competition section of a 10-K; quoted"},
    "EXPOSED_TO": {"from": "company", "to": "economic_indicator", "collected": False,
                   "evidence": "Item 7A market-risk disclosure, or a measured sensitivity with its sample period"},
}

# The multi-factor schema: family -> factor -> (definition, tables it reads). data/build_quant.py computes the
# fundamental, macro and days_since_earnings factors (arithmetic in quant/factors.py); the rest are definitions
# waiting for their inputs. factor_readiness() says whether a factor's input tables have rows.
FACTORS: dict[str, dict[str, tuple[str, tuple[str, ...]]]] = {
    "fundamental": {"revenue_growth_yoy": ("revenue over the trailing twelve months / the same a year earlier - 1", ("fundamentals",)),
                    "gross_margin": ("gross_profit / revenue, trailing twelve months (revenue - cost_of_revenue where gross profit is not reported)", ("fundamentals",)),
                    "operating_margin": ("operating_income / revenue, trailing twelve months", ("fundamentals",)),
                    "return_on_equity": ("net_income (trailing twelve months) / equity at the end of those months; none if equity <= 0", ("fundamentals",)),
                    "leverage": ("1 - equity / assets on the newest balance sheet (the share of assets financed by others)", ("fundamentals",)),
                    "accruals": ("(net_income - operating_cash_flow, trailing twelve months) / assets", ("fundamentals",))},
    "valuation": {"earnings_yield": ("net_income (trailing four quarters) / market value", ("fundamentals", "prices_daily")),
                  "book_to_price": ("equity / market value", ("fundamentals", "prices_daily")),
                  "sales_to_price": ("revenue (trailing four quarters) / market value", ("fundamentals", "prices_daily"))},
    "momentum": {"return_12m_skip_1m": ("price return from 252 to 21 trading days ago", ("prices_daily", "corporate_actions")),
                 "return_1m": ("price return over the last 21 trading days (short-term reversal)", ("prices_daily", "corporate_actions"))},
    "technical": {"price_vs_ma50": ("close / 50-day average close - 1", ("prices_daily", "corporate_actions")),
                  "rsi_14": ("14-day relative strength index", ("prices_daily", "corporate_actions"))},
    "volatility": {"realised_vol_20d": ("standard deviation of daily returns over 20 days, annualised", ("prices_daily", "corporate_actions")),
                   "beta_252d": ("slope of stock returns on benchmark returns over 252 days", ("prices_daily", "corporate_actions"))},
    "liquidity": {"dollar_volume_20d": ("average close x volume over 20 days", ("prices_daily",)),
                  "amihud_illiquidity": ("average of |return| / dollar volume over 20 days", ("prices_daily",))},
    "earnings": {"days_since_earnings": ("calendar days since the last earnings_release event (trading days once a price calendar exists)", ("events",)),
                 "earnings_surprise": ("reported EPS minus expected EPS; expectation = same quarter last year until analyst data is licensed", ("fundamentals", "events"))},
    "macro": {"yield_curve_10y_2y": ("tsy_10y - tsy_2y, as known", ("macro_series",)),
              "cpi_yoy": ("cpi_all_nsa / value 12 months earlier - 1, as known", ("macro_series",)),
              "unemployment_change_3m": ("unemployment_rate minus its value 3 months earlier, as known", ("macro_series",))},
    "sector": {"sector_relative_return_1m": ("stock 21-day return minus the equal-weighted return of its sector peers", ("prices_daily", "kg_edges"))},
    "sentiment": {"news_sentiment_7d": ("mean sentiment score of items published in the last 7 days", ("sentiment_scores",))},
    "supply_chain": {"customer_momentum": ("average 21-day return of companies this one SUPPLIES_TO", ("kg_edges", "prices_daily"))},
}


def factor_readiness(available: set[str]) -> dict[str, dict[str, bool]]:
    """For each factor: do all the tables it reads have rows today?"""
    return {family: {name: all(t in available for t in tables) for name, (_, tables) in factors.items()}
            for family, factors in FACTORS.items()}


def check(contract: Contract, row: dict) -> list[str]:
    """Problems with one row, as text. Empty list = the row fits the contract."""
    problems = [f"unknown column {k}" for k in row if k not in contract.names()]
    for column in contract.columns:
        if column.required and row.get(column.name) in (None, ""):
            problems.append(f"{column.name} is required")
    allowed = VALIDATION + (("unresolved",) if contract.name == "ticker_links" else ())
    if "validation" in contract.names() and row.get("validation") not in allowed:
        problems.append(f"validation must be one of {allowed}")
    return problems


def markdown() -> str:
    lines = []
    for c in CONTRACTS:
        state = "collected" if c.status == "collected" else f"schema only: {c.blocked_by}"
        lines += [f"### `{c.name}` ({state})", "", c.doc, "",
                  f"- Unique by: {', '.join(c.key)}", f"- Known at: `{c.known_at}`" if c.known_at else "- Known at: none (snapshot)",
                  f"- Read by: {', '.join(c.pipelines)}", "", "| column | type | required | meaning |", "|---|---|---|---|"]
        lines += [f"| `{col.name}` | {col.type} | {'yes' if col.required else 'no'} | {col.doc} |" for col in c.columns]
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown())
