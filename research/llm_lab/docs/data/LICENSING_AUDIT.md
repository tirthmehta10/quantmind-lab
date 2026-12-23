# Dataset licensing audit (Phase 3.7)

Written 2026-12-21 from the source registry `research/llm_lab/data/sources.json`. The registry has 40
entries and was last verified on 2026-12-20. Each entry's class below is computed by
`registry.decision()` in `research/llm_lab/data/registry.py`. A test
(`tests/test_data_sources.py::test_every_entry_has_one_decision_and_the_audit_document_states_it`)
fails if a row of the matrix disagrees with the registry. The evidence for each decision (quotes, dates
read, file sizes) is in the entry's `evidence` field and is not repeated here.

Nothing in this audit is legal advice. It records what each source's own terms say, what they leave
open, and what the lab decided.

## The rule behind every decision

A financial dataset has three layers of rights, and the lab uses a source only when all three allow the
use.

1. **The collector's licence.** This is the licence on the repository or dataset card, for example MIT
   on FinQA's GitHub repository.
2. **The underlying documents.** These are the annual-report pages, news articles, transcripts and
   tweets the collector gathered. A repository's software licence does not cover documents written by
   other people. FinQA's MIT licence and its CC BY 4.0 statement cover the questions and programs its
   authors wrote. They do not cover the companies' annual-report text.
3. **The access terms.** These are the rules of the service the data came from: an API agreement, a
   site's scraping ban, a rate limit.

Training and redistribution are separate permissions. Training means the model learns from the data.
Redistribution means the lab passes the data, or a dataset derived from it, to someone else. A source
can allow the first and not the second. Every built dataset inherits the most restrictive value among
its sources (`registry.licence_summary`).

## Decision classes

| Class | Meaning | Entries |
|---|---|---|
| ALREADY_AVAILABLE | Cleared, downloaded and processed. Its training permission still applies: TAT-QA is here and is research-only. | 9 |
| APPROVED | Cleared for the purposes its fields allow. Not downloaded, and nothing blocks it. | 1 |
| RESEARCH_ONLY | Non-commercial research or evaluation only (registry status `restricted`). | 3 |
| DEFERRED | Waiting on something: the user (a key, a payment or a decision), or the reason in the entry's `deferred` field (a size over the ask-first line, or terms that would bind derived data). | 7 |
| REJECTED | Terms, provenance or access rule it out. It is never fetched. | 15 |
| NOT_A_DATA_SOURCE | A framework, model or upstream studied for its method. | 5 |

## The matrix

Columns 2 to 4 are checked against the registry by the test. The licence and the reason are summaries;
the registry holds the full text.

| Source | Decision | Training | Redistribution | Licence as stated | Why |
|---|---|---|---|---|---|
| `bls_api` | ALREADY_AVAILABLE | allowed | attribution | Public domain (US government); citation requested | Monthly macro series. BLS's requested citation sentence is carried with the data. |
| `convfinqa` | ALREADY_AVAILABLE | allowed | attribution | MIT (repository). It names "the Software"; no separate data licence is stated. | Multi-turn questions over FinQA's pages. The data licence rests on the repository-wide notice (medium confidence). The excerpts are company text. |
| `edgar_corpus` | ALREADY_AVAILABLE | allowed | attribution | Apache-2.0 (dataset card), over public SEC filings | 10-K text 2016-2020: the 0.91 GB "validate" files only. The 7.4 GB train files are over the ask-first line. |
| `finqa` | ALREADY_AVAILABLE | allowed | attribution | MIT (repository) and CC BY 4.0 (authors' homepage). Pages from IBM's FinTabNet (CDLA-Permissive-1.0). | The programs can be executed, so answers are checked by code. No licence here covers the companies' annual-report text. |
| `frb_h15` | ALREADY_AVAILABLE | allowed | attribution | Public domain (US government); citation requested | Treasury yields taken from their publisher, replacing FRED's copies. |
| `sec_edgar` | ALREADY_AVAILABLE | allowed | allowed | Public records: "free to access and reuse" (SEC); 15 U.S.C. 78ll(1)(D) | XBRL facts with their filing times, the filing index, 8-K items and 10-K text. Per-form decisions below. |
| `sp500_current` | ALREADY_AVAILABLE | allowed | share_alike | CC BY-SA 4.0 | Ticker-to-CIK lookup only. It is kept in its own table so the share-alike terms do not spread. |
| `sp500_membership` | ALREADY_AVAILABLE | allowed | attribution | MIT | The point-in-time index universe, cross-checked against `sp500_current`. |
| `tatqa` | ALREADY_AVAILABLE | research_only | attribution | CC BY 4.0 (README since 2024-02-14); MIT (LICENSE file); the ACL 2021 paper says "publicly available for non-commercial use" | Research-only until the authors confirm CC BY replaces the paper's statement. Its reports came from annualreports.com, which grants no reuse rights. |
| `sec_financial_statement_data_sets` | APPROVED | allowed | allowed | Public records (SEC) | Could link up to 54 more former index members to a CIK. Low priority. |
| `financebench` | RESEARCH_ONLY | research_only | attribution | CC BY-NC 4.0 | A benchmark: evaluation only, never training. Not ingested. |
| `financial_phrasebank` | RESEARCH_ONLY | research_only | share_alike | CC BY-NC-SA 3.0 | Non-commercial, and derived data inherit the licence. Left out so the datasets stay free of it. |
| `fiqa_2018_task2` | RESEARCH_ONLY | research_only | share_alike | Challenge terms: "available only for non-commercial use"; posts CC BY-SA (StackExchange) | Forum opinions with no figures to verify. At most a retrieval evaluation with author credit. Not downloaded. |
| `alpaca` | DEFERRED | unclear | prohibited | Alpaca customer agreement; account and API key | The zero-cost price candidate. Opening an account (a personal key) and accepting its data terms are the user's decisions. |
| `eodhd` | DEFERRED | unclear | prohibited | EODHD terms; paid | The cheapest paid candidate. Needs the vendor's written word on training and retention before any purchase. |
| `kl3m_edgar` | DEFERRED | allowed | attribution | CC BY 4.0 | The 10-K set alone is 31 GB, over the ask-first line. Reading it needs pyarrow and the KL3M tokenizer. |
| `rev_earnings_calls` | DEFERRED | allowed | share_alike | CC BY-SA 4.0 | Only 169 calls, and the share-alike terms would bind every dataset built from them. |
| `sharadar` | DEFERRED | unclear | prohibited | Subscription terms; paid | The strongest paid candidate where explicit training permission matters. A purchase is the user's decision. |
| `teraflop_sec_edgar` | DEFERRED | allowed | attribution | Apache-2.0 | Too large for this machine in one piece. A streamed S&P 500 slice is the candidate. |
| `yahoo_finance` | DEFERRED | unclear | prohibited | Yahoo terms of service; personal use | The terms say nothing that permits training, and delisted companies are missing (survivorship bias). |
| `earnings_call_transcript_sites` | REJECTED | prohibited | prohibited | Site terms: personal, non-commercial use; no scraping or data mining | Transcripts are the sites' or vendors' work. Calls enter the lab only when a company files one as an 8-K exhibit. |
| `edgar_xbrl_companyfacts_mirror` | REJECTED | unclear | unclear | Tagged "gpl", version not stated | Not needed: the SEC itself serves the same facts. |
| `financial_news_multisource` | REJECTED | unclear | unclear | Gated; licence "other" | No clear grant for the underlying articles. |
| `fingpt_headline` | REJECTED | prohibited | prohibited | None stated (upstream Kaggle set: CC BY-NC-ND 4.0) | The upstream licence forbids derivatives, and the headlines belong to their publishers. |
| `fingpt_sentiment_train` | REJECTED | unclear | unclear | None stated | No licence, and it was assembled from parts that carry their own terms. |
| `fiqa_2018_task1` | REJECTED | unclear | unclear | None stated | No stated terms, and undisclosed sources (probably microblogs). |
| `fnspid` | REJECTED | unclear | prohibited | CC BY-NC 4.0 (README) | The articles belong to their publishers. A collector's licence cannot grant rights to them. |
| `fred` | REJECTED | prohibited | prohibited | FRED Services Terms of Use | The terms forbid use in developing or training machine learning. The same series come from their publishers instead. |
| `massive_polygon` | REJECTED | prohibited | prohibited | Massive terms; paid | Over budget, and training is prohibited. |
| `norgate` | REJECTED | unclear | prohibited | Norgate subscription; paid | Over budget, and not usable on this Mac. |
| `sp500_earnings_transcripts` | REJECTED | unclear | unclear | Tagged MIT; the card text says "for research and educational use only" | No source is stated, and its ids are described as Capital IQ identifiers. An uploader's tag cannot license a vendor's transcripts. |
| `sp500_pit_benchmark` | REJECTED | prohibited | prohibited | Gated; derived from licensed CRSP data | CRSP data are licensed and not redistributable. |
| `stooq` | REJECTED | unclear | unclear | No terms published for automated use | The site blocks automated downloads, and the block is not worked around. |
| `tiingo` | REJECTED | unclear | prohibited | Tiingo terms; free tier and paid plan | The storage and deletion terms conflict with a reproducible research dataset. |
| `twitter_financial_news_sentiment` | REJECTED | unclear | unclear | Tagged MIT | The tag can cover the labels, but the tweets are third-party text, so training rights are unresolved. |
| `fin_r1` | NOT_A_DATA_SOURCE | not_applicable | not_applicable | Unverified: an Apache-2.0 badge in the README; the model page differs | The method blueprint for Phases 5-6. Not downloaded. |
| `fingpt` | NOT_A_DATA_SOURCE | not_applicable | not_applicable | MIT (code) | A reference for LoRA fine-tuning. Its datasets are not ingested. |
| `finrl` | NOT_A_DATA_SOURCE | not_applicable | not_applicable | MIT | A reference for the Phase 6 environment. It brings no data of its own. |
| `fintabnet` | NOT_A_DATA_SOURCE | allowed | attribution | CDLA-Permissive-1.0 | FinQA's upstream: 16 GB of page images. FinQA already carries the pages it needs. |
| `qlib` | NOT_A_DATA_SOURCE | not_applicable | not_applicable | MIT | Studied, not installed. Its US prices come from Yahoo, with the same limits. |

## SEC EDGAR, decided per form

The SEC's statements cover the dissemination of filings, not the filing companies' own copyright in
the text they wrote:

- the Webmaster FAQ: "EDGAR public filing content are free to access and reuse";
- the privacy page: public information "may be copied or further distributed";
- 15 U.S.C. 78ll(1)(D): EDGAR information "may be used, resold, or redisseminated by any person who has
  lawfully obtained such information without restriction".

The lab uses filings for research training. It cites the accession number of every figure, and it does
not republish filing text in bulk.

| Form or part | Decision | Note |
|---|---|---|
| XBRL company facts (companyfacts.zip) | ALREADY_AVAILABLE | 2,230,035 statement figures in reference v1, each with the time its filing was accepted |
| Filing index (submissions.zip, daily index) | ALREADY_AVAILABLE | 129,124 filings |
| 10-K text | ALREADY_AVAILABLE | 2016-2020 through EDGAR-CORPUS; later years from the SEC |
| 8-K item codes | ALREADY_AVAILABLE | 123,432 dated events |
| 10-Q and 8-K text | DEFERRED | Approved under the same terms, but not downloaded. The size is not estimated yet; the lab rule is to state the size first and ask before anything over ~2 GB. |
| Earnings-release exhibits (8-K Item 2.02) | DEFERRED | As above. These are the licensed route to earnings information that call transcripts cannot provide. |
| Company-filed call transcripts (8-K exhibits) | DEFERRED | As above. These are rare. |

## The underlying documents, by family

| Family | Whose text it is | Consequence |
|---|---|---|
| SEC filings and the QA sets built on them (FinQA, ConvFinQA) | The filing companies' | Research training with citations. Do not republish the text. The annotations follow their own licences (MIT, CC BY). |
| FinTabNet pages (inside FinQA) | IBM's extraction of company pages, under CDLA-Permissive-1.0 | Section 3.1(a) asks anyone republishing the data to pass on the agreement text. The FinQA repository does not, and the lab republishes nothing (artifacts are not in Git). |
| TAT-QA reports | The companies' text, taken from annualreports.com, which grants no reuse rights | Research only. Training stops if the project becomes commercial (`registry.require(..., research_only_ok=False)` refuses). |
| News (FNSPID, multisource, FinGPT headlines) | The publishers' | Rejected. A collector cannot license what it does not own. |
| Call transcripts (vendor sites, kurry) | The vendors' (S&P Capital IQ, FactSet, LSEG, the sites) | Rejected. Rev's CC BY-SA set is the only open one, and it is deferred. |
| Tweets and forum posts | Their authors', under the platforms' terms | Rejected or research-only. |
| Prices | The exchange's and the vendor's | No price source is cleared. See the open questions. |

## What the code enforces

- `data/store.py` calls `registry.require(source_id, purpose)` before it opens any connection. A
  rejected source, or a purpose the entry does not allow, raises `LicenceError` before any byte is
  fetched.
- `require(..., research_only_ok=False)` refuses research-only sources, so a commercial build cannot
  include TAT-QA by accident.
- `registry.validate()` refuses a malformed registry. For example, an approved source with a training
  pipeline and `training: unclear` is refused.
- `registry.decision()` gives the class above, and a test ties this document to it.

## Open questions for the user

1. **TAT-QA's licence.** The README says CC BY 4.0 and the paper says non-commercial. Only the authors
   can settle it. Until then the lab trains on TAT-QA for non-commercial research only.
2. **A price source.** No price data is cleared for training. The free option (Alpaca) needs an account
   with a personal key. The paid options need a purchase and the vendor's written word on training and
   retention. Both are the user's decisions. No money has been spent ($0 of the $50 budget).
3. **10-Q, 8-K and earnings-release text.** It is approved but not downloaded. A size estimate comes
   first, then the user's approval if it exceeds ~2 GB.
