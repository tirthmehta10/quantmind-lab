# References

Everything QuantMind Lab cites, uses or plans to use, with its licence and its role in the project.

- **Used** means the project has run it or built on it. **Planned** means a design names it and nothing
  has been run. **Reference** means it was read for its method and is neither a dependency nor a data
  source.
- Licences of datasets and frameworks were read from the official repository or dataset page on
  13 December 2026 and are recorded with their evidence in [`data/sources.json`](../../data/sources.json).
  Licences of the software in sections 3 and 5 were read from each project's GitHub repository on
  17 December 2026.
- No third-party code, dataset or paper is redistributed in this repository.

---

## 1. Papers that inspired the project

The authors of these papers did not take part in QuantMind Lab and have not reviewed or endorsed it. We
have not reproduced their experimental results. Our reading of both is in
[PAPER_ANALYSIS.md](PAPER_ANALYSIS.md).

**[P1]** Vu Thanh Tung and Vu Thi Huong Giang (2026). "Analyzing Some Successful AI Models for Stock
Investment Today." *Eunomia – Rozwój Zrównoważony – Sustainable Development*, 2(112), pp. 121–135.

| | |
|---|---|
| Publisher | University of Applied Sciences in Racibórz (Akademia Nauk Stosowanych w Raciborzu), Poland |
| ISSN | 1897-2349 (print), 2657-5760 (online) |
| Issue date | 1 December 2026 (volume 112, issue 2 in the journal's online record) |
| Affiliations | University of Finance – Marketing, Ho Chi Minh City, Vietnam; Swiss Institute of Management and Sciences (SIMS), Zug, Switzerland |
| DOI | None is given in the journal's record |
| Licence | CC BY-NC-ND 4.0; copyright 2026 University of Applied Sciences in Racibórz |
| Official publication | <https://ojs.akademiarac.edu.pl/index.php/eunomia/article/view/336> |
| Role here | Source of ideas: knowledge graph, ranking from many sources, awareness of regime change. Not used as evidence |

**[P2]** Felix Jobi, Nagaraj Menon K S, Revathy Biju, Shraya S Santhosh and Anu V Kottath (2026).
"StockGenie: AI-Driven Stock Market Assistant and Forecasting System." *International Journal on Emerging
Research Areas (IJERA)*, 6(1), pp. 205–210.

| | |
|---|---|
| ISSN | 2230-9993 |
| Published | 30 April 2026 |
| Affiliation | St. Joseph's College of Engineering and Technology, Palai, India |
| DOI | <https://doi.org/10.5281/zenodo.19851699> |
| Licence | CC BY 4.0, open access |
| Role here | Source of ideas for planned work: forecasting ladder, portfolio risk, practice simulator, research assistant. Not used as evidence |

The author order of [P2] follows the published paper and its Zenodo record. Both papers are linked, not
copied. The licence of [P1] restricts reuse. The licence of [P2] would allow redistribution with
attribution, but a link to the official record is the more reliable reference.

---

## 2. Datasets and data sources

### Used

| Source | Licence | What we take from it |
|---|---|---|
| [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces): filings, submissions index, XBRL company facts | Public records of the US government; free to access and reuse | Filings index, dated 8-K events, statement figures |
| [EDGAR-CORPUS](https://huggingface.co/datasets/eloukas/edgar-corpus) [D1] | Apache-2.0 | Annual-report text for language-model pretraining |
| [FinQA](https://github.com/czyssrs/FinQA) [D2] | MIT | Records for the instruction dataset and the reward tasks |
| [ConvFinQA](https://github.com/czyssrs/ConvFinQA) [D3] | MIT | The same two datasets |
| [TAT-QA](https://github.com/NExTplusplus/TAT-QA) [D4] | MIT (repository); CC BY 4.0 (Hugging Face mirror) | The same two datasets |
| [S&P 500 historical components](https://github.com/fja05680/sp500) | MIT | Index membership through time, so that companies that left the index are kept |
| [S&P 500 companies with CIK](https://github.com/datasets/s-and-p-500-companies) | CC BY-SA 4.0 | Today's members and their SEC company numbers |
| [Federal Reserve Board H.15](https://www.federalreserve.gov/releases/h15/) | US government, public domain; citation requested | Daily interest rates |
| [US Bureau of Labor Statistics public data API](https://www.bls.gov/developers/) | US government, public domain; citation requested | Inflation and employment series |

- **[D1]** Loukas, L., Fergadiotis, M., Androutsopoulos, I. and Malakasiotis, P. (2021). "EDGAR-CORPUS:
  Billions of Tokens Make The World Go Round." *Proceedings of the Third Workshop on Economics and Natural
  Language Processing (ECONLP)*. arXiv:2109.14394.
- **[D2]** Chen, Z., Chen, W., Smiley, C., Shah, S., Borova, I., Langdon, D., Moussa, R., Beane, M.,
  Huang, T.-H., Routledge, B. and Wang, W. Y. (2021). "FinQA: A Dataset of Numerical Reasoning over
  Financial Data." *EMNLP 2021*. arXiv:2109.00122.
- **[D3]** Chen, Z., Li, S., Smiley, C., Ma, Z., Shah, S. and Wang, W. Y. (2022). "ConvFinQA: Exploring the
  Chain of Numerical Reasoning in Conversational Finance Question Answering." *EMNLP 2022*.
  arXiv:2210.03849.
- **[D4]** Zhu, F., Lei, W., Huang, Y., Wang, C., Zhang, S., Lv, J., Feng, F. and Chua, T.-S. (2021).
  "TAT-QA: A Question Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance."
  *ACL 2021*. arXiv:2105.07624.

### Approved, not yet used

KL3M Data SEC EDGAR filings (CC BY 4.0), TeraflopAI/SEC-EDGAR (Apache-2.0) and the SEC Financial Statement
Data Sets (public records).

### Reviewed and not used

| Group | Sources | Reason |
|---|---|---|
| Daily prices | Alpaca, Yahoo Finance, Sharadar, EODHD | An account, a purchase or a decision on the terms is needed first |
| Daily prices | Stooq, Tiingo, Massive (formerly Polygon.io), Norgate | No terms for automated use, training prohibited or unclear, or over the project's budget |
| Macro data | FRED and ALFRED | The terms of use prohibit machine-learning use; the Federal Reserve and the BLS are used directly instead |
| Sentiment and question answering | Financial PhraseBank (CC BY-NC-SA 3.0), FinanceBench (CC BY-NC 4.0) | Non-commercial research only; kept out to keep every dataset's licence clean |
| News, tweets, transcripts and derived sets | FNSPID, twitter-financial-news-sentiment, FinGPT sentiment set, S&P 500 earnings transcripts, financial-news-multisource, an S&P 500 point-in-time benchmark derived from CRSP, a mirror of EDGAR company facts | Non-commercial, unlicensed, gated, unclear, or tagged with a licence the uploader could not grant |

The exact wording of each licence finding and the date it was read are in
[`data/sources.json`](../../data/sources.json).

---

## 3. Open-source research resources

| Resource | Licence | Status | Relevance |
|---|---|---|---|
| [Andrej Karpathy: *Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero), including "Let's build GPT: from scratch, in code, spelled out", and [nanoGPT](https://github.com/karpathy/nanoGPT) | MIT | Used as an educational reference | The order of Phases 1 and 2: bigram model, self-attention, small GPT. Our code was written for this project and is not copied from these repositories |
| [Apple MLX](https://github.com/ml-explore/mlx) | MIT | Used for a benchmark only | Array framework for Apple silicon. Installed and benchmarked; not yet imported by lab code |
| [MLX-LM](https://github.com/ml-explore/mlx-lm) | MIT | Planned (Phase 5) | LoRA and QLoRA fine-tuning and local inference on Apple silicon |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Planned (Phase 4) | Loading open pretrained models for benchmarking and as fine-tuning bases |
| [Hugging Face TRL](https://github.com/huggingface/trl) | Apache-2.0 | Planned (Phase 6) | GRPO training on the verifiable reward tasks |
| [Microsoft Qlib](https://github.com/microsoft/qlib) [R1] | MIT | Reference | Evaluation vocabulary (IC, rank IC, cost-aware backtests) and the order of baselines before deep models. Its bundled price data is not used |
| [FinGPT](https://github.com/AI4Finance-Foundation/FinGPT) [R2] | MIT (code) | Reference; recipe planned for Phase 5 | A small open model adapted with LoRA on financial text. Its training sets are not used |
| [FinRL](https://github.com/AI4Finance-Foundation/FinRL) [R3] | MIT | Reference; planned for Phase 6 | The shape of a market environment for reinforcement learning |
| [Fin-R1](https://github.com/SUFE-AIFLM-Lab/Fin-R1) | Unverified: the README shows an Apache-2.0 badge, the model page has no licence tag and no licence file is detected | Reference | The order of training: supervised fine-tuning, then reinforcement learning. The model is not used until its licence is verified |

- **[R1]** Yang, X., Liu, W., Zhou, D., Bian, J. and Liu, T.-Y. (2020). "Qlib: An AI-oriented Quantitative
  Investment Platform." arXiv:2009.11189.
- **[R2]** Yang, H., Liu, X.-Y. and Wang, C. D. (2023). "FinGPT: Open-Source Financial Large Language
  Models." arXiv:2306.06031.
- **[R3]** Liu, X.-Y., Yang, H., Chen, Q., Zhang, R., Yang, L., Xiao, B. and Wang, C. D. (2020). "FinRL: A
  Deep Reinforcement Learning Library for Automated Stock Trading in Quantitative Finance."
  arXiv:2011.09607.

---

## 4. Methods

Methods the project implements or plans to implement, with the publication each comes from.

| | Reference | Where it appears here |
|---|---|---|
| **[M1]** | Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł. and Polosukhin, I. (2017). "Attention Is All You Need." *Advances in Neural Information Processing Systems 30*. arXiv:1706.03762 | The transformer in `models/attention.py` and `models/gpt.py` (built) |
| **[M2]** | Kneser, R. and Ney, H. (1995). "Improved backing-off for m-gram language modeling." *ICASSP-95*, vol. 1, pp. 181–184 | The n-gram baseline in `models/ngram_sparse.py` (built) |
| **[M3]** | Chen, S. F. and Goodman, J. (1999). "An empirical study of smoothing techniques for language modeling." *Computer Speech & Language*, 13(4), pp. 359–394 | The interpolated form of the same baseline (built) |
| **[M4]** | Gage, P. (1994). "A New Algorithm for Data Compression." *The C Users Journal*, 12(2), pp. 23–38 | Byte-pair encoding in `tokenizer/bpe.py` (built) |
| **[M5]** | Sennrich, R., Haddow, B. and Birch, A. (2016). "Neural Machine Translation of Rare Words with Subword Units." *ACL 2016*. arXiv:1508.07909 | Byte-pair encoding as a tokenizer (built) |
| **[M6]** | López de Prado, M. (2018). *Advances in Financial Machine Learning*. Wiley | Purged walk-forward validation with an embargo in `quant/targets.py` (built, tested on synthetic data) |
| **[M7]** | Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L. and Chen, W. (2022). "LoRA: Low-Rank Adaptation of Large Language Models." *ICLR 2022*. arXiv:2106.09685 | Fine-tuning (planned, Phase 5) |
| **[M8]** | Dettmers, T., Pagnoni, A., Holtzman, A. and Zettlemoyer, L. (2023). "QLoRA: Efficient Finetuning of Quantized LLMs." *NeurIPS 2023*. arXiv:2305.14314 | Fine-tuning on a quantised base model (planned, Phase 5) |
| **[M9]** | Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y. and Guo, D. (2024). "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models." arXiv:2402.03300 | GRPO, which this paper introduces (planned, Phase 6) |
| **[M10]** | Schulman, J., Wolski, F., Dhariwal, P., Radford, A. and Klimov, O. (2017). "Proximal Policy Optimization Algorithms." arXiv:1707.06347 | PPO for the market-simulation track (planned, Phase 6) |

Two further works are cited through paper [P1] and were not read by us at the source: Khandani, A. E. and
Lo, A. W. (2011), "What happened to the quants in August 2007? Evidence from factors and transactions
data", *Journal of Financial Markets*, 14(1);
and the Financial Stability Board's 2017 report on artificial intelligence and machine learning in
financial services.

---

## 5. Software

| Software | Licence | Used by |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-style (3-clause) | Lab: every neural model |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause | Lab and bot |
| [DuckDB](https://github.com/duckdb/duckdb) | MIT | Lab: point-in-time tables and as-of joins |
| [NetworkX](https://github.com/networkx/networkx) | BSD-style (3-clause) | Lab: graph traversal |
| [pytest](https://github.com/pytest-dev/pytest) | MIT | Lab: tests |
| [Apple MLX](https://github.com/ml-explore/mlx) | MIT | Lab: benchmark only so far |
| [yfinance](https://github.com/ranaroussi/yfinance), [pandas](https://github.com/pandas-dev/pandas), [requests](https://github.com/psf/requests), [pandas_market_calendars](https://github.com/rsheftel/pandas_market_calendars), [python-dotenv](https://github.com/theskumar/python-dotenv), [anthropic](https://github.com/anthropics/anthropic-sdk-python) | See each project | Bot only (`requirements.txt`) |

The exact dependency lists are `requirements-research.txt` (lab) and `requirements.txt` (bot).
