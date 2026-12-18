# Paper analysis: two papers on AI for stock investment

Both papers were read in full on 2026-12-16. They are sources of ideas for QuantMind Lab. Their authors
did not take part in this project and have not reviewed or endorsed it, and we have not reproduced their
experimental results. The papers' files are not redistributed here; the official records are:

- **Paper 1.** Vu Thanh Tung and Vu Thi Huong Giang (2026). "Analyzing Some Successful AI Models for Stock
  Investment Today." *Eunomia – Rozwój Zrównoważony – Sustainable Development*, 2(112), pp. 121–135.
  University of Applied Sciences in Racibórz. Licence: CC BY-NC-ND 4.0.
  <https://ojs.akademiarac.edu.pl/index.php/eunomia/article/view/336>
- **Paper 2.** Felix Jobi, Nagaraj Menon K S, Revathy Biju, Shraya S Santhosh and Anu V Kottath (2026).
  "StockGenie: AI-Driven Stock Market Assistant and Forecasting System." *International Journal on Emerging
  Research Areas (IJERA)*, 6(1), pp. 205–210. Licence: CC BY 4.0. <https://doi.org/10.5281/zenodo.19851699>

Full bibliographic details are in [REFERENCES.md](REFERENCES.md).

This document keeps three things apart throughout:

- **The paper reports**: what is written in the paper.
- **Our assessment**: what that evidence does and does not support. It is our reading, and it concerns the
  evidence in the text, not the authors.
- **Our proposal**: experiments and designs for QuantMind. None of these are results from the papers.

| | Paper 1 | Paper 2 |
|---|---|---|
| Title | *Analyzing Some Successful AI Models for Stock Investment Today* | *StockGenie: AI-Driven Stock Market Assistant and Forecasting System* |
| Authors | Vu Thanh Tung, Vu Thi Huong Giang | Felix Jobi, Nagaraj Menon K S, Revathy Biju, Shraya S Santhosh, Anu V Kottath |
| Where | Eunomia 2(112)/2026, pages 121–135 | IJERA volume 6, issue 1, pages 205–210, DOI 10.5281/zenodo.19851699 |
| Kind of paper | A descriptive review. No data, no model, no experiment of its own | A system description with one results table |
| What it demonstrates | That AI-run funds and rule-based trading robots exist, and how the press and fund documents describe them | That the authors built a platform with a forecasting module; one table of three error figures on an unnamed dataset |
| What it does not demonstrate | That any of the systems it describes predicts returns | That any of its models beats the simplest possible forecast, or predicts direction |

**Bottom line for QuantMind.** Neither paper contains a result we can build on as evidence. Both contain
*ideas* worth taking: a knowledge graph linking companies to news and economic factors (paper 1), and a
layered product with forecasting, portfolio risk and a practice simulator around a model (paper 2). Our
contribution is to build those ideas with the things both papers lack: data that respects time, a baseline
every model must beat, and tests that cannot be passed by accident.

---

## Paper 1: Analyzing Some Successful AI Models for Stock Investment Today

### Research objectives

The paper reports that it sets out to present basic concepts of AI, its development worldwide and in
Vietnam, and to "evaluate and analyze" AI models applied to securities investment. Two kinds of system are
covered: the AI Powered Equity ETF (ticker AIEQ) run on EquBot's model, and rule-based stock-trading robots,
with examples from Vietnamese brokers.

### Architecture

The paper describes architecture only at second hand, from the fund's prospectus and from press articles.

- **AIEQ / EquBot.** An actively managed fund, started October 2017. A proprietary model running on IBM
  Watson analyses US-listed companies using up to ten years of history plus recent economic and news
  information, ranks companies by their probability of benefiting from current conditions, and proposes
  30–70 holdings with weights (widened to 30–125 in June 2018). A human investment adviser makes the final
  buy and sell decisions from the model's recommendations.
- **The knowledge graph.** Quoting a 2019 Forbes article: about 1.3 million texts a day (news, blogs,
  social media, SEC filings) are processed into a graph of about one million nodes (companies, keywords,
  economic factors), and neural networks estimate which relationships matter for later price moves.
- **Trading robots.** Programs that place orders by fixed rules on price and volume, checked on past data
  (a backtest) before use.

### Algorithms

None is specified. The paper names "machine learning", "natural-language processing", "pattern
recognition" and "neural-network techniques" without a model, a loss function, features or training
procedure. The chart-pattern example (triangles) is, in the paper's own words, an illustration and not a
rule AIEQ is known to use.

### Data sources

Secondary sources only: the fund's SEC prospectuses (2017–2021), a Forbes article, Vietnamese business
press, an IBM blog post, and industry surveys. No market data is analysed in the paper.

### Experimental methodology

There is none. The paper runs no experiment and performs no statistical analysis.

### Reported results

All figures below are quoted by the paper from the fund's prospectuses:

| | AIEQ | S&P 500 |
|---|---|---|
| 2018 | −7.29% | not given |
| 2019 | +31.14% | not given |
| 2020 | +25.42% | not given |
| Average yearly return, October 2017 to end of 2020, before taxes | 15.35% | 14.91% |

Costs: total yearly fund expenses 0.77% (AIEQ, 2019) and 0.79% (the international fund AIIQ, 2018).
One stock pick is told as a success story (Amarin, bought below $3 before rising to about $15), with the
remark that other picks failed.

### Limitations (our assessment)

1. **The comparison window ends in 2020 although the paper is dated 2026.** Five further years of
   performance existed when it was published and are not shown. We have not checked them; until someone
   does, "successful" in the title is unsupported. *Our proposal:* read the fund's later prospectuses from
   SEC EDGAR (our SEC client can fetch them) and extend the table before citing AIEQ anywhere.
2. **A difference of 0.44 points a year over about 3.2 years is not evidence of skill.** How much an active
   fund's yearly return differs from its benchmark typically fluctuates by several points. Our calculation:
   if that fluctuation is 6 points (an assumption, not a measured figure), the uncertainty of a 3.2-year
   average is 6 / √3.2 ≈ 3.4 points, so 0.44 is 0.13 standard errors from zero. With 4 or 8 points the
   answer is 0.20 or 0.10. Under any plausible value the result is indistinguishable from luck.
3. **One winning stock is an anecdote.** A fund holding 30–125 stocks will always have a best one.
4. **Scale figures come from marketing.** "One million nodes" and "half a quadrillion calculations a day"
   are a journalist's account of the company's own description. Size says nothing about accuracy.
5. **Nothing separates the AI from the adviser.** A person makes the final decisions, so the fund's return
   cannot be attributed to the model.
6. **The robot section describes products, not performance.** No robot's track record is given.

What the paper gets right, and we adopt: its section on disadvantages. Models learn from history and fail
when market relationships change; opaque models are hard to audit (Financial Stability Board, 2017); quant
strategies that work in normal times lost heavily in the August 2007 unwind (Khandani and Lo, 2011); signals
sent to many users at once move the market against them.

### Reproducibility gaps

Nothing can be reproduced: the EquBot model is proprietary, the graph's contents, the training data, the
features and the ranking method are all undisclosed. Only the fund's returns are public.

### Useful ideas for QuantMind

| Idea in the paper | Where it lands in our design | State |
|---|---|---|
| A graph joining companies, text and economic factors | `graph/kg.py` + the `kg_entities` / `kg_edges` contracts | Built for the relations we have evidence for |
| Rank companies, do not predict prices | Cross-sectional ranking with rank IC as the headline metric (`quant/baselines.py`) | Metric built and tested; models are Phase 4+ |
| Consider each stock's correlation with the rest of the portfolio | Portfolio risk module (correlation, concentration) | Designed, see the roadmap |
| A person stays in the loop | The bot proposes and explains; it never trades | Already a project rule |
| Multi-source input: filings, news, macro | Our contracts for `filings`, `events`, `fundamentals`, `macro_series`, `news_items` | First four collected; news blocked by licences |

### Proposed improvements beyond the paper (our proposal)

- **Every edge carries its evidence and two dates.** EquBot's graph cannot be inspected. Ours stores, for
  each relationship, the document that states it, when the relationship held and when the world could know
  it. A graph query "as of 30 June 2020" returns only what was public then. This is built and tested.
- **No inferred relationships.** Supplier, customer and competitor edges stay empty until a step exists
  that quotes the sentence from a filing. We would rather have 0 such edges than 100,000 guessed ones.
- **A measured test of whether the graph helps.** Train the same ranking model with and without graph
  features (for example the average factor value of same-industry companies) and compare rank IC on the
  same walk-forward folds. Until that shows a gain, graph neural networks are not justified.
- **Honest benchmark comparison.** Any strategy result is reported against the benchmark with a confidence
  interval, after costs, on a period fixed before the experiment.

---

## Paper 2: StockGenie

### Research objectives

The paper reports the design of a platform for beginner investors that combines price forecasting, charts,
portfolio analysis, a practice trading simulator and a chatbot, and it claims an experimental comparison
showing that an LSTM forecasts better than ARIMA and a moving average.

### Architecture

Five layers: data acquisition (prices and volume) → preprocessing (cleaning, normalising, building
sequences) → forecasting (ARIMA and LSTM) → application services (portfolio analysis and risk, virtual
trading simulator, advisory chatbot) → user interface (dashboards). The modules are described as
independent but joined by one workflow.

### Algorithms

- **Moving average**: appears only in the results table, with no window length.
- **ARIMA**: "parameters are selected based on data stationarity and autocorrelation analysis". The order
  (p, d, q) is not given.
- **LSTM**: "trained using sequential input data and optimized through multiple training iterations". No
  layer count, width, input window, loss, optimiser, epochs or random seed.
- **Chatbot, portfolio risk, simulator**: described by purpose only. No model or formula is named beyond
  "volatility measures".

### Data sources

"Publicly available and reliable financial data sources": open, high, low, close and volume. The paper
does not say which stocks, which market, which years, how many rows or which provider.

### Experimental methodology

The paper reports that models were "trained using historical closing prices and tested on unseen data" and
scored with RMSE and MAE. It does not state how the data was split, how far ahead the forecast looks,
whether the test period comes after the training period, how the normalisation was fitted, how many runs
were made, or whether the test set was also used to choose the model.

### Reported results

The paper's Table I, complete:

| Model | RMSE | MAE | "Prediction accuracy" |
|---|---|---|---|
| Moving average | 4.82 | 3.91 | 81.5% |
| ARIMA | 3.27 | 2.64 | 87.2% |
| LSTM | 2.14 | 1.78 | 92.6% |

### The 92.6% figure

**The paper never defines "prediction accuracy".** The term appears once, as a column heading. It
therefore cannot be read as a directional accuracy (the share of days on which the predicted direction, up
or down, was right), and we do not treat it as one anywhere in this project. What can be said:

1. **The paper's own text points to a price-level measure.** The only metrics it describes are RMSE and
   MAE "comparing forecasted values with actual market prices". Direction is never mentioned.
2. **Our inference, not the paper's statement:** if accuracy means 100% minus the mean absolute percentage
   error, the three rows imply an average price of 3.91 / 0.185 = 21.1, 2.64 / 0.128 = 20.6 and
   1.78 / 0.074 = 24.1. Three similar values are what one stock priced in the low twenties would give, so
   the reading is consistent. It is not proven.
3. **Under that reading the result is weak, not strong.** An error of 7.4% of the price is large. Our
   experiment below shows that the forecast "the price will not change" has an error of about 1% one day
   ahead on simulated prices that contain no pattern at all.
4. **The decisive comparison is missing.** No last-price baseline is reported. Without it, no number in
   the table can be called good or bad.

**Our experiment** (runs in the repository: `tests/test_quant.py::test_a_price_forecast_can_look_accurate_and_know_nothing`;
the table is from the same simulation at larger size: 2,500 days, 50 simulated stocks, independent daily
moves of about 1.2%, seed 11). These prices are unpredictable by construction.

| Days ahead | Rule that needs no model | "Accuracy" (100% − mean % error) | Direction right | Rank IC |
|---|---|---|---|---|
| 1 | price stays the same | 99.0% | takes no side | undefined |
| 1 | repeat the last move | 98.6% | 49.9% | −0.002 |
| 5 | price stays the same | 97.9% | takes no side | undefined |
| 20 | price stays the same | 95.7% | takes no side | undefined |
| 20 | return to the 20-day average | 95.1% | 49.6% | −0.002 |
| 60 | price stays the same | 92.6% | takes no side | undefined |

A forecast with no information scores 93–99% on this kind of metric and a coin's 50% on direction. (That
the 60-day row also reads 92.6% is a coincidence of the simulation settings and says nothing about the
paper.) The lesson is general: **a price-level accuracy must be compared with the last-price figure on the
same data before it means anything.** High level accuracy is what prices do by themselves, because
tomorrow's price is close to today's.

### Limitations (our assessment)

1. No baseline that a model must beat. The moving average is a weaker forecast than the last price.
2. No definition of the headline metric, and no directional or ranking metric.
3. One table, apparently one dataset and one run: no variation across stocks, periods or random seeds, so
   the ordering LSTM < ARIMA < moving average may not survive a second sample.
4. Price levels are forecast instead of returns. Errors then scale with the price and reward copying the
   last value.
5. Preprocessing is described as normalising the data; whether the scaling was fitted on the training part
   only is not stated. Fitting it on all data leaks the test period into training.
6. The claims about the chatbot, portfolio module and simulator ("successfully evaluated", "improving user
   confidence") are not backed by any measurement or user study.
7. No transaction costs and no test of whether following the forecasts would have made money.

### Reproducibility gaps

Dataset, tickers, dates, split, horizon, every hyperparameter, the code and the definition of accuracy are
all missing. The result cannot be reproduced or checked. We did not verify the paper's reference list.

### Useful ideas for QuantMind

| Idea in the paper | Where it lands in our design | State |
|---|---|---|
| Classical and neural forecasters side by side | Forecasting engine: baselines → ARIMA → gradient-boosted trees → LSTM → optional transformer | Baselines and metrics built; models wait for prices |
| A portfolio risk view next to forecasts | Research-only risk analytics (volatility, correlation, drawdown, concentration) | Designed |
| A practice simulator with no real money | Virtual market simulator, historical replay, costs and slippage | Designed; no real-money trading, ever |
| A chatbot that explains | The existing WhatsApp bot, later backed by our own model with retrieval | Bot in production; own model is the long-term goal |
| Layered, modular pipeline | Already how the lab is organised (sources → raw store → tables → datasets → models) | Built |

### Proposed improvements beyond the paper (our proposal)

- **Predict benchmark-relative returns, not prices.** Label: the stock's return over the next 1, 5 or 20
  trading days minus the benchmark's. Built in `quant/targets.py`.
- **Baselines first.** Zero, last price, last return and moving average are implemented and every later
  model is reported next to them on identical data.
- **Validation that respects time.** Walk-forward folds with purging: a training day whose label reaches
  into the test block is removed. Scaling is fitted on training rows only. Both are built and tested.
- **Metrics that match the use.** MAE and RMSE for size of error, directional accuracy (zero forecasts take
  no side), and rank IC with its t-value for ranking skill. Calibration, benchmark-relative performance and
  results after costs are specified in the roadmap for the model stage.
- **Several stocks, several periods, several seeds**, with intervals instead of single numbers.
- **A sealed test period** that no tuning decision may look at.
- **No claim of profit without out-of-sample evidence after costs.**

---

## What we test next (our proposal, not the papers')

These experiments would test the papers' ideas on our own data. Each has a stated baseline and a way to fail.

| # | Question | Baseline to beat | Needs | Fails if |
|---|---|---|---|---|
| 1 | Do our point-in-time fundamental factors rank next-month returns? | Rank IC of 0 (and of a shuffled factor) | Daily prices | Mean rank IC within two standard errors of 0 across walk-forward folds |
| 2 | Does ARIMA beat last price on returns? | Zero and last-return forecasts | Daily prices | Its MAE is not lower out of sample |
| 3 | Do boosted trees on the factor panel beat a single factor? | The best single factor's rank IC | Prices, panel (built) | No gain on the same folds |
| 4 | Does an LSTM add anything over trees? | The tree model | Prices | No gain, or gain disappears across seeds |
| 5 | Do graph features help? | Model 3 without them | Prices, graph (built) | No gain in rank IC |
| 6 | Did AIEQ beat the S&P 500 after 2020? | The index | Fund prospectuses from EDGAR | (a fact to look up, not a model) |

All of 1–5 wait on one thing: a licensed source of daily prices. The options are listed in the roadmap
(section 9).

## Questions to test your understanding

1. A model predicts tomorrow's closing price with 98% accuracy (100% minus the average percentage error).
   What single number do you need before you can say whether that is good?
2. Why does subtracting the benchmark's return from a stock's return make the prediction task harder and
   more useful?
3. With a 20-day label, why must the 20 training days before a test block be removed?
4. A fund beats its index by 0.44 points a year for three years. What else do you need to know to judge
   whether that is skill?
5. Why is a knowledge-graph edge with no evidence worse than no edge?
