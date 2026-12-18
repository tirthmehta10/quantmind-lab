"""
The quantitative package (research/llm_lab/quant): point-in-time factor
arithmetic, labels, purged walk-forward validation, baselines and metrics.
Prices here are simulated; the fundamentals example uses Apple's published
revenue figures because the right answer can be checked by hand.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from research.llm_lab.quant import baselines, factors, targets

D = date
# Apple revenue in billions, as public before 2020-08-15: (start, end, value, filed)
APPLE = [
    (D(2017, 10, 1), D(2018, 6, 30), 202.695, D(2019, 7, 31)),      # nine months of fiscal 2018
    (D(2017, 10, 1), D(2018, 9, 29), 265.595, D(2019, 10, 31)),     # fiscal 2018
    (D(2018, 9, 30), D(2018, 12, 29), 84.310, D(2020, 1, 29)),
    (D(2018, 9, 30), D(2019, 3, 30), 142.325, D(2020, 5, 1)),
    (D(2018, 9, 30), D(2019, 6, 29), 196.134, D(2020, 7, 31)),      # nine months of fiscal 2019
    (D(2018, 9, 30), D(2019, 9, 28), 260.174, D(2019, 10, 31)),     # fiscal 2019
    (D(2019, 6, 30), D(2019, 9, 28), 64.040, D(2019, 10, 31)),      # a single quarter: not a "year so far" figure
    (D(2019, 9, 29), D(2019, 12, 28), 91.819, D(2020, 1, 29)),
    (D(2019, 9, 29), D(2020, 3, 28), 150.132, D(2020, 5, 1)),
    (D(2019, 9, 29), D(2020, 6, 27), 209.817, D(2020, 7, 31)),      # nine months of fiscal 2020
]


# ------------------------------------------------------- trailing twelve months
def test_trailing_twelve_months_by_hand():
    value, end, filed = factors.trailing(APPLE)
    assert value == pytest.approx(260.174 + 209.817 - 196.134) == pytest.approx(273.857)
    assert end == D(2020, 6, 27) and filed == D(2020, 7, 31)                    # as fresh as its newest piece
    earlier, end_earlier, _ = factors.trailing(APPLE, years_back=1)
    assert earlier == pytest.approx(265.595 + 196.134 - 202.695) and end_earlier == D(2019, 6, 29)


def test_trailing_uses_only_what_is_known():
    before_q3 = [p for p in APPLE if p[3] < D(2020, 7, 1)]                      # the world before the June-quarter report
    value, end, _ = factors.trailing(before_q3)
    assert end == D(2020, 3, 28) and value == pytest.approx(260.174 + 150.132 - 142.325)
    just_after_annual = [p for p in APPLE if p[1] <= D(2019, 9, 28)]
    assert factors.trailing(just_after_annual)[:2] == (260.174, D(2019, 9, 28))  # the annual figure is the newest news


def test_trailing_refuses_to_guess():
    assert factors.trailing([]) is None
    assert factors.trailing([p for p in APPLE if (p[1] - p[0]).days < 300]) is None                # no full year at all
    no_comparison = [p for p in APPLE if p[:2] != (D(2018, 9, 30), D(2019, 6, 29))]
    assert factors.trailing(no_comparison) is None                              # last year's nine months are missing
    assert factors.trailing([p for p in APPLE if p[1] > D(2018, 9, 29)], years_back=1) is None      # no fiscal 2018


def test_fiscal_years_of_52_or_53_weeks_still_line_up():
    periods = [(D(2018, 12, 30), D(2019, 12, 28), 100.0, D(2020, 2, 1)),        # 52 weeks
               (D(2019, 12, 29), D(2021, 1, 2), 120.0, D(2021, 2, 20)),         # 53 weeks
               (D(2021, 1, 3), D(2021, 4, 3), 33.0, D(2021, 5, 1)),
               (D(2019, 12, 29), D(2020, 3, 28), 28.0, D(2021, 5, 1))]          # the comparison ends 6 days "early"
    assert factors.trailing(periods)[0] == pytest.approx(120.0 + 33.0 - 28.0)


# ------------------------------------------------------------------- factors
def company(day_filed=D(2021, 2, 10)):
    year, last = (D(2020, 1, 1), D(2020, 12, 31)), (D(2019, 1, 1), D(2019, 12, 31))
    flows = {"revenue": [(*year, 200.0, day_filed), (*last, 160.0, D(2020, 2, 10))],
             "gross_profit": [(*year, 80.0, day_filed)], "cost_of_revenue": [(*year, 120.0, day_filed)],
             "operating_income": [(*year, 30.0, day_filed)], "net_income": [(*year, 20.0, day_filed)],
             "operating_cash_flow": [(*year, 26.0, day_filed)]}
    levels = {"assets": [(D(2020, 12, 31), 400.0, day_filed), (D(2019, 12, 31), 350.0, D(2020, 2, 10))],
              "equity": [(D(2020, 12, 31), 100.0, day_filed)]}
    return flows, levels


def test_factors_by_hand():
    flows, levels = company()
    got = factors.fundamental_factors(flows, levels, D(2021, 3, 31))
    assert {k: round(v[0], 6) for k, v in got.items()} == {
        "revenue_growth_yoy": 0.25, "gross_margin": 0.4, "operating_margin": 0.15, "return_on_equity": 0.2,
        "accruals": round((20 - 26) / 400, 6), "leverage": 0.75}
    assert all(known == D(2021, 2, 10) for _, known in got.values())             # each carries when it became knowable


def test_a_factor_that_cannot_be_computed_exactly_is_absent():
    flows, levels = company()
    assert factors.fundamental_factors(flows, levels, D(2021, 12, 31)) == {}     # a year without a report: stale, not reused
    del flows["gross_profit"]
    assert factors.fundamental_factors(flows, levels, D(2021, 3, 31))["gross_margin"][0] == pytest.approx(0.4)   # revenue - cost
    del flows["cost_of_revenue"]
    assert "gross_margin" not in factors.fundamental_factors(flows, levels, D(2021, 3, 31))
    levels["equity"] = [(D(2020, 12, 31), -5.0, D(2021, 2, 10))]
    assert "return_on_equity" not in factors.fundamental_factors(flows, levels, D(2021, 3, 31))    # negative equity
    flows["operating_income"] = [(D(2019, 7, 1), D(2020, 6, 30), 30.0, D(2020, 8, 1))]               # other twelve months
    assert "operating_margin" not in factors.fundamental_factors(flows, levels, D(2021, 3, 31))


def test_macro_factors_by_hand():
    series = {"tsy_10y": [(D(2020, 3, 2), 1.10, D(2020, 3, 3)), (D(2020, 3, 3), 1.02, D(2020, 3, 4))],
              "tsy_2y": [(D(2020, 3, 2), 0.84, D(2020, 3, 3))],                  # the 2-year for 3 March is not out yet
              "cpi_all_nsa": [(D(2019, 1, 1), 250.0, D(2019, 3, 1)), (D(2020, 1, 1), 257.5, D(2020, 3, 1))],
              "unemployment_rate": [(D(2019, 10, 1), 3.6, D(2019, 12, 1)), (D(2020, 1, 1), 3.5, D(2020, 3, 1))]}
    got = factors.macro_factors(series)
    assert got["yield_curve_10y_2y"] == (pytest.approx(0.26), D(2020, 3, 3))      # the newest day BOTH are known
    assert got["cpi_yoy"] == (pytest.approx(0.03), D(2020, 3, 1))
    assert got["unemployment_change_3m"] == (pytest.approx(-0.1), D(2020, 3, 1))
    assert "cpi_yoy" not in factors.macro_factors({"cpi_all_nsa": series["cpi_all_nsa"][1:]})


# -------------------------------------------------------------------- labels
def test_forward_and_excess_returns_by_hand():
    close = np.array([[100.0, 50.0], [110.0, 50.0], [121.0, 45.0], [133.1, 45.0]])     # (T=4, N=2)
    one = targets.forward_returns(close, 1)
    assert np.allclose(one[:3], [[0.1, 0.0], [0.1, -0.1], [0.1, 0.0]]) and np.isnan(one[3]).all()
    two = targets.forward_returns(close, 2)
    assert np.allclose(two[:2], [[0.21, -0.1], [0.21, -0.1]]) and np.isnan(two[2:]).all()        # the future is not known yet
    bench = np.array([10.0, 10.5, 10.5, 11.025])
    excess = targets.excess_returns(close, bench, 1)
    assert np.allclose(excess[:3], [[0.05, -0.05], [0.1, -0.1], [0.05, -0.05]])
    with pytest.raises(ValueError):
        targets.forward_returns(close, 0)


def test_walk_forward_never_trains_on_a_label_that_reaches_the_test_block():
    folds = targets.walk_forward(n_days=1000, n_folds=4, horizon=20, embargo=5, min_train=252)
    assert len(folds) == 4 and folds[0].test.min() == 252 + 20 + 5
    for fold in folds:
        assert fold.train.max() + 20 + 5 < fold.test.min() and targets.overlap(fold, 20) == 0
        assert np.array_equal(fold.test, np.arange(fold.test.min(), fold.test.max() + 1))          # one block
    for a, b in zip(folds, folds[1:]):
        assert b.test.min() == a.test.max() + 1 and len(b.train) > len(a.train)                    # in order, expanding
    assert folds[-1].test.max() == 1000 - 20 - 1                                                   # the last day with a label
    careless = targets.Fold(np.arange(0, folds[0].test.min()), folds[0].test)                      # train right up to the test
    assert targets.overlap(careless, 20) == 20
    with pytest.raises(ValueError):
        targets.walk_forward(n_days=270, n_folds=4, horizon=20)                # 250 labelled days: no room after 252 + 20


def test_scaling_is_fitted_on_training_rows_only():
    rng = np.random.default_rng(0)
    x = rng.normal(5.0, 2.0, size=(200, 3))
    x[:, 2] = 7.0                                                                # a constant feature
    scaler = targets.Standardiser().fit(x[:150])
    z = scaler.transform(x)
    assert np.allclose(z[:150, :2].mean(axis=0), 0) and np.allclose(z[:150, :2].std(axis=0), 1) and np.allclose(z[:, 2], 0)
    changed = x.copy()
    changed[150:] += 1000.0                                                      # the test period goes wild
    again = targets.Standardiser().fit(changed[:150])
    assert np.array_equal(again.mean, scaler.mean) and np.array_equal(again.std, scaler.std)


def test_ranks_within_one_day():
    assert targets.ranks(np.array([10.0, 20.0, 20.0, 30.0])).tolist() == [0.0, 1.5, 1.5, 3.0]     # ties share a rank
    ranked = targets.cross_sectional_rank(np.array([[3.0, 1.0, 2.0], [5.0, np.nan, 4.0], [np.nan, np.nan, 9.0]]))
    assert ranked[0].tolist() == [0.5, -0.5, 0.0] and ranked[1, 0] == 0.5 and ranked[1, 2] == -0.5
    assert np.isnan(ranked[1, 1]) and ranked[2, 2] == 0.0


# ----------------------------------------------------------------- baselines
def test_baseline_forecasts_by_hand():
    close = np.array([[100.0], [110.0], [99.0], [108.9]])
    assert np.allclose(baselines.last_return(close, 1)[1:, 0], [0.1, -0.1, 0.1]) and np.isnan(baselines.last_return(close, 1)[0, 0])
    average = baselines.moving_average_return(close, 2)
    assert np.isnan(average[0, 0]) and np.allclose(average[1:, 0], [105 / 110 - 1, 104.5 / 99 - 1, 103.95 / 108.9 - 1])
    assert baselines.zero((2, 3)).tolist() == [[0, 0, 0], [0, 0, 0]]


def test_error_metrics_by_hand():
    forecast, outcome = np.array([0.1, -0.1, np.nan, 0.0]), np.array([0.0, 0.1, 0.3, 0.2])
    assert baselines.mae(forecast, outcome) == pytest.approx((0.1 + 0.2 + 0.2) / 3)                # the NaN pair is left out
    assert baselines.rmse(forecast, outcome) == pytest.approx(np.sqrt((0.01 + 0.04 + 0.04) / 3))
    sides = baselines.directional_accuracy(np.array([0.1, -0.1, 0.2, 0.0]), np.array([0.05, 0.1, 0.3, 0.2]))
    assert sides == {"accuracy": pytest.approx(2 / 3), "n": 3, "no_side": 1}                        # a 0 forecast takes no side


def test_rank_correlation_by_hand():
    assert baselines.spearman([0.3, 0.1, 0.2], [0.05, -0.02, 0.01]) == pytest.approx(1.0)
    assert baselines.spearman([0.3, 0.1, 0.2], [-0.05, 0.02, -0.01]) == pytest.approx(-1.0)
    assert baselines.spearman([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(1 - 6 * 2 / (4 * 15))     # 1 - 6*sum(d^2)/(n(n^2-1))
    assert np.isnan(baselines.spearman([1, 1, 1], [1, 2, 3]))                                       # nothing to rank


def test_rank_ic_finds_a_planted_signal_and_nothing_in_noise():
    rng = np.random.default_rng(7)
    signal = rng.normal(size=(300, 50))                                          # (T, N)
    outcome = 0.004 * signal + rng.normal(scale=0.02, size=(300, 50))            # a weak true effect in a lot of noise
    found = baselines.rank_ic(signal, outcome)
    assert 0.12 < found["mean"] < 0.26 and found["t"] > 10 and found["days"] == 300
    nothing = baselines.rank_ic(rng.normal(size=(300, 50)), outcome)
    assert abs(nothing["mean"]) < 0.03 and abs(nothing["t"]) < 3
    constant = baselines.rank_ic(baselines.zero((300, 50)), outcome)
    assert constant["days"] == 0 and constant["skipped"] == 300                  # "everything the same" ranks nothing


def test_a_price_forecast_can_look_accurate_and_know_nothing():
    rng = np.random.default_rng(11)
    returns = rng.normal(0.0003, 0.012, size=(1500, 20))                         # about 1.2% a day: an ordinary stock
    close = 100 * np.cumprod(1 + returns, axis=0)                                # prices with no pattern at all
    tomorrow = close[1:]
    naive = close[:-1]                                                           # "tomorrow's price = today's price"
    assert baselines.level_accuracy(naive, tomorrow) > 0.99                      # 99% "accurate"
    as_return = naive / close[:-1] - 1                                           # the same forecast as a return: exactly 0
    outcome = targets.forward_returns(close, 1)[:-1]
    assert baselines.directional_accuracy(as_return, outcome)["n"] == 0          # it takes no side on direction at all
    momentum = baselines.last_return(close, 1)[:-1]
    assert 0.47 < baselines.directional_accuracy(momentum, outcome)["accuracy"] < 0.53      # a coin
    assert abs(baselines.rank_ic(momentum, outcome)["mean"]) < 0.02
    report = baselines.evaluate(momentum, outcome)
    assert set(report) == {"mae", "rmse", "directional", "rank_ic"} and report["rmse"] >= report["mae"] > 0
