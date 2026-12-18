"""
Baselines and metrics for return forecasts.

A forecasting model has to beat the forecasts that cost nothing:

    zero            "the stock will do exactly what the benchmark does" (excess return 0)
    last price      "the price in h days will be today's price"         (raw return 0)
    last return     "the next h days will repeat the last h days"       (persistence)
    moving average  "the price will return to its k-day average"

WHY "ACCURACY" ON PRICE LEVELS MEANS LITTLE

Predict tomorrow's price to be today's price. Daily moves are about 1%, so the
prediction is off by about 1%, and "accuracy = 100% - error%" reads 99%. The
forecast contains no information at all about direction. level_accuracy()
exists to demonstrate this: any reported price-prediction accuracy must be
compared with the last-price figure on the same data before it is believed.

METRICS (all computed over the entries where both forecast and outcome exist)

    MAE   = mean |forecast - outcome|            typical miss, in return units
    RMSE  = sqrt(mean (forecast - outcome)^2)    the same, punishing big misses more
    directional accuracy = share of forecasts with the right sign.
          Forecasts of exactly 0 take no side and are left out (and counted).
    rank IC (information coefficient) = for each day, the Spearman correlation
          between that day's forecasts and that day's outcomes across stocks;
          then the mean over days. Spearman = ordinary correlation of the ranks.

          forecasts  [0.3, 0.1, 0.2]  ranks [2, 0, 1]
          outcomes   [0.05, -0.02, 0.01]  ranks [2, 0, 1]     IC = 1.0

          A rank IC of 0.02 to 0.05, sustained over years, is a strong result
          in this field. t = mean / (std / sqrt(days)) says whether the mean
          is distinguishable from 0; with overlapping labels the days are not
          independent, so that t is too generous by about sqrt(h).
"""

from __future__ import annotations

import numpy as np

from research.llm_lab.quant.targets import ranks


# --------------------------------------------------------------- baselines
def zero(shape: tuple[int, ...]) -> np.ndarray:
    return np.zeros(shape)


def last_return(close: np.ndarray, horizon: int) -> np.ndarray:
    """(T, N) -> (T, N): the return over the h days that END at t. Known at t. NaN for the first h days."""
    close = np.asarray(close, dtype=np.float64)
    out = np.full(close.shape, np.nan)
    out[horizon:] = close[horizon:] / close[:-horizon] - 1
    return out


def moving_average_return(close: np.ndarray, window: int) -> np.ndarray:
    """(T, N) -> (T, N): mean of the last `window` closes (today included) / today's close - 1. NaN until the window is full."""
    close = np.asarray(close, dtype=np.float64)
    total = np.cumsum(close, axis=0)
    total[window:] = total[window:] - total[:-window]
    out = np.full(close.shape, np.nan)
    out[window - 1:] = total[window - 1:] / window / close[window - 1:] - 1
    return out


# ----------------------------------------------------------------- metrics
def _pairs(forecast: np.ndarray, outcome: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    forecast, outcome = np.broadcast_arrays(np.asarray(forecast, dtype=np.float64), np.asarray(outcome, dtype=np.float64))
    ok = ~np.isnan(forecast) & ~np.isnan(outcome)
    return forecast[ok], outcome[ok]


def mae(forecast: np.ndarray, outcome: np.ndarray) -> float:
    f, y = _pairs(forecast, outcome)
    return float(np.mean(np.abs(f - y)))


def rmse(forecast: np.ndarray, outcome: np.ndarray) -> float:
    f, y = _pairs(forecast, outcome)
    return float(np.sqrt(np.mean((f - y) ** 2)))


def directional_accuracy(forecast: np.ndarray, outcome: np.ndarray) -> dict:
    """{"accuracy", "n", "no_side"}: accuracy over forecasts and outcomes that are not exactly 0."""
    f, y = _pairs(forecast, outcome)
    sided = (f != 0) & (y != 0)
    n = int(sided.sum())
    return {"accuracy": float(np.mean(np.sign(f[sided]) == np.sign(y[sided]))) if n else float("nan"),
            "n": n, "no_side": int(len(f) - n)}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = ranks(np.asarray(a, dtype=np.float64)), ranks(np.asarray(b, dtype=np.float64))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    scale = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / scale) if scale > 0 else float("nan")


def rank_ic(forecast: np.ndarray, outcome: np.ndarray, min_names: int = 5) -> dict:
    """
    forecast, outcome (T, N). {"mean", "std", "t", "days", "skipped"}: the daily Spearman correlation across
    stocks, averaged over days. A day is skipped when fewer than min_names stocks have both numbers or when
    the forecasts are all equal (a constant forecast ranks nothing).
    """
    forecast, outcome = np.asarray(forecast, dtype=np.float64), np.asarray(outcome, dtype=np.float64)
    daily, skipped = [], 0
    for f, y in zip(forecast, outcome):
        ok = ~np.isnan(f) & ~np.isnan(y)
        value = spearman(f[ok], y[ok]) if ok.sum() >= min_names else float("nan")
        if np.isnan(value):
            skipped += 1
        else:
            daily.append(value)
    if not daily:
        return {"mean": float("nan"), "std": float("nan"), "t": float("nan"), "days": 0, "skipped": skipped}
    mean, std = float(np.mean(daily)), float(np.std(daily, ddof=1)) if len(daily) > 1 else float("nan")
    t = mean / (std / np.sqrt(len(daily))) if len(daily) > 1 and std > 0 else float("nan")
    return {"mean": mean, "std": std, "t": float(t), "days": len(daily), "skipped": skipped}


def level_accuracy(predicted_price: np.ndarray, actual_price: np.ndarray) -> float:
    """100% minus the mean absolute percentage error of a PRICE forecast. See the module text before trusting it."""
    p, a = _pairs(predicted_price, actual_price)
    return float(1 - np.mean(np.abs(p - a) / np.abs(a)))


def evaluate(forecast: np.ndarray, outcome: np.ndarray) -> dict:
    """The four metrics for one forecast."""
    return {"mae": mae(forecast, outcome), "rmse": rmse(forecast, outcome),
            "directional": directional_accuracy(forecast, outcome), "rank_ic": rank_ic(forecast, outcome)}
