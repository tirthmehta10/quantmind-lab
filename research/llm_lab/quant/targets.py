"""
Labels and leak-free validation for stock prediction.

THE LABEL

    y[t, i] = (close[t+h, i] / close[t, i] - 1)  -  (bench[t+h] / bench[t] - 1)
               return of stock i over the next h days   return of the benchmark

Shapes: close is (T, N) = (days, stocks), bench is (T,), y is (T, N). The last
h rows of y do not exist yet (NaN): their future has not happened.

Why subtract the benchmark: on most days most stocks move with the market.
A model that predicts "up" during a rising market looks clever and has learned
nothing about stocks. The benchmark-relative return asks the harder and more
useful question: which stocks will do better than the others?

WHY ORDINARY CROSS-VALIDATION IS WRONG HERE

1. Time. Shuffled folds let the model train on 2020 and be tested on 2019.
   Walk-forward validation only ever tests on days after the training days.

2. Overlapping labels. With h = 20 the label of day t is built from prices up
   to day t+20. The labels of day t and day t+1 share 19 of their 20 days. If
   day t is the last training day and day t+1 the first test day, the model
   has in effect been shown the answer. PURGING removes every training day
   whose label reaches into the test block:

       train days:  t + h < first test day        (the label is finished before the test starts)

   days:    0 ................ 99 | 100 ..... 119 | 120 ........ 180
            <---- train ---------> <-- purged ---> <---- test ---->      h = 20

   An EMBARGO widens the gap by a few more days, for features that are
   themselves slow moving averages.

3. Preprocessing. A mean and standard deviation computed over all days
   contains the test period. Standardiser.fit() takes the training rows only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def forward_returns(close: np.ndarray, horizon: int) -> np.ndarray:
    """close (T, N) or (T,) -> same shape; out[t] = close[t+h] / close[t] - 1, NaN where t+h is past the end."""
    if horizon < 1:
        raise ValueError("horizon must be at least 1 day")
    close = np.asarray(close, dtype=np.float64)
    out = np.full(close.shape, np.nan)
    if horizon < len(close):
        out[:-horizon] = close[horizon:] / close[:-horizon] - 1
    return out


def excess_returns(close: np.ndarray, benchmark: np.ndarray, horizon: int) -> np.ndarray:
    """close (T, N), benchmark (T,) -> (T, N): each stock's forward return minus the benchmark's."""
    return forward_returns(close, horizon) - forward_returns(benchmark, horizon)[:, None]


@dataclass(frozen=True)
class Fold:
    train: np.ndarray        # day indices, all strictly before the test block and purged
    test: np.ndarray         # day indices of one contiguous block


def walk_forward(n_days: int, n_folds: int, horizon: int, embargo: int = 0, min_train: int = 252) -> list[Fold]:
    """
    Expanding-window walk-forward folds over days 0 .. n_days-1.
    Days without a label (the last `horizon`) are in no fold. For a test block
    starting at day a, training days are 0 .. a - horizon - embargo - 1.
    """
    labelled = n_days - horizon                                        # days 0 .. labelled-1 have a label
    first_test = min_train + horizon + embargo
    if n_folds < 1 or labelled - first_test < n_folds:
        raise ValueError(f"{n_days} days are not enough for {n_folds} folds with horizon {horizon}, "
                         f"embargo {embargo} and {min_train} training days")
    edges = np.linspace(first_test, labelled, n_folds + 1).astype(int)
    return [Fold(np.arange(0, a - horizon - embargo), np.arange(a, b)) for a, b in zip(edges[:-1], edges[1:])]


def overlap(fold: Fold, horizon: int) -> int:
    """How many training labels reach into the test block. Must be 0."""
    return int(np.sum(fold.train + horizon >= fold.test.min()))


class Standardiser:
    """z = (x - mean) / std, with mean and std taken from the training rows only."""

    def fit(self, x_train: np.ndarray) -> "Standardiser":
        self.mean = np.nanmean(x_train, axis=0)                        # (F,) one per feature
        std = np.nanstd(x_train, axis=0)
        self.std = np.where(std > 0, std, 1.0)                         # a constant feature stays 0 instead of dividing by 0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std


def cross_sectional_rank(values: np.ndarray) -> np.ndarray:
    """
    (T, N) -> (T, N) in [-0.5, 0.5]: each day's values replaced by their rank among that day's stocks.
    Uses one day at a time, so it needs no fitting and cannot leak across time. NaN stays NaN.
    """
    values = np.asarray(values, dtype=np.float64)
    out = np.full(values.shape, np.nan)
    for t, row in enumerate(values):
        ok = ~np.isnan(row)
        n = int(ok.sum())
        if n > 1:
            out[t, ok] = ranks(row[ok]) / (n - 1) - 0.5
        elif n == 1:
            out[t, ok] = 0.0
    return out


def ranks(x: np.ndarray) -> np.ndarray:
    """0-based ranks; equal values share the average of their ranks."""
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x))
    values, inverse = np.unique(x, return_inverse=True)
    if len(values) < len(x):
        sums = np.zeros(len(values))
        np.add.at(sums, inverse, r)
        r = (sums / np.bincount(inverse))[inverse]
    return r
