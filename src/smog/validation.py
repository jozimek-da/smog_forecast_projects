"""Chronological validation (rolling origin) without leaking the future."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error


@dataclass(frozen=True)
class Fold:
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def rolling_origin_folds(origins: pd.Series, n_folds: int, test_days: int) -> list[Fold]:
    """Consecutive test windows of `test_days` days, ending at the last data point."""
    end = origins.max() + pd.Timedelta(hours=1)
    folds = []
    for k in range(n_folds, 0, -1):
        test_end = end - pd.Timedelta(days=test_days * (k - 1))
        folds.append(Fold(test_start=test_end - pd.Timedelta(days=test_days), test_end=test_end))
    return folds


def split(df: pd.DataFrame, fold: Fold) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train: only rows whose TARGET was known before the test start.

    Filtering on `ts_utc` < test_start is a classic mistake: a row with ts = test_start - 1h
    has its target in the test period, so the model would "see" part of the test.
    """
    train = df[df["target_ts_utc"] < fold.test_start]
    test = df[(df["ts_utc"] >= fold.test_start) & (df["ts_utc"] < fold.test_end)]
    return train, test


def regression_metrics(y_true: pd.Series, y_pred: pd.Series, threshold: float) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "exceed_f1": float(f1_score(y_true > threshold, y_pred > threshold, zero_division=0)),
    }


def interval_coverage(y_true: pd.Series, lower: pd.Series, upper: pd.Series) -> float:
    y = np.asarray(y_true, float)
    return float(np.mean((y >= np.asarray(lower)) & (y <= np.asarray(upper))))
