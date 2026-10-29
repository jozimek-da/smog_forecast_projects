import numpy as np
import pandas as pd
import pytest

from smog.features import build_features, make_hourly_panel
from smog.validation import Fold, rolling_origin_folds, split


@pytest.fixture
def measurements() -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=24 * 30, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    frames = [
        pd.DataFrame({"station_id": sid, "ts_utc": ts, "value": rng.gamma(2, 15, len(ts))})
        for sid in (1, 2)
    ]
    df = pd.concat(frames, ignore_index=True)
    return df.drop(index=[5, 6, 7])  # gap in the data


def test_panel_fills_gaps_with_nan(measurements):
    panel = make_hourly_panel(measurements)
    station = panel[panel["station_id"] == 1]
    assert len(station) == 24 * 30
    assert station["value"].isna().sum() == 3


def test_lags_respect_time_not_row_position(measurements):
    df = build_features(make_hourly_panel(measurements), horizon_h=24)
    station = df[df["station_id"] == 1].set_index("ts_utc")
    t = station.index[100]
    assert station.loc[t, "lag_24"] == station.loc[t - pd.Timedelta(hours=24), "value"]
    assert station.loc[t, "target"] == station.loc[t + pd.Timedelta(hours=24), "value"]


def test_no_lag_reaches_into_future(measurements):
    df = build_features(make_hourly_panel(measurements), horizon_h=24)
    station = df[df["station_id"] == 1].reset_index(drop=True)
    # Changing a future value must not change the features at time t.
    modified = make_hourly_panel(measurements)
    mask = (modified["station_id"] == 1) & (modified["ts_utc"] > station["ts_utc"][200])
    modified.loc[mask, "value"] = 9999
    df2 = build_features(modified, horizon_h=24)
    station2 = df2[df2["station_id"] == 1].reset_index(drop=True)
    feature_cols = [c for c in df.columns if c.startswith(("lag_", "roll_"))]
    pd.testing.assert_frame_equal(
        station.loc[:200, feature_cols], station2.loc[:200, feature_cols]
    )


def test_split_excludes_rows_whose_target_is_in_test_period(measurements):
    df = build_features(make_hourly_panel(measurements), horizon_h=24)
    fold = Fold(
        test_start=pd.Timestamp("2025-01-20", tz="UTC"),
        test_end=pd.Timestamp("2025-01-25", tz="UTC"),
    )
    train, test = split(df, fold)
    assert train["target_ts_utc"].max() < fold.test_start
    assert train["ts_utc"].max() < fold.test_start - pd.Timedelta(hours=23)
    assert test["ts_utc"].min() >= fold.test_start


def test_rolling_origin_folds_are_consecutive(measurements):
    folds = rolling_origin_folds(measurements["ts_utc"], n_folds=3, test_days=5)
    assert len(folds) == 3
    for a, b in zip(folds, folds[1:], strict=False):
        assert a.test_end == b.test_start
