"""Features for forecasting concentration `horizon_h` hours ahead.

Rule: a row for time t (origin) may only use information known at time t.
The target is the value at t + horizon_h.
"""

from __future__ import annotations

import pandas as pd

from smog.ingest.weather import WEATHER_COLS

LAGS = (1, 2, 3, 6, 12, 24, 48, 168)
HEATING_MONTHS = (10, 11, 12, 1, 2, 3, 4)

FEATURE_COLS = [
    "station_id",
    "lag_0",
    *(f"lag_{lag}" for lag in LAGS),
    "roll_mean_24",
    "roll_mean_168",
    "roll_std_24",
    "target_hour",
    "target_dow",
    "target_month",
    "heating_season",
]


def make_hourly_panel(measurements: pd.DataFrame) -> pd.DataFrame:
    """Regular hourly grid per station; missing hours become NaN.

    Without it, `shift(24)` would not mean "24 hours earlier" when the data has gaps.
    """
    frames = []
    for station_id, group in measurements.groupby("station_id"):
        series = group.set_index("ts_utc")["value"].sort_index()
        series = series[~series.index.duplicated(keep="last")].asfreq("h")
        frames.append(series.rename("value").to_frame().assign(station_id=station_id))
    return pd.concat(frames).rename_axis("ts_utc").reset_index()


def build_features(
    panel: pd.DataFrame, horizon_h: int, weather: pd.DataFrame | None = None
) -> pd.DataFrame:
    """`weather`: output of `ingest.weather.to_features` - FORECASTS, joined at the target time."""
    df = panel.sort_values(["station_id", "ts_utc"]).reset_index(drop=True)
    by_station = df.groupby("station_id")["value"]

    df["lag_0"] = df["value"]
    for lag in LAGS:
        df[f"lag_{lag}"] = by_station.shift(lag)
    df["roll_mean_24"] = by_station.transform(lambda s: s.rolling(24, min_periods=12).mean())
    df["roll_mean_168"] = by_station.transform(lambda s: s.rolling(168, min_periods=72).mean())
    df["roll_std_24"] = by_station.transform(lambda s: s.rolling(24, min_periods=12).std())

    # Calendar for the forecasted time - it is known in advance, so this is not leakage.
    df["target_ts_utc"] = df["ts_utc"] + pd.Timedelta(hours=horizon_h)
    target_local = df["target_ts_utc"].dt.tz_convert("Europe/Warsaw")
    df["target_hour"] = target_local.dt.hour
    df["target_dow"] = target_local.dt.dayofweek
    df["target_month"] = target_local.dt.month
    df["heating_season"] = target_local.dt.month.isin(HEATING_MONTHS).astype(int)

    # Seasonal baseline: the value one week before the target time.
    df["seasonal_naive"] = by_station.shift(168 - horizon_h) if horizon_h < 168 else pd.NA
    df["target"] = by_station.shift(-horizon_h)

    # Weather at the target time comes from a FORECAST (known at the origin), never from a
    # measurement taken at the target time.
    if weather is not None:
        df = df.merge(
            weather.rename(columns={"ts_utc": "target_ts_utc"}),
            on=["station_id", "target_ts_utc"],
            how="left",
        )
    return df


def to_model_matrix(df: pd.DataFrame, with_weather: bool = True) -> pd.DataFrame:
    """Missing weather columns become NaN, which LightGBM treats as 'unknown'."""
    cols = FEATURE_COLS + (WEATHER_COLS if with_weather else [])
    X = df.reindex(columns=cols).copy()
    X["station_id"] = X["station_id"].astype("category")
    return X
