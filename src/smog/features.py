"""Cechy do prognozy stężenia na `horizon_h` godzin naprzód.

Zasada: w wierszu dla chwili t (origin) wolno używać tylko informacji znanych w chwili t.
Cel (target) to wartość w t + horizon_h.
"""

from __future__ import annotations

import pandas as pd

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
    """Regularna siatka godzinowa per stacja; brakujące godziny jako NaN.

    Bez tego `shift(24)` nie oznaczałby "24 godziny wcześniej" przy lukach w danych.
    """
    frames = []
    for station_id, group in measurements.groupby("station_id"):
        series = group.set_index("ts_utc")["value"].sort_index()
        series = series[~series.index.duplicated(keep="last")].asfreq("h")
        frames.append(series.rename("value").to_frame().assign(station_id=station_id))
    return pd.concat(frames).rename_axis("ts_utc").reset_index()


def build_features(panel: pd.DataFrame, horizon_h: int) -> pd.DataFrame:
    df = panel.sort_values(["station_id", "ts_utc"]).reset_index(drop=True)
    by_station = df.groupby("station_id")["value"]

    df["lag_0"] = df["value"]
    for lag in LAGS:
        df[f"lag_{lag}"] = by_station.shift(lag)
    df["roll_mean_24"] = by_station.transform(lambda s: s.rolling(24, min_periods=12).mean())
    df["roll_mean_168"] = by_station.transform(lambda s: s.rolling(168, min_periods=72).mean())
    df["roll_std_24"] = by_station.transform(lambda s: s.rolling(24, min_periods=12).std())

    # Kalendarz dla chwili, którą prognozujemy - jest znany z góry, więc to nie przeciek.
    df["target_ts_utc"] = df["ts_utc"] + pd.Timedelta(hours=horizon_h)
    target_local = df["target_ts_utc"].dt.tz_convert("Europe/Warsaw")
    df["target_hour"] = target_local.dt.hour
    df["target_dow"] = target_local.dt.dayofweek
    df["target_month"] = target_local.dt.month
    df["heating_season"] = target_local.dt.month.isin(HEATING_MONTHS).astype(int)

    # Baseline sezonowy: wartość sprzed tygodnia względem chwili docelowej.
    df["seasonal_naive"] = by_station.shift(168 - horizon_h) if horizon_h < 168 else pd.NA
    df["target"] = by_station.shift(-horizon_h)

    # TODO: cechy pogodowe. Obserwacje IMGW z chwili t są dozwolone (opóźnione);
    # pogoda z chwili docelowej musi pochodzić z PROGNOZY pogody, nie z pomiaru.
    return df


def to_model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURE_COLS].copy()
    X["station_id"] = X["station_id"].astype("category")
    return X
