"""Forecast from the latest data + forecast log (for tracking live accuracy)."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from smog.config import Settings
from smog.features import build_features, make_hourly_panel, to_model_matrix
from smog.ingest import weather
from smog.storage import read_parquet, upsert_parquet


def forecast_log_path(settings: Settings) -> Path:
    return settings.forecasts_dir / "log.parquet"


def predict_latest(settings: Settings) -> pd.DataFrame:
    model_path = settings.models_dir / f"lgbm_{settings.pollutant}_h{settings.horizon_h}.joblib"
    models = joblib.load(model_path)

    panel = make_hourly_panel(read_parquet(settings.measurements_path))
    stations = read_parquet(settings.stations_path)
    live = weather.for_stations(
        stations[stations["station_id"].isin(panel["station_id"].unique())], weather.fetch_live
    )
    df = build_features(panel, settings.horizon_h, weather.to_features(live))
    df = df.dropna(subset=["lag_0"])
    latest = df.loc[df.groupby("station_id")["ts_utc"].idxmax()].reset_index(drop=True)

    X = to_model_matrix(latest)
    out = latest[["station_id", "ts_utc", "target_ts_utc", "lag_0"]].rename(
        columns={"ts_utc": "origin_ts_utc", "lag_0": "current_value"}
    )
    for q, model in models.items():
        out[f"q{int(q * 100)}"] = model.predict(X).clip(min=0)

    out = out.merge(stations, on="station_id", how="left")
    out["pollutant"] = settings.pollutant
    out["model_version"] = model_path.name

    upsert_parquet(out, forecast_log_path(settings), keys=["station_id", "origin_ts_utc"])
    return out


def track_record(settings: Settings) -> pd.DataFrame:
    """Join logged forecasts with the measurements that arrived later."""
    log = read_parquet(forecast_log_path(settings))
    actual = read_parquet(settings.measurements_path)[["station_id", "ts_utc", "value"]]
    merged = log.merge(
        actual.rename(columns={"ts_utc": "target_ts_utc", "value": "actual"}),
        on=["station_id", "target_ts_utc"],
        how="inner",
    ).dropna(subset=["actual"])
    merged["abs_err_model"] = (merged["q50"] - merged["actual"]).abs()
    merged["abs_err_persistence"] = (merged["current_value"] - merged["actual"]).abs()
    merged["in_interval"] = merged["actual"].between(merged["q10"], merged["q90"])
    return merged
