"""Training: comparison with baselines in chronological validation + final model.

Model: LightGBM with quantile regression (q10, q50, q90) -> point forecast and 80% interval.
The same model without weather features is evaluated too, to show what the weather
forecast adds.
"""

from __future__ import annotations

import joblib
import mlflow
import pandas as pd
from lightgbm import LGBMRegressor

from smog.config import Settings
from smog.features import build_features, make_hourly_panel, to_model_matrix
from smog.ingest.weather import to_features
from smog.storage import read_parquet
from smog.validation import (
    interval_coverage,
    regression_metrics,
    rolling_origin_folds,
    split,
)

QUANTILES = (0.1, 0.5, 0.9)
LGBM_PARAMS = {"n_estimators": 500, "learning_rate": 0.05, "num_leaves": 31, "verbose": -1}


def load_training_frame(settings: Settings) -> pd.DataFrame:
    panel = make_hourly_panel(read_parquet(settings.measurements_path))
    weather = to_features(read_parquet(settings.weather_history_path))
    df = build_features(panel, settings.horizon_h, weather)
    # Compare models on the same rows: both the target and the current measurement must exist.
    return df.dropna(subset=["target", "lag_0"]).reset_index(drop=True)


def fit_quantile_models(
    train: pd.DataFrame, with_weather: bool = True, quantiles: tuple[float, ...] = QUANTILES
) -> dict[float, LGBMRegressor]:
    X = to_model_matrix(train, with_weather)
    return {
        q: LGBMRegressor(objective="quantile", alpha=q, **LGBM_PARAMS).fit(X, train["target"])
        for q in quantiles
    }


def evaluate(
    df: pd.DataFrame, settings: Settings, n_folds: int = 12, test_days: int = 30
) -> pd.DataFrame:
    """12 consecutive 30-day test windows: one year, so every season is in the score."""
    rows = []
    for i, fold in enumerate(rolling_origin_folds(df["ts_utc"], n_folds, test_days)):
        train, test = split(df, fold)
        if train.empty or test.empty:
            continue
        models = fit_quantile_models(train)
        preds = {q: m.predict(to_model_matrix(test)) for q, m in models.items()}
        no_weather = fit_quantile_models(train, with_weather=False, quantiles=(0.5,))[0.5]

        candidates = {
            "persistence": test["lag_0"],
            "seasonal_naive": test["seasonal_naive"].fillna(test["lag_0"]),
            "lgbm_no_weather": no_weather.predict(to_model_matrix(test, with_weather=False)),
            "lgbm_weather": preds[0.5],
        }
        for name, y_pred in candidates.items():
            metrics = regression_metrics(test["target"], y_pred, settings.threshold)
            rows.append({"fold": i, "test_start": fold.test_start, "model": name, **metrics})
        rows[-1]["coverage_80"] = interval_coverage(test["target"], preds[0.1], preds[0.9])
    return pd.DataFrame(rows)


def main(settings: Settings) -> pd.DataFrame:
    df = load_training_frame(settings)
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment(f"smog-{settings.pollutant}-h{settings.horizon_h}")

    with mlflow.start_run():
        mlflow.log_params({**LGBM_PARAMS, "horizon_h": settings.horizon_h, "n_rows": len(df)})
        results = evaluate(df, settings)
        settings.eval_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(settings.eval_dir / "model_comparison_folds.csv", index=False)
        summary = results.groupby("model", sort=False).mean(numeric_only=True).drop(columns="fold")
        for model_name, metrics in summary.iterrows():
            for metric, value in metrics.dropna().items():
                mlflow.log_metric(f"{model_name}.{metric}", value)

        models = fit_quantile_models(df)
        settings.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = settings.models_dir / f"lgbm_{settings.pollutant}_h{settings.horizon_h}.joblib"
        joblib.dump(models, model_path)
        mlflow.log_artifact(str(model_path))

    print(summary.round(2).to_string())
    return summary
