"""Training: comparison with baselines in chronological validation + final model.

Model: LightGBM with quantile regression (q10, q50, q90) -> point forecast and 80% interval.
"""

from __future__ import annotations

import joblib
import mlflow
import pandas as pd
from lightgbm import LGBMRegressor

from smog.config import Settings
from smog.features import build_features, make_hourly_panel, to_model_matrix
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
    df = build_features(panel, settings.horizon_h)
    # Compare models on the same rows: both the target and the current measurement must exist.
    return df.dropna(subset=["target", "lag_0"]).reset_index(drop=True)


def fit_quantile_models(train: pd.DataFrame) -> dict[float, LGBMRegressor]:
    X = to_model_matrix(train)
    return {
        q: LGBMRegressor(objective="quantile", alpha=q, **LGBM_PARAMS).fit(X, train["target"])
        for q in QUANTILES
    }


def evaluate(df: pd.DataFrame, settings: Settings, n_folds: int = 4, test_days: int = 14) -> pd.DataFrame:
    rows = []
    for i, fold in enumerate(rolling_origin_folds(df["ts_utc"], n_folds, test_days)):
        train, test = split(df, fold)
        if train.empty or test.empty:
            continue
        models = fit_quantile_models(train)
        X_test = to_model_matrix(test)
        preds = {q: m.predict(X_test) for q, m in models.items()}

        candidates = {
            "persistence": test["lag_0"],
            "seasonal_naive": test["seasonal_naive"].fillna(test["lag_0"]),
            "lgbm_q50": preds[0.5],
        }
        for name, y_pred in candidates.items():
            metrics = regression_metrics(test["target"], y_pred, settings.threshold)
            rows.append({"fold": i, "model": name, **metrics})
        rows[-1]["coverage_80"] = interval_coverage(test["target"], preds[0.1], preds[0.9])
    return pd.DataFrame(rows)


def main(settings: Settings) -> pd.DataFrame:
    df = load_training_frame(settings)
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment(f"smog-{settings.pollutant}-h{settings.horizon_h}")

    with mlflow.start_run():
        mlflow.log_params({**LGBM_PARAMS, "horizon_h": settings.horizon_h, "n_rows": len(df)})
        results = evaluate(df, settings)
        summary = results.groupby("model").mean(numeric_only=True).drop(columns="fold")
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
