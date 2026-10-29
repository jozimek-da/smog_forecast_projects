"""REST API: najnowsza prognoza i podsumowanie. Uruchom: uvicorn smog.api:app"""

from __future__ import annotations

import json

import pandas as pd
from fastapi import FastAPI, HTTPException

from smog.config import get_settings
from smog.predict import forecast_log_path

app = FastAPI(title="Smog forecast")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/forecast/latest")
def latest_forecast() -> list[dict]:
    path = forecast_log_path(get_settings())
    if not path.exists():
        raise HTTPException(404, "Brak prognoz - uruchom `smog predict`.")
    log = pd.read_parquet(path)
    latest = log[log["origin_ts_utc"] == log["origin_ts_utc"].max()]
    return json.loads(latest.to_json(orient="records", date_format="iso"))


@app.get("/summary/latest")
def latest_summary() -> dict:
    files = sorted(get_settings().summaries_dir.glob("summary_*.json"))
    if not files:
        raise HTTPException(404, "Brak podsumowań - uruchom `smog summarize`.")
    return json.loads(files[-1].read_text(encoding="utf-8"))
