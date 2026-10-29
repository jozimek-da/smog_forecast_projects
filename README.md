# Smog forecast for Poland 🌫️

## Problem

Smog episodes in Poland are only partly predictable, and official announcements tend to be
generic. The project answers the question: *what pollutant concentration will there be tomorrow
at this time near a specific station, and how confident are we about it?* The answer takes the
form of a forecast with an uncertainty interval and a short message for residents.

## Architecture

```mermaid
flowchart LR
    G[GIOŚ API<br/>PM measurements] --> I[ingest]
    W[IMGW API<br/>synoptic data] --> I
    I --> P[(Parquet)]
    P --> F[features + validation<br/>rolling origin]
    F --> M[LightGBM<br/>quantiles q10/q50/q90]
    M -. MLflow .-> E[experiments]
    M --> L[(forecast log)]
    L --> S[Claude<br/>PL message]
    S --> C{faithfulness<br/>check}
    L --> D[Streamlit<br/>dashboard]
    C --> D
    L --> A[FastAPI]
```

## What's interesting here

- **Validation without data leakage.** Only rows whose *target* was known before the start of
  the test period reach training (`validation.split`). Tests verify that changing future data
  does not change the features.
- **Honest baselines:** persistence ("tomorrow like today"), seasonal naive (a week earlier),
  and eventually the official IOŚ-PIB forecast.
- **Uncertainty:** quantile regression; the coverage of the 80% interval is reported.
- **Live accuracy:** every forecast is logged *before* the measurement, and the dashboard
  compares it against the value measured later.
- **LLM with a check:** Claude turns the numbers into a message in Polish. The response has an
  enforced JSON schema, and a deterministic `check_faithfulness` function verifies that the
  model did not make up stations or numbers. The check results are visible on the dashboard.
- **Time zones:** current GIOŚ data is in local time (CET/CEST), archival data in fixed UTC+1.
  Everything is normalized to UTC.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env

smog stations --city Kraków     # pick stations -> SMOG_STATION_IDS in .env
smog backfill --days 730        # history from the archive (API limit: 2 requests/min)
smog train                      # validation + model; results in MLflow (mlflow ui)
smog pipeline                   # ingest -> forecast -> LLM message
streamlit run app/dashboard.py
```

Docker: `docker compose up --build` (dashboard :8501, API :8000, MLflow :5000).

## Structure

```
src/smog/
  ingest/gios.py    GIOŚ API client (pagination, limits, time zones)
  ingest/imgw.py    IMGW synoptic data
  features.py       hourly grid, lags, rolling statistics, calendar
  validation.py     rolling origin, metrics, interval coverage
  train.py          baselines vs LightGBM, MLflow
  predict.py        forecast + log + live accuracy
  llm/summary.py    message from Claude + faithfulness check
  api.py            FastAPI
app/dashboard.py    Streamlit
.github/workflows/  CI + daily job
```

## Roadmap

- [ ] Backfill 2 years for 10–30 stations, EDA (gaps, seasonality, episodes)
- [ ] Baseline results in the README
- [ ] Weather features: IMGW observations (lagged) and weather **forecasts** for the target time
- [ ] Map GIOŚ stations to the nearest IMGW station
- [ ] Comparison with the IOŚ-PIB forecast (`api.prognozy.ios.edu.pl`)
- [ ] Error analysis: stations, seasons, smog episodes
- [ ] Exceedance decision: threshold selection, cost of a false alarm
- [ ] Deploy the dashboard (e.g. Streamlit Community Cloud) and a daily job
- [ ] Eval of LLM messages: share of summaries with no issues from `check_faithfulness`
- [ ] A "Limitations and what I didn't do" section

## Limitations

- GIOŚ measurements are not verified in real time and may change; we compare forecasts against
  the data available at the given moment.
- The daily threshold (50 µg/m³ for PM10) is compared against an hourly forecast, which is a
  simplification.
- This is an educational project, not an official air quality forecast.

## Data sources

- Chief Inspectorate of Environmental Protection: [GIOŚ API](https://powietrze.gios.gov.pl/pjp/content/api)
- The data originates from the Institute of Meteorology and Water Management – National Research
  Institute ([danepubliczne.imgw.pl](https://danepubliczne.imgw.pl)). The data has been processed.
