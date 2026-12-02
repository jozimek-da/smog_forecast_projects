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
    O[Open-Meteo<br/>weather forecasts] --> I
    I --> P[(Parquet)]
    P --> F[features + validation<br/>rolling origin]
    F --> M[LightGBM<br/>quantiles q10/q50/q90]
    M -. MLflow .-> E[experiments]
    M --> L[(forecast log)]
    L --> S[message in Polish<br/>template or local LLM]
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
- **Weather forecasts, not weather measurements.** Wind, temperature, humidity, rain and
  pressure at the *target* time come from a forecast issued a day earlier (Open-Meteo Previous
  Runs API), because that is all the model can know when it forecasts live. Training on the
  weather actually measured tomorrow would look better in validation and fail in production.
- **Uncertainty:** quantile regression; the coverage of the 80% interval is reported.
- **Live accuracy:** every forecast is logged *before* the measurement, and the dashboard
  compares it against the value measured later.
- **LLM with a check - and an eval against a baseline.** The numbers become a message in
  Polish in one of two ways: a deterministic template (default, used in the daily job) or a
  local LLM ([Bielik](https://ollama.com/SpeakLeash/bielik-11b-v3.0-instruct), a Polish model,
  served by Ollama - free, no API key). The LLM response has an enforced JSON schema, and a
  deterministic `check_faithfulness` function verifies that it did not make up stations or
  numbers. `smog eval-summaries` measures how often each backend gets the forecast wrong (see
  [Message eval](#message-eval)).
- **Time zones:** current GIOŚ data is in local time (CET/CEST), archival data in fixed UTC+1.
  Everything is normalized to UTC.

## Quick start

Requires Python 3.11+.

**1. Install**

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env
```

**2. Choose stations**

```bash
smog stations --city Kraków
```

Copy the IDs of the stations you want into `.env`, e.g. `SMOG_STATION_IDS=400,401`.

**3. Download history and train**

```bash
smog backfill --days 730   # slow: the GIOŚ archive allows 2 requests/min (~20 min per station)
smog weather --days 730    # archived weather forecasts for the same stations (seconds)
smog train                 # validation + model; browse results with `mlflow ui`
```

**4. Forecast and view the results**

```bash
smog pipeline                    # fetch latest data -> forecast -> message (template)
streamlit run app/dashboard.py   # http://localhost:8501
```

**5. (Optional) Message from a local LLM**

Install [Ollama](https://ollama.com/download) (or `docker compose --profile llm up -d ollama`),
then:

```bash
ollama pull SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M   # ~6.7 GB; needs ~8 GB of RAM
smog summarize --backend ollama
smog eval-summaries --last 30                            # template vs LLM, see below
```

With less memory, use `SpeakLeash/bielik-4.5b-v3.0-instruct:Q8_0` (set `SMOG_OLLAMA_MODEL`).
To use the LLM by default, set `SMOG_SUMMARY_BACKEND=ollama`.

The `Makefile` has shortcuts for the common commands (`make test`, `make dashboard`, `make api`).

**Docker (optional).** After steps 2–3, `docker compose up --build` starts the dashboard
(:8501), API (:8000) and MLflow (:5000), using `data/` and `models/` from your machine.

## Results

PM10, 24 hours ahead, three automatic GIOŚ stations in Kraków (Al. Krasińskiego, ul. Bujaka,
ul. Bulwarowa), hourly data Dec 2024 – Dec 2026. Rolling-origin validation: 12 consecutive
30-day test windows covering Dec 2025 – Nov 2026, each model trained only on data whose target
was known before its window. Units: µg/m³. Per-window results: `data/eval/model_comparison_folds.csv`.

| Model | MAE | RMSE | Exceedance F1 (> 50) | 80% interval coverage |
|---|---|---|---|---|
| Persistence (tomorrow = now) | 12.50 | 17.45 | **0.29** | – |
| Seasonal naive (a week earlier) | 17.84 | 23.97 | 0.18 | – |
| LightGBM, no weather | 12.18 | 16.97 | 0.13 | – |
| **LightGBM + weather forecast** | **10.01** | **14.20** | 0.20 | 0.65 |

Heating season only (Oct – Mar windows), when smog actually happens:

| Model | MAE | RMSE | Exceedance F1 | 80% interval coverage |
|---|---|---|---|---|
| Persistence | 17.44 | 24.38 | **0.42** | – |
| Seasonal naive | 25.80 | 34.56 | 0.30 | – |
| LightGBM, no weather | 17.75 | 24.81 | 0.25 | – |
| **LightGBM + weather forecast** | **14.39** | **20.51** | 0.38 | 0.61 |

What this says:

- **The weather forecast is what makes the model useful.** Without it LightGBM barely beats
  "tomorrow like today" (12.18 vs 12.50); with it the error drops by about 20%, and it is the
  best model in every one of the 12 windows.
- **It still misses exceedances.** The median forecast (q50) is pulled towards typical values,
  so it under-predicts peaks and raises fewer alarms than persistence. Warning on the median is
  the wrong decision rule - next step is to warn on a higher quantile and choose it by the cost
  of a missed episode vs. a false alarm.
- **The interval is too narrow:** 65% of measurements fall inside the "80%" interval (61% in
  winter). It needs calibration (e.g. conformal adjustment on recent errors) before it is
  shown to residents as "80%".

## Message eval

`smog eval-summaries` generates a message for each of the last N forecasts with every backend
and runs `check_faithfulness` on it. Per-message results go to `data/eval/summary_eval.csv`.

| Backend | Messages | Faithful | Failed (no valid JSON) | Mean latency |
|---|---|---|---|---|
| template | – | – | – | – |
| ollama: Bielik 11B v3.0 Q4_K_M | – | – | – | – |

*To be filled in after running the eval.* The template is faithful by construction - it is the
baseline the LLM has to justify itself against (fluency vs. risk of a wrong number).

## Structure

```
src/smog/
  ingest/gios.py    GIOŚ API client (pagination, limits, time zones)
  ingest/imgw.py    IMGW synoptic data
  ingest/weather.py Open-Meteo weather forecasts (archived and live)
  features.py       hourly grid, lags, rolling statistics, calendar
  validation.py     rolling origin, metrics, interval coverage
  train.py          baselines vs LightGBM, MLflow
  predict.py        forecast + log + live accuracy
  llm/summary.py    message: template or local LLM (Ollama) + faithfulness check
  llm/evaluate.py   eval of the message backends
  api.py            FastAPI
app/dashboard.py    Streamlit
.github/workflows/  CI + daily job
```

## Roadmap

- [ ] Backfill 2 years for 10–30 stations (done for 3), EDA (gaps, seasonality, episodes)
- [x] Baseline results in the README
- [x] Weather **forecasts** for the target time (Open-Meteo, issued a day earlier)
- [ ] Exceedance warning on an upper quantile; calibrate the 80% interval
- [ ] Lagged weather observations (IMGW), mapped to the nearest station
- [ ] Comparison with the IOŚ-PIB forecast (`api.prognozy.ios.edu.pl`)
- [ ] Error analysis: stations, seasons, smog episodes
- [ ] Exceedance decision: threshold selection, cost of a false alarm
- [ ] Deploy the dashboard (e.g. Streamlit Community Cloud) and a daily job
- [ ] Run `smog eval-summaries` and fill in the [Message eval](#message-eval) table
- [ ] A "Limitations and what I didn't do" section

## Limitations

- GIOŚ measurements are not verified in real time and may change; we compare forecasts against
  the data available at the given moment.
- The daily threshold (50 µg/m³ for PM10) is compared against an hourly forecast, which is a
  simplification.
- Weather comes from the grid point nearest each station, not from a local measurement. Boundary
  layer height and upper-air temperature (the inversions behind winter smog) are not in the
  Previous Runs API, so the model only sees their surface symptoms (low wind, cold, high pressure).
- "Forecast issued a day earlier" is an approximation of the forecast available at the origin:
  the exact lead time varies by a few hours with the weather model's run schedule.
- This is an educational project, not an official air quality forecast.

## Data sources

- Chief Inspectorate of Environmental Protection: [GIOŚ API](https://powietrze.gios.gov.pl/pjp/content/api)
- The data originates from the Institute of Meteorology and Water Management – National Research
  Institute ([danepubliczne.imgw.pl](https://danepubliczne.imgw.pl)). The data has been processed.
- Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
