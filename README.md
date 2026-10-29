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

- [ ] Backfill 2 years for 10–30 stations, EDA (gaps, seasonality, episodes)
- [ ] Baseline results in the README
- [ ] Weather features: IMGW observations (lagged) and weather **forecasts** for the target time
- [ ] Map GIOŚ stations to the nearest IMGW station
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
- This is an educational project, not an official air quality forecast.

## Data sources

- Chief Inspectorate of Environmental Protection: [GIOŚ API](https://powietrze.gios.gov.pl/pjp/content/api)
- The data originates from the Institute of Meteorology and Water Management – National Research
  Institute ([danepubliczne.imgw.pl](https://danepubliczne.imgw.pl)). The data has been processed.
