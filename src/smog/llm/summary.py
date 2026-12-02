"""Forecast summary in Polish for residents.

Two backends, both free and without API keys:
- "template": deterministic rules - always faithful to the forecast, used in CI,
- "ollama": a local LLM (default: Bielik, a Polish model) served by Ollama.

The LLM does not forecast - it only describes the ML model's output. Therefore:
- it receives only structured numbers,
- it returns JSON matching a schema (structured outputs),
- the result is checked deterministically (`check_faithfulness`) before reaching the dashboard.
"""

from __future__ import annotations

import json

import pandas as pd
import requests
from pydantic import BaseModel, ValidationError

BACKENDS = ("template", "ollama")
DEFAULT_OLLAMA_MODEL = "SpeakLeash/bielik-11b-v3.0-instruct:Q4_K_M"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

SYSTEM_PROMPT = """\
You write short air quality messages for residents of Poland.
You receive a machine learning forecast as JSON. For each station it contains the median
forecast (q50) and the 80% interval (q10-q90) of the concentration in µg/m³, plus the
threshold of the air quality standard.

Rules:
- Write all text fields in Polish, in plain language, without jargon.
- Use only the stations and numbers from the input. Do not mention causes or facts that are
  not in the data.
- stations_at_risk: exactly the stations whose q50 is above the threshold, with q50 copied
  from the input.
- possible_exceedances: IDs of the stations whose q50 is not above the threshold but q90 is.
- In the summary, say that this is a model forecast, not an official GIOŚ announcement.
- The summary field has at most 5 sentences."""

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "headline": {"type": "string"},
        "summary": {"type": "string"},
        "stations_at_risk": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "station_id": {"type": "integer"},
                    "station_name": {"type": "string"},
                    "q50": {"type": "number"},
                },
                "required": ["station_id", "station_name", "q50"],
                "additionalProperties": False,
            },
        },
        "possible_exceedances": {"type": "array", "items": {"type": "integer"}},
        "advice": {"type": "string"},
    },
    "required": ["headline", "summary", "stations_at_risk", "possible_exceedances", "advice"],
    "additionalProperties": False,
}


class StationRisk(BaseModel):
    station_id: int
    station_name: str
    q50: float


class DailySummary(BaseModel):
    headline: str
    summary: str
    stations_at_risk: list[StationRisk]
    possible_exceedances: list[int]
    advice: str


class SummaryError(RuntimeError):
    pass


def forecast_payload(forecast: pd.DataFrame, pollutant: str, threshold: float) -> str:
    stations = [
        {
            "station_id": int(row.station_id),
            "station_name": str(row.station_name),
            "city": str(row.city),
            "q10": round(float(row.q10), 1),
            "q50": round(float(row.q50), 1),
            "q90": round(float(row.q90), 1),
        }
        for row in forecast.sort_values("station_id").itertuples()
    ]
    return json.dumps(
        {
            "pollutant": pollutant,
            "threshold_ug_m3": threshold,
            "forecast_for_local_time": f"{_target_local(forecast):%Y-%m-%d %H:%M}",
            "stations": stations,
        },
        ensure_ascii=False,
        indent=2,
    )


def _target_local(forecast: pd.DataFrame) -> pd.Timestamp:
    return forecast["target_ts_utc"].max().tz_convert("Europe/Warsaw")


def _risk_masks(forecast: pd.DataFrame, threshold: float) -> tuple[pd.Series, pd.Series]:
    at_risk = forecast["q50"] > threshold
    possible = ~at_risk & (forecast["q90"] > threshold)
    return at_risk, possible


def template_summary(forecast: pd.DataFrame, pollutant: str, threshold: float) -> DailySummary:
    """Rule-based message: no LLM, faithful to the forecast by construction."""
    at_risk_mask, possible_mask = _risk_masks(forecast, threshold)
    at_risk = forecast[at_risk_mask].sort_values("q50", ascending=False)
    possible = forecast[possible_mask].sort_values("station_id")
    when = f"{_target_local(forecast):%d.%m, godz. %H:%M}"
    n_total = len(forecast)

    if len(at_risk):
        headline = (
            f"Prognozowane przekroczenie normy {pollutant} na {len(at_risk)} z {n_total} stacji"
        )
        worst = at_risk.iloc[0]
        details = (
            f"Najwyższe stężenie: {worst.station_name} - ok. {worst.q50:.0f} µg/m³ "
            f"(przedział 80%: {worst.q10:.0f}-{worst.q90:.0f} µg/m³)."
        )
        advice = (
            "Ogranicz aktywność na zewnątrz, zwłaszcza dzieci, osoby starsze "
            "i osoby z chorobami układu oddechowego."
        )
    elif len(possible):
        headline = f"Możliwe przekroczenie normy {pollutant} na {len(possible)} z {n_total} stacji"
        details = "Mediana prognozy jest poniżej normy, ale górna granica przedziału ją przekracza."
        advice = "Przed wyjściem z domu sprawdź bieżące pomiary."
    else:
        headline = f"Brak prognozowanych przekroczeń normy {pollutant}"
        details = f"Na wszystkich {n_total} stacjach prognoza mieści się poniżej normy."
        advice = "Nie ma potrzeby zmiany planów."

    summary = (
        f"Prognoza na {when} (norma: {threshold:.0f} µg/m³). {details} "
        "To prognoza modelu uczenia maszynowego, a nie oficjalny komunikat GIOŚ."
    )
    return DailySummary(
        headline=headline,
        summary=summary,
        stations_at_risk=[
            StationRisk(
                station_id=int(r.station_id),
                station_name=str(r.station_name),
                q50=round(float(r.q50), 1),
            )
            for r in at_risk.itertuples()
        ],
        possible_exceedances=[int(s) for s in possible["station_id"]],
        advice=advice,
    )


def ollama_summary(
    forecast: pd.DataFrame,
    pollutant: str,
    threshold: float,
    model: str = DEFAULT_OLLAMA_MODEL,
    host: str = DEFAULT_OLLAMA_HOST,
    session: requests.Session | None = None,
    timeout_s: float = 600,
) -> DailySummary:
    """Message from a local LLM via the Ollama REST API (`ollama serve`)."""
    session = session or requests.Session()
    try:
        response = session.post(
            f"{host.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": "Write the message based on this forecast:\n"
                        + forecast_payload(forecast, pollutant, threshold),
                    },
                ],
                # Ollama constrains decoding to this JSON schema (structured outputs).
                "format": SUMMARY_SCHEMA,
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=timeout_s,
        )
        response.raise_for_status()
    except requests.ConnectionError as e:
        raise SummaryError(f"Brak połączenia z Ollama ({host}). Czy działa `ollama serve`?") from e
    except requests.HTTPError as e:
        raise SummaryError(f"Ollama zwróciła błąd: {response.text}") from e

    body = response.json()
    if body.get("done_reason") == "length":
        raise SummaryError("Odpowiedź ucięta (limit długości).")
    try:
        return DailySummary.model_validate_json(body["message"]["content"])
    except ValidationError as e:
        raise SummaryError(f"Odpowiedź niezgodna ze schematem: {e}") from e


def generate_summary(
    forecast: pd.DataFrame,
    pollutant: str,
    threshold: float,
    backend: str = "template",
    **ollama_kwargs,
) -> DailySummary:
    if backend == "template":
        return template_summary(forecast, pollutant, threshold)
    if backend == "ollama":
        return ollama_summary(forecast, pollutant, threshold, **ollama_kwargs)
    raise ValueError(f"Nieznany backend: {backend!r} (dostępne: {', '.join(BACKENDS)})")


def check_faithfulness(
    summary: DailySummary, forecast: pd.DataFrame, threshold: float, tol: float = 0.5
) -> list[str]:
    """Deterministic check that the LLM did not "make up" stations or numbers.

    Returns a list of issues; an empty list means the summary matches the forecast.
    """
    issues = []
    by_id = forecast.set_index("station_id")
    at_risk_mask, possible_mask = _risk_masks(by_id, threshold)
    expected_risk = set(by_id.index[at_risk_mask])
    expected_possible = set(by_id.index[possible_mask])

    reported_risk = {s.station_id for s in summary.stations_at_risk}
    for s in summary.stations_at_risk:
        if s.station_id not in by_id.index:
            issues.append(f"Nieznana stacja w stations_at_risk: {s.station_id}")
        elif abs(s.q50 - by_id.loc[s.station_id, "q50"]) > tol:
            issues.append(
                f"Stacja {s.station_id}: q50={s.q50}, a w prognozie "
                f"{by_id.loc[s.station_id, 'q50']:.1f}"
            )
    if missing := expected_risk - reported_risk:
        issues.append(f"Pominięte stacje z przekroczeniem: {sorted(missing)}")
    if extra := (reported_risk & set(by_id.index)) - expected_risk:
        issues.append(f"Stacje bez przekroczenia oznaczone jako zagrożone: {sorted(extra)}")
    if (possible := set(summary.possible_exceedances)) != expected_possible:
        issues.append(
            f"possible_exceedances {sorted(possible)} != oczekiwane {sorted(expected_possible)}"
        )
    return issues
