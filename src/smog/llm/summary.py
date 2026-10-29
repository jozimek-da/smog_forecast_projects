"""Podsumowanie prognozy w języku polskim generowane przez Claude.

LLM nie prognozuje - tylko opisuje wynik modelu ML. Dlatego:
- dostaje wyłącznie ustrukturyzowane liczby,
- zwraca JSON zgodny ze schematem (structured outputs),
- wynik jest sprawdzany deterministycznie (`check_faithfulness`), zanim trafi na dashboard.
"""

from __future__ import annotations

import json

import anthropic
import pandas as pd
from pydantic import BaseModel

SYSTEM_PROMPT = """\
Piszesz krótkie komunikaty dla mieszkańców o prognozowanej jakości powietrza w Polsce.
Dostajesz prognozę modelu uczenia maszynowego w formacie JSON. Dla każdej stacji masz
medianę prognozy (q50) i przedział 80% (q10-q90) stężenia w µg/m³ oraz próg normy.

Zasady:
- Używaj wyłącznie stacji i liczb z danych wejściowych. Nie podawaj przyczyn ani faktów,
  których nie ma w danych.
- stations_at_risk: dokładnie te stacje, dla których q50 przekracza próg, z wartością q50
  przepisaną z danych.
- possible_exceedances: identyfikatory stacji, dla których q50 nie przekracza progu,
  ale q90 tak.
- Napisz w podsumowaniu, że to prognoza modelu, a nie oficjalny komunikat GIOŚ.
- Pisz prostym językiem, bez żargonu, maksymalnie 5 zdań w polu summary."""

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

# Fallback po stronie serwera: gdy model odmówi (safety classifier), API ponawia
# zapytanie na innym modelu. Dostępny dla modeli z tej listy.
FALLBACK_MODELS = {"claude-opus-5", "claude-fable-5", "claude-fable-5-1"}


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
    target = forecast["target_ts_utc"].max().tz_convert("Europe/Warsaw")
    return json.dumps(
        {
            "pollutant": pollutant,
            "threshold_ug_m3": threshold,
            "forecast_for_local_time": f"{target:%Y-%m-%d %H:%M}",
            "stations": stations,
        },
        ensure_ascii=False,
        indent=2,
    )


def generate_summary(
    forecast: pd.DataFrame,
    pollutant: str,
    threshold: float,
    model: str = "claude-opus-5",
    client: anthropic.Anthropic | None = None,
) -> DailySummary:
    client = client or anthropic.Anthropic()
    extra: dict = {}
    if model in FALLBACK_MODELS:
        extra = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        # Zadanie jest proste, więc niski effort wystarcza i obniża koszt.
        output_config={
            "effort": "low",
            "format": {"type": "json_schema", "schema": SUMMARY_SCHEMA},
        },
        messages=[
            {
                "role": "user",
                "content": "Przygotuj komunikat na podstawie prognozy:\n"
                + forecast_payload(forecast, pollutant, threshold),
            }
        ],
        **extra,
    )

    if response.stop_reason == "refusal":
        raise SummaryError(f"Model odmówił odpowiedzi: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise SummaryError("Odpowiedź ucięta (max_tokens).")
    text = next(block.text for block in response.content if block.type == "text")
    return DailySummary.model_validate_json(text)


def check_faithfulness(
    summary: DailySummary, forecast: pd.DataFrame, threshold: float, tol: float = 0.5
) -> list[str]:
    """Deterministyczna kontrola, czy LLM nie "zmyślił" stacji ani liczb.

    Zwraca listę problemów; pusta lista = podsumowanie zgodne z prognozą.
    """
    issues = []
    by_id = forecast.set_index("station_id")
    expected_risk = set(by_id.index[by_id["q50"] > threshold])
    expected_possible = set(by_id.index[(by_id["q50"] <= threshold) & (by_id["q90"] > threshold)])

    reported_risk = {s.station_id for s in summary.stations_at_risk}
    for s in summary.stations_at_risk:
        if s.station_id not in by_id.index:
            issues.append(f"Nieznana stacja w stations_at_risk: {s.station_id}")
        elif abs(s.q50 - by_id.loc[s.station_id, "q50"]) > tol:
            issues.append(f"Stacja {s.station_id}: q50={s.q50}, a w prognozie "
                          f"{by_id.loc[s.station_id, 'q50']:.1f}")
    if missing := expected_risk - reported_risk:
        issues.append(f"Pominięte stacje z przekroczeniem: {sorted(missing)}")
    if extra := (reported_risk & set(by_id.index)) - expected_risk:
        issues.append(f"Stacje bez przekroczenia oznaczone jako zagrożone: {sorted(extra)}")
    if (possible := set(summary.possible_exceedances)) != expected_possible:
        issues.append(
            f"possible_exceedances {sorted(possible)} != oczekiwane {sorted(expected_possible)}"
        )
    return issues
