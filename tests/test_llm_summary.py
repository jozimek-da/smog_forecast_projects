import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from smog.llm.summary import (
    DailySummary,
    SummaryError,
    check_faithfulness,
    generate_summary,
)

THRESHOLD = 50.0


@pytest.fixture
def forecast() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": [1, 2, 3],
            "station_name": ["Kraków Bulwarowa", "Zakopane", "Gdańsk"],
            "city": ["Kraków", "Zakopane", "Gdańsk"],
            "q10": [40.0, 30.0, 5.0],
            "q50": [72.3, 45.0, 12.0],
            "q90": [110.0, 61.0, 20.0],
            "target_ts_utc": pd.Timestamp("2026-01-15 11:00", tz="UTC"),
        }
    )


def _summary(**overrides) -> DailySummary:
    data = {
        "headline": "Smog w Krakowie",
        "summary": "...",
        "stations_at_risk": [{"station_id": 1, "station_name": "Kraków Bulwarowa", "q50": 72.3}],
        "possible_exceedances": [2],
        "advice": "...",
    }
    return DailySummary.model_validate({**data, **overrides})


def test_faithful_summary_has_no_issues(forecast):
    assert check_faithfulness(_summary(), forecast, THRESHOLD) == []


def test_detects_hallucinated_number(forecast):
    s = _summary(stations_at_risk=[{"station_id": 1, "station_name": "Kraków", "q50": 95.0}])
    assert any("q50" in issue for issue in check_faithfulness(s, forecast, THRESHOLD))


def test_detects_missing_and_unknown_station(forecast):
    s = _summary(stations_at_risk=[{"station_id": 99, "station_name": "X", "q50": 80.0}])
    issues = check_faithfulness(s, forecast, THRESHOLD)
    assert any("Nieznana" in i for i in issues)
    assert any("Pominięte" in i for i in issues)


def _fake_client(text: str, stop_reason: str = "end_turn") -> MagicMock:
    client = MagicMock()
    client.beta.messages.create.return_value = SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=None,
        content=[SimpleNamespace(type="text", text=text)],
    )
    return client


def test_generate_summary_parses_structured_output(forecast):
    client = _fake_client(json.dumps(_summary().model_dump()))
    result = generate_summary(forecast, "PM10", THRESHOLD, client=client)
    assert result.stations_at_risk[0].station_id == 1

    kwargs = client.beta.messages.create.call_args.kwargs
    assert kwargs["output_config"]["format"]["type"] == "json_schema"
    assert kwargs["fallbacks"] == "default"
    assert "72.3" in kwargs["messages"][0]["content"]


def test_generate_summary_raises_on_refusal(forecast):
    with pytest.raises(SummaryError):
        generate_summary(forecast, "PM10", THRESHOLD, client=_fake_client("", "refusal"))
