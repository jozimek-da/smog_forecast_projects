import json
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

from smog.llm.evaluate import eval_report, evaluate_backends
from smog.llm.summary import (
    SUMMARY_SCHEMA,
    DailySummary,
    SummaryError,
    check_faithfulness,
    generate_summary,
    ollama_summary,
    template_summary,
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


def test_template_is_faithful(forecast):
    s = template_summary(forecast, "PM10", THRESHOLD)
    assert check_faithfulness(s, forecast, THRESHOLD) == []
    assert "Kraków Bulwarowa" in s.summary
    assert "GIOŚ" in s.summary


@pytest.mark.parametrize(
    ("q50", "q90", "expected"),
    [([10.0, 20.0, 12.0], [70.0, 30.0, 20.0], "Możliwe"), ([10.0] * 3, [20.0] * 3, "Brak")],
)
def test_template_headline_without_exceedance(forecast, q50, q90, expected):
    forecast = forecast.assign(q50=q50, q90=q90)
    s = template_summary(forecast, "PM10", THRESHOLD)
    assert s.headline.startswith(expected)
    assert check_faithfulness(s, forecast, THRESHOLD) == []


def _fake_session(content: str, done_reason: str = "stop") -> MagicMock:
    session = MagicMock()
    session.post.return_value.json.return_value = {
        "message": {"role": "assistant", "content": content},
        "done_reason": done_reason,
    }
    return session


def test_ollama_sends_schema_and_parses_response(forecast):
    session = _fake_session(json.dumps(_summary().model_dump()))
    result = ollama_summary(forecast, "PM10", THRESHOLD, session=session)
    assert result.stations_at_risk[0].station_id == 1

    url, kwargs = session.post.call_args.args[0], session.post.call_args.kwargs
    assert url.endswith("/api/chat")
    assert kwargs["json"]["format"] == SUMMARY_SCHEMA
    assert kwargs["json"]["stream"] is False
    assert "72.3" in kwargs["json"]["messages"][1]["content"]


@pytest.mark.parametrize(
    ("content", "done_reason"), [('{"headline": "x"}', "stop"), ("{", "length")]
)
def test_ollama_raises_on_invalid_or_truncated_output(forecast, content, done_reason):
    with pytest.raises(SummaryError):
        ollama_summary(forecast, "PM10", THRESHOLD, session=_fake_session(content, done_reason))


def test_ollama_connection_error_is_summary_error(forecast):
    session = MagicMock()
    session.post.side_effect = requests.ConnectionError()
    with pytest.raises(SummaryError, match="ollama serve"):
        ollama_summary(forecast, "PM10", THRESHOLD, session=session)


def test_unknown_backend(forecast):
    with pytest.raises(ValueError):
        generate_summary(forecast, "PM10", THRESHOLD, backend="gpt")


def test_eval_counts_faithful_and_failed(forecast):
    log = pd.concat(
        [
            forecast.assign(origin_ts_utc=pd.Timestamp("2026-01-14 11:00", tz="UTC")),
            forecast.assign(origin_ts_utc=pd.Timestamp("2026-01-15 11:00", tz="UTC")),
        ]
    )
    calls = iter([_summary(possible_exceedances=[]), SummaryError("bad json")])

    def flaky_llm(_):
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    generators = {
        "template": lambda f: template_summary(f, "PM10", THRESHOLD),
        "llm": flaky_llm,
    }
    results = evaluate_backends(log, generators, THRESHOLD)
    report = eval_report(results)
    assert len(results) == 4
    assert report.loc["template", "faithful_share"] == 1.0
    assert report.loc["llm", "faithful_share"] == 0.0
    assert report.loc["llm", "failed"] == 1
