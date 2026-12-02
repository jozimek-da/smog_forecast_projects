"""Weather FORECASTS from Open-Meteo, for the time being forecasted.

Why forecasts and not measurements: at 12:00 today the model predicts PM10 for 12:00
tomorrow. The weather at that time is not known yet - only its forecast is. Training on
measured weather would teach the model to rely on information it never has live.

- Training: the Previous Runs API returns, for every past hour, the forecast issued one
  day earlier (`<variable>_previous_day1`), i.e. roughly what we would have known at the
  forecast origin for a 24 h horizon.
- Live: the regular Forecast API.

Documentation: https://open-meteo.com/en/docs/previous-runs-api
Terms: free for non-commercial use, no API key; attribution "Weather data by Open-Meteo.com"
(CC BY 4.0). Boundary layer height and upper-air temperature (inversion) are not available
in the Previous Runs API, so they are not used.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

HISTORY_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
LIVE_URL = "https://api.open-meteo.com/v1/forecast"

VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "surface_pressure",
)


def _session() -> requests.Session:
    """Session that retries short outages (Open-Meteo occasionally answers 503)."""
    retry = Retry(total=4, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504))
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _hourly_frame(payload: dict, suffix: str = "") -> pd.DataFrame:
    hourly = payload["hourly"]
    df = pd.DataFrame({"ts_utc": pd.to_datetime(hourly["time"]).tz_localize("UTC")})
    for var in VARIABLES:
        df[var] = pd.to_numeric(pd.Series(hourly[f"{var}{suffix}"]), errors="coerce")
    return df


def fetch_history(
    lat: float,
    lon: float,
    start: date,
    end: date,
    session: requests.Session | None = None,
    timeout: float = 60.0,
) -> pd.DataFrame:
    """Hourly forecasts issued one day before each hour, for [start, end]."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(f"{v}_previous_day1" for v in VARIABLES),
        "start_date": f"{start:%Y-%m-%d}",
        "end_date": f"{end:%Y-%m-%d}",
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    resp = (session or _session()).get(HISTORY_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return _hourly_frame(resp.json(), suffix="_previous_day1")


def fetch_live(
    lat: float,
    lon: float,
    session: requests.Session | None = None,
    timeout: float = 30.0,
) -> pd.DataFrame:
    """Current forecast for the next days (and the last day, so recent origins are covered)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(VARIABLES),
        "past_days": 1,
        "forecast_days": 3,
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    resp = (session or _session()).get(LIVE_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    return _hourly_frame(resp.json())


def for_stations(stations: pd.DataFrame, fetch, **kwargs) -> pd.DataFrame:
    """Call `fetch(lat, lon, **kwargs)` for every station and stack the results."""
    frames = [
        fetch(row.lat, row.lon, **kwargs).assign(station_id=row.station_id)
        for row in stations.dropna(subset=["lat", "lon"]).itertuples()
    ]
    return pd.concat(frames, ignore_index=True)


def to_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Model-ready weather columns (prefixed `wx_`), keyed by station_id and ts_utc.

    Wind direction in degrees is circular (359 and 1 are neighbours), so it becomes the
    east/north wind components instead.
    """
    out = weather[["station_id", "ts_utc"]].copy()
    rad = np.deg2rad(weather["wind_direction_10m"])
    out["wx_temp"] = weather["temperature_2m"]
    out["wx_humidity"] = weather["relative_humidity_2m"]
    out["wx_wind_speed"] = weather["wind_speed_10m"]
    # Meteorological direction is where the wind blows FROM, hence the minus sign.
    out["wx_wind_u"] = -weather["wind_speed_10m"] * np.sin(rad)
    out["wx_wind_v"] = -weather["wind_speed_10m"] * np.cos(rad)
    out["wx_precip"] = weather["precipitation"]
    out["wx_pressure"] = weather["surface_pressure"]
    return out


WEATHER_COLS = [
    "wx_temp",
    "wx_humidity",
    "wx_wind_speed",
    "wx_wind_u",
    "wx_wind_v",
    "wx_precip",
    "wx_pressure",
]
