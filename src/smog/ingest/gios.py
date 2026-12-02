"""GIOŚ API client.

Documentation: https://api.gios.gov.pl/pjp-api/swagger-ui/index.html
Terms: the data source (GIOŚ) must be credited. Limits: current data 1500 requests/min,
archive 2 requests/min. Current data is in local time, archival data in CET (UTC+1).
Measurements are not verified in real time and may change later.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import datetime, timedelta

import pandas as pd
import requests

BASE_URL = "https://api.gios.gov.pl/pjp-api/v1/rest"
ARCHIVE_MIN_INTERVAL_S = 31.0
ARCHIVE_MAX_DAYS = 366
PAGE_SIZE = 500

_META_KEYS = {"@context", "meta", "links", "totalPages"}


def _records(payload: dict) -> list[dict]:
    """Return the list of records from a JSON-LD response.

    The key holding the list differs per endpoint (e.g. "Lista stacji pomiarowych"),
    so we take the first list that is not metadata.
    """
    for key, value in payload.items():
        if key not in _META_KEYS and isinstance(value, list):
            return value
    return []


def _measurements_frame(records: list[dict]) -> pd.DataFrame:
    """Normalize measurement records ("Kod stanowiska", "Data", "Wartość").

    Output columns: sensor_code, ts, value.
    """
    df = pd.DataFrame.from_records(records)
    if df.empty:
        return pd.DataFrame(columns=["sensor_code", "ts", "value"])
    rename = {}
    for col in df.columns:
        if col.startswith("Kod"):
            rename[col] = "sensor_code"
        elif col.startswith("Data"):
            rename[col] = "ts"
        elif col.startswith("Warto"):
            rename[col] = "value"
    df = df.rename(columns=rename)[["sensor_code", "ts", "value"]]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df


def local_to_utc(ts: pd.Series) -> pd.Series:
    """Local time (CET/CEST) -> UTC. Ambiguous hours around DST changes -> NaT."""
    return (
        pd.to_datetime(ts)
        .dt.tz_localize("Europe/Warsaw", ambiguous="NaT", nonexistent="NaT")
        .dt.tz_convert("UTC")
    )


def cet_to_utc(ts: pd.Series) -> pd.Series:
    """Fixed UTC+1 (GIOŚ archive) -> UTC. Note: 'Etc/GMT-1' means UTC+1."""
    return pd.to_datetime(ts).dt.tz_localize("Etc/GMT-1").dt.tz_convert("UTC")


class GiosClient:
    def __init__(
        self,
        session: requests.Session | None = None,
        timeout: float = 30.0,
        archive_interval_s: float = ARCHIVE_MIN_INTERVAL_S,
    ) -> None:
        self.session = session or requests.Session()
        self.timeout = timeout
        self.archive_interval_s = archive_interval_s
        self._last_archive_call = 0.0

    def _get(self, path: str, params: dict | None = None) -> dict:
        resp = self.session.get(f"{BASE_URL}{path}", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def _wait_for_archive_slot(self) -> None:
        elapsed = time.monotonic() - self._last_archive_call
        if elapsed < self.archive_interval_s:
            time.sleep(self.archive_interval_s - elapsed)
        self._last_archive_call = time.monotonic()

    def _paginate(
        self, path: str, params: dict | None = None, archive: bool = False
    ) -> Iterator[dict]:
        page = 0
        while True:
            if archive:
                self._wait_for_archive_slot()
            payload = self._get(path, {**(params or {}), "page": page, "size": PAGE_SIZE})
            yield from _records(payload)
            page += 1
            if page >= int(payload.get("totalPages", 1)):
                break

    def stations(self) -> pd.DataFrame:
        df = pd.DataFrame.from_records(self._paginate("/station/findAll"))
        df = df.rename(
            columns={
                "Identyfikator stacji": "station_id",
                "Kod stacji": "station_code",
                "Nazwa stacji": "station_name",
                "WGS84 φ N": "lat",
                "WGS84 λ E": "lon",
                "Nazwa miasta": "city",
                "Województwo": "voivodeship",
            }
        )
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
        cols = ["station_id", "station_code", "station_name", "lat", "lon", "city", "voivodeship"]
        return df[cols]

    def sensors(self, station_id: int) -> pd.DataFrame:
        df = pd.DataFrame.from_records(self._paginate(f"/station/sensors/{station_id}"))
        df = df.rename(
            columns={
                "Identyfikator stanowiska": "sensor_id",
                "Identyfikator stacji": "station_id",
                "Wskaźnik - kod": "param_code",
            }
        )
        return df[["sensor_id", "station_id", "param_code"]]

    def find_sensor(self, station_id: int, param_code: str) -> int | None:
        sensors = self.sensors(station_id)
        match = sensors[sensors["param_code"] == param_code]
        return None if match.empty else int(match["sensor_id"].iloc[0])

    def current_data(self, sensor_id: int) -> pd.DataFrame:
        """Measurements from the last ~3 days (local time -> UTC)."""
        df = _measurements_frame(list(self._paginate(f"/data/getData/{sensor_id}")))
        df["ts_utc"] = local_to_utc(df.pop("ts"))
        return df.dropna(subset=["ts_utc"]).assign(sensor_id=sensor_id)

    def archive_data(self, sensor_id: int, date_from: datetime, date_to: datetime) -> pd.DataFrame:
        """Archival data for a sensor (max 366 days per request, CET -> UTC)."""
        frames = []
        start = date_from
        while start < date_to:
            end = min(start + timedelta(days=ARCHIVE_MAX_DAYS - 1), date_to)
            params = {"dateFrom": f"{start:%Y-%m-%d %H:00}", "dateTo": f"{end:%Y-%m-%d %H:00}"}
            records = list(
                self._paginate(f"/archivalData/getDataBySensor/{sensor_id}", params, archive=True)
            )
            frames.append(_measurements_frame(records))
            start = end
        df = pd.concat(frames, ignore_index=True)
        df["ts_utc"] = cet_to_utc(df.pop("ts"))
        return df.assign(sensor_id=sensor_id)
