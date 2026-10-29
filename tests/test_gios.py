from unittest.mock import MagicMock

import pandas as pd

from smog.ingest.gios import GiosClient, _records, cet_to_utc, local_to_utc

STATIONS_PAGE = {
    "@context": {},
    "Lista stacji pomiarowych": [
        {
            "Identyfikator stacji": 52,
            "Kod stacji": "XX",
            "Nazwa stacji": "Testowa",
            "WGS84 φ N": "50.06",
            "WGS84 λ E": "19.94",
            "Identyfikator miasta": 1,
            "Nazwa miasta": "Kraków",
            "Gmina": "Kraków",
            "Powiat": "Kraków",
            "Województwo": "MAŁOPOLSKIE",
            "Ulica": None,
        }
    ],
    "meta": {},
    "links": {},
    "totalPages": 1,
}

DATA_PAGE = {
    "Lista danych pomiarowych": [
        {"Kod stanowiska": "X-PM10-1g", "Data": "2026-01-15 12:00:00", "Wartość": 42.5},
        {"Kod stanowiska": "X-PM10-1g", "Data": "2026-01-15 11:00:00", "Wartość": None},
    ],
    "totalPages": 1,
}


def _client(*payloads) -> GiosClient:
    session = MagicMock()
    session.get.return_value.json.side_effect = list(payloads)
    return GiosClient(session=session, archive_interval_s=0)


def test_records_skips_metadata():
    assert _records(STATIONS_PAGE) == STATIONS_PAGE["Lista stacji pomiarowych"]


def test_stations_parsed():
    df = _client(STATIONS_PAGE).stations()
    assert df.loc[0, "station_id"] == 52
    assert df.loc[0, "lat"] == 50.06


def test_current_data_converts_local_time_to_utc():
    df = _client(DATA_PAGE).current_data(sensor_id=1)
    # Styczeń = CET (UTC+1)
    assert df["ts_utc"].iloc[0] == pd.Timestamp("2026-01-15 11:00", tz="UTC")
    assert df["value"].isna().sum() == 1


def test_pagination_follows_total_pages():
    page = {**DATA_PAGE, "totalPages": 2}
    client = _client(page, page)
    df = client.current_data(sensor_id=1)
    assert len(df) == 4
    assert client.session.get.call_count == 2


def test_summer_local_time_is_utc_plus_2_but_archive_is_always_utc_plus_1():
    ts = pd.Series(["2026-07-01 12:00"])
    assert local_to_utc(ts).iloc[0] == pd.Timestamp("2026-07-01 10:00", tz="UTC")
    assert cet_to_utc(ts).iloc[0] == pd.Timestamp("2026-07-01 11:00", tz="UTC")
