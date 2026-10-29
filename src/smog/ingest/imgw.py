"""Klient danych synoptycznych IMGW-PIB.

Dokumentacja: https://danepubliczne.imgw.pl/apiinfo
Warunki: bezpłatnie do celów prywatnych/niekomercyjnych; wymagane oznaczenie:
"Źródłem pochodzenia danych jest Instytut Meteorologii i Gospodarki Wodnej –
Państwowy Instytut Badawczy" oraz informacja, że dane zostały przetworzone.

API zwraca tylko ostatni pomiar z każdej stacji, więc historię trzeba zbierać
regularnie albo pobrać z archiwum: https://danepubliczne.imgw.pl/data/dane_pomiarowo_obserwacyjne/
"""

from __future__ import annotations

import pandas as pd
import requests

SYNOP_URL = "https://danepubliczne.imgw.pl/api/data/synop"

NUMERIC_COLS = [
    "temperatura",
    "predkosc_wiatru",
    "kierunek_wiatru",
    "wilgotnosc_wzgledna",
    "suma_opadu",
    "cisnienie",
]


def fetch_synop(session: requests.Session | None = None, timeout: float = 30.0) -> pd.DataFrame:
    resp = (session or requests.Session()).get(SYNOP_URL, timeout=timeout)
    resp.raise_for_status()
    df = pd.DataFrame.from_records(resp.json())
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # TODO: potwierdź strefę czasową godzina_pomiaru (dane synoptyczne zwykle są w UTC).
    df["ts_utc"] = pd.to_datetime(
        df["data_pomiaru"] + " " + df["godzina_pomiaru"].str.zfill(2) + ":00"
    ).dt.tz_localize("UTC")
    return df.rename(columns={"id_stacji": "imgw_station_id", "stacja": "imgw_station"})[
        ["imgw_station_id", "imgw_station", "ts_utc", *NUMERIC_COLS]
    ]
