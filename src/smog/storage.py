"""Simple data storage in Parquet files (enough to start with; later e.g. DuckDB)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def upsert_parquet(df: pd.DataFrame, path: Path, keys: list[str]) -> pd.DataFrame:
    """Append rows to the file, overwriting existing rows with the same keys.

    Newer data wins, because GIOŚ may correct measurements with a delay.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df = pd.concat([pd.read_parquet(path), df], ignore_index=True)
    df = df.drop_duplicates(subset=keys, keep="last").sort_values(keys).reset_index(drop=True)
    df.to_parquet(path, index=False)
    return df


def read_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku {path} - najpierw uruchom ingest/backfill.")
    return pd.read_parquet(path)
