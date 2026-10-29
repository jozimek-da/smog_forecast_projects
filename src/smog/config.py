"""Konfiguracja z zmiennych środowiskowych (patrz .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _station_ids() -> tuple[int, ...]:
    raw = os.getenv("SMOG_STATION_IDS", "")
    return tuple(int(s) for s in raw.split(",") if s.strip())


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("SMOG_DATA_DIR", ROOT / "data")))
    models_dir: Path = field(
        default_factory=lambda: Path(os.getenv("SMOG_MODELS_DIR", ROOT / "models"))
    )
    station_ids: tuple[int, ...] = field(default_factory=_station_ids)
    pollutant: str = field(default_factory=lambda: os.getenv("SMOG_POLLUTANT", "PM10"))
    horizon_h: int = field(default_factory=lambda: int(os.getenv("SMOG_HORIZON_H", "24")))
    threshold: float = field(default_factory=lambda: float(os.getenv("SMOG_THRESHOLD", "50")))
    llm_model: str = field(default_factory=lambda: os.getenv("SMOG_LLM_MODEL", "claude-opus-5"))
    mlflow_uri: str = field(
        default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    )

    @property
    def measurements_path(self) -> Path:
        return self.data_dir / "raw" / "gios" / "measurements.parquet"

    @property
    def stations_path(self) -> Path:
        return self.data_dir / "raw" / "gios" / "stations.parquet"

    @property
    def synop_path(self) -> Path:
        return self.data_dir / "raw" / "imgw" / "synop.parquet"

    @property
    def forecasts_dir(self) -> Path:
        return self.data_dir / "forecasts"

    @property
    def summaries_dir(self) -> Path:
        return self.data_dir / "summaries"


def get_settings() -> Settings:
    return Settings()
