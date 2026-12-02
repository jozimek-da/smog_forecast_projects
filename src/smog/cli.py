"""Entry point: `smog <command>` (or `python -m smog.cli <command>`)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta

import pandas as pd
from dotenv import load_dotenv

from smog.config import Settings, get_settings
from smog.ingest.gios import GiosClient
from smog.ingest.imgw import fetch_synop
from smog.llm.summary import BACKENDS, check_faithfulness, generate_summary
from smog.storage import read_parquet, upsert_parquet

MEASUREMENT_KEYS = ["station_id", "ts_utc"]


def _require_stations(settings: Settings) -> tuple[int, ...]:
    if not settings.station_ids:
        raise SystemExit("Ustaw SMOG_STATION_IDS w .env (lista: `smog stations --city ...`).")
    return settings.station_ids


def cmd_stations(settings: Settings, args: argparse.Namespace) -> None:
    stations = GiosClient().stations()
    upsert_parquet(stations, settings.stations_path, keys=["station_id"])
    if args.city:
        stations = stations[stations["city"].str.contains(args.city, case=False, na=False)]
    print(stations.to_string(index=False))


def _sensor_ids(client: GiosClient, settings: Settings) -> dict[int, int]:
    sensors = {}
    for station_id in _require_stations(settings):
        sensor_id = client.find_sensor(station_id, settings.pollutant)
        if sensor_id is None:
            print(f"Stacja {station_id} nie mierzy {settings.pollutant} - pomijam.")
        else:
            sensors[station_id] = sensor_id
    return sensors


def cmd_backfill(settings: Settings, args: argparse.Namespace) -> None:
    client = GiosClient()
    date_to = datetime.now().replace(minute=0, second=0, microsecond=0)
    date_from = date_to - timedelta(days=args.days)
    for station_id, sensor_id in _sensor_ids(client, settings).items():
        print(f"Archiwum: stacja {station_id} (limit API 2 zapytania/min - to potrwa)...")
        df = client.archive_data(sensor_id, date_from, date_to).assign(station_id=station_id)
        upsert_parquet(df, settings.measurements_path, keys=MEASUREMENT_KEYS)


def cmd_weather(settings: Settings, args: argparse.Namespace) -> None:
    from smog.ingest import weather

    stations = read_parquet(settings.stations_path)
    stations = stations[stations["station_id"].isin(_require_stations(settings))]
    end = datetime.now().date()
    df = weather.for_stations(
        stations, weather.fetch_history, start=end - timedelta(days=args.days), end=end
    )
    df = upsert_parquet(df, settings.weather_history_path, keys=["station_id", "ts_utc"])
    print(f"Prognozy pogody: {len(df)} wierszy, {df['station_id'].nunique()} stacji")


def cmd_ingest(settings: Settings, args: argparse.Namespace) -> None:
    client = GiosClient()
    frames = [
        client.current_data(sensor_id).assign(station_id=station_id)
        for station_id, sensor_id in _sensor_ids(client, settings).items()
    ]
    df = upsert_parquet(pd.concat(frames), settings.measurements_path, keys=MEASUREMENT_KEYS)
    upsert_parquet(fetch_synop(), settings.synop_path, keys=["imgw_station_id", "ts_utc"])
    print(f"Pomiary: {len(df)} wierszy, ostatni: {df['ts_utc'].max()}")


def cmd_train(settings: Settings, args: argparse.Namespace) -> None:
    from smog.train import main

    main(settings)


def cmd_predict(settings: Settings, args: argparse.Namespace) -> None:
    from smog.predict import predict_latest

    forecast = predict_latest(settings)
    print(forecast[["station_name", "current_value", "q10", "q50", "q90"]].round(1).to_string())


def _summary_generator(settings: Settings, backend: str):
    kwargs = {}
    if backend == "ollama":
        kwargs = {"model": settings.ollama_model, "host": settings.ollama_host}

    def generate(forecast: pd.DataFrame):
        return generate_summary(
            forecast, settings.pollutant, settings.threshold, backend=backend, **kwargs
        )

    return generate


def _generated_by(settings: Settings, backend: str) -> str:
    return f"ollama:{settings.ollama_model}" if backend == "ollama" else backend


def cmd_summarize(settings: Settings, args: argparse.Namespace) -> None:
    from smog.predict import forecast_log_path

    backend = getattr(args, "backend", None) or settings.summary_backend
    log = read_parquet(forecast_log_path(settings))
    forecast = log[log["origin_ts_utc"] == log["origin_ts_utc"].max()]
    summary = _summary_generator(settings, backend)(forecast)
    issues = check_faithfulness(summary, forecast, settings.threshold)

    origin = forecast["origin_ts_utc"].max()
    settings.summaries_dir.mkdir(parents=True, exist_ok=True)
    path = settings.summaries_dir / f"summary_{origin:%Y%m%dT%H}.json"
    record = {
        "origin_ts_utc": origin.isoformat(),
        "generated_by": _generated_by(settings, backend),
        "faithfulness_issues": issues,
        **summary.model_dump(),
    }
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.headline)
    if issues:
        print("UWAGA - niezgodności z prognozą:", *issues, sep="\n  ")


def cmd_eval_summaries(settings: Settings, args: argparse.Namespace) -> None:
    from smog.llm.evaluate import eval_report, evaluate_backends
    from smog.predict import forecast_log_path

    log = read_parquet(forecast_log_path(settings))
    generators = {
        _generated_by(settings, b): _summary_generator(settings, b) for b in args.backends
    }
    results = evaluate_backends(log, generators, settings.threshold, last_n=args.last)

    settings.eval_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(settings.eval_dir / "summary_eval.csv", index=False)
    print(eval_report(results).round(2).to_string())


def cmd_pipeline(settings: Settings, args: argparse.Namespace) -> None:
    cmd_ingest(settings, args)
    cmd_predict(settings, args)
    cmd_summarize(settings, args)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="smog")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("stations", help="pobierz listę stacji GIOŚ")
    p.add_argument("--city")
    p.set_defaults(func=cmd_stations)

    p = sub.add_parser("backfill", help="pobierz dane historyczne z archiwum GIOŚ")
    p.add_argument("--days", type=int, default=730)
    p.set_defaults(func=cmd_backfill)

    p = sub.add_parser("weather", help="pobierz archiwalne prognozy pogody (Open-Meteo)")
    p.add_argument("--days", type=int, default=730)
    p.set_defaults(func=cmd_weather)

    for name, func, help_ in [
        ("ingest", cmd_ingest, "pobierz bieżące pomiary GIOŚ i IMGW"),
        ("train", cmd_train, "walidacja + trening modelu (MLflow)"),
        ("predict", cmd_predict, "prognoza z najnowszych danych"),
        ("pipeline", cmd_pipeline, "ingest + predict + summarize (codzienny job)"),
    ]:
        sub.add_parser(name, help=help_).set_defaults(func=func)

    p = sub.add_parser("summarize", help="komunikat na podstawie prognozy")
    p.add_argument("--backend", choices=BACKENDS, help="domyślnie SMOG_SUMMARY_BACKEND")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("eval-summaries", help="ewaluacja backendów komunikatów")
    p.add_argument("--backends", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    p.add_argument("--last", type=int, default=30, help="liczba ostatnich prognoz")
    p.set_defaults(func=cmd_eval_summaries)

    args = parser.parse_args()
    args.func(get_settings(), args)


if __name__ == "__main__":
    main()
