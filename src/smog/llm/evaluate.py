"""Eval of the summary backends on historical forecasts.

For every forecast origin in the log, generate a message with each backend and run
`check_faithfulness`. The result answers: how often does the LLM misstate the forecast?
"""

from __future__ import annotations

import time
from collections.abc import Callable

import pandas as pd

from smog.llm.summary import DailySummary, SummaryError, check_faithfulness

Generator = Callable[[pd.DataFrame], DailySummary]


def evaluate_backends(
    log: pd.DataFrame,
    generators: dict[str, Generator],
    threshold: float,
    last_n: int = 30,
) -> pd.DataFrame:
    """One row per (origin, backend): issues found, errors and latency."""
    origins = sorted(log["origin_ts_utc"].unique())[-last_n:]
    rows = []
    for origin in origins:
        forecast = log[log["origin_ts_utc"] == origin]
        for backend, generate in generators.items():
            start = time.perf_counter()
            try:
                issues = check_faithfulness(generate(forecast), forecast, threshold)
                error = None
            except SummaryError as e:
                issues, error = [], str(e)
            rows.append(
                {
                    "origin_ts_utc": origin,
                    "backend": backend,
                    "n_issues": len(issues),
                    "issues": "; ".join(issues),
                    "error": error,
                    "latency_s": time.perf_counter() - start,
                }
            )
    return pd.DataFrame(rows)


def eval_report(results: pd.DataFrame) -> pd.DataFrame:
    """Per-backend aggregates: share of faithful messages, failures, mean latency."""
    results = results.assign(
        failed=results["error"].notna(),
        faithful=results["error"].isna() & (results["n_issues"] == 0),
    )
    return results.groupby("backend").agg(
        messages=("faithful", "size"),
        faithful_share=("faithful", "mean"),
        failed=("failed", "sum"),
        mean_latency_s=("latency_s", "mean"),
    )
