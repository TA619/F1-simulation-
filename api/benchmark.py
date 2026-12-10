"""Cold vs. cached latency benchmark runner for the FastAPI prediction endpoints."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd


def summarize_latencies(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Compute count, min, mean, p50, p95, and max latencies in milliseconds."""
    if not latencies_ms:
        return {
            "count": 0.0,
            "min_ms": 0.0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
        }
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "count": float(len(arr)),
        "min_ms": round(float(np.min(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _time_get_requests(
    client: httpx.Client, paths: Sequence[str]
) -> tuple[list[float], list[str | None]]:
    latencies_ms: list[float] = []
    cache_headers: list[str | None] = []
    for path in paths:
        start = time.perf_counter()
        resp = client.get(path)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        resp.raise_for_status()
        latencies_ms.append(elapsed_ms)
        cache_headers.append(resp.headers.get("X-Cache"))
    return latencies_ms, cache_headers


def run_benchmark(
    client: httpx.Client,
    race_id: str,
    cold_laps: Sequence[int],
    cached_iterations: int = 50,
    cached_lap: int | None = None,
) -> dict[str, Any]:
    """Measure cold single-lap requests against repeated cached requests."""
    if not cold_laps:
        raise ValueError("cold_laps must not be empty")
    if cached_iterations < 1:
        raise ValueError("cached_iterations must be >= 1")

    cold_paths = [f"/races/{race_id}/predictions?lap={lap}" for lap in cold_laps]
    cold_latencies, cold_headers = _time_get_requests(client, cold_paths)
    if any(header != "MISS" for header in cold_headers):
        raise RuntimeError(
            "Cold benchmark samples included non-MISS responses; clear cache before running."
        )

    target_lap = cached_lap if cached_lap is not None else cold_laps[0]
    warm_path = f"/races/{race_id}/predictions?lap={target_lap}"
    warm_latencies, warm_headers = _time_get_requests(client, [warm_path] * cached_iterations)
    if any(header != "HIT" for header in warm_headers):
        raise RuntimeError(
            "Cached benchmark samples included non-HIT responses; verify cache connectivity."
        )

    cold_summary = summarize_latencies(cold_latencies)
    warm_summary = summarize_latencies(warm_latencies)
    speedup = (
        round(cold_summary["p50_ms"] / warm_summary["p50_ms"], 2)
        if warm_summary["p50_ms"] > 0
        else 0.0
    )

    return {
        "race_id": race_id,
        "cold": cold_summary,
        "cached": warm_summary,
        "p50_speedup_x": speedup,
        "cold_cache_statuses": cold_headers,
        "cached_hit_rate": round(
            sum(1 for h in warm_headers if h == "HIT") / len(warm_headers), 4
        ),
    }


class _InMemoryRedis:
    """Minimal in-memory Redis substitute for offline benchmark verification."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    def get(self, name: str) -> str | None:
        return self.store.get(name)

    def setex(self, name: str, _time: int, value: str | bytes) -> bool:
        self.store[name] = value.decode("utf-8") if isinstance(value, bytes) else value
        return True

    def pipeline(self, transaction: bool = True) -> Any:
        parent = self

        class _Pipe:
            def __init__(self) -> None:
                self.ops: list[tuple[str, str]] = []

            def setex(self, key: str, _ttl: int, val: str | bytes) -> Any:
                self.ops.append((key, val.decode("utf-8") if isinstance(val, bytes) else val))
                return self

            def execute(self) -> list[bool]:
                for key, val in self.ops:
                    parent.store[key] = val
                return [True] * len(self.ops)

        return _Pipe()

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return None


def _seed_benchmark_race(engine: Any, race_id: str, n_laps: int) -> None:
    from sqlalchemy.orm import Session

    from ingestion.models import Driver, Lap, Race, Result

    drivers = [
        ("ver", "VER", "Max Verstappen", "Red Bull"),
        ("lec", "LEC", "Charles Leclerc", "Ferrari"),
        ("nor", "NOR", "Lando Norris", "McLaren"),
        ("ham", "HAM", "Lewis Hamilton", "Mercedes"),
    ]
    base_ts = datetime(2024, 9, 15, 13, 0, tzinfo=UTC)
    with Session(engine) as session:
        session.add(
            Race(
                race_id=race_id,
                season=2024,
                round=17,
                name="Azerbaijan Grand Prix",
                circuit="Baku City Circuit",
                date=date(2024, 9, 15),
                race_start_ts=base_ts,
                total_laps=n_laps,
            )
        )
        for pos, (did, code, name, team) in enumerate(drivers, start=1):
            session.add(Driver(driver_id=did, code=code, name=name))
            session.add(
                Result(
                    race_id=race_id,
                    driver_id=did,
                    constructor=team,
                    grid_position=pos,
                    is_pit_lane_start=False,
                    final_position=pos,
                    status="Finished",
                )
            )
            for lap_num in range(1, n_laps + 1):
                end_ts = base_ts + timedelta(seconds=lap_num * 95 + pos * 2)
                session.add(
                    Lap(
                        race_id=race_id,
                        driver_id=did,
                        lap_number=lap_num,
                        position=pos,
                        lap_time_ms=95_000 + pos * 250,
                        lap_start_ts=end_ts - timedelta(seconds=95),
                        lap_end_ts=end_ts,
                        compound="MEDIUM" if lap_num <= 5 else "HARD",
                        tyre_age=lap_num if lap_num <= 5 else lap_num - 5,
                        stint=1 if lap_num <= 5 else 2,
                        is_pit_in=(lap_num == 5),
                        is_pit_out=(lap_num == 6),
                        safety_car=False,
                        vsc=False,
                        yellow=False,
                        red=False,
                        gap_to_leader_s=float((pos - 1) * 2.0),
                    )
                )
        session.commit()


def _fit_demo_bundle() -> Any:
    from ml import fit_race_models

    rows: list[dict[str, Any]] = []
    for race_id in ("2023_01", "2023_02"):
        for lap_num in range(1, 6):
            for pos, did in enumerate(("ver", "lec", "nor", "ham"), start=1):
                rows.append(
                    {
                        "race_id": race_id,
                        "driver_id": did,
                        "lap": lap_num,
                        "position": pos,
                        "grid_position": pos,
                        "laps_remaining": 5 - lap_num,
                        "race_progress": lap_num / 5.0,
                        "gap_to_leader": float((pos - 1) * 2.0),
                        "gap_to_car_ahead": 0.0 if pos == 1 else 2.0,
                        "gap_to_car_behind": 2.0 if pos < 4 else np.nan,
                        "laps_behind": 0,
                        "tyre_compound": "MEDIUM",
                        "tyre_age": lap_num,
                        "stops_made": 0,
                        "laps_since_last_stop": lap_num,
                        "rolling_pace": 95.0 + pos * 0.2,
                        "pace_delta_vs_leader": (pos - 1) * 0.2,
                        "safety_car_active": False,
                        "vsc_active": False,
                        "laps_under_sc_so_far": 0,
                        "track_temp": 35.0,
                        "rain_flag": False,
                        "driver_form_avg_finish": float(pos),
                        "driver_form_avg_points": float(26 - pos * 4),
                        "team_form_avg_finish": float(pos),
                        "team_form_avg_points": float(26 - pos * 4),
                        "won_race": 1 if pos == 1 else 0,
                        "podium": 1 if pos <= 3 else 0,
                    }
                )
    return fit_race_models(pd.DataFrame(rows), tune=False)


def _build_in_process_client() -> tuple[Any, str, list[int], Any]:
    """Create a synthetic SQLite + in-memory cache TestClient for offline benchmarking."""
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool

    from api.cache import PredictionCache
    from api.main import create_app
    from ingestion.db import init_db

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    race_id, n_laps = "2024_17", 20
    _seed_benchmark_race(engine, race_id, n_laps)
    bundle = _fit_demo_bundle()
    app = create_app(engine=engine, cache=PredictionCache(_InMemoryRedis()), model_bundle=bundle)
    tc = TestClient(app)
    tc.__enter__()
    return tc, race_id, list(range(1, n_laps + 1)), engine


def main() -> None:
    """CLI entrypoint to benchmark cold vs. cached FastAPI prediction latencies."""
    parser = argparse.ArgumentParser(description="Benchmark F1 API cold vs. cached latency.")
    parser.add_argument(
        "--base-url",
        default=None,
        help="Target API base URL (e.g. http://127.0.0.1:8000)",
    )
    parser.add_argument("--race-id", default="2024_17", help="Race ID to benchmark")
    parser.add_argument(
        "--laps", type=int, nargs="+", default=[1, 5, 10, 15, 20], help="Cold laps"
    )
    parser.add_argument("--iterations", type=int, default=50, help="Cached request count")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run offline against an in-process synthetic TestClient",
    )
    args = parser.parse_args()

    if args.in_process or not args.base_url:
        tc, race_id, laps, engine = _build_in_process_client()
        try:
            report = run_benchmark(
                tc, race_id=race_id, cold_laps=laps, cached_iterations=args.iterations
            )
            report["mode"] = "in_process"
        finally:
            tc.__exit__(None, None, None)
            engine.dispose()
    else:
        with httpx.Client(base_url=args.base_url, timeout=30.0) as client:
            report = run_benchmark(
                client,
                race_id=args.race_id,
                cold_laps=args.laps,
                cached_iterations=args.iterations,
            )
            report["mode"] = "http"

    rendered = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
