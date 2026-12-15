"""Integration and unit tests for Phase 5 FastAPI endpoints, caching, and errors."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

import api.service as api_service
from api.benchmark import run_benchmark, summarize_latencies
from api.cache import PredictionCache, prediction_cache_key, strategy_cache_key, timeline_cache_key
from api.main import create_app
from ingestion.db import init_db
from ingestion.models import Driver, Lap, Race, Result, Weather
from ml import RaceOutcomeModels, fit_race_models


class FakeRedis:
    """In-memory Redis stub tracking reads, TTL writes, and pipelines."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.store: dict[str, tuple[int, str]] = {}
        self.get_calls: list[str] = []

    def get(self, name: str) -> str | None:
        self.get_calls.append(name)
        if self.fail:
            raise RedisConnectionError("Redis unavailable")
        entry = self.store.get(name)
        return entry[1] if entry is not None else None

    def setex(self, name: str, time: int, value: str | bytes) -> bool:
        if self.fail:
            raise RedisConnectionError("Redis unavailable")
        raw = value.decode("utf-8") if isinstance(value, bytes) else value
        self.store[name] = (time, raw)
        return True

    def pipeline(self, transaction: bool = True) -> Any:
        parent = self

        class _Pipe:
            def __init__(self) -> None:
                self.ops: list[tuple[str, int, str]] = []

            def setex(self, name: str, time: int, value: str | bytes) -> Any:
                raw = value.decode("utf-8") if isinstance(value, bytes) else value
                self.ops.append((name, time, raw))
                return self

            def execute(self) -> list[bool]:
                if parent.fail:
                    raise RedisConnectionError("Redis unavailable")
                for name, ttl, raw in self.ops:
                    parent.store[name] = (ttl, raw)
                return [True] * len(self.ops)

        return _Pipe()

    def ping(self) -> bool:
        if self.fail:
            raise RedisConnectionError("Redis unavailable")
        return True

    def close(self) -> None:
        return None


def _fit_tiny_bundle() -> RaceOutcomeModels:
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
                        "tyre_compound": "SOFT" if pos == 1 else "MEDIUM",
                        "tyre_age": lap_num,
                        "stops_made": 1 if lap_num >= 4 else 0,
                        "laps_since_last_stop": lap_num - 4 if lap_num >= 4 else lap_num,
                        "rolling_pace": 89.5 + pos * 0.4,
                        "pace_delta_vs_leader": (pos - 1) * 0.4,
                        "safety_car_active": False,
                        "vsc_active": False,
                        "laps_under_sc_so_far": 0,
                        "track_temp": 33.0,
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


def _seed_test_db(engine: Any) -> None:
    drivers = [
        ("ver", "VER", "Max Verstappen", "Red Bull"),
        ("lec", "LEC", "Charles Leclerc", "Ferrari"),
        ("nor", "NOR", "Lando Norris", "McLaren"),
        ("ham", "HAM", "Lewis Hamilton", "Mercedes"),
    ]
    races = [
        (
            "2023_01",
            2023,
            1,
            "Bahrain Grand Prix",
            "Bahrain International Circuit",
            date(2023, 3, 5),
            5,
        ),
        ("2024_17", 2024, 17, "Azerbaijan Grand Prix", "Baku City Circuit", date(2024, 9, 15), 6),
    ]
    with Session(engine) as session:
        for did, code, name, _team in drivers:
            session.add(Driver(driver_id=did, code=code, name=name))

        for race_id, season, rnd, name, circuit, race_date, n_laps in races:
            start_ts = datetime(
                race_date.year, race_date.month, race_date.day, 13, 0, tzinfo=UTC
            )
            session.add(
                Race(
                    race_id=race_id,
                    season=season,
                    round=rnd,
                    name=name,
                    circuit=circuit,
                    date=race_date,
                    race_start_ts=start_ts,
                    total_laps=n_laps,
                )
            )
            for pos, (did, _code, _name, team) in enumerate(drivers, start=1):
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
                    pit_lap = 3 if pos <= 2 else 4
                    stint = 1 if lap_num <= pit_lap else 2
                    compound = "SOFT" if stint == 1 else "HARD"
                    end_ts = start_ts + timedelta(seconds=lap_num * 92 + pos * 2)
                    session.add(
                        Lap(
                            race_id=race_id,
                            driver_id=did,
                            lap_number=lap_num,
                            position=pos,
                            lap_time_ms=92_000 + pos * 300,
                            lap_start_ts=end_ts - timedelta(seconds=92),
                            lap_end_ts=end_ts,
                            compound=compound,
                            tyre_age=lap_num if stint == 1 else lap_num - pit_lap,
                            stint=stint,
                            is_pit_in=(lap_num == pit_lap),
                            is_pit_out=(lap_num == pit_lap + 1),
                            safety_car=(race_id == "2024_17" and lap_num == 4),
                            vsc=False,
                            yellow=False,
                            red=False,
                            gap_to_leader_s=float((pos - 1) * 1.8),
                        )
                    )
            for lap_num in range(1, n_laps + 1):
                session.add(
                    Weather(
                        race_id=race_id,
                        lap_number=lap_num,
                        air_temp=27.5,
                        track_temp=34.0,
                        rain=(race_id == "2024_17" and lap_num >= 5),
                    )
                )
        session.commit()


@pytest.fixture()
def api_env() -> tuple[Any, FakeRedis, RaceOutcomeModels]:
    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    _seed_test_db(engine)
    fake_redis = FakeRedis()
    bundle = _fit_tiny_bundle()
    yield engine, fake_redis, bundle
    engine.dispose()


def test_health_and_races_endpoints(api_env: tuple[Any, FakeRedis, RaceOutcomeModels]) -> None:
    """Verify /health, /races filtering, validation errors, and timing headers."""
    engine, fake_redis, bundle = api_env
    app = create_app(
        engine=engine,
        cache=PredictionCache(fake_redis, ttl_seconds=3600),
        model_bundle=bundle,
    )

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert "X-Process-Time-Ms" in health_resp.headers
        assert health_resp.json() == {
            "status": "ok",
            "database": "ok",
            "redis": "ok",
            "model_loaded": True,
            "model_version": "0.1.0",
        }

        all_races = client.get("/races")
        assert all_races.status_code == 200
        assert all_races.json()["count"] == 2
        assert [r["race_id"] for r in all_races.json()["races"]] == ["2023_01", "2024_17"]

        filtered = client.get("/races?season=2024")
        assert filtered.status_code == 200
        assert [r["race_id"] for r in filtered.json()["races"]] == ["2024_17"]

        empty_season = client.get("/races?season=2025")
        assert empty_season.status_code == 200
        assert empty_season.json()["count"] == 0

        assert client.get("/races?season=bad").status_code == 422


def test_predictions_caching_and_error_codes(
    api_env: tuple[Any, FakeRedis, RaceOutcomeModels], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cold MISS -> warm HIT caching, schema fields, and 404/422 error codes."""
    engine, fake_redis, bundle = api_env
    app = create_app(
        engine=engine,
        cache=PredictionCache(fake_redis, ttl_seconds=7200),
        model_bundle=bundle,
    )

    calls = {"count": 0}
    real_build_features = api_service.build_features

    def wrapped_build_features(*args: Any, **kwargs: Any) -> pd.DataFrame:
        calls["count"] += 1
        return real_build_features(*args, **kwargs)

    monkeypatch.setattr(api_service, "build_features", wrapped_build_features)

    with TestClient(app) as client:
        cold = client.get("/races/2024_17/predictions?lap=4")
        assert cold.status_code == 200
        assert cold.headers["X-Cache"] == "MISS"
        body = cold.json()
        assert body["race_id"] == "2024_17"
        assert body["lap"] == 4
        assert body["safety_car_active"] is True
        assert len(body["predictions"]) == 4
        assert np.isclose(sum(p["win_prob"] for p in body["predictions"]), 1.0, atol=1e-4)
        assert prediction_cache_key("2024_17", 4) in fake_redis.store
        assert fake_redis.store[prediction_cache_key("2024_17", 4)][0] == 7200
        assert calls["count"] == 1

        warm = client.get("/races/2024_17/predictions?lap=4")
        assert warm.status_code == 200
        assert warm.headers["X-Cache"] == "HIT"
        assert warm.json() == body
        assert calls["count"] == 1  # Served directly from cache without re-computing features

        assert client.get("/races/2099_01/predictions?lap=1").status_code == 404
        assert client.get("/races/2024_17/predictions?lap=0").status_code == 422
        assert client.get("/races/2024_17/predictions?lap=99").status_code == 422
        assert client.get("/races/2024_17/predictions").status_code == 422


def test_timeline_warms_per_lap_cache_and_strategy_endpoint(
    api_env: tuple[Any, FakeRedis, RaceOutcomeModels], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /timeline caches both timeline & per-lap predictions, and /strategy stints."""
    engine, fake_redis, bundle = api_env
    app = create_app(
        engine=engine,
        cache=PredictionCache(fake_redis, ttl_seconds=3600),
        model_bundle=bundle,
    )

    with TestClient(app) as client:
        tl_cold = client.get("/races/2024_17/timeline")
        assert tl_cold.status_code == 200
        assert tl_cold.headers["X-Cache"] == "MISS"
        tl_body = tl_cold.json()
        assert [entry["lap"] for entry in tl_body["laps"]] == [1, 2, 3, 4, 5, 6]
        assert tl_body["laps"][4]["rain_flag"] is True
        assert timeline_cache_key("2024_17") in fake_redis.store
        assert prediction_cache_key("2024_17", 2) in fake_redis.store

        # Per-lap predictions after timeline computation must hit Redis without DB calls
        monkeypatch.setattr(
            api_service,
            "build_features",
            lambda *_a, **_kw: pytest.fail("Should have hit warmed lap cache"),
        )
        lap2 = client.get("/races/2024_17/predictions?lap=2")
        assert lap2.status_code == 200
        assert lap2.headers["X-Cache"] == "HIT"

        tl_warm = client.get("/races/2024_17/timeline")
        assert tl_warm.status_code == 200
        assert tl_warm.headers["X-Cache"] == "HIT"

        strat_cold = client.get("/races/2024_17/strategy")
        assert strat_cold.status_code == 200
        assert strat_cold.headers["X-Cache"] == "MISS"
        strat = strat_cold.json()
        assert strategy_cache_key("2024_17") in fake_redis.store
        ver = next(d for d in strat["drivers"] if d["driver_id"] == "ver")
        assert ver["total_stops"] == 1
        assert len(ver["stints"]) == 2
        assert ver["stints"][0]["compound"] == "SOFT"
        assert ver["stints"][0]["start_lap"] == 1
        assert ver["stints"][0]["end_lap"] == 3
        assert ver["stints"][1]["compound"] == "HARD"
        assert ver["pit_stops"][0]["lap"] == 3
        assert ver["pit_stops"][0]["compound_before"] == "SOFT"
        assert ver["pit_stops"][0]["compound_after"] == "HARD"

        strat_warm = client.get("/races/2024_17/strategy")
        assert strat_warm.status_code == 200
        assert strat_warm.headers["X-Cache"] == "HIT"

        assert client.get("/races/2099_01/timeline").status_code == 404
        assert client.get("/races/2099_01/strategy").status_code == 404


def test_missing_model_and_redis_outage_degrade_gracefully(
    api_env: tuple[Any, FakeRedis, RaceOutcomeModels],
) -> None:
    """Verify 503 when model is unloaded and graceful fallback when Redis errors."""
    engine, _unused, bundle = api_env

    # Case 1: Model unloaded -> /health degraded, prediction/timeline 503, /strategy 200
    app_no_model = create_app(engine=engine, cache=None, model_bundle=None)
    with TestClient(app_no_model) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["redis"] == "unavailable"
        assert health["model_loaded"] is False
        assert client.get("/races/2024_17/predictions?lap=1").status_code == 503
        assert client.get("/races/2024_17/timeline").status_code == 503
        assert client.get("/races/2024_17/strategy").status_code == 200

    # Case 2: Failing Redis -> predictions still succeed with X-Cache: MISS
    broken_redis = FakeRedis(fail=True)
    app_redis_down = create_app(
        engine=engine,
        cache=PredictionCache(broken_redis),
        model_bundle=bundle,
    )
    with TestClient(app_redis_down) as client:
        assert client.get("/health").json()["redis"] == "unavailable"
        resp = client.get("/races/2024_17/predictions?lap=1")
        assert resp.status_code == 200
        assert resp.headers["X-Cache"] == "MISS"

    # Case 3: Warm cache must still return 503 when model_bundle is None
    warm_redis = FakeRedis()
    app_warm = create_app(engine=engine, cache=PredictionCache(warm_redis), model_bundle=bundle)
    with TestClient(app_warm) as client:
        assert client.get("/races/2024_17/predictions?lap=1").status_code == 200
        assert client.get("/races/2024_17/timeline").status_code == 200

    app_warm_no_model = create_app(
        engine=engine, cache=PredictionCache(warm_redis), model_bundle=None
    )
    with TestClient(app_warm_no_model) as client:
        assert client.get("/races/2024_17/predictions?lap=1").status_code == 503
        assert client.get("/races/2024_17/timeline").status_code == 503


def test_invalid_utf8_cache_and_partial_pit_stop_reconciliation(
    api_env: tuple[Any, FakeRedis, RaceOutcomeModels],
) -> None:
    """Verify invalid UTF-8 cache misses gracefully and missing pit-in flags reconcile."""
    engine, fake_redis, bundle = api_env

    # Invalid UTF-8 bytes or decode error on Redis get() fall back to None
    class _BytesRedis(FakeRedis):
        def get(self, name: str) -> Any:
            return b"\xff\xfe"

    class _RaiseUtf8Redis(FakeRedis):
        def get(self, name: str) -> Any:
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")

    assert PredictionCache(_BytesRedis()).get_json("2024_17:1") is None
    assert PredictionCache(_RaiseUtf8Redis()).get_json("2024_17:1") is None

    # Update 'ham' in 2024_17 to 3 stints (SOFT 1-2, MEDIUM 3-4, HARD 5-6) with only lap 4 flagged
    with Session(engine) as session:
        ham_laps = (
            session.query(Lap)
            .filter(Lap.race_id == "2024_17", Lap.driver_id == "ham")
            .order_by(Lap.lap_number)
            .all()
        )
        for row in ham_laps:
            if row.lap_number <= 2:
                row.stint, row.compound, row.is_pit_in = 1, "SOFT", False
            elif row.lap_number <= 4:
                row.stint, row.compound, row.is_pit_in = 2, "MEDIUM", (row.lap_number == 4)
            else:
                row.stint, row.compound, row.is_pit_in = 3, "HARD", False
        session.commit()

    app = create_app(engine=engine, cache=PredictionCache(fake_redis), model_bundle=bundle)
    with TestClient(app) as client:
        strat = client.get("/races/2024_17/strategy").json()
        ham = next(d for d in strat["drivers"] if d["driver_id"] == "ham")
        assert len(ham["stints"]) == 3
        assert ham["total_stops"] == 2
        assert [p["lap"] for p in ham["pit_stops"]] == [2, 4]
        assert ham["pit_stops"][0]["compound_before"] == "SOFT"
        assert ham["pit_stops"][0]["compound_after"] == "MEDIUM"
        assert ham["pit_stops"][1]["compound_before"] == "MEDIUM"
        assert ham["pit_stops"][1]["compound_after"] == "HARD"


def test_benchmark_runner_and_latency_summary(
    api_env: tuple[Any, FakeRedis, RaceOutcomeModels],
) -> None:
    """Verify cold vs. cached benchmark summary stats and strict MISS/HIT guards."""
    engine, fake_redis, bundle = api_env
    summary = summarize_latencies([10.0, 20.0, 30.0, 40.0])
    assert summary["count"] == 4.0
    assert summary["p50_ms"] == 25.0
    assert summary["p95_ms"] >= 35.0

    app = create_app(
        engine=engine,
        cache=PredictionCache(fake_redis),
        model_bundle=bundle,
    )
    with TestClient(app) as client:
        report = run_benchmark(
            client, race_id="2024_17", cold_laps=[1, 2, 3], cached_iterations=10
        )
        assert report["cold"]["count"] == 3.0
        assert report["cached"]["count"] == 10.0
        assert report["cold_cache_statuses"] == ["MISS", "MISS", "MISS"]
        assert report["cached_hit_rate"] == 1.0

        with pytest.raises(RuntimeError, match="non-MISS"):
            run_benchmark(client, race_id="2024_17", cold_laps=[1, 2], cached_iterations=3)

    app_no_cache = create_app(engine=engine, cache=None, model_bundle=bundle)
    with TestClient(app_no_cache) as client:
        with pytest.raises(RuntimeError, match="non-HIT"):
            run_benchmark(client, race_id="2024_17", cold_laps=[1], cached_iterations=2)


def test_health_strict_db_outage_versioned_cache_and_dotenv(
    api_env: tuple[Any, FakeRedis, RaceOutcomeModels],
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict health, versioned cache isolation, race_id validation, and .env fallback."""
    from dataclasses import replace

    import api.config as api_config

    engine, fake_redis, bundle = api_env

    # 1. Strict health returns 503 when model_bundle is missing, and 503 when DB fails
    app_no_model = create_app(engine=engine, cache=PredictionCache(fake_redis), model_bundle=None)
    with TestClient(app_no_model) as client:
        assert client.get("/health").status_code == 200
        strict_resp = client.get("/health?strict=true")
        assert strict_resp.status_code == 503
        assert strict_resp.json()["status"] == "degraded"
        assert client.get("/races/invalid$id/strategy").status_code == 422

    dead_engine = create_engine("sqlite+pysqlite:///:memory:")
    with TestClient(create_app(engine=dead_engine, cache=None, model_bundle=bundle)) as client:
        # Empty SQLite responds to SELECT 1; simulate DB outage via monkeypatch.
        monkeypatch.setattr("api.main.check_db_health", lambda _e: False)
        assert client.get("/health").status_code == 503
    dead_engine.dispose()
    monkeypatch.undo()

    # 2. Version bump misses prior model version cache
    app_v1 = create_app(engine=engine, cache=PredictionCache(fake_redis), model_bundle=bundle)
    with TestClient(app_v1) as client:
        assert client.get("/races/2024_17/predictions?lap=1").headers["X-Cache"] == "MISS"
        assert client.get("/races/2024_17/predictions?lap=1").headers["X-Cache"] == "HIT"

    bundle_v2 = replace(bundle, version="0.2.0")
    app_v2 = create_app(engine=engine, cache=PredictionCache(fake_redis), model_bundle=bundle_v2)
    with TestClient(app_v2) as client:
        assert client.get("/races/2024_17/predictions?lap=1").headers["X-Cache"] == "MISS"

    # 3. Unified .env fallback for MODEL_PATH, CACHE_TTL_SECONDS, and CORS_ORIGINS
    env_file = tmp_path / ".env"
    env_file.write_text(
        "MODEL_PATH=custom/model.joblib\n"
        "CACHE_TTL_SECONDS=120\n"
        "CORS_ORIGINS=https://example.com\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("MODEL_PATH", raising=False)
    monkeypatch.delenv("CACHE_TTL_SECONDS", raising=False)
    monkeypatch.delenv("CORS_ORIGINS", raising=False)
    monkeypatch.setattr(api_config, "_REPO_ENV_PATH", env_file)
    loaded = api_config.get_settings()
    assert str(loaded.model_path).replace("\\", "/") == "custom/model.joblib"
    assert loaded.cache_ttl_seconds == 120
    assert loaded.cors_origins == ("https://example.com",)


def test_health_recovers_after_transient_init_db_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup init_db failures must return 503 on /health until deferred init_db succeeds."""
    from sqlalchemy.exc import OperationalError

    engine = create_engine(
        "sqlite+pysqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    bundle = _fit_tiny_bundle()
    attempts = {"count": 0}
    real_init_db = init_db

    def flaky_init_db(target_engine: Any) -> None:
        attempts["count"] += 1
        if attempts["count"] <= 4:
            raise OperationalError("SELECT 1", {}, Exception("db starting"))
        real_init_db(target_engine)

    monkeypatch.setattr("api.main.create_db_engine", lambda _url: engine)
    monkeypatch.setattr("api.main.init_db", flaky_init_db)
    monkeypatch.setattr("api.main.time.sleep", lambda _s: None)

    try:
        with TestClient(create_app(cache=None, model_bundle=bundle)) as client:
            # Startup ran 3 attempts and failed; 4th attempt on first /health also fails -> 503.
            first = client.get("/health")
            assert first.status_code == 503
            assert first.json()["database"] == "unavailable"

            # 5th attempt on second /health succeeds and marks schema initialized -> 200.
            second = client.get("/health?strict=true")
            assert second.status_code == 200
            assert second.json()["database"] == "ok"
    finally:
        engine.dispose()
