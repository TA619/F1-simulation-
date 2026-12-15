"""Database schema, idempotent upsert, and orchestration tests."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import create_engine, event, func, select

from ingestion.backfill import backfill_seasons
from ingestion.cleaning import clean_race_data
from ingestion.db import get_database_url, get_session, init_db, normalize_database_url
from ingestion.load_race import load_race, persist_race_bundle
from ingestion.models import Driver, Lap, Race, Result, Weather


class _StubJolpica:
    def __init__(self, race_inputs: dict[str, Any]) -> None:
        self._inputs = race_inputs
        self.lap_calls = 0

    def get_schedule(self, season: int, force_refresh: bool = False):
        return [{"round": "6"}]

    def get_results(self, season: int, round_num: int, force_refresh: bool = False):
        return self._inputs["race_meta"]

    def get_laps(self, season: int, round_num: int, force_refresh: bool = False):
        self.lap_calls += 1
        return self._inputs["jolpica_laps"]

    def get_pitstops(self, season: int, round_num: int, force_refresh: bool = False):
        return self._inputs["jolpica_pitstops"]


class _StubOpenF1:
    def __init__(self, race_inputs: dict[str, Any]) -> None:
        self._inputs = race_inputs

    def get_race_sessions(self, season: int, force_refresh: bool = False):
        return [self._inputs["openf1_session"]]

    def get_drivers(self, session_key: int, force_refresh: bool = False):
        return self._inputs["openf1_drivers"]

    def get_laps(self, session_key: int, force_refresh: bool = False):
        return []

    def get_stints(self, session_key: int, force_refresh: bool = False):
        return self._inputs["openf1_stints"]

    def get_weather(self, session_key: int, force_refresh: bool = False):
        return self._inputs["openf1_weather"]

    def get_race_control(self, session_key: int, force_refresh: bool = False):
        return self._inputs["openf1_race_control"]


def _sqlite_fk_engine():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    init_db(engine)
    return engine


def test_persist_race_bundle_is_idempotent_and_cleans_orphans(
    race_inputs: dict[str, Any],
) -> None:
    """Re-persisting a race updates parent rows and removes stale child rows."""
    engine = _sqlite_fk_engine()
    bundle = clean_race_data(season=2023, round_num=6, **race_inputs)
    persist_race_bundle(engine, bundle)

    updated_bundle = type(bundle)(
        race=dict(bundle.race, name="Monaco GP Updated"),
        drivers=bundle.drivers,
        results=bundle.results[:2],
        laps=[lap for lap in bundle.laps if lap["lap_number"] <= 2],
        weather=bundle.weather[:2],
    )
    persist_race_bundle(engine, updated_bundle)

    with get_session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Race)) == 1
        assert session.scalar(select(func.count()).select_from(Driver)) == 3
        assert session.scalar(select(func.count()).select_from(Result)) == 2
        assert session.scalar(select(func.count()).select_from(Lap)) == 6
        assert session.scalar(select(func.count()).select_from(Weather)) == 2

        stored_race = session.scalar(select(Race).where(Race.race_id == "2023_06"))
        assert stored_race is not None
        assert stored_race.name == "Monaco GP Updated"


def test_persist_large_batch_chunking(race_inputs: dict[str, Any]) -> None:
    """Verify multi-chunk upserts (>250 rows) succeed cleanly."""
    engine = _sqlite_fk_engine()
    bundle = clean_race_data(season=2023, round_num=6, **race_inputs)
    many_laps = [dict(bundle.laps[0], lap_number=idx + 1) for idx in range(300)]
    large_bundle = type(bundle)(
        race=bundle.race,
        drivers=bundle.drivers,
        results=bundle.results,
        laps=many_laps,
        weather=bundle.weather,
    )
    persist_race_bundle(engine, large_bundle)

    with get_session(engine) as session:
        assert session.scalar(select(func.count()).select_from(Lap)) == 300


def test_load_race_and_backfill_skip_existing(race_inputs: dict[str, Any]) -> None:
    """Verify load_race and backfill_seasons with skip_existing using mock clients."""
    engine = _sqlite_fk_engine()
    j_stub = _StubJolpica(race_inputs)
    o_stub = _StubOpenF1(race_inputs)

    load_race(2023, 6, engine=engine, jolpica_client=j_stub, openf1_client=o_stub)  # type: ignore[arg-type]
    assert j_stub.lap_calls == 1

    summary = backfill_seasons(
        [2023],
        engine=engine,
        jolpica_client=j_stub,  # type: ignore[arg-type]
        openf1_client=o_stub,  # type: ignore[arg-type]
        skip_existing=True,
    )
    assert summary == {"succeeded": [], "skipped": ["2023_06"], "failed": []}
    assert j_stub.lap_calls == 1


def test_normalize_database_url() -> None:
    """Normalize Render-style postgres:// and bare postgresql:// URLs for psycopg2."""
    assert (
        normalize_database_url("postgres://u:p@host:5432/db")
        == "postgresql+psycopg2://u:p@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql://u:p@host:5432/db")
        == "postgresql+psycopg2://u:p@host:5432/db"
    )
    assert (
        normalize_database_url("postgresql+psycopg2://u:p@host:5432/db")
        == "postgresql+psycopg2://u:p@host:5432/db"
    )
    assert normalize_database_url("sqlite:///:memory:") == "sqlite:///:memory:"


def test_get_database_url_encodes_postgres_password(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discrete POSTGRES_* env vars must percent-encode @ and : in passwords."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "db")
    monkeypatch.setenv("POSTGRES_PORT", "5432")
    monkeypatch.setenv("POSTGRES_USER", "f1user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "p@ss:word/1")
    monkeypatch.setenv("POSTGRES_DB", "f1_insights")
    assert get_database_url() == "postgresql+psycopg2://f1user:p%40ss%3Aword%2F1@db:5432/f1_insights"
