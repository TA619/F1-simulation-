"""Load, clean, and upsert a single F1 Grand Prix into the database."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import Any

import httpx
from sqlalchemy import Engine, delete

from ingestion.cleaning import CleanedRaceBundle, clean_race_data, match_openf1_session
from ingestion.clients import JolpicaClient, OpenF1Client
from ingestion.db import create_db_engine, get_session, init_db, upsert_rows
from ingestion.models import Driver, Lap, Race, Result, Weather

logger = logging.getLogger(__name__)


@contextmanager
def managed_ingestion_resources(
    engine: Engine | None = None,
    jolpica_client: JolpicaClient | None = None,
    openf1_client: OpenF1Client | None = None,
) -> Iterator[tuple[Engine, JolpicaClient, OpenF1Client]]:
    """Manage DB engine and API client lifecycles cleanly across single or batch runs."""
    owns_engine = engine is None
    db_engine = engine or create_db_engine()
    j_ctx = nullcontext(jolpica_client) if jolpica_client else JolpicaClient()
    o_ctx = nullcontext(openf1_client) if openf1_client else OpenF1Client()

    try:
        if owns_engine:
            init_db(db_engine)
        with j_ctx as j_client, o_ctx as o_client:
            yield db_engine, j_client, o_client
    finally:
        if owns_engine:
            db_engine.dispose()


def persist_race_bundle(engine: Engine, bundle: CleanedRaceBundle) -> None:
    """Atomically replace race child rows and upsert a cleaned race bundle."""
    race_id = bundle.race["race_id"]
    with get_session(engine) as session:
        upsert_rows(session, Race, [bundle.race], ["race_id"])
        upsert_rows(session, Driver, bundle.drivers, ["driver_id"])
        session.execute(delete(Lap).where(Lap.race_id == race_id))
        session.execute(delete(Weather).where(Weather.race_id == race_id))
        session.execute(delete(Result).where(Result.race_id == race_id))
        upsert_rows(session, Result, bundle.results, ["race_id", "driver_id"])
        upsert_rows(session, Lap, bundle.laps, ["race_id", "driver_id", "lap_number"])
        upsert_rows(session, Weather, bundle.weather, ["race_id", "lap_number"])


def _safe_openf1_call(fn: Any, label: str, season: int, round_num: int) -> list[dict[str, Any]]:
    try:
        data = fn()
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            logger.warning("OpenF1 %s returned 404 for %d R%d", label, season, round_num)
            return []
        raise
    if not data:
        logger.warning("OpenF1 %s returned empty for %d R%d", label, season, round_num)
    return data


def _fetch_openf1_bundle(
    o_client: OpenF1Client,
    race_meta: dict[str, Any],
    season: int,
    round_num: int,
    openf1_sessions: list[dict[str, Any]] | None,
    force_refresh: bool,
) -> dict[str, Any]:
    """Fetch optional OpenF1 enrichment data for a matched session."""
    sessions = (
        openf1_sessions
        if openf1_sessions is not None
        else o_client.get_race_sessions(season, force_refresh=force_refresh)
    )
    of1_session = match_openf1_session(race_meta, sessions)
    if of1_session is None:
        logger.warning(
            "No OpenF1 session matched for %d round %d; tyre/weather fields will be null",
            season,
            round_num,
        )
        return {"openf1_session": None}

    session_key = int(of1_session["session_key"])
    logger.info("Matched OpenF1 session_key=%d", session_key)
    return {
        "openf1_session": of1_session,
        "openf1_drivers": _safe_openf1_call(
            lambda: o_client.get_drivers(session_key, force_refresh=force_refresh),
            "drivers",
            season,
            round_num,
        ),
        "openf1_laps": _safe_openf1_call(
            lambda: o_client.get_laps(session_key, force_refresh=force_refresh),
            "laps",
            season,
            round_num,
        ),
        "openf1_stints": _safe_openf1_call(
            lambda: o_client.get_stints(session_key, force_refresh=force_refresh),
            "stints",
            season,
            round_num,
        ),
        "openf1_weather": _safe_openf1_call(
            lambda: o_client.get_weather(session_key, force_refresh=force_refresh),
            "weather",
            season,
            round_num,
        ),
        "openf1_race_control": o_client.get_race_control(
            session_key, force_refresh=force_refresh
        ),
    }


def load_race(
    season: int,
    round_num: int,
    engine: Engine | None = None,
    jolpica_client: JolpicaClient | None = None,
    openf1_client: OpenF1Client | None = None,
    openf1_sessions: list[dict[str, Any]] | None = None,
    force_refresh: bool = False,
) -> CleanedRaceBundle:
    """Fetch, clean, and upsert a single (season, round_num) race."""
    with managed_ingestion_resources(engine, jolpica_client, openf1_client) as (
        db_engine,
        j_client,
        o_client,
    ):
        logger.info("Fetching Jolpica data for %d round %d", season, round_num)
        race_meta = j_client.get_results(season, round_num, force_refresh=force_refresh)
        jolpica_laps = j_client.get_laps(season, round_num, force_refresh=force_refresh)
        jolpica_pitstops = j_client.get_pitstops(
            season, round_num, force_refresh=force_refresh
        )
        of1_inputs = _fetch_openf1_bundle(
            o_client=o_client,
            race_meta=race_meta,
            season=season,
            round_num=round_num,
            openf1_sessions=openf1_sessions,
            force_refresh=force_refresh,
        )
        bundle = clean_race_data(
            season=season,
            round_num=round_num,
            race_meta=race_meta,
            jolpica_laps=jolpica_laps,
            jolpica_pitstops=jolpica_pitstops,
            **of1_inputs,
        )
        persist_race_bundle(db_engine, bundle)
        logger.info(
            "Upserted %s (%s): %d drivers, %d laps, %d weather rows",
            bundle.race["race_id"],
            bundle.race["name"],
            len(bundle.drivers),
            len(bundle.laps),
            len(bundle.weather),
        )
        return bundle


def main() -> None:
    """CLI entrypoint for loading a single race."""
    parser = argparse.ArgumentParser(description="Load a single F1 race into Postgres.")
    parser.add_argument(
        "--season", type=int, required=True, help="F1 season year (e.g. 2023)"
    )
    parser.add_argument(
        "--round", type=int, required=True, dest="round_num", help="Round number"
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass disk cache and re-fetch API responses",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    load_race(
        season=args.season,
        round_num=args.round_num,
        force_refresh=args.force_refresh,
    )


if __name__ == "__main__":
    main()
