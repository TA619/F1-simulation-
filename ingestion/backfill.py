"""Idempotent multi-season backfill script for 2023-2025 F1 races."""

from __future__ import annotations

import argparse
import logging

from sqlalchemy import Engine, select

from ingestion.cleaning import make_race_id
from ingestion.clients import JolpicaClient, OpenF1Client
from ingestion.db import get_session, init_db
from ingestion.load_race import load_race, managed_ingestion_resources
from ingestion.models import Race

logger = logging.getLogger(__name__)

DEFAULT_SEASONS = [2023, 2024, 2025]


def _get_existing_race_ids(engine: Engine) -> set[str]:
    with get_session(engine) as session:
        return set(session.scalars(select(Race.race_id)).all())


def _backfill_season(
    season: int,
    db_engine: Engine,
    j_client: JolpicaClient,
    o_client: OpenF1Client,
    existing_ids: set[str],
    force_refresh: bool,
) -> tuple[list[str], list[str], list[str]]:
    succeeded: list[str] = []
    skipped: list[str] = []
    failed: list[str] = []

    try:
        schedule = j_client.get_schedule(season, force_refresh=force_refresh)
        openf1_sessions = o_client.get_race_sessions(season, force_refresh=force_refresh)
    except Exception as exc:
        logger.exception("Failed to fetch season %d metadata: %s", season, exc)
        return succeeded, skipped, [f"{season}_schedule"]

    logger.info("Season %d: found %d scheduled races", season, len(schedule))
    for race_entry in schedule:
        round_num = int(race_entry["round"])
        race_id = make_race_id(season, round_num)
        if race_id in existing_ids:
            skipped.append(race_id)
            continue
        try:
            load_race(
                season=season,
                round_num=round_num,
                engine=db_engine,
                jolpica_client=j_client,
                openf1_client=o_client,
                openf1_sessions=openf1_sessions,
                force_refresh=force_refresh,
            )
            succeeded.append(race_id)
        except Exception as exc:
            logger.exception("Failed to ingest %s: %s", race_id, exc)
            failed.append(race_id)

    return succeeded, skipped, failed


def backfill_seasons(
    seasons: list[int],
    engine: Engine | None = None,
    jolpica_client: JolpicaClient | None = None,
    openf1_client: OpenF1Client | None = None,
    force_refresh: bool = False,
    skip_existing: bool = False,
) -> dict[str, list[str]]:
    """Backfill all scheduled races for the given seasons."""
    succeeded: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []

    with managed_ingestion_resources(engine, jolpica_client, openf1_client) as (
        db_engine,
        j_client,
        o_client,
    ):
        init_db(db_engine)
        existing_ids = _get_existing_race_ids(db_engine) if skip_existing else set()
        for season in seasons:
            s_ok, s_skip, s_fail = _backfill_season(
                season=season,
                db_engine=db_engine,
                j_client=j_client,
                o_client=o_client,
                existing_ids=existing_ids,
                force_refresh=force_refresh,
            )
            succeeded.extend(s_ok)
            skipped.extend(s_skip)
            failed.extend(s_fail)

    logger.info(
        "Backfill finished: %d succeeded, %d skipped, %d failed",
        len(succeeded),
        len(skipped),
        len(failed),
    )
    return {"succeeded": succeeded, "skipped": skipped, "failed": failed}


def main() -> None:
    """CLI entrypoint for backfilling F1 seasons."""
    parser = argparse.ArgumentParser(description="Backfill F1 races into Postgres.")
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=DEFAULT_SEASONS,
        help="Seasons to backfill (default: 2023 2024 2025)",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Bypass disk cache and re-fetch API responses",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip races already present in the database",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    summary = backfill_seasons(
        seasons=args.seasons,
        force_refresh=args.force_refresh,
        skip_existing=args.skip_existing,
    )
    if summary["failed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
