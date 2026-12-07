"""Database-backed feature builders for inference and training datasets."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pandas as pd
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from features.engineering import (
    _coerce_output_dtypes,
    attach_targets,
    build_features_from_data,
    compute_form_stats,
)
from ingestion.db import create_db_engine, get_session
from ingestion.models import Lap, Race, Result, Weather


@contextmanager
def _managed_engine(engine: Engine | None) -> Iterator[Engine]:
    owns_engine = engine is None
    db_engine = engine or create_db_engine()
    try:
        yield db_engine
    finally:
        if owns_engine:
            db_engine.dispose()


def _empty_output(include_targets: bool) -> pd.DataFrame:
    empty = _coerce_output_dtypes(pd.DataFrame())
    return attach_targets(empty, pd.DataFrame()) if include_targets else empty


def _load_race_info(session: Session, race_id: str) -> dict[str, Any]:
    race = session.scalar(select(Race).where(Race.race_id == race_id))
    if race is None:
        raise ValueError(f"Unknown race_id: {race_id}")
    return {
        "race_id": race.race_id,
        "season": race.season,
        "round": race.round,
        "date": race.date,
        "total_laps": race.total_laps,
    }


def _query_laps_df(session: Session, race_id: str, max_lap: int | None) -> pd.DataFrame:
    lap_stmt = select(
        Lap.race_id,
        Lap.driver_id,
        Lap.lap_number,
        Lap.position,
        Lap.lap_time_ms,
        Lap.lap_end_ts,
        Lap.compound,
        Lap.tyre_age,
        Lap.is_pit_in,
        Lap.is_pit_out,
        Lap.safety_car,
        Lap.vsc,
        Lap.red,
        Lap.gap_to_leader_s,
    ).where(Lap.race_id == race_id)
    if max_lap is not None:
        lap_stmt = lap_stmt.where(Lap.lap_number <= max_lap)
    df = pd.DataFrame(session.execute(lap_stmt).mappings().all())
    if not df.empty:
        df["lap_end_ts"] = pd.to_datetime(df["lap_end_ts"], utc=True, errors="coerce")
    return df


def _query_prior_results(session: Session, up_to_date: Any | None = None) -> pd.DataFrame:
    stmt = select(
        Result.race_id,
        Result.driver_id,
        Result.constructor,
        Result.final_position,
        Race.date.label("race_date"),
        Race.season,
        Race.round,
    ).join(Race, Result.race_id == Race.race_id)
    if up_to_date is not None:
        stmt = stmt.where(Race.date <= up_to_date)
    return pd.DataFrame(session.execute(stmt).mappings().all())


def _load_causal_race_inputs(
    session: Session,
    race_info: dict[str, Any],
    max_lap: int | None,
    include_targets: bool,
    prior_results_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Query race laps, results, weather, and prior race results."""
    race_id = race_info["race_id"]
    laps_df = _query_laps_df(session, race_id, max_lap)

    result_cols = [Result.driver_id, Result.constructor, Result.grid_position]
    if include_targets:
        result_cols.append(Result.final_position)
    results_df = pd.DataFrame(
        session.execute(select(*result_cols).where(Result.race_id == race_id)).mappings().all()
    )

    weather_stmt = select(Weather.lap_number, Weather.track_temp, Weather.rain).where(
        Weather.race_id == race_id
    )
    if max_lap is not None:
        weather_stmt = weather_stmt.where(Weather.lap_number <= max_lap)
    weather_df = pd.DataFrame(session.execute(weather_stmt).mappings().all())

    prior_df = (
        prior_results_df
        if prior_results_df is not None
        else _query_prior_results(session, up_to_date=race_info["date"])
    )
    return laps_df, results_df, weather_df, prior_df


def build_features(
    race_id: str,
    lap: int,
    engine: Engine | None = None,
) -> pd.DataFrame:
    """Build strictly leakage-free features for race_id at lap N."""
    if lap < 1:
        raise ValueError(f"lap must be >= 1, got {lap}")

    with _managed_engine(engine) as db_engine, get_session(db_engine) as session:
        race_info = _load_race_info(session, race_id)
        total_laps = race_info["total_laps"]
        if total_laps is not None and total_laps > 0 and lap > total_laps:
            raise ValueError(f"lap {lap} exceeds total_laps ({total_laps}) for {race_id}")
        laps_df, results_df, weather_df, prior_df = _load_causal_race_inputs(
            session, race_info, max_lap=lap, include_targets=False
        )

    return build_features_from_data(
        race_info=race_info,
        laps_df=laps_df,
        results_df=results_df,
        weather_df=weather_df,
        prior_results_df=prior_df,
        lap=lap,
    )


def build_race_features(
    race_id: str,
    engine: Engine | None = None,
    include_targets: bool = False,
    prior_results_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build per-lap features across every completed lap of a race."""
    with _managed_engine(engine) as db_engine, get_session(db_engine) as session:
        race_info = _load_race_info(session, race_id)
        laps_df, results_df, weather_df, prior_df = _load_causal_race_inputs(
            session,
            race_info,
            max_lap=None,
            include_targets=include_targets,
            prior_results_df=prior_results_df,
        )

    if laps_df.empty:
        return _empty_output(include_targets)

    max_observed = int(laps_df["lap_number"].max())
    raw_total = race_info["total_laps"]
    max_lap = (
        min(int(raw_total), max_observed)
        if raw_total is not None and int(raw_total) > 0
        else max_observed
    )
    precomputed_forms = compute_form_stats(prior_df, race_info)

    frames = [
        build_features_from_data(
            race_info=race_info,
            laps_df=laps_df,
            results_df=results_df,
            weather_df=weather_df,
            prior_results_df=prior_df,
            lap=lap_num,
            precomputed_forms=precomputed_forms,
        )
        for lap_num in range(1, max_lap + 1)
    ]
    non_empty = [frame for frame in frames if not frame.empty]
    if not non_empty:
        return _empty_output(include_targets)
    combined = pd.concat(non_empty, ignore_index=True)
    return attach_targets(combined, results_df) if include_targets else combined


def build_training_dataset(
    seasons: list[int] | None = None,
    engine: Engine | None = None,
    include_targets: bool = True,
) -> pd.DataFrame:
    """Build the multi-race feature dataset ordered chronologically by race date."""
    if seasons is not None and len(seasons) == 0:
        return _empty_output(include_targets)

    with _managed_engine(engine) as db_engine:
        with get_session(db_engine) as session:
            stmt = select(Race.race_id).order_by(Race.date, Race.season, Race.round)
            if seasons is not None:
                stmt = stmt.where(Race.season.in_(seasons))
            race_ids = list(session.scalars(stmt).all())
            if not race_ids:
                return _empty_output(include_targets)
            all_prior_df = _query_prior_results(session)

        frames = [
            build_race_features(
                rid,
                engine=db_engine,
                include_targets=include_targets,
                prior_results_df=all_prior_df,
            )
            for rid in race_ids
        ]

    non_empty = [frame for frame in frames if not frame.empty]
    if not non_empty:
        return _empty_output(include_targets)
    return pd.concat(non_empty, ignore_index=True)
