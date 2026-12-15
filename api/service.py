"""Database queries, inference orchestration, and strategy builders for the API."""

from __future__ import annotations

import logging
import math
from typing import Any

import pandas as pd
from pydantic import ValidationError
from sqlalchemy import Engine, func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from api.cache import (
    PredictionCache,
    prediction_cache_key,
    strategy_cache_key,
    timeline_cache_key,
)
from api.schemas import (
    DriverPrediction,
    DriverStrategy,
    LapTimelineEntry,
    PitStopEvent,
    RacePredictionResponse,
    RacesResponse,
    RaceStrategyResponse,
    RaceSummary,
    RaceTimelineResponse,
    StintSummary,
)
from features import build_features, build_race_features
from features.engineering import FALLBACK_POSITION
from ingestion.db import get_session
from ingestion.models import Driver, Lap, Race, Result
from ml import RaceOutcomeModels, predict_race_probabilities

logger = logging.getLogger(__name__)


class RaceNotFoundError(ValueError):
    """Raised when a requested race_id does not exist in the database."""


class InvalidLapError(ValueError):
    """Raised when a requested lap is outside valid bounds for a race."""


class ModelUnavailableError(RuntimeError):
    """Raised when inference is requested without a loaded ML model bundle."""


def _clean_optional_int(value: Any, *, invalid_ge: int | None = None) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return None
    num = int(value)
    if invalid_ge is not None and num >= invalid_ge:
        return None
    return num


def _clean_optional_float(value: Any, digits: int = 4) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return None
    return round(float(value), digits)


def _clamp_prob(value: Any) -> float:
    num = float(value)
    if math.isnan(num):
        return 0.0
    return round(max(0.0, min(1.0, num)), 6)


def check_db_health(engine: Engine) -> bool:
    """Return True if the SQLAlchemy database engine responds to a trivial query."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except SQLAlchemyError as exc:
        logger.warning("Database health check failed: %s", exc)
        return False


def list_races(engine: Engine, season: int | None = None) -> RacesResponse:
    """List ingested races ordered chronologically, optionally filtered by season."""
    with get_session(engine) as session:
        stmt = select(Race).order_by(Race.season, Race.round, Race.race_id)
        if season is not None:
            stmt = stmt.where(Race.season == season)
        races = list(session.scalars(stmt).all())

    summaries = [RaceSummary.model_validate(race) for race in races]
    return RacesResponse(season=season, count=len(summaries), races=summaries)


def _get_race_or_raise(session: Session, race_id: str) -> Race:
    race = session.scalar(select(Race).where(Race.race_id == race_id))
    if race is None:
        raise RaceNotFoundError(f"Unknown race_id: {race_id}")
    return race


def _load_driver_metadata(session: Session, race_id: str) -> dict[str, dict[str, Any]]:
    """Map driver_id -> driver code, name, constructor, and grid position for one race."""
    result_rows = session.execute(
        select(
            Result.driver_id,
            Result.constructor,
            Result.grid_position,
            Driver.code,
            Driver.name,
        )
        .outerjoin(Driver, Result.driver_id == Driver.driver_id)
        .where(Result.race_id == race_id)
    ).mappings()

    meta: dict[str, dict[str, Any]] = {}
    for row in result_rows:
        did = str(row["driver_id"])
        meta[did] = {
            "driver_code": str(row["code"] or did.upper()),
            "driver_name": str(row["name"] or did),
            "constructor": row["constructor"],
            "grid_position": int(row["grid_position"]),
        }

    lap_driver_rows = session.execute(
        select(Driver.driver_id, Driver.code, Driver.name)
        .join(Lap, Lap.driver_id == Driver.driver_id)
        .where(Lap.race_id == race_id)
        .distinct()
    ).mappings()
    for row in lap_driver_rows:
        did = str(row["driver_id"])
        if did not in meta:
            meta[did] = {
                "driver_code": str(row["code"] or did.upper()),
                "driver_name": str(row["name"] or did),
                "constructor": None,
                "grid_position": None,
            }
    return meta


def _build_lap_predictions(
    merged_lap_df: pd.DataFrame, meta_map: dict[str, dict[str, Any]]
) -> tuple[bool, bool, bool, list[DriverPrediction]]:
    """Assemble sorted DriverPrediction schemas for a single lap DataFrame."""
    first_row = merged_lap_df.iloc[0]
    sc_active = bool(first_row.get("safety_car_active", False))
    vsc_active = bool(first_row.get("vsc_active", False))
    rain_flag = bool(first_row.get("rain_flag", False))

    entries: list[DriverPrediction] = []
    for row in merged_lap_df.to_dict(orient="records"):
        did = str(row["driver_id"])
        meta = meta_map.get(did, {})
        entries.append(
            DriverPrediction(
                driver_id=did,
                driver_code=str(meta.get("driver_code") or did.upper()),
                driver_name=str(meta.get("driver_name") or did),
                constructor=meta.get("constructor"),
                position=_clean_optional_int(row.get("position"), invalid_ge=FALLBACK_POSITION),
                grid_position=_clean_optional_int(
                    row.get("grid_position"), invalid_ge=FALLBACK_POSITION
                ),
                gap_to_leader=_clean_optional_float(row.get("gap_to_leader"), digits=3),
                tyre_compound=str(row.get("tyre_compound") or "UNKNOWN"),
                tyre_age=_clean_optional_int(row.get("tyre_age")),
                stops_made=max(0, _clean_optional_int(row.get("stops_made")) or 0),
                win_prob=_clamp_prob(row.get("win_prob", 0.0)),
                podium_prob=_clamp_prob(row.get("podium_prob", 0.0)),
            )
        )

    entries.sort(
        key=lambda item: (
            -item.win_prob,
            -item.podium_prob,
            item.position if item.position is not None else FALLBACK_POSITION,
            item.driver_id,
        )
    )
    return sc_active, vsc_active, rain_flag, entries


def _merge_features_and_probs(
    features_df: pd.DataFrame, model_bundle: RaceOutcomeModels
) -> pd.DataFrame:
    probs_df = predict_race_probabilities(model_bundle, features_df)
    return features_df.merge(
        probs_df[["race_id", "driver_id", "lap", "win_prob", "podium_prob"]],
        on=["race_id", "driver_id", "lap"],
        how="inner",
    )


def get_race_predictions(
    race_id: str,
    lap: int,
    engine: Engine,
    cache: PredictionCache,
    model_bundle: RaceOutcomeModels | None,
) -> tuple[RacePredictionResponse, bool]:
    """Return cached or freshly inferred driver probabilities for race_id at lap N."""
    if lap < 1:
        raise InvalidLapError(f"lap must be >= 1, got {lap}")
    if model_bundle is None:
        raise ModelUnavailableError("Trained model artifact is not loaded")

    cache_key = prediction_cache_key(race_id, lap, model_version=model_bundle.version)
    cached = cache.get_json(cache_key)
    if cached is not None:
        try:
            return RacePredictionResponse.model_validate(cached), True
        except ValidationError:
            logger.warning("Ignoring malformed cached payload at key %s", cache_key)

    with get_session(engine) as session:
        race = _get_race_or_raise(session, race_id)
        if race.total_laps is not None and race.total_laps > 0 and lap > race.total_laps:
            raise InvalidLapError(
                f"lap {lap} exceeds total_laps ({race.total_laps}) for {race_id}"
            )
        max_observed = session.scalar(
            select(func.max(Lap.lap_number)).where(Lap.race_id == race_id)
        )
        if max_observed is None or lap > int(max_observed):
            raise InvalidLapError(f"Lap {lap} has no telemetry for race {race_id}")
        meta_map = _load_driver_metadata(session, race_id)

    features_df = build_features(race_id, lap, engine=engine)
    if features_df.empty:
        raise InvalidLapError(f"No causal snapshot rows available for {race_id} at lap {lap}")

    merged = _merge_features_and_probs(features_df, model_bundle)
    sc_active, vsc_active, rain_flag, predictions = _build_lap_predictions(merged, meta_map)
    response = RacePredictionResponse(
        race_id=race_id,
        lap=lap,
        total_laps=race.total_laps,
        safety_car_active=sc_active,
        vsc_active=vsc_active,
        rain_flag=rain_flag,
        predictions=predictions,
    )
    cache.set_json(cache_key, response.model_dump(mode="json"))
    return response, False


def get_race_timeline(
    race_id: str,
    engine: Engine,
    cache: PredictionCache,
    model_bundle: RaceOutcomeModels | None,
) -> tuple[RaceTimelineResponse, bool]:
    """Compute or retrieve the full lap-by-lap probability timeline for a race."""
    if model_bundle is None:
        raise ModelUnavailableError("Trained model artifact is not loaded")

    tl_key = timeline_cache_key(race_id, model_version=model_bundle.version)
    cached = cache.get_json(tl_key)
    if cached is not None:
        try:
            return RaceTimelineResponse.model_validate(cached), True
        except ValidationError:
            logger.warning("Ignoring malformed cached timeline at key %s", tl_key)

    with get_session(engine) as session:
        race = _get_race_or_raise(session, race_id)
        meta_map = _load_driver_metadata(session, race_id)

    features_df = build_race_features(race_id, engine=engine, include_targets=False)
    if features_df.empty:
        empty_resp = RaceTimelineResponse(
            race_id=race.race_id,
            name=race.name,
            season=race.season,
            round=race.round,
            total_laps=race.total_laps,
            laps=[],
        )
        return empty_resp, False

    merged = _merge_features_and_probs(features_df, model_bundle).sort_values("lap")
    lap_entries: list[LapTimelineEntry] = []
    cache_batch: dict[str, dict[str, Any]] = {}

    for lap_num, lap_df in merged.groupby("lap", sort=True):
        lap_int = int(lap_num)
        sc_active, vsc_active, rain_flag, predictions = _build_lap_predictions(lap_df, meta_map)
        entry = LapTimelineEntry(
            lap=lap_int,
            safety_car_active=sc_active,
            vsc_active=vsc_active,
            rain_flag=rain_flag,
            predictions=predictions,
        )
        lap_entries.append(entry)
        per_lap_resp = RacePredictionResponse(
            race_id=race.race_id,
            lap=lap_int,
            total_laps=race.total_laps,
            safety_car_active=sc_active,
            vsc_active=vsc_active,
            rain_flag=rain_flag,
            predictions=predictions,
        )
        cache_batch[
            prediction_cache_key(race.race_id, lap_int, model_version=model_bundle.version)
        ] = per_lap_resp.model_dump(mode="json")

    timeline = RaceTimelineResponse(
        race_id=race.race_id,
        name=race.name,
        season=race.season,
        round=race.round,
        total_laps=race.total_laps,
        laps=lap_entries,
    )
    cache_batch[tl_key] = timeline.model_dump(mode="json")
    cache.set_many_json(cache_batch)
    return timeline, False


def _is_new_stint(prev: Lap, curr: Lap) -> bool:
    if curr.stint is not None and prev.stint is not None:
        return curr.stint != prev.stint
    if prev.is_pit_in:
        return True
    prev_c = (prev.compound or "UNKNOWN").upper()
    curr_c = (curr.compound or "UNKNOWN").upper()
    return prev_c != "UNKNOWN" and curr_c != "UNKNOWN" and curr_c != prev_c


def _summarize_stint_group(stint_index: int, rows: list[Lap]) -> StintSummary:
    compounds = [str(r.compound).upper() for r in rows if r.compound and r.compound != "UNKNOWN"]
    compound = compounds[0] if compounds else str(rows[0].compound or "UNKNOWN").upper()
    ages = [int(r.tyre_age) for r in rows if r.tyre_age is not None]
    start_lap = int(rows[0].lap_number)
    end_lap = int(rows[-1].lap_number)
    return StintSummary(
        stint=stint_index,
        compound=compound,
        start_lap=start_lap,
        end_lap=end_lap,
        lap_count=len(rows),
        tyre_age_start=ages[0] if ages else None,
        tyre_age_end=ages[-1] if ages else None,
    )


def _build_pit_stops(
    ordered: list[Lap],
    stint_groups: list[list[Lap]],
    stints: list[StintSummary],
) -> list[PitStopEvent]:
    """Reconcile recorded pit-in flags with missing stint transitions."""
    lap_to_stint_idx = {
        int(row.lap_number): idx
        for idx, group in enumerate(stint_groups)
        for row in group
    }
    raw_stops: list[tuple[int, str | None, str | None]] = []
    covered_transitions: set[int] = set()

    for pit_row in ordered:
        if not pit_row.is_pit_in:
            continue
        pit_lap = int(pit_row.lap_number)
        stint_idx = lap_to_stint_idx[pit_lap]
        covered_transitions.add(stint_idx)
        before_c = stints[stint_idx].compound
        after_c = stints[stint_idx + 1].compound if stint_idx + 1 < len(stints) else None
        raw_stops.append((pit_lap, before_c, after_c))

    for stint_idx in range(len(stints) - 1):
        if stint_idx not in covered_transitions:
            raw_stops.append(
                (
                    stints[stint_idx].end_lap,
                    stints[stint_idx].compound,
                    stints[stint_idx + 1].compound,
                )
            )

    raw_stops.sort(key=lambda item: item[0])
    return [
        PitStopEvent(
            lap=pit_lap,
            stop_number=stop_num,
            compound_before=before_c,
            compound_after=after_c,
        )
        for stop_num, (pit_lap, before_c, after_c) in enumerate(raw_stops, start=1)
    ]


def _compute_driver_strategy(
    driver_id: str,
    driver_laps: list[Lap],
    meta: dict[str, Any],
) -> DriverStrategy:
    """Derive ordered tyre stints and pit stop transitions for one driver."""
    ordered = sorted(driver_laps, key=lambda row: row.lap_number)
    stint_groups: list[list[Lap]] = [[ordered[0]]]
    for prev, curr in zip(ordered, ordered[1:], strict=False):
        if _is_new_stint(prev, curr):
            stint_groups.append([curr])
        else:
            stint_groups[-1].append(curr)

    stints = [
        _summarize_stint_group(idx, group) for idx, group in enumerate(stint_groups, start=1)
    ]
    pit_stops = _build_pit_stops(ordered, stint_groups, stints)

    return DriverStrategy(
        driver_id=driver_id,
        driver_code=str(meta.get("driver_code") or driver_id.upper()),
        driver_name=str(meta.get("driver_name") or driver_id),
        constructor=meta.get("constructor"),
        total_stops=len(pit_stops),
        stints=stints,
        pit_stops=pit_stops,
    )


def get_race_strategy(
    race_id: str,
    engine: Engine,
    cache: PredictionCache,
) -> tuple[RaceStrategyResponse, bool]:
    """Compute or retrieve per-driver tyre stints and pit stops for a race."""
    strat_key = strategy_cache_key(race_id)
    cached = cache.get_json(strat_key)
    if cached is not None:
        try:
            return RaceStrategyResponse.model_validate(cached), True
        except ValidationError:
            logger.warning("Ignoring malformed cached strategy at key %s", strat_key)

    with get_session(engine) as session:
        race = _get_race_or_raise(session, race_id)
        meta_map = _load_driver_metadata(session, race_id)
        lap_rows = list(
            session.scalars(
                select(Lap)
                .where(Lap.race_id == race_id)
                .order_by(Lap.driver_id, Lap.lap_number)
            ).all()
        )

    laps_by_driver: dict[str, list[Lap]] = {}
    for row in lap_rows:
        laps_by_driver.setdefault(str(row.driver_id), []).append(row)

    strategies = [
        _compute_driver_strategy(did, rows, meta_map.get(did, {}))
        for did, rows in laps_by_driver.items()
    ]
    strategies.sort(
        key=lambda item: (
            (meta_map.get(item.driver_id, {}).get("grid_position") or FALLBACK_POSITION),
            item.driver_code,
        )
    )

    response = RaceStrategyResponse(
        race_id=race.race_id,
        name=race.name,
        season=race.season,
        round=race.round,
        total_laps=race.total_laps,
        drivers=strategies,
    )
    cache.set_json(strat_key, response.model_dump(mode="json"))
    return response, False
