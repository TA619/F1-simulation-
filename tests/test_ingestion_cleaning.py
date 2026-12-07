"""Unit tests for Phase 2 race data cleaning and normalization."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest

from ingestion.cleaning import (
    build_driver_number_map,
    clean_race_data,
    match_openf1_session,
    normalize_compound,
    parse_lap_time_ms,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1:23.456", 83456),
        ("58.123", 58123),
        ("1:02:03.500", 3723500),
        (None, None),
        ("", None),
        ("invalid", None),
    ],
)
def test_parse_lap_time_ms(raw: str | None, expected: int | None) -> None:
    """Parse Jolpica lap time strings into integer milliseconds."""
    assert parse_lap_time_ms(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("soft", "SOFT"),
        (" MEDIUM ", "MEDIUM"),
        ("HARD", "HARD"),
        ("INTERMEDIATE", "INTERMEDIATE"),
        ("WET", "WET"),
        ("C3", "UNKNOWN"),
        (None, "UNKNOWN"),
    ],
)
def test_normalize_compound(raw: str | None, expected: str) -> None:
    """Normalize tyre compounds to canonical F1 labels."""
    assert normalize_compound(raw) == expected


def test_match_openf1_session_fallback_and_country_alias() -> None:
    """Match OpenF1 Race session with +/-1 day fallback and country alias tie-breaking."""
    race_meta = {
        "date": "2023-11-19",
        "Circuit": {
            "circuitName": "Las Vegas Strip Street Circuit",
            "Location": {"country": "USA"},
        },
    }
    sessions = [
        {
            "session_key": 1001,
            "date_start": "2023-11-18T06:00:00+00:00",
            "country_name": "Other",
            "circuit_short_name": "Other",
        },
        {
            "session_key": 9149,
            "date_start": "2023-11-19T06:00:00+00:00",
            "country_name": "United States",
            "circuit_short_name": "Las Vegas",
        },
    ]
    matched = match_openf1_session(race_meta, sessions)
    assert matched is not None
    assert matched["session_key"] == 9149

    # +/-1 day fallback when UTC date differs from local race date
    near = match_openf1_session(
        {"date": "2023-11-20", "Circuit": {"circuitName": "", "Location": {"country": "USA"}}},
        [sessions[1]],
    )
    assert near is not None
    assert near["session_key"] == 9149


def test_build_driver_number_map_uses_code_then_number() -> None:
    """Map drivers by 3-letter code first, falling back to permanent car number."""
    results = [
        {
            "number": "1",
            "Driver": {"driverId": "max_verstappen", "code": "VER", "permanentNumber": "33"},
        },
        {
            "number": "20",
            "Driver": {"driverId": "kevin_magnussen", "code": "", "permanentNumber": "20"},
        },
    ]
    of1_drivers = [
        {"driver_number": 1, "name_acronym": "VER"},
        {"driver_number": 20, "name_acronym": "MAG"},
    ]
    assert build_driver_number_map(results, of1_drivers) == {
        "max_verstappen": 1,
        "kevin_magnussen": 20,
    }


def test_clean_race_data_rules(race_inputs: dict[str, Any]) -> None:
    """Verify pit-lane grid=0, DNF handling, gaps, pit-in, SC flags, and weather alignment."""
    bundle = clean_race_data(season=2023, round_num=6, **race_inputs)

    assert bundle.race["race_id"] == "2023_06"
    assert bundle.race["total_laps"] == 3

    results_by_driver = {r["driver_id"]: r for r in bundle.results}
    assert results_by_driver["max_verstappen"]["grid_position"] == 1
    assert results_by_driver["max_verstappen"]["is_pit_lane_start"] is False
    assert results_by_driver["perez"]["is_pit_lane_start"] is True
    assert results_by_driver["perez"]["grid_position"] == 6
    assert results_by_driver["kevin_magnussen"]["final_position"] is None

    laps_by_key = {(r["driver_id"], r["lap_number"]): r for r in bundle.laps}
    assert laps_by_key[("max_verstappen", 2)]["gap_to_leader_s"] == 0.0
    assert laps_by_key[("perez", 2)]["gap_to_leader_s"] == 3.0
    assert laps_by_key[("perez", 2)]["is_pit_in"] is True
    assert laps_by_key[("perez", 3)]["is_pit_out"] is True
    assert laps_by_key[("kevin_magnussen", 2)]["is_pit_in"] is False
    assert laps_by_key[("perez", 2)]["compound"] == "HARD"
    assert laps_by_key[("perez", 2)]["tyre_age"] == 3
    assert laps_by_key[("perez", 3)]["compound"] == "SOFT"
    assert laps_by_key[("perez", 3)]["tyre_age"] == 0
    assert laps_by_key[("max_verstappen", 1)]["safety_car"] is False
    assert laps_by_key[("max_verstappen", 3)]["safety_car"] is True

    weather_by_lap = {w["lap_number"]: w for w in bundle.weather}
    assert weather_by_lap[1]["rain"] is False
    assert weather_by_lap[3]["rain"] is True
    assert weather_by_lap[3]["air_temp"] == 23.0


def test_missing_lap_time_invalidates_cumulative_gap_and_uses_openf1_fallback(
    race_inputs: dict[str, Any],
) -> None:
    """Missing lap_time_ms without OpenF1 fallback must yield gap_to_leader_s=None."""
    race_inputs["jolpica_laps"][1]["Timings"][1]["time"] = None
    bundle = clean_race_data(season=2023, round_num=6, **race_inputs)
    laps_by_key = {(r["driver_id"], r["lap_number"]): r for r in bundle.laps}

    assert laps_by_key[("perez", 2)]["gap_to_leader_s"] is None
    assert laps_by_key[("perez", 3)]["gap_to_leader_s"] is None
    assert laps_by_key[("max_verstappen", 2)]["gap_to_leader_s"] == 0.0


def test_lap1_date_start_back_calculated_and_no_early_weather_leak(
    race_inputs: dict[str, Any],
) -> None:
    """Back-calculate Lap 1 start from Lap 2 and skip weather if all samples are after Lap 1."""
    race_inputs["openf1_laps"] = [
        {"driver_number": 1, "lap_number": 1, "date_start": None, "is_pit_out_lap": False},
        {
            "driver_number": 1,
            "lap_number": 2,
            "date_start": "2023-05-28T13:04:20+00:00",
            "is_pit_out_lap": False,
        },
    ]
    race_inputs["openf1_weather"] = [
        {
            "date": "2023-05-28T13:05:00+00:00",
            "air_temperature": 22.0,
            "track_temperature": 35.0,
            "rainfall": 1,
        }
    ]
    bundle = clean_race_data(season=2023, round_num=6, **race_inputs)
    laps_by_key = {(r["driver_id"], r["lap_number"]): r for r in bundle.laps}

    # Lap 1 (80s) ends at Lap 2 start (13:04:20), so Lap 1 start is 13:03:00
    assert laps_by_key[("max_verstappen", 1)]["lap_start_ts"] == datetime(
        2023, 5, 28, 13, 3, 0, tzinfo=UTC
    )
    weather_by_lap = {w["lap_number"]: w for w in bundle.weather}
    assert 1 not in weather_by_lap
    assert weather_by_lap[2]["rain"] is True


def test_race_control_sector_clear_and_red_flag_transitions(
    race_inputs: dict[str, Any],
) -> None:
    """Sector CLEAR must not erase another sector's yellow; RED clears yellow/SC."""
    race_inputs["openf1_race_control"] = [
        {
            "date": "2023-05-28T13:00:20+00:00",
            "scope": "Sector",
            "sector": "1",
            "flag": "YELLOW",
            "message": "YELLOW IN SECTOR 1",
        },
        {
            "date": "2023-05-28T13:00:30+00:00",
            "scope": "Sector",
            "sector": "2",
            "flag": "YELLOW",
            "message": "YELLOW IN SECTOR 2",
        },
        {
            "date": "2023-05-28T13:00:40+00:00",
            "scope": "Sector",
            "sector": "1",
            "flag": "CLEAR",
            "message": "CLEAR IN SECTOR 1",
        },
        {
            "date": "2023-05-28T13:02:00+00:00",
            "scope": "Track",
            "flag": "RED",
            "message": "RED FLAG",
        },
    ]
    bundle = clean_race_data(season=2023, round_num=6, **race_inputs)
    laps_by_key = {(r["driver_id"], r["lap_number"]): r for r in bundle.laps}

    assert laps_by_key[("max_verstappen", 1)]["yellow"] is True
    assert laps_by_key[("max_verstappen", 2)]["red"] is True
    assert laps_by_key[("max_verstappen", 3)]["red"] is True
    assert laps_by_key[("max_verstappen", 3)]["yellow"] is False
