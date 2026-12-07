"""Shared pytest fixtures for Phase 2 ingestion tests."""

from __future__ import annotations

from typing import Any

import pytest


def build_fixture_race_inputs() -> dict[str, Any]:
    """Create a 3-driver, 3-lap fixture race covering pit-lane start, pit, SC, and DNF."""
    race_meta = {
        "season": "2023",
        "round": "6",
        "raceName": "Monaco Grand Prix",
        "date": "2023-05-28",
        "time": "13:00:00Z",
        "Circuit": {
            "circuitName": "Circuit de Monaco",
            "Location": {"country": "Monaco"},
        },
        "Results": [
            {
                "number": "1",
                "position": "1",
                "positionText": "1",
                "grid": "1",
                "status": "Finished",
                "Driver": {
                    "driverId": "max_verstappen",
                    "code": "VER",
                    "givenName": "Max",
                    "familyName": "Verstappen",
                },
                "Constructor": {"name": "Red Bull"},
            },
            {
                "number": "11",
                "position": "2",
                "positionText": "2",
                "grid": "0",
                "status": "Finished",
                "Driver": {
                    "driverId": "perez",
                    "code": "PER",
                    "givenName": "Sergio",
                    "familyName": "Perez",
                },
                "Constructor": {"name": "Red Bull"},
            },
            {
                "number": "20",
                "position": "3",
                "positionText": "R",
                "grid": "5",
                "status": "Engine",
                "Driver": {
                    "driverId": "kevin_magnussen",
                    "code": "MAG",
                    "givenName": "Kevin",
                    "familyName": "Magnussen",
                },
                "Constructor": {"name": "Haas F1 Team"},
            },
        ],
    }

    jolpica_laps = [
        {
            "number": "1",
            "Timings": [
                {"driverId": "max_verstappen", "position": "1", "time": "1:20.000"},
                {"driverId": "perez", "position": "2", "time": "1:22.000"},
                {"driverId": "kevin_magnussen", "position": "3", "time": "1:23.000"},
            ],
        },
        {
            "number": "2",
            "Timings": [
                {"driverId": "max_verstappen", "position": "1", "time": "1:18.000"},
                {"driverId": "perez", "position": "2", "time": "1:19.000"},
                {"driverId": "kevin_magnussen", "position": "3", "time": "1:25.000"},
            ],
        },
        {
            "number": "3",
            "Timings": [
                {"driverId": "max_verstappen", "position": "1", "time": "1:30.000"},
                {"driverId": "perez", "position": "2", "time": "1:45.000"},
            ],
        },
    ]

    jolpica_pitstops = [
        {"driverId": "perez", "lap": "2", "stop": "1", "duration": "22.5"},
    ]

    openf1_session = {"session_key": 9094, "date_start": "2023-05-28T13:00:00+00:00"}
    openf1_drivers = [
        {"driver_number": 1, "name_acronym": "VER"},
        {"driver_number": 11, "name_acronym": "PER"},
        {"driver_number": 20, "name_acronym": "MAG"},
    ]
    openf1_stints = [
        {
            "driver_number": 1,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": 3,
            "compound": "MEDIUM",
            "tyre_age_at_start": 0,
        },
        {
            "driver_number": 11,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": 2,
            "compound": "HARD",
            "tyre_age_at_start": 2,
        },
        {
            "driver_number": 11,
            "stint_number": 2,
            "lap_start": 3,
            "lap_end": 3,
            "compound": "SOFT",
            "tyre_age_at_start": 0,
        },
        {
            "driver_number": 20,
            "stint_number": 1,
            "lap_start": 1,
            "lap_end": 2,
            "compound": "SOFT",
            "tyre_age_at_start": 0,
        },
    ]
    openf1_race_control = [
        {
            "date": "2023-05-28T13:02:45+00:00",
            "category": "SafetyCar",
            "message": "SAFETY CAR DEPLOYED",
            "flag": "",
        },
        {
            "date": "2023-05-28T13:04:15+00:00",
            "category": "SafetyCar",
            "message": "SAFETY CAR IN THIS LAP",
            "flag": "GREEN",
        },
    ]
    openf1_weather = [
        {
            "date": "2023-05-28T13:00:30+00:00",
            "air_temperature": 24.0,
            "track_temperature": 42.0,
            "rainfall": 0,
        },
        {
            "date": "2023-05-28T13:03:00+00:00",
            "air_temperature": 23.0,
            "track_temperature": 38.0,
            "rainfall": 1,
        },
        {
            "date": "2023-05-28T13:05:00+00:00",
            "air_temperature": 19.0,
            "track_temperature": 30.0,
            "rainfall": 1,
        },
    ]

    return {
        "race_meta": race_meta,
        "jolpica_laps": jolpica_laps,
        "jolpica_pitstops": jolpica_pitstops,
        "openf1_session": openf1_session,
        "openf1_drivers": openf1_drivers,
        "openf1_stints": openf1_stints,
        "openf1_race_control": openf1_race_control,
        "openf1_weather": openf1_weather,
    }


@pytest.fixture
def race_inputs() -> dict[str, Any]:
    """Pytest fixture providing sample race inputs."""
    return build_fixture_race_inputs()
