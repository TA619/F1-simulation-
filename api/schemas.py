"""Pydantic v2 response schemas for the F1 Live Race Win Probability API."""

from __future__ import annotations

from datetime import date as dt_date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Service health report including database, Redis, and model status."""

    status: Literal["ok", "degraded"]
    database: Literal["ok", "unavailable"]
    redis: Literal["ok", "unavailable"]
    model_loaded: bool
    model_version: str | None = None


class RaceSummary(BaseModel):
    """Summary metadata for a single Formula 1 Grand Prix."""

    model_config = ConfigDict(from_attributes=True)

    race_id: str
    season: int
    round: int
    name: str
    circuit: str
    date: dt_date
    total_laps: int | None = None


class RacesResponse(BaseModel):
    """List of races optionally filtered by season."""

    season: int | None = None
    count: int = Field(ge=0)
    races: list[RaceSummary]


class DriverPrediction(BaseModel):
    """Per-driver win/podium prediction and causal lap state at a race lap."""

    driver_id: str
    driver_code: str
    driver_name: str
    constructor: str | None = None
    position: int | None = None
    grid_position: int | None = None
    gap_to_leader: float | None = None
    tyre_compound: str
    tyre_age: int | None = None
    stops_made: int = Field(ge=0)
    win_prob: float = Field(ge=0.0, le=1.0)
    podium_prob: float = Field(ge=0.0, le=1.0)


class RacePredictionResponse(BaseModel):
    """Win and podium probability snapshot for all drivers at a single lap."""

    race_id: str
    lap: int = Field(ge=1)
    total_laps: int | None = None
    safety_car_active: bool = False
    vsc_active: bool = False
    rain_flag: bool = False
    predictions: list[DriverPrediction]


class LapTimelineEntry(BaseModel):
    """Single lap snapshot within a full-race replay timeline."""

    lap: int = Field(ge=1)
    safety_car_active: bool = False
    vsc_active: bool = False
    rain_flag: bool = False
    predictions: list[DriverPrediction]


class RaceTimelineResponse(BaseModel):
    """Full lap-by-lap win and podium probability timeline for replay."""

    race_id: str
    name: str
    season: int
    round: int
    total_laps: int | None = None
    laps: list[LapTimelineEntry]


class StintSummary(BaseModel):
    """Single tyre stint interval for a driver."""

    stint: int = Field(ge=1)
    compound: str
    start_lap: int = Field(ge=1)
    end_lap: int = Field(ge=1)
    lap_count: int = Field(ge=1)
    tyre_age_start: int | None = None
    tyre_age_end: int | None = None


class PitStopEvent(BaseModel):
    """Recorded pit stop event with compound transition context."""

    lap: int = Field(ge=1)
    stop_number: int = Field(ge=1)
    compound_before: str | None = None
    compound_after: str | None = None


class DriverStrategy(BaseModel):
    """Driver-level stint breakdown and pit stop summary."""

    driver_id: str
    driver_code: str
    driver_name: str
    constructor: str | None = None
    total_stops: int = Field(ge=0)
    stints: list[StintSummary]
    pit_stops: list[PitStopEvent]


class RaceStrategyResponse(BaseModel):
    """Race tyre strategy and pit stop summary across all participating drivers."""

    race_id: str
    name: str
    season: int
    round: int
    total_laps: int | None = None
    drivers: list[DriverStrategy]
