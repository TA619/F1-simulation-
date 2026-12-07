"""SQLAlchemy ORM models for the F1 Live Race Win Probability database."""

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Base declarative class for all database models."""


class Race(Base):
    """Formula 1 Grand Prix race metadata."""

    __tablename__ = "races"
    __table_args__ = (UniqueConstraint("season", "round", name="uq_races_season_round"),)

    race_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    season: Mapped[int] = mapped_column(Integer, nullable=False, index=True)
    round: Mapped[int] = mapped_column(Integer, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    circuit: Mapped[str] = mapped_column(String(128), nullable=False)
    date: Mapped[date] = mapped_column(Date, nullable=False, index=True)
    race_start_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    total_laps: Mapped[int | None] = mapped_column(Integer, nullable=True)


class Driver(Base):
    """Formula 1 driver reference record."""

    __tablename__ = "drivers"

    driver_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    code: Mapped[str] = mapped_column(String(8), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)


class Lap(Base):
    """Per-driver, per-lap race telemetry and track status."""

    __tablename__ = "laps"
    __table_args__ = (
        Index("ix_laps_race_lap", "race_id", "lap_number"),
        Index("ix_laps_race_driver_end_ts", "race_id", "driver_id", "lap_end_ts"),
    )

    race_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("races.race_id", ondelete="CASCADE"), primary_key=True
    )
    driver_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drivers.driver_id"), primary_key=True
    )
    lap_number: Mapped[int] = mapped_column(Integer, primary_key=True)
    position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lap_time_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    lap_start_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    lap_end_ts: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    compound: Mapped[str | None] = mapped_column(String(16), nullable=True)
    tyre_age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    stint: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_pit_in: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_pit_out: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    safety_car: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    vsc: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    yellow: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    red: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    gap_to_leader_s: Mapped[float | None] = mapped_column(Float, nullable=True)


class Result(Base):
    """Final race classification and starting grid record per driver."""

    __tablename__ = "results"
    __table_args__ = (Index("ix_results_driver_id", "driver_id"),)

    race_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("races.race_id", ondelete="CASCADE"), primary_key=True
    )
    driver_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("drivers.driver_id"), primary_key=True
    )
    constructor: Mapped[str] = mapped_column(String(128), nullable=False)
    grid_position: Mapped[int] = mapped_column(Integer, nullable=False)
    is_pit_lane_start: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    final_position: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[str] = mapped_column(String(64), nullable=False)


class Weather(Base):
    """Race weather snapshot aligned to each race lap."""

    __tablename__ = "weather"

    race_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("races.race_id", ondelete="CASCADE"), primary_key=True
    )
    lap_number: Mapped[int] = mapped_column(Integer, primary_key=True)
    air_temp: Mapped[float | None] = mapped_column(Float, nullable=True)
    track_temp: Mapped[float | None] = mapped_column(Float, nullable=True)
    rain: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
