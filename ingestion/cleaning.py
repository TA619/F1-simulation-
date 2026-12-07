"""Pure cleaning and normalization functions for Jolpica + OpenF1 race data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any

logger = logging.getLogger(__name__)

VALID_COMPOUNDS = frozenset({"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"})

_COUNTRY_ALIASES: dict[str, set[str]] = {
    "usa": {"united states", "usa"},
    "united states": {"usa", "united states"},
    "uk": {"united kingdom", "great britain", "uk"},
    "great britain": {"united kingdom", "great britain", "uk"},
    "uae": {"united arab emirates", "uae"},
}


@dataclass(frozen=True)
class CleanedRaceBundle:
    """Normalized database-ready records for a single Grand Prix."""

    race: dict[str, Any]
    drivers: list[dict[str, Any]]
    results: list[dict[str, Any]]
    laps: list[dict[str, Any]]
    weather: list[dict[str, Any]]


@dataclass
class _TrackState:
    safety_car: bool = False
    vsc: bool = False
    red: bool = False
    track_yellow: bool = False
    yellow_sectors: set[str] | None = None

    def __post_init__(self) -> None:
        if self.yellow_sectors is None:
            self.yellow_sectors = set()

    def snapshot(self) -> dict[str, bool]:
        return {
            "safety_car": self.safety_car,
            "vsc": self.vsc,
            "yellow": self.track_yellow or bool(self.yellow_sectors),
            "red": self.red,
        }


def make_race_id(season: int, round_num: int) -> str:
    """Create a deterministic race_id from season and round number."""
    return f"{season}_{round_num:02d}"


def parse_iso_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp string into a UTC-aware datetime."""
    if not value:
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = f"{normalized[:-1]}+00:00"
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_lap_time_ms(lap_time_str: str | None) -> int | None:
    """Convert a Jolpica lap time string (e.g. '1:23.456' or '58.123') to milliseconds."""
    if not lap_time_str:
        return None
    raw = lap_time_str.strip()
    if not raw:
        return None
    parts = raw.split(":")
    try:
        if len(parts) == 1:
            total_seconds = float(parts[0])
        elif len(parts) == 2:
            total_seconds = int(parts[0]) * 60.0 + float(parts[1])
        elif len(parts) == 3:
            total_seconds = int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2])
        else:
            return None
    except ValueError:
        return None
    return round(total_seconds * 1000)


def normalize_compound(compound: str | None) -> str:
    """Normalize tyre compound strings to canonical F1 names."""
    if not compound:
        return "UNKNOWN"
    upper = compound.strip().upper()
    return upper if upper in VALID_COMPOUNDS else "UNKNOWN"


def _countries_match(jolpica_country: str, openf1_country: str) -> bool:
    j_norm = jolpica_country.strip().lower()
    o_norm = openf1_country.strip().lower()
    if not j_norm or not o_norm:
        return False
    if j_norm in o_norm or o_norm in j_norm:
        return True
    return o_norm in _COUNTRY_ALIASES.get(j_norm, set())


def match_openf1_session(
    race_meta: dict[str, Any],
    openf1_sessions: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Match a Jolpica race record to an OpenF1 Race session by UTC date (+/- 1 day)."""
    race_date_str = race_meta.get("date")
    if not race_date_str:
        return None
    target_date = date.fromisoformat(race_date_str)
    country = str(race_meta.get("Circuit", {}).get("Location", {}).get("country") or "")
    circuit_name = str(race_meta.get("Circuit", {}).get("circuitName") or "").lower()

    exact_matches: list[dict[str, Any]] = []
    near_matches: list[dict[str, Any]] = []
    for session in openf1_sessions:
        start_dt = parse_iso_timestamp(session.get("date_start"))
        if start_dt is None:
            continue
        delta_days = abs((start_dt.date() - target_date).days)
        if delta_days == 0:
            exact_matches.append(session)
        elif delta_days == 1:
            near_matches.append(session)

    candidates = exact_matches or near_matches
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    for session in candidates:
        s_country = str(session.get("country_name") or "")
        s_circuit = str(session.get("circuit_short_name") or "").lower()
        if _countries_match(country, s_country) or (
            s_circuit and s_circuit in circuit_name
        ):
            return session
    return candidates[0]


def build_driver_number_map(
    jolpica_results: list[dict[str, Any]],
    openf1_drivers: list[dict[str, Any]],
) -> dict[str, int]:
    """Map Jolpica driverId to OpenF1 driver_number using 3-letter code then car number."""
    by_acronym: dict[str, int] = {}
    available_numbers: set[int] = set()
    for drv in openf1_drivers:
        num = drv.get("driver_number")
        if num is None:
            continue
        num_int = int(num)
        available_numbers.add(num_int)
        acronym = str(drv.get("name_acronym") or "").strip().upper()
        if acronym:
            by_acronym[acronym] = num_int

    mapping: dict[str, int] = {}
    for res in jolpica_results:
        drv = res.get("Driver", {})
        driver_id = str(drv.get("driverId", ""))
        code = str(drv.get("code") or "").strip().upper()
        if code and code in by_acronym:
            mapping[driver_id] = by_acronym[code]
            continue

        car_num_raw = res.get("number") or drv.get("permanentNumber")
        if car_num_raw is not None and str(car_num_raw).isdigit():
            car_num = int(car_num_raw)
            if car_num in available_numbers:
                mapping[driver_id] = car_num
                continue

        if openf1_drivers:
            logger.warning("Could not map Jolpica driver %s to OpenF1", driver_id)

    return mapping


def _apply_race_control_event(state: _TrackState, item: dict[str, Any]) -> None:
    """Update mutable _TrackState from a single OpenF1 race_control message."""
    category = str(item.get("category") or "")
    scope = str(item.get("scope") or "").upper()
    sector = str(item.get("sector") or "")
    flag = str(item.get("flag") or "").upper()
    msg = str(item.get("message") or "").upper()
    assert state.yellow_sectors is not None

    if category == "SafetyCar":
        if "VIRTUAL SAFETY CAR DEPLOYED" in msg:
            state.vsc, state.safety_car = True, False
        elif "VIRTUAL SAFETY CAR ENDING" in msg or "VIRTUAL SAFETY CAR ENDED" in msg:
            state.vsc = False
        elif "SAFETY CAR DEPLOYED" in msg:
            state.safety_car, state.vsc = True, False
        elif "SAFETY CAR IN THIS LAP" in msg or "SAFETY CAR ENDING" in msg:
            state.safety_car = False

    if flag == "RED":
        state.red, state.safety_car, state.vsc, state.track_yellow = True, False, False, False
        state.yellow_sectors.clear()
    elif flag in {"YELLOW", "DOUBLE YELLOW"}:
        if scope == "SECTOR" and sector:
            state.yellow_sectors.add(sector)
        else:
            state.track_yellow = True
    elif flag in {"GREEN", "CLEAR"}:
        if scope == "SECTOR" and sector:
            state.yellow_sectors.discard(sector)
        elif scope in {"", "TRACK"}:
            state.red, state.track_yellow = False, False
            state.yellow_sectors.clear()
            if "TRACK CLEAR" in msg or flag == "CLEAR" or (
                "GREEN LIGHT" in msg and "PIT EXIT" not in msg
            ):
                state.safety_car, state.vsc = False, False


def _build_track_status_intervals(
    race_control: list[dict[str, Any]],
) -> list[tuple[datetime, dict[str, bool]]]:
    """Convert chronological OpenF1 race_control events into state snapshots."""
    events: list[tuple[datetime, dict[str, Any]]] = []
    for item in race_control:
        ts = parse_iso_timestamp(item.get("date"))
        if ts is not None:
            events.append((ts, item))
    events.sort(key=lambda pair: pair[0])

    state = _TrackState()
    snapshots: list[tuple[datetime, dict[str, bool]]] = []
    for ts, item in events:
        _apply_race_control_event(state, item)
        snapshots.append((ts, state.snapshot()))
    return snapshots


def _flags_for_interval(
    snapshots: list[tuple[datetime, dict[str, bool]]],
    start_ts: datetime | None,
    end_ts: datetime | None,
) -> dict[str, bool]:
    """Determine track status flags active during [start_ts, end_ts]."""
    flags = {"safety_car": False, "vsc": False, "yellow": False, "red": False}
    if not snapshots or start_ts is None or end_ts is None:
        return flags

    current = {"safety_car": False, "vsc": False, "yellow": False, "red": False}
    for ts, state in snapshots:
        if ts <= start_ts:
            current = state
        elif ts <= end_ts:
            for key in flags:
                flags[key] = flags[key] or current[key] or state[key]
            current = state
        else:
            break

    for key in flags:
        flags[key] = flags[key] or current[key]
    return flags


def _find_stint_for_lap(
    driver_stints: list[dict[str, Any]], lap_number: int
) -> dict[str, Any] | None:
    """Return the OpenF1 stint covering lap_number for a single driver."""
    for stint in driver_stints:
        lap_start = stint.get("lap_start")
        lap_end = stint.get("lap_end")
        if lap_start is None:
            continue
        if lap_number >= int(lap_start) and (
            lap_end is None or lap_number <= int(lap_end)
        ):
            return stint
    return None


def _clean_results(
    race_id: str, jolpica_results: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize drivers and results tables, handling grid=0 pit-lane starts."""
    raw_grids = [
        int(res.get("grid", 0))
        for res in jolpica_results
        if str(res.get("grid", "")).isdigit() and int(res.get("grid", 0)) > 0
    ]
    pit_lane_grid = (max(raw_grids) + 1) if raw_grids else (len(jolpica_results) + 1)

    drivers_by_id: dict[str, dict[str, Any]] = {}
    results_by_id: dict[str, dict[str, Any]] = {}

    for res in jolpica_results:
        drv = res.get("Driver", {})
        driver_id = str(drv["driverId"])
        code = str(drv.get("code") or driver_id[:3]).upper()
        full_name = f"{drv.get('givenName', '')} {drv.get('familyName', '')}".strip()
        drivers_by_id[driver_id] = {
            "driver_id": driver_id,
            "code": code,
            "name": full_name,
        }

        raw_grid_str = str(res.get("grid", "")).strip()
        pos_text = str(res.get("positionText", ""))
        raw_grid = int(raw_grid_str) if raw_grid_str.isdigit() else 0
        is_pit_lane = raw_grid_str == "0" and pos_text != "W"
        grid_pos = pit_lane_grid if raw_grid == 0 else raw_grid
        final_pos = int(res["position"]) if pos_text.isdigit() else None

        results_by_id[driver_id] = {
            "race_id": race_id,
            "driver_id": driver_id,
            "constructor": str(res.get("Constructor", {}).get("name", "Unknown")),
            "grid_position": grid_pos,
            "is_pit_lane_start": is_pit_lane,
            "final_position": final_pos,
            "status": str(res.get("status", "Unknown")),
        }

    return list(drivers_by_id.values()), list(results_by_id.values())


def _is_rainfall(raw_rainfall: Any) -> bool:
    if isinstance(raw_rainfall, bool):
        return raw_rainfall
    try:
        return int(float(raw_rainfall or 0)) > 0
    except (TypeError, ValueError):
        return bool(raw_rainfall)


def _clean_weather(
    race_id: str,
    total_laps: int,
    leader_end_by_lap: dict[int, datetime],
    openf1_weather: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Align OpenF1 weather readings to each race lap without future leakage."""
    parsed_weather: list[tuple[datetime, dict[str, Any]]] = []
    for row in openf1_weather:
        ts = parse_iso_timestamp(row.get("date"))
        if ts is not None:
            parsed_weather.append((ts, row))
    parsed_weather.sort(key=lambda pair: pair[0])

    if not parsed_weather or total_laps <= 0:
        return []

    weather_rows: list[dict[str, Any]] = []
    idx = 0
    for lap_num in range(1, total_laps + 1):
        cutoff_ts = leader_end_by_lap.get(lap_num)
        if cutoff_ts is None or parsed_weather[0][0] > cutoff_ts:
            continue
        if parsed_weather[idx][0] > cutoff_ts:
            idx = 0
        while idx + 1 < len(parsed_weather) and parsed_weather[idx + 1][0] <= cutoff_ts:
            idx += 1
        chosen = parsed_weather[idx][1]
        air_temp = chosen.get("air_temperature")
        track_temp = chosen.get("track_temperature")
        weather_rows.append(
            {
                "race_id": race_id,
                "lap_number": lap_num,
                "air_temp": float(air_temp) if air_temp is not None else None,
                "track_temp": float(track_temp) if track_temp is not None else None,
                "rain": _is_rainfall(chosen.get("rainfall", 0)),
            }
        )

    return weather_rows


def _index_openf1_data(
    openf1_laps: list[dict[str, Any]],
    openf1_stints: list[dict[str, Any]],
) -> tuple[dict[tuple[int, int], dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Index OpenF1 laps by (driver_number, lap_number) and sorted stints per driver."""
    lap_map: dict[tuple[int, int], dict[str, Any]] = {}
    for row in openf1_laps:
        if row.get("driver_number") is not None and row.get("lap_number") is not None:
            lap_map[(int(row["driver_number"]), int(row["lap_number"]))] = row

    stints_by_driver: dict[int, list[dict[str, Any]]] = {}
    for stint in openf1_stints:
        if stint.get("driver_number") is not None:
            stints_by_driver.setdefault(int(stint["driver_number"]), []).append(stint)
    for driver_stints in stints_by_driver.values():
        driver_stints.sort(
            key=lambda s: (int(s.get("stint_number") or 0), int(s.get("lap_start") or 0))
        )
    return lap_map, stints_by_driver


def _resolve_lap_timing(
    lap_num: int,
    raw_lap_time_ms: int | None,
    of1_lap: dict[str, Any] | None,
    next_of1_lap: dict[str, Any] | None,
    prev_end_ts: datetime | None,
    is_consecutive: bool,
) -> tuple[int | None, datetime | None, datetime | None]:
    """Resolve lap_time_ms, lap_start_ts, and lap_end_ts using OpenF1 fallbacks."""
    of1_start = parse_iso_timestamp(of1_lap.get("date_start")) if of1_lap else None
    next_start = (
        parse_iso_timestamp(next_of1_lap.get("date_start")) if next_of1_lap else None
    )

    lap_time_ms = raw_lap_time_ms
    if lap_time_ms is None and of1_lap and of1_lap.get("lap_duration") is not None:
        duration_ms = round(float(of1_lap["lap_duration"]) * 1000)
        if duration_ms > 0:
            lap_time_ms = duration_ms
    if lap_time_ms is None and of1_start is not None and next_start is not None:
        delta_ms = round((next_start - of1_start).total_seconds() * 1000)
        if delta_ms > 0:
            lap_time_ms = delta_ms

    lap_start_ts = of1_start
    if lap_start_ts is None and next_start is not None and lap_time_ms is not None:
        lap_start_ts = next_start - timedelta(milliseconds=lap_time_ms)
    elif lap_start_ts is None and (lap_num == 1 or is_consecutive):
        lap_start_ts = prev_end_ts

    lap_end_ts: datetime | None = None
    if lap_start_ts is not None and lap_time_ms is not None:
        lap_end_ts = lap_start_ts + timedelta(milliseconds=lap_time_ms)
    elif next_start is not None:
        lap_end_ts = next_start

    return lap_time_ms, lap_start_ts, lap_end_ts


def _group_jolpica_laps(
    jolpica_laps: list[dict[str, Any]],
) -> tuple[dict[str, dict[int, dict[str, Any]]], int]:
    """Pivot Jolpica lap timings into {driver_id: {lap_number: entry}}."""
    grouped: dict[str, dict[int, dict[str, Any]]] = {}
    max_lap_num = 0
    for lap_entry in jolpica_laps:
        lap_num = int(lap_entry["number"])
        max_lap_num = max(max_lap_num, lap_num)
        for timing in lap_entry.get("Timings", []):
            driver_id = str(timing["driverId"])
            grouped.setdefault(driver_id, {})[lap_num] = {
                "lap_number": lap_num,
                "position": int(timing["position"])
                if timing.get("position") is not None
                else None,
                "lap_time_ms": parse_lap_time_ms(timing.get("time")),
            }
    return grouped, max_lap_num


def _build_lap_record(
    race_id: str,
    driver_id: str,
    entry: dict[str, Any],
    lap_time_ms: int | None,
    lap_start_ts: datetime | None,
    lap_end_ts: datetime | None,
    of1_lap: dict[str, Any] | None,
    driver_stints: list[dict[str, Any]],
    pit_in_set: set[tuple[str, int]],
    snapshots: list[tuple[datetime, dict[str, bool]]],
) -> dict[str, Any]:
    """Assemble one normalized lap row dict with pit, tyre, and track status flags."""
    lap_num = entry["lap_number"]
    is_pit_in = (driver_id, lap_num) in pit_in_set
    is_pit_out = (
        bool(of1_lap["is_pit_out_lap"])
        if of1_lap and of1_lap.get("is_pit_out_lap") is not None
        else (driver_id, lap_num - 1) in pit_in_set
    )
    stint = _find_stint_for_lap(driver_stints, lap_num)
    stint_num = (
        int(stint["stint_number"])
        if stint and stint.get("stint_number") is not None
        else None
    )
    compound = normalize_compound(stint.get("compound")) if stint else None
    tyre_age = (
        int(stint.get("tyre_age_at_start") or 0) + (lap_num - int(stint["lap_start"]))
        if stint and stint.get("lap_start") is not None
        else None
    )
    flags = _flags_for_interval(snapshots, lap_start_ts, lap_end_ts)

    return {
        "race_id": race_id,
        "driver_id": driver_id,
        "lap_number": lap_num,
        "position": entry["position"],
        "lap_time_ms": lap_time_ms,
        "lap_start_ts": lap_start_ts,
        "lap_end_ts": lap_end_ts,
        "compound": compound,
        "tyre_age": tyre_age,
        "stint": stint_num,
        "is_pit_in": is_pit_in,
        "is_pit_out": is_pit_out,
        "safety_car": flags["safety_car"],
        "vsc": flags["vsc"],
        "yellow": flags["yellow"],
        "red": flags["red"],
        "gap_to_leader_s": None,
    }


def _clean_driver_laps(
    race_id: str,
    driver_id: str,
    entries_map: dict[int, dict[str, Any]],
    driver_num: int | None,
    pit_in_set: set[tuple[str, int]],
    openf1_lap_map: dict[tuple[int, int], dict[str, Any]],
    driver_stints: list[dict[str, Any]],
    snapshots: list[tuple[datetime, dict[str, bool]]],
    race_start_ts: datetime | None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], int | None]]:
    """Process chronological laps for one driver and track cumulative validity."""
    records: list[dict[str, Any]] = []
    cum_times: dict[tuple[str, int], int | None] = {}
    cum_ms = 0
    cum_valid = True
    prev_lap_num = 0
    prev_end_ts = race_start_ts

    for lap_num in sorted(entries_map):
        entry = entries_map[lap_num]
        is_consecutive = lap_num == prev_lap_num + 1
        of1_lap = (
            openf1_lap_map.get((driver_num, lap_num)) if driver_num is not None else None
        )
        next_of1 = (
            openf1_lap_map.get((driver_num, lap_num + 1))
            if driver_num is not None
            else None
        )
        lap_time_ms, lap_start_ts, lap_end_ts = _resolve_lap_timing(
            lap_num=lap_num,
            raw_lap_time_ms=entry["lap_time_ms"],
            of1_lap=of1_lap,
            next_of1_lap=next_of1,
            prev_end_ts=prev_end_ts,
            is_consecutive=is_consecutive,
        )

        if not is_consecutive or lap_time_ms is None:
            cum_valid = False
        elif cum_valid:
            cum_ms += lap_time_ms
        cum_times[(driver_id, lap_num)] = cum_ms if cum_valid else None

        prev_lap_num = lap_num
        prev_end_ts = lap_end_ts
        records.append(
            _build_lap_record(
                race_id=race_id,
                driver_id=driver_id,
                entry=entry,
                lap_time_ms=lap_time_ms,
                lap_start_ts=lap_start_ts,
                lap_end_ts=lap_end_ts,
                of1_lap=of1_lap,
                driver_stints=driver_stints,
                pit_in_set=pit_in_set,
                snapshots=snapshots,
            )
        )

    return records, cum_times


def _collect_leader_end_timestamps(
    lap_records: list[dict[str, Any]],
) -> dict[int, datetime]:
    """Resolve leader completion timestamps per lap, falling back to earliest end."""
    leader_end_by_lap: dict[int, datetime] = {}
    earliest_end_by_lap: dict[int, datetime] = {}
    for rec in lap_records:
        lap_end_ts = rec["lap_end_ts"]
        if lap_end_ts is None:
            continue
        lap_num = rec["lap_number"]
        if rec["position"] == 1:
            leader_end_by_lap[lap_num] = lap_end_ts
        if lap_num not in earliest_end_by_lap or lap_end_ts < earliest_end_by_lap[lap_num]:
            earliest_end_by_lap[lap_num] = lap_end_ts

    for lap_num, ts in earliest_end_by_lap.items():
        leader_end_by_lap.setdefault(lap_num, ts)
    return leader_end_by_lap


def _clean_laps(
    race_id: str,
    jolpica_laps: list[dict[str, Any]],
    pit_in_set: set[tuple[str, int]],
    driver_num_map: dict[str, int],
    openf1_lap_map: dict[tuple[int, int], dict[str, Any]],
    stints_by_driver: dict[int, list[dict[str, Any]]],
    snapshots: list[tuple[datetime, dict[str, bool]]],
    race_start_ts: datetime | None,
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], int | None], dict[int, datetime], int]:
    """Build normalized lap rows, cumulative times, and leader end timestamps."""
    grouped_laps, max_lap_num = _group_jolpica_laps(jolpica_laps)
    lap_records: list[dict[str, Any]] = []
    cum_time_by_driver_lap: dict[tuple[str, int], int | None] = {}

    for driver_id, entries_map in grouped_laps.items():
        driver_num = driver_num_map.get(driver_id)
        driver_stints = (
            stints_by_driver.get(driver_num, []) if driver_num is not None else []
        )
        driver_rows, driver_cums = _clean_driver_laps(
            race_id=race_id,
            driver_id=driver_id,
            entries_map=entries_map,
            driver_num=driver_num,
            pit_in_set=pit_in_set,
            openf1_lap_map=openf1_lap_map,
            driver_stints=driver_stints,
            snapshots=snapshots,
            race_start_ts=race_start_ts,
        )
        lap_records.extend(driver_rows)
        cum_time_by_driver_lap.update(driver_cums)

    leader_end_by_lap = _collect_leader_end_timestamps(lap_records)
    return lap_records, cum_time_by_driver_lap, leader_end_by_lap, max_lap_num


def _populate_gaps(
    lap_records: list[dict[str, Any]],
    cum_time_by_driver_lap: dict[tuple[str, int], int | None],
) -> None:
    """Compute gap_to_leader_s per lap without rebasing onto P2+ when P1 is invalid."""
    laps_with_p1: set[int] = {
        rec["lap_number"] for rec in lap_records if rec["position"] == 1
    }
    leader_cum_by_lap: dict[int, int] = {}

    for rec in lap_records:
        lap_num = rec["lap_number"]
        cum_ms = cum_time_by_driver_lap.get((rec["driver_id"], lap_num))
        if cum_ms is None:
            continue
        if rec["position"] == 1:
            leader_cum_by_lap[lap_num] = cum_ms
        elif lap_num not in laps_with_p1:
            if lap_num not in leader_cum_by_lap or cum_ms < leader_cum_by_lap[lap_num]:
                leader_cum_by_lap[lap_num] = cum_ms

    for rec in lap_records:
        lap_num = rec["lap_number"]
        leader_ms = leader_cum_by_lap.get(lap_num)
        driver_ms = cum_time_by_driver_lap.get((rec["driver_id"], lap_num))
        if leader_ms is not None and driver_ms is not None:
            rec["gap_to_leader_s"] = round((driver_ms - leader_ms) / 1000.0, 3)


def _resolve_race_start_ts(
    race_meta: dict[str, Any], openf1_session: dict[str, Any] | None
) -> datetime | None:
    if openf1_session:
        ts = parse_iso_timestamp(openf1_session.get("date_start"))
        if ts is not None:
            return ts
    if race_meta.get("time"):
        return parse_iso_timestamp(f"{race_meta['date']}T{race_meta['time']}")
    return None


def clean_race_data(
    season: int,
    round_num: int,
    race_meta: dict[str, Any],
    jolpica_laps: list[dict[str, Any]],
    jolpica_pitstops: list[dict[str, Any]],
    openf1_session: dict[str, Any] | None = None,
    openf1_drivers: list[dict[str, Any]] | None = None,
    openf1_laps: list[dict[str, Any]] | None = None,
    openf1_stints: list[dict[str, Any]] | None = None,
    openf1_weather: list[dict[str, Any]] | None = None,
    openf1_race_control: list[dict[str, Any]] | None = None,
) -> CleanedRaceBundle:
    """Clean and join Jolpica + OpenF1 payloads into database-ready records."""
    race_id = make_race_id(season, round_num)
    jolpica_results = race_meta.get("Results", [])
    drivers, results = _clean_results(race_id, jolpica_results)
    race_start_ts = _resolve_race_start_ts(race_meta, openf1_session)

    pit_in_set = {
        (str(p["driverId"]), int(p["lap"]))
        for p in jolpica_pitstops
        if p.get("driverId") and p.get("lap")
    }
    openf1_lap_map, stints_by_driver = _index_openf1_data(
        openf1_laps or [], openf1_stints or []
    )
    lap_records, cum_times, leader_end_by_lap, max_lap_num = _clean_laps(
        race_id=race_id,
        jolpica_laps=jolpica_laps,
        pit_in_set=pit_in_set,
        driver_num_map=build_driver_number_map(jolpica_results, openf1_drivers or []),
        openf1_lap_map=openf1_lap_map,
        stints_by_driver=stints_by_driver,
        snapshots=_build_track_status_intervals(openf1_race_control or []),
        race_start_ts=race_start_ts,
    )
    _populate_gaps(lap_records, cum_times)

    race_record = {
        "race_id": race_id,
        "season": season,
        "round": round_num,
        "name": str(race_meta.get("raceName", f"Round {round_num}")),
        "circuit": str(race_meta.get("Circuit", {}).get("circuitName", "Unknown")),
        "date": date.fromisoformat(race_meta["date"]),
        "race_start_ts": race_start_ts,
        "total_laps": max_lap_num if max_lap_num > 0 else None,
    }
    weather_rows = _clean_weather(
        race_id=race_id,
        total_laps=max_lap_num,
        leader_end_by_lap=leader_end_by_lap,
        openf1_weather=openf1_weather or [],
    )
    return CleanedRaceBundle(
        race=race_record,
        drivers=drivers,
        results=results,
        laps=lap_records,
        weather=weather_rows,
    )
