"""Pure, leakage-free feature engineering functions for F1 race lap snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

F1_POINTS_BY_POS: dict[int, float] = {
    1: 25.0,
    2: 18.0,
    3: 15.0,
    4: 12.0,
    5: 10.0,
    6: 8.0,
    7: 6.0,
    8: 4.0,
    9: 2.0,
    10: 1.0,
}

ROLLING_PACE_WINDOW = 5
FORM_RACE_WINDOW = 5
DNF_FINISH_PENALTY = 20.0
FALLBACK_POSITION = 999

FEATURE_COLUMNS: tuple[str, ...] = (
    "position",
    "grid_position",
    "laps_remaining",
    "race_progress",
    "gap_to_leader",
    "gap_to_car_ahead",
    "gap_to_car_behind",
    "laps_behind",
    "tyre_compound",
    "tyre_age",
    "stops_made",
    "laps_since_last_stop",
    "rolling_pace",
    "pace_delta_vs_leader",
    "safety_car_active",
    "vsc_active",
    "laps_under_sc_so_far",
    "track_temp",
    "rain_flag",
    "driver_form_avg_finish",
    "driver_form_avg_points",
    "team_form_avg_finish",
    "team_form_avg_points",
)

_FLOAT_COLUMNS: tuple[str, ...] = (
    "laps_remaining",
    "race_progress",
    "gap_to_leader",
    "gap_to_car_ahead",
    "gap_to_car_behind",
    "tyre_age",
    "rolling_pace",
    "pace_delta_vs_leader",
    "track_temp",
    "driver_form_avg_finish",
    "driver_form_avg_points",
    "team_form_avg_finish",
    "team_form_avg_points",
)
_INT_COLUMNS: tuple[str, ...] = (
    "lap",
    "position",
    "grid_position",
    "laps_behind",
    "stops_made",
    "laps_since_last_stop",
    "laps_under_sc_so_far",
)
_BOOL_COLUMNS: tuple[str, ...] = ("safety_car_active", "vsc_active", "rain_flag")

OUTPUT_COLUMNS: tuple[str, ...] = ("race_id", "driver_id", "lap", *FEATURE_COLUMNS)


def _coerce_output_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce deterministic numeric/bool dtypes across single-lap and concat outputs."""
    out = df.reindex(columns=list(OUTPUT_COLUMNS)).copy()
    for col in _FLOAT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    for col in _INT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype("int64")
    for col in _BOOL_COLUMNS:
        out[col] = out[col].fillna(False).astype("bool")
    return out


FormMap = dict[str, tuple[float | None, float | None]]


@dataclass(frozen=True)
class _RaceSnapshotContext:
    race_id: str
    lap: int
    total_laps: int | None
    safety_car_active: bool
    vsc_active: bool
    laps_under_sc_so_far: int
    track_temp: float | None
    rain_flag: bool


def _safe_bool(val: Any) -> bool:
    return bool(val) if pd.notna(val) else False


def _resolve_leader_end_ts(laps_df: pd.DataFrame, lap: int) -> pd.Timestamp | None:
    """Return the leader's completion timestamp at race lap N, if available."""
    lap_n = laps_df[laps_df["lap_number"] == lap]
    if lap_n.empty or "lap_end_ts" not in lap_n.columns:
        return None

    ts_series = pd.to_datetime(lap_n["lap_end_ts"], utc=True, errors="coerce")
    has_leader = bool((lap_n["position"] == 1).any())
    if has_leader:
        leader_ts = ts_series[lap_n["position"] == 1].dropna()
        return pd.Timestamp(leader_ts.iloc[0]) if not leader_ts.empty else None

    valid_ts = ts_series.dropna()
    return pd.Timestamp(valid_ts.min()) if not valid_ts.empty else None


def _filter_causal_laps(laps_df: pd.DataFrame, lap: int) -> pd.DataFrame:
    """Filter laps strictly to those completed at or before leader's lap N end."""
    if laps_df.empty:
        return laps_df.copy()

    up_to_n = laps_df[laps_df["lap_number"] <= lap].copy()
    leader_end_ts = _resolve_leader_end_ts(up_to_n, lap)
    if leader_end_ts is None or pd.isna(leader_end_ts):
        mask = (up_to_n["lap_number"] < lap) | (
            (up_to_n["lap_number"] == lap) & (up_to_n["position"] == 1)
        )
        return up_to_n[mask].copy()

    end_ts_series = pd.to_datetime(up_to_n["lap_end_ts"], utc=True, errors="coerce")
    leader_utc = pd.Timestamp(leader_end_ts)
    leader_utc = (
        leader_utc.tz_localize("UTC") if leader_utc.tzinfo is None else leader_utc.tz_convert("UTC")
    )

    verified = end_ts_series.notna() & (end_ts_series <= leader_utc)
    is_lap_n_leader = (up_to_n["lap_number"] == lap) & (up_to_n["position"] == 1)
    max_verified = up_to_n.loc[verified | is_lap_n_leader].groupby("driver_id")["lap_number"].max()
    proven_prior = (up_to_n["lap_number"] <= up_to_n["driver_id"].map(max_verified)).fillna(False)
    return up_to_n[verified | proven_prior | is_lap_n_leader].copy()


def _compute_sc_and_weather_context(
    causal_laps: pd.DataFrame,
    weather_df: pd.DataFrame,
    race_info: dict[str, Any],
    lap: int,
) -> _RaceSnapshotContext:
    """Extract track status, cumulative SC laps, and latest weather up to lap N."""
    sc_active, vsc_active, laps_under_sc = False, False, 0

    if not causal_laps.empty:
        lap_n = causal_laps[causal_laps["lap_number"] == lap]
        ref_rows = lap_n if not lap_n.empty else causal_laps
        leader_ref = ref_rows.sort_values(["lap_number", "position"], ascending=[False, True]).iloc[
            0
        ]
        sc_active = _safe_bool(leader_ref.get("safety_car"))
        vsc_active = _safe_bool(leader_ref.get("vsc"))

        sc_mask = causal_laps["safety_car"].fillna(False) | causal_laps["vsc"].fillna(False)
        laps_under_sc = int(causal_laps.loc[sc_mask, "lap_number"].nunique())

    track_temp: float | None = None
    rain_flag = False
    if not weather_df.empty:
        causal_w = weather_df[weather_df["lap_number"] <= lap].sort_values("lap_number")
        if not causal_w.empty:
            latest_w = causal_w.iloc[-1]
            raw_temp = latest_w.get("track_temp")
            track_temp = float(raw_temp) if pd.notna(raw_temp) else None
            rain_flag = _safe_bool(latest_w.get("rain"))

    raw_total = race_info.get("total_laps")
    total_laps = int(raw_total) if pd.notna(raw_total) and int(raw_total) > 0 else None

    return _RaceSnapshotContext(
        race_id=str(race_info["race_id"]),
        lap=lap,
        total_laps=total_laps,
        safety_car_active=sc_active,
        vsc_active=vsc_active,
        laps_under_sc_so_far=laps_under_sc,
        track_temp=track_temp,
        rain_flag=rain_flag,
    )


def _aggregate_group_form(df: pd.DataFrame, group_col: str, window: int) -> FormMap:
    """Aggregate rolling finish position and points over the last `window` entries."""
    stats: FormMap = {}
    for key, grp in df.groupby(group_col, sort=False):
        if pd.isna(key):
            continue
        tail = grp.tail(window)
        stats[str(key)] = (
            round(float(tail["_finish_num"].mean()), 4),
            round(float(tail["_points"].mean()), 4),
        )
    return stats


def _filter_prior_races(prior_results_df: pd.DataFrame, race_info: dict[str, Any]) -> pd.DataFrame:
    """Filter prior results strictly to races chronologically before `race_info`."""
    df = prior_results_df.copy()
    if "race_id" in df.columns:
        df = df[df["race_id"] != race_info["race_id"]]

    has_sr = (
        {"season", "round"}.issubset(df.columns)
        and race_info.get("season") is not None
        and race_info.get("round") is not None
    )
    if "race_date" in df.columns and race_info.get("date") is not None:
        cur_date = pd.to_datetime(race_info["date"])
        dates = pd.to_datetime(df["race_date"])
        mask = dates < cur_date
        if has_sr:
            cur_s, cur_r = int(race_info["season"]), int(race_info["round"])
            same_day_prior = (dates == cur_date) & (
                (df["season"] < cur_s) | ((df["season"] == cur_s) & (df["round"] < cur_r))
            )
            mask = mask | same_day_prior
        return df[mask]

    if has_sr:
        cur_s, cur_r = int(race_info["season"]), int(race_info["round"])
        return df[(df["season"] < cur_s) | ((df["season"] == cur_s) & (df["round"] < cur_r))]
    return df


def compute_form_stats(
    prior_results_df: pd.DataFrame,
    race_info: dict[str, Any],
) -> tuple[FormMap, FormMap]:
    """Compute pre-race rolling finish and points averages excluding current/future races."""
    if prior_results_df.empty:
        return {}, {}

    df = _filter_prior_races(prior_results_df, race_info)
    if df.empty:
        return {}, {}

    sort_cols = [c for c in ("race_date", "season", "round", "race_id") if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols)

    finishes = pd.to_numeric(df["final_position"], errors="coerce")
    df["_finish_num"] = finishes.fillna(DNF_FINISH_PENALTY)
    df["_points"] = finishes.map(
        lambda p: F1_POINTS_BY_POS.get(int(p), 0.0) if pd.notna(p) else 0.0
    )

    driver_stats = _aggregate_group_form(df, "driver_id", FORM_RACE_WINDOW)
    team_stats = (
        _aggregate_group_form(df, "constructor", FORM_RACE_WINDOW * 2)
        if "constructor" in df.columns
        else {}
    )
    return driver_stats, team_stats


def _compute_rolling_pace(driver_laps: pd.DataFrame) -> float | None:
    """Compute mean lap time (seconds) over the driver's last clean flying laps (>1)."""
    if driver_laps.empty:
        return None
    clean_mask = (
        (driver_laps["lap_number"] > 1)
        & driver_laps["lap_time_ms"].notna()
        & ~driver_laps["is_pit_in"].fillna(False)
        & ~driver_laps["is_pit_out"].fillna(False)
        & ~driver_laps["safety_car"].fillna(False)
        & ~driver_laps["vsc"].fillna(False)
        & ~driver_laps["red"].fillna(False)
    )
    clean_times = driver_laps.loc[clean_mask, "lap_time_ms"].tail(ROLLING_PACE_WINDOW)
    if clean_times.empty:
        return None
    return round(float(clean_times.mean()) / 1000.0, 4)


def _make_snapshot_row(
    driver_id: str,
    ctx: _RaceSnapshotContext,
    grid_position: int,
    latest_lap: int,
    latest_end_ts: pd.Timestamp,
    raw_pos: int,
    driver_form: tuple[float | None, float | None],
    team_form: tuple[float | None, float | None],
    **overrides: Any,
) -> dict[str, Any]:
    """Construct a base snapshot feature dictionary for one driver at lap N."""
    rem = max(0, ctx.total_laps - ctx.lap) if ctx.total_laps is not None else None
    prog = round(ctx.lap / ctx.total_laps, 6) if ctx.total_laps is not None else None
    row: dict[str, Any] = {
        "race_id": ctx.race_id,
        "driver_id": driver_id,
        "lap": ctx.lap,
        "_latest_lap": latest_lap,
        "_latest_end_ts": latest_end_ts,
        "_raw_pos": raw_pos,
        "position": raw_pos,
        "grid_position": grid_position,
        "laps_remaining": rem,
        "race_progress": prog,
        "gap_to_leader": None,
        "gap_to_car_ahead": None,
        "gap_to_car_behind": None,
        "laps_behind": max(0, (ctx.lap - 1) - latest_lap) if latest_lap < ctx.lap else 0,
        "tyre_compound": "UNKNOWN",
        "tyre_age": None,
        "stops_made": 0,
        "laps_since_last_stop": 0,
        "rolling_pace": None,
        "pace_delta_vs_leader": None,
        "safety_car_active": ctx.safety_car_active,
        "vsc_active": ctx.vsc_active,
        "laps_under_sc_so_far": ctx.laps_under_sc_so_far,
        "track_temp": ctx.track_temp,
        "rain_flag": ctx.rain_flag,
        "driver_form_avg_finish": driver_form[0],
        "driver_form_avg_points": driver_form[1],
        "team_form_avg_finish": team_form[0],
        "team_form_avg_points": team_form[1],
    }
    row.update(overrides)
    return row


def _extract_result_meta(res_row: dict[str, Any]) -> tuple[str, int]:
    raw_team = res_row.get("constructor")
    team = str(raw_team) if pd.notna(raw_team) and raw_team else ""
    raw_grid = res_row.get("grid_position")
    grid_pos = int(raw_grid) if pd.notna(raw_grid) and int(raw_grid) > 0 else FALLBACK_POSITION
    return team, grid_pos


def _summarize_driver_snapshot(
    driver_id: str,
    driver_laps: pd.DataFrame,
    grid_position: int,
    ctx: _RaceSnapshotContext,
    driver_form: tuple[float | None, float | None],
    team_form: tuple[float | None, float | None],
) -> dict[str, Any]:
    """Build per-driver feature dictionary before cross-driver rank & gap features."""
    ordered = driver_laps.sort_values("lap_number")
    latest = ordered.iloc[-1]
    latest_lap = int(latest["lap_number"])
    pit_laps = ordered.loc[ordered["is_pit_in"].fillna(False), "lap_number"]
    stops_made = int(len(pit_laps))
    last_stop_lap = int(pit_laps.iloc[-1]) if stops_made > 0 else 0

    raw_gap = latest.get("gap_to_leader_s")
    raw_tyre_age = latest.get("tyre_age")
    raw_pos = latest.get("position")
    raw_compound = latest.get("compound")
    end_ts = pd.to_datetime(latest.get("lap_end_ts"), utc=True, errors="coerce")

    return _make_snapshot_row(
        driver_id=driver_id,
        ctx=ctx,
        grid_position=grid_position,
        latest_lap=latest_lap,
        latest_end_ts=end_ts,
        raw_pos=int(raw_pos) if pd.notna(raw_pos) else FALLBACK_POSITION,
        driver_form=driver_form,
        team_form=team_form,
        gap_to_leader=float(raw_gap) if pd.notna(raw_gap) else None,
        tyre_compound=str(raw_compound) if pd.notna(raw_compound) and raw_compound else "UNKNOWN",
        tyre_age=int(raw_tyre_age) if pd.notna(raw_tyre_age) else None,
        stops_made=stops_made,
        laps_since_last_stop=latest_lap - last_stop_lap,
        rolling_pace=_compute_rolling_pace(ordered),
    )


def _seed_uncompleted_starters(
    rows: list[dict[str, Any]],
    results_df: pd.DataFrame,
    ctx: _RaceSnapshotContext,
    driver_forms: FormMap,
    team_forms: FormMap,
) -> list[dict[str, Any]]:
    """Retain starters who have not yet completed a causal lap by lap N without leakage."""
    if results_df.empty:
        return rows
    present = {row["driver_id"] for row in rows}
    seeded = list(rows)
    for res in results_df.to_dict(orient="records"):
        did = str(res["driver_id"])
        if did in present:
            continue
        team, grid_pos = _extract_result_meta(res)
        seeded.append(
            _make_snapshot_row(
                driver_id=did,
                ctx=ctx,
                grid_position=grid_pos,
                latest_lap=0,
                latest_end_ts=pd.NaT,
                raw_pos=grid_pos,
                driver_form=driver_forms.get(did, (None, None)),
                team_form=team_forms.get(team, (None, None)),
            )
        )
    return seeded


def _compute_causal_gap_to_leader(
    row: dict[str, Any],
    pos: int,
    lap: int,
    leader_end_by_lap: dict[int, pd.Timestamp],
    leader_pos_by_lap: dict[int, int | None],
) -> float | None:
    """Compute causal gap to current lap-N leader for lead-lap cars only."""
    if pos == 1:
        return 0.0
    latest_lap = row["_latest_lap"]
    if latest_lap < lap - 1 or latest_lap <= 0:
        return None
    d_end = row["_latest_end_ts"]
    l_end = leader_end_by_lap.get(latest_lap)
    if pd.notna(d_end) and l_end is not None and pd.notna(l_end):
        delta = (d_end - l_end).total_seconds()
        return round(delta, 3) if delta >= 0 else None
    if leader_pos_by_lap.get(latest_lap) == 1:
        raw_gap = row["gap_to_leader"]
        return max(0.0, float(raw_gap)) if raw_gap is not None else None
    return None


def _with_inter_car_gaps(enriched: list[dict[str, Any]], lap: int) -> list[dict[str, Any]]:
    """Return updated snapshot rows with gap_to_car_ahead and gap_to_car_behind."""
    updated = [dict(row) for row in enriched]
    for idx, row in enumerate(updated):
        if idx == 0:
            row["gap_to_car_ahead"] = 0.0
            continue
        prev = updated[idx - 1]
        same_lap = row["_latest_lap"] == prev["_latest_lap"]
        ts_ready = pd.notna(row["_latest_end_ts"]) and pd.notna(prev["_latest_end_ts"])
        if same_lap and ts_ready:
            gap_diff = round(
                max(0.0, (row["_latest_end_ts"] - prev["_latest_end_ts"]).total_seconds()), 3
            )
            row["gap_to_car_ahead"] = gap_diff
            prev["gap_to_car_behind"] = gap_diff
            continue
        comparable = same_lap or (
            idx == 1 and prev["_latest_lap"] == lap and row["_latest_lap"] == lap - 1
        )
        if comparable and row["gap_to_leader"] is not None and prev["gap_to_leader"] is not None:
            gap_diff = round(max(0.0, row["gap_to_leader"] - prev["gap_to_leader"]), 3)
            row["gap_to_car_ahead"] = gap_diff
            prev["gap_to_car_behind"] = gap_diff
    return updated


def _rank_and_compute_relative_features(
    rows: list[dict[str, Any]],
    causal_laps: pd.DataFrame,
    lap: int,
) -> pd.DataFrame:
    """Assign causal positions and compute inter-car gaps and pace delta vs leader."""
    if not rows:
        return _coerce_output_dtypes(pd.DataFrame())

    laps_with_nat = {row["_latest_lap"] for row in rows if pd.isna(row["_latest_end_ts"])}

    def _sort_key(row: dict[str, Any]) -> tuple[int, float, int]:
        if row["_latest_lap"] in laps_with_nat:
            return (-row["_latest_lap"], 0.0, row["_raw_pos"])
        return (-row["_latest_lap"], row["_latest_end_ts"].timestamp(), row["_raw_pos"])

    sorted_rows = sorted(rows, key=_sort_key)
    leader_id = sorted_rows[0]["driver_id"]
    leader_pace = sorted_rows[0]["rolling_pace"]

    leader_rows = causal_laps[causal_laps["driver_id"] == leader_id]
    leader_end_by_lap = {
        int(r["lap_number"]): ts
        for r in leader_rows.to_dict(orient="records")
        if pd.notna(ts := pd.to_datetime(r.get("lap_end_ts"), utc=True, errors="coerce"))
    }
    leader_pos_by_lap = {
        int(r["lap_number"]): (int(r["position"]) if pd.notna(r.get("position")) else None)
        for r in leader_rows.to_dict(orient="records")
    }

    enriched: list[dict[str, Any]] = []
    for idx, row in enumerate(sorted_rows):
        updated = dict(row)
        pos = idx + 1
        updated["position"] = pos
        updated["gap_to_leader"] = _compute_causal_gap_to_leader(
            updated, pos, lap, leader_end_by_lap, leader_pos_by_lap
        )
        if leader_pace is not None and updated["rolling_pace"] is not None:
            updated["pace_delta_vs_leader"] = round(updated["rolling_pace"] - leader_pace, 4)
        enriched.append(updated)

    return _coerce_output_dtypes(pd.DataFrame(_with_inter_car_gaps(enriched, lap)))


def _build_driver_rows(
    causal_laps: pd.DataFrame,
    results_df: pd.DataFrame,
    ctx: _RaceSnapshotContext,
    driver_forms: FormMap,
    team_forms: FormMap,
) -> list[dict[str, Any]]:
    results_by_driver = {str(row["driver_id"]): row for row in results_df.to_dict(orient="records")}
    rows: list[dict[str, Any]] = []
    for driver_id, drv_laps in causal_laps.groupby("driver_id", sort=False):
        did = str(driver_id)
        res_row = results_by_driver.get(did)
        if res_row is None:
            continue
        team, grid_pos = _extract_result_meta(res_row)
        rows.append(
            _summarize_driver_snapshot(
                did,
                drv_laps,
                grid_pos,
                ctx,
                driver_forms.get(did, (None, None)),
                team_forms.get(team, (None, None)),
            )
        )
    return _seed_uncompleted_starters(rows, results_df, ctx, driver_forms, team_forms)


def build_features_from_data(
    race_info: dict[str, Any],
    laps_df: pd.DataFrame,
    results_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    prior_results_df: pd.DataFrame,
    lap: int,
    precomputed_forms: tuple[FormMap, FormMap] | None = None,
) -> pd.DataFrame:
    """Build strictly leakage-free features for every active driver at race lap N."""
    if lap < 1:
        raise ValueError(f"lap must be >= 1, got {lap}")
    raw_total = race_info.get("total_laps")
    if pd.notna(raw_total) and int(raw_total) > 0 and lap > int(raw_total):
        raise ValueError(f"lap {lap} exceeds total_laps ({int(raw_total)})")

    causal_laps = _filter_causal_laps(laps_df, lap)
    if causal_laps.empty:
        return _coerce_output_dtypes(pd.DataFrame())

    ctx = _compute_sc_and_weather_context(causal_laps, weather_df, race_info, lap)
    driver_forms, team_forms = (
        precomputed_forms
        if precomputed_forms is not None
        else compute_form_stats(prior_results_df, race_info)
    )
    rows = _build_driver_rows(causal_laps, results_df, ctx, driver_forms, team_forms)
    return _rank_and_compute_relative_features(rows, causal_laps, lap)


def attach_targets(features_df: pd.DataFrame, results_df: pd.DataFrame) -> pd.DataFrame:
    """Attach binary won_race and podium training targets without mutating input."""
    if features_df.empty:
        out = features_df.copy()
        out["won_race"] = pd.Series(dtype="int64")
        out["podium"] = pd.Series(dtype="int64")
        return out

    out = features_df.copy()
    use_race = "race_id" in out.columns and "race_id" in results_df.columns
    if use_race:
        lookup = {
            (str(r["race_id"]), str(r["driver_id"])): r.get("final_position")
            for r in results_df.to_dict(orient="records")
        }
        keys = pd.Series(
            list(zip(out["race_id"].astype(str), out["driver_id"].astype(str), strict=True)),
            index=out.index,
        )
        final_pos = pd.to_numeric(keys.map(lookup), errors="coerce")
    else:
        lookup_drv = {
            str(r["driver_id"]): r.get("final_position")
            for r in results_df.to_dict(orient="records")
        }
        final_pos = pd.to_numeric(out["driver_id"].map(lookup_drv), errors="coerce")

    out["won_race"] = (final_pos == 1).astype("int64")
    out["podium"] = (final_pos.notna() & (final_pos <= 3)).astype("int64")
    return out
