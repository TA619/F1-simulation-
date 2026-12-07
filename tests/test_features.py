"""Tests for Phase 3 leakage-free feature engineering and DB builders."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sqlalchemy import create_engine, event

from features import (
    FEATURE_COLUMNS,
    OUTPUT_COLUMNS,
    build_features,
    build_features_from_data,
    build_race_features,
    build_training_dataset,
)
from ingestion.cleaning import clean_race_data
from ingestion.db import init_db
from ingestion.load_race import persist_race_bundle


def _build_lap_rows(t0: datetime) -> pd.DataFrame:
    schedules = {
        "lec": [
            (80, 1, "MEDIUM", False, False, False, 0.0),
            (80, 1, "MEDIUM", False, False, False, 0.0),
            (110, 1, "MEDIUM", False, False, True, 0.0),
            (102, 1, "HARD", True, False, False, 0.0),
            (80, 1, "HARD", False, True, False, 0.0),
        ],
        "pia": [
            (82, 2, "MEDIUM", False, False, False, 2.0),
            (82, 2, "MEDIUM", False, False, False, 4.0),
            (112, 2, "MEDIUM", True, False, True, 6.0),
            (105, 2, "HARD", False, True, False, 9.0),
            (79, 2, "HARD", False, False, False, 8.0),
        ],
        "hul": [
            (85, 3, "SOFT", False, False, False, 5.0),
            (86, 3, "SOFT", False, False, False, 11.0),
            (160, 3, "SOFT", False, False, True, 61.0),
        ],
    }
    rows: list[dict[str, Any]] = []
    for did, entries in schedules.items():
        cum_s, stops = 0, 0
        for idx, (sec, pos, comp, pit_in, pit_out, sc, gap) in enumerate(entries, start=1):
            cum_s += sec
            stops += int(pit_out)
            rows.append(
                {
                    "race_id": "2024_08",
                    "driver_id": did,
                    "lap_number": idx,
                    "position": pos,
                    "lap_time_ms": sec * 1000,
                    "lap_end_ts": t0 + timedelta(seconds=cum_s),
                    "compound": comp,
                    "tyre_age": idx - 1,
                    "stint": 1 + stops,
                    "is_pit_in": pit_in,
                    "is_pit_out": pit_out,
                    "safety_car": sc,
                    "vsc": False,
                    "red": False,
                    "gap_to_leader_s": gap,
                }
            )
    return pd.DataFrame(rows)


def _build_prior_results() -> pd.DataFrame:
    rows = [
        ("2024_07", "lec", "Ferrari", 3, date(2024, 5, 19), 7),
        ("2024_07", "pia", "McLaren", 4, date(2024, 5, 19), 7),
        ("2024_08", "lec", "Ferrari", 1, date(2024, 5, 26), 8),
        ("2024_09", "lec", "Ferrari", 20, date(2024, 6, 9), 9),
    ]
    return pd.DataFrame(
        [
            {
                "race_id": rid,
                "driver_id": did,
                "constructor": team,
                "final_position": pos,
                "race_date": rdate,
                "season": 2024,
                "round": rnd,
            }
            for rid, did, team, pos, rdate, rnd in rows
        ]
    )


def _synthetic_race_tables() -> dict[str, Any]:
    t0 = datetime(2024, 5, 26, 13, 0, 0, tzinfo=UTC)
    return {
        "race_info": {
            "race_id": "2024_08",
            "season": 2024,
            "round": 8,
            "date": date(2024, 5, 26),
            "total_laps": 5,
        },
        "laps_df": _build_lap_rows(t0),
        "results_df": pd.DataFrame(
            [
                {
                    "driver_id": "lec",
                    "constructor": "Ferrari",
                    "grid_position": 1,
                    "final_position": 1,
                },
                {
                    "driver_id": "pia",
                    "constructor": "McLaren",
                    "grid_position": 2,
                    "final_position": 2,
                },
                {
                    "driver_id": "hul",
                    "constructor": "Haas",
                    "grid_position": 10,
                    "final_position": None,
                },
            ]
        ),
        "weather_df": pd.DataFrame(
            [
                {"lap_number": 1, "track_temp": 38.0, "rain": False},
                {"lap_number": 3, "track_temp": 35.0, "rain": True},
                {"lap_number": 5, "track_temp": 30.0, "rain": True},
            ]
        ),
        "prior_results_df": _build_prior_results(),
    }


def test_no_future_leakage_when_deleting_laps_after_n() -> None:
    """Features at lap N match when future laps, weather, and results are removed."""
    tables = _synthetic_race_tables()
    full_df = build_features_from_data(lap=3, **tables)

    altered_results = tables["results_df"].copy()
    altered_results["final_position"] = [20, 19, 1]
    truncated_df = build_features_from_data(
        race_info=tables["race_info"],
        laps_df=tables["laps_df"][tables["laps_df"]["lap_number"] <= 3].copy(),
        results_df=altered_results,
        weather_df=tables["weather_df"][tables["weather_df"]["lap_number"] <= 3].copy(),
        prior_results_df=tables["prior_results_df"][
            tables["prior_results_df"]["race_date"] < date(2024, 5, 26)
        ].copy(),
        lap=3,
    )
    assert list(full_df.columns) == list(OUTPUT_COLUMNS)
    assert_frame_equal(full_df, truncated_df)


def test_causal_snapshot_gaps_pace_and_retired_driver_handling() -> None:
    """Trailing cars use lap N-1; Lap 1 excluded from pace; retired cars do not clamp to 0.0."""
    tables = _synthetic_race_tables()
    df_lap3 = build_features_from_data(lap=3, **tables).set_index("driver_id")

    assert df_lap3.loc["pia", "stops_made"] == 0
    assert df_lap3.loc["pia", "gap_to_leader"] == 4.0
    assert df_lap3.loc["pia", "gap_to_car_ahead"] == 4.0
    assert df_lap3.loc["lec", "gap_to_car_behind"] == 4.0
    assert df_lap3.loc["lec", "rolling_pace"] == 80.0
    assert df_lap3.loc["pia", "rolling_pace"] == 82.0
    assert df_lap3.loc["pia", "pace_delta_vs_leader"] == 2.0
    assert bool(df_lap3.loc["lec", "safety_car_active"]) is True
    assert df_lap3.loc["lec", "laps_under_sc_so_far"] == 1
    assert df_lap3.loc["lec", "driver_form_avg_finish"] == 3.0
    assert df_lap3.loc["lec", "team_form_avg_points"] == 15.0

    # At lap 5, hul stopped after lap 3 (laps_behind=1) -> gaps must be None, not 0.0!
    df_lap5 = build_features_from_data(lap=5, **tables).set_index("driver_id")
    assert df_lap5.loc["hul", "laps_behind"] == 1
    assert pd.isna(df_lap5.loc["hul", "gap_to_leader"])
    assert pd.isna(df_lap5.loc["hul", "gap_to_car_ahead"])
    assert pd.isna(df_lap5.loc["pia", "gap_to_car_behind"])


def test_overtake_on_lap_n_and_nat_lap_end_ts_guard() -> None:
    """Overtake recomputes gap vs new leader; NaT lap_end_ts on lap N is excluded for P2+."""
    tables = _synthetic_race_tables()
    laps = tables["laps_df"].copy()
    # Make pia overtake lec on lap 3 (ends at 268s < lec's 270s) and corrupt hul lap 3 to NaT
    laps.loc[
        (laps["driver_id"] == "pia") & (laps["lap_number"] == 3), ["position", "lap_end_ts"]
    ] = [
        1,
        datetime(2024, 5, 26, 13, 4, 28, tzinfo=UTC),
    ]
    laps.loc[(laps["driver_id"] == "lec") & (laps["lap_number"] == 3), "position"] = 2
    laps.loc[(laps["driver_id"] == "hul") & (laps["lap_number"] == 3), "lap_end_ts"] = pd.NaT
    tables["laps_df"] = laps

    df = build_features_from_data(lap=3, **tables).set_index("driver_id")
    assert df.loc["pia", "position"] == 1
    assert df.loc["lec", "position"] == 2
    assert pd.isna(df.loc["lec", "gap_to_leader"])
    assert df.loc["hul", "position"] == 3
    assert df.loc["hul", "gap_to_car_ahead"] == 11.0
    assert df.loc["lec", "gap_to_car_behind"] == 11.0
    assert df.loc["lec", "laps_behind"] == 0
    # hul had NaT on lap 3 so stays on lap 2; NaT on lap 2 must also be excluded
    assert df.loc["hul", "tyre_age"] == 1

    laps_nat_l2 = laps.copy()
    laps_nat_l2.loc[
        (laps_nat_l2["driver_id"] == "hul") & (laps_nat_l2["lap_number"] == 2), "lap_end_ts"
    ] = pd.NaT
    tables["laps_df"] = laps_nat_l2
    df_nat_l2 = build_features_from_data(lap=3, **tables).set_index("driver_id")
    assert df_nat_l2.loc["hul", "tyre_age"] == 0
    assert df_nat_l2.loc["hul", "laps_behind"] == 1


def test_edge_cases_empty_lap1_and_validation() -> None:
    """Verify lap 1-2 starter retention, empty inputs, missing pace/gaps, and lap<1 checks."""
    tables = _synthetic_race_tables()
    df_lap1 = build_features_from_data(lap=1, **tables).set_index("driver_id")
    assert set(df_lap1.index) == {"lec", "pia", "hul"}
    assert pd.isna(df_lap1.loc["lec", "rolling_pace"])
    assert df_lap1.loc["pia", "tyre_compound"] == "UNKNOWN"

    # Slow starter completing lap 1 at t0+200s (after lap 2 leader at t0+160s) stays at lap 2
    slow_laps = tables["laps_df"].copy()
    slow_laps.loc[
        (slow_laps["driver_id"] == "hul") & (slow_laps["lap_number"] == 1), "lap_end_ts"
    ] = datetime(2024, 5, 26, 13, 3, 20, tzinfo=UTC)
    tables_slow = dict(tables, laps_df=slow_laps)
    df_lap2 = build_features_from_data(lap=2, **tables_slow).set_index("driver_id")
    assert "hul" in df_lap2.index
    assert df_lap2.loc["hul", "laps_behind"] == 1
    assert pd.isna(df_lap2.loc["hul", "gap_to_leader"])

    empty = build_features_from_data(
        tables["race_info"],
        tables["laps_df"].iloc[0:0],
        tables["results_df"],
        pd.DataFrame(),
        pd.DataFrame(),
        1,
    )
    assert empty.empty

    with pytest.raises(ValueError, match="lap must be >= 1"):
        build_features_from_data(lap=0, **tables)


def test_p1_nat_lap_end_ts_and_same_date_prior_round_exclusion() -> None:
    """P1 with NaT lap_end_ts keeps P1 rank; same-date prior rounds are included/excluded."""
    tables = _synthetic_race_tables()
    laps = tables["laps_df"].copy()
    laps.loc[(laps["driver_id"] == "lec") & (laps["lap_number"] == 3), "lap_end_ts"] = pd.NaT
    tables["laps_df"] = laps
    tables["prior_results_df"] = pd.DataFrame(
        [
            {
                "race_id": "2024_07b",
                "driver_id": "lec",
                "constructor": "Ferrari",
                "final_position": 2,
                "race_date": date(2024, 5, 26),
                "season": 2024,
                "round": 7,
            },
            {
                "race_id": "2024_08b",
                "driver_id": "lec",
                "constructor": "Ferrari",
                "final_position": 20,
                "race_date": date(2024, 5, 26),
                "season": 2024,
                "round": 9,
            },
        ]
    )

    df = build_features_from_data(lap=3, **tables).set_index("driver_id")
    assert df.loc["lec", "position"] == 1
    assert df.loc["lec", "driver_form_avg_finish"] == 2.0
    assert df.loc["pia", "stops_made"] == 0
    assert df.loc["pia", "tyre_age"] == 1


def _sqlite_fk_engine():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_connection, _connection_record) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    init_db(engine)
    return engine


def test_db_build_features_and_future_race_exclusion(race_inputs: dict[str, Any]) -> None:
    """Verify build_features excludes future DB races and validates race/lap bounds."""
    engine = _sqlite_fk_engine()
    for rnd, rdate, name in [
        (5, "2023-05-07", "Miami"),
        (6, "2023-05-28", "Monaco"),
        (7, "2023-06-04", "Spain"),
    ]:
        meta = dict(race_inputs["race_meta"], round=str(rnd), raceName=name, date=rdate)
        if rnd == 7:
            meta["Results"] = [
                dict(
                    r,
                    position="20" if r["Driver"]["driverId"] == "max_verstappen" else "1",
                    positionText="20" if r["Driver"]["driverId"] == "max_verstappen" else "1",
                )
                for r in meta["Results"]
            ]
        bundle = clean_race_data(
            season=2023,
            round_num=rnd,
            race_meta=meta,
            jolpica_laps=race_inputs["jolpica_laps"][:2]
            if rnd != 6
            else race_inputs["jolpica_laps"],
            jolpica_pitstops=[] if rnd != 6 else race_inputs["jolpica_pitstops"],
        )
        persist_race_bundle(engine, bundle)

    lap2_df = build_features("2023_06", lap=2, engine=engine)
    assert all(col in lap2_df.columns for col in FEATURE_COLUMNS)
    assert "won_race" not in lap2_df.columns
    ver = lap2_df.set_index("driver_id").loc["max_verstappen"]
    assert ver["driver_form_avg_finish"] == 1.0  # Round 7 (finish 20) excluded!
    assert ver["driver_form_avg_points"] == 25.0

    with pytest.raises(ValueError, match="Unknown race_id"):
        build_features("2023_99", lap=1, engine=engine)
    with pytest.raises(ValueError, match="exceeds total_laps"):
        build_features("2023_06", lap=99, engine=engine)


def test_db_build_race_features_and_training_dataset_parity(race_inputs: dict[str, Any]) -> None:
    """Verify build_race_features matches per-lap build_features and handles empty seasons."""
    engine = _sqlite_fk_engine()
    persist_race_bundle(engine, clean_race_data(season=2023, round_num=6, **race_inputs))

    race_df = build_race_features("2023_06", engine=engine, include_targets=False)
    lap2_direct = build_features("2023_06", lap=2, engine=engine)
    lap2_from_race = race_df[race_df["lap"] == 2].reset_index(drop=True)
    assert_frame_equal(lap2_direct, lap2_from_race)

    ds = build_training_dataset(seasons=[2023], engine=engine, include_targets=True)
    assert {"won_race", "podium"}.issubset(ds.columns)
    assert build_training_dataset(seasons=[], engine=engine, include_targets=True).empty
