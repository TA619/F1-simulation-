"""Unit and integration tests for Phase 4 modeling, baselines, splits, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from features import FEATURE_COLUMNS
from ml import (
    PositionRateBaseline,
    RaceOutcomeModels,
    analyze_race_errors,
    compute_calibration_curve,
    evaluate_predictions,
    load_models,
    normalize_lap_probabilities,
    parse_race_id,
    predict_race_probabilities,
    save_models,
    split_by_chronology,
    train_and_evaluate,
)


def _make_race_rows(race_id: str, n_laps: int = 5, rain: bool = False) -> list[dict]:
    drivers = ["ver", "lec", "nor", "ham", "alo"]
    compounds = ["SOFT", "MEDIUM", "HARD", "MEDIUM", "SOFT"]
    rows: list[dict] = []
    for lap_num in range(1, n_laps + 1):
        for pos, did in enumerate(drivers, start=1):
            rows.append(
                {
                    "race_id": race_id,
                    "driver_id": did,
                    "lap": lap_num,
                    "position": pos,
                    "grid_position": pos,
                    "laps_remaining": n_laps - lap_num,
                    "race_progress": lap_num / n_laps,
                    "gap_to_leader": float((pos - 1) * 2.5),
                    "gap_to_car_ahead": 0.0 if pos == 1 else 2.5,
                    "gap_to_car_behind": 2.5 if pos < 5 else np.nan,
                    "laps_behind": 0,
                    "tyre_compound": compounds[pos - 1],
                    "tyre_age": lap_num,
                    "stops_made": 1 if lap_num >= 3 else 0,
                    "laps_since_last_stop": lap_num - 3 if lap_num >= 3 else lap_num,
                    "rolling_pace": 80.0 + pos * 0.4,
                    "pace_delta_vs_leader": (pos - 1) * 0.4,
                    "safety_car_active": False,
                    "vsc_active": False,
                    "laps_under_sc_so_far": 0,
                    "track_temp": 34.0,
                    "rain_flag": rain,
                    "driver_form_avg_finish": float(pos),
                    "driver_form_avg_points": float(26 - pos * 4),
                    "team_form_avg_finish": float(pos),
                    "team_form_avg_points": float(26 - pos * 4),
                    "won_race": 1 if pos == 1 else 0,
                    "podium": 1 if pos <= 3 else 0,
                }
            )
    return rows


def _synthetic_ml_dataset() -> pd.DataFrame:
    race_ids = ["2023_01", "2023_02", "2024_01", "2024_16", "2024_17", "2024_24", "2025_01"]
    all_rows: list[dict] = []
    for idx, rid in enumerate(race_ids):
        all_rows.extend(_make_race_rows(rid, n_laps=5, rain=(idx % 2 == 1)))
    return pd.DataFrame(all_rows)


def test_chronological_splits_and_race_id_parsing() -> None:
    """Verify strict season/round train/val/test partitioning without overlap."""
    df = _synthetic_ml_dataset()
    splits = split_by_chronology(df)

    assert set(splits.train["race_id"]) == {"2023_01", "2023_02", "2024_01", "2024_16"}
    assert set(splits.val["race_id"]) == {"2024_17", "2024_24"}
    assert set(splits.test["race_id"]) == {"2025_01"}
    assert parse_race_id("2024_08") == (2024, 8)
    with pytest.raises(ValueError, match="Invalid race_id"):
        parse_race_id("bad_id")
    with pytest.raises(ValueError, match="Unsupported seasons"):
        split_by_chronology(pd.DataFrame([{"race_id": "2022_01", "lap": 1}]))


def test_per_lap_probability_normalization_and_water_filling() -> None:
    """Win probs sum to 1.0; podium probs sum to min(3, n) and never exceed 1.0."""
    df = pd.DataFrame(
        [
            {"race_id": "2024_01", "lap": 1, "driver_id": "a"},
            {"race_id": "2024_01", "lap": 1, "driver_id": "b"},
            {"race_id": "2024_01", "lap": 1, "driver_id": "c"},
            {"race_id": "2024_01", "lap": 1, "driver_id": "d"},
            {"race_id": "2024_01", "lap": 2, "driver_id": "a"},
            {"race_id": "2024_01", "lap": 2, "driver_id": "b"},
        ],
        index=[0, 1, 2, 3, 0, 1],
    )
    win_probs = normalize_lap_probabilities(df, np.array([0.8, 0.2, 0.0, 0.0, 0.0, 0.0]), 1.0)
    assert np.isclose(win_probs[:4].sum(), 1.0)
    assert np.allclose(win_probs[4:], [0.5, 0.5])

    pod_probs = normalize_lap_probabilities(df, np.array([0.99, 0.99, 0.1, 0.05, 0.5, 0.5]), 3.0)
    assert np.isclose(pod_probs[:4].sum(), 3.0)
    assert np.all(pod_probs <= 1.0 + 1e-12)
    assert np.allclose(pod_probs[4:], [1.0, 1.0])


def test_baselines_metrics_and_error_analysis() -> None:
    """Verify Baseline A/B predictions, calibration bins, checkpoints, and error ranking."""
    df = _synthetic_ml_dataset()
    splits = split_by_chronology(df)

    base_a = PositionRateBaseline.fit(splits.train, "grid_position")
    win_a, pod_a = base_a.predict(splits.val)
    eval_df = splits.val.copy()
    eval_df["win_prob"] = win_a
    eval_df["podium_prob"] = pod_a

    report = evaluate_predictions(eval_df)
    assert report["races"] == 2
    assert set(report["checkpoints"]) == {"lap_1", "pct_25", "pct_50", "pct_75", "pct_90"}
    assert report["checkpoints"]["lap_1"]["top1_accuracy"] == 1.0

    cal = compute_calibration_curve(eval_df["won_race"], eval_df["win_prob"], n_bins=5)
    assert sum(cal["counts"]) == len(eval_df)

    # Make 2024_24 predict lowest probability for the actual winner so it ranks worst
    eval_df.loc[(eval_df["race_id"] == "2024_24") & (eval_df["won_race"] == 1), "win_prob"] = 0.01
    errors = analyze_race_errors(eval_df, "win_prob", top_k=2)
    assert errors[0]["race_id"] == "2024_24"
    assert errors[0]["rain_laps"] == 5

    no_lap1_df = eval_df[eval_df["lap"] >= 2].copy()
    no_lap1_report = evaluate_predictions(no_lap1_df)
    assert no_lap1_report["checkpoints"]["lap_1"]["top1_accuracy"] == 0.0

    # Partial-race prefix (laps 1..20 of a 70-lap race): pct_25 reaches lap 18; 50/75/90 are omitted
    prefix_rows = [
        {
            "race_id": "2024_99",
            "driver_id": "ver" if pos == 1 else "lec",
            "lap": lap_num,
            "laps_remaining": 70 - lap_num,
            "race_progress": round(lap_num / 70, 6),
            "won_race": 1 if pos == 1 else 0,
            "podium": 1,
            # On lap 18 (~25.7%), ver has highest prob; on lap 5 (~25% of 20), lec is highest
            "win_prob": (
                0.8 if (lap_num == 18 and pos == 1) or (lap_num != 18 and pos == 2) else 0.2
            ),
            "podium_prob": 0.9,
        }
        for lap_num in range(1, 21)
        for pos in (1, 2)
    ]
    prefix_df = pd.DataFrame(prefix_rows)
    prefix_report = evaluate_predictions(prefix_df)
    assert prefix_report["checkpoints"]["pct_25"]["top1_accuracy"] == 1.0
    for unreached in ("pct_50", "pct_75", "pct_90"):
        assert prefix_report["checkpoints"][unreached]["top1_accuracy"] == 0.0

    # Same prefix when only race_progress is retained (laps_remaining missing)
    progress_only = prefix_df.drop(columns=["laps_remaining"])
    assert evaluate_predictions(progress_only)["checkpoints"]["pct_25"]["top1_accuracy"] == 1.0
    assert evaluate_predictions(progress_only)["checkpoints"]["pct_90"]["top1_accuracy"] == 0.0


def test_train_and_evaluate_pipeline_and_joblib_roundtrip(tmp_path: Path) -> None:
    """Verify grouped CV training, artifact saving, schema checks, and val/test gating."""
    df = _synthetic_ml_dataset()
    fast_grid = (
        {"n_estimators": 10, "max_depth": 2, "learning_rate": 0.1},
        {"n_estimators": 15, "max_depth": 3, "learning_rate": 0.1},
    )

    metrics = train_and_evaluate(
        df,
        artifacts_dir=tmp_path,
        tune=True,
        evaluate_test=False,
        save_plots=True,
        param_grid=fast_grid,
    )
    assert "validation" in metrics
    assert "test" not in metrics
    assert (tmp_path / "models.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "checkpoint_comparison.png").exists()

    loaded = load_models(tmp_path / "models.joblib")
    assert isinstance(loaded, RaceOutcomeModels)
    assert loaded.feature_columns == FEATURE_COLUMNS

    val_df = split_by_chronology(df).val
    preds = predict_race_probabilities(loaded, val_df)
    lap_sums = preds.groupby(["race_id", "lap"])["win_prob"].sum()
    assert np.allclose(lap_sums.to_numpy(), 1.0)

    with pytest.raises(ValueError, match="Missing required feature columns"):
        predict_race_probabilities(loaded, val_df.drop(columns=["tyre_compound"]))

    # Save/load round-trip with test split enabled
    test_metrics = train_and_evaluate(
        df, artifacts_dir=tmp_path / "full", tune=False, evaluate_test=True, save_plots=False
    )
    assert "test" in test_metrics
    save_models(loaded, tmp_path / "copy.joblib")
    assert load_models(tmp_path / "copy.joblib").feature_columns == FEATURE_COLUMNS

    # Re-running with save_plots=False removes stale plot and leaves no temp artifacts
    train_and_evaluate(df, artifacts_dir=tmp_path, tune=False, save_plots=False)
    assert not (tmp_path / "checkpoint_comparison.png").exists()
    assert not list(tmp_path.glob("*.tmp.*"))

    # Empty validation split with save_plots=True succeeds and clears any stale plot
    (tmp_path / "checkpoint_comparison.png").write_bytes(b"stale")
    train_only_df = df[df["race_id"].str.startswith("2023_")].copy()
    empty_val_metrics = train_and_evaluate(
        train_only_df, artifacts_dir=tmp_path, tune=False, save_plots=True
    )
    assert empty_val_metrics["splits"]["val_rows"] == 0
    assert not (tmp_path / "checkpoint_comparison.png").exists()
