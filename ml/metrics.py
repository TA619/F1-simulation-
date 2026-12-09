"""Probability quality, calibration, checkpoint accuracy, and error analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

CHECKPOINTS: tuple[tuple[str, float | None], ...] = (
    ("lap_1", None),
    ("pct_25", 0.25),
    ("pct_50", 0.50),
    ("pct_75", 0.75),
    ("pct_90", 0.90),
)
PROB_EPS = 1e-15


def safe_log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute binary log loss safely even when a slice has only one class."""
    if len(y_true) == 0:
        return 0.0
    clipped = np.clip(y_prob.astype("float64"), PROB_EPS, 1.0 - PROB_EPS)
    return float(log_loss(y_true, clipped, labels=[0, 1]))


def safe_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score safely on clipped probabilities."""
    if len(y_true) == 0:
        return 0.0
    clipped = np.clip(y_prob.astype("float64"), 0.0, 1.0)
    return float(brier_score_loss(y_true, clipped))


def compute_calibration_curve(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    n_bins: int = 10,
) -> dict[str, list[float | int | None]]:
    """Compute uniform-bin reliability diagram statistics."""
    y_arr = np.asarray(y_true, dtype="float64")
    p_arr = np.clip(np.asarray(y_prob, dtype="float64"), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    mean_predicted: list[float | None] = []
    fraction_positive: list[float | None] = []
    counts: list[int] = []

    for idx in range(n_bins):
        low, high = edges[idx], edges[idx + 1]
        in_bin = (p_arr >= low) & (p_arr <= high if idx == n_bins - 1 else p_arr < high)
        cnt = int(in_bin.sum())
        counts.append(cnt)
        if cnt == 0:
            mean_predicted.append(None)
            fraction_positive.append(None)
        else:
            mean_predicted.append(round(float(p_arr[in_bin].mean()), 6))
            fraction_positive.append(round(float(y_arr[in_bin].mean()), 6))

    return {
        "bin_edges": [round(float(e), 4) for e in edges],
        "mean_predicted": mean_predicted,
        "fraction_positive": fraction_positive,
        "counts": counts,
    }


def _infer_race_length(race_df: pd.DataFrame) -> int | None:
    """Recover scheduled race length from causal features when present."""
    if {"lap", "laps_remaining"}.issubset(race_df.columns):
        valid = race_df.loc[
            race_df["lap"].notna() & race_df["laps_remaining"].notna(),
            ["lap", "laps_remaining"],
        ]
        if not valid.empty:
            inferred = (valid["lap"].astype(float) + valid["laps_remaining"].astype(float)).max()
            if pd.notna(inferred) and inferred >= 1:
                return int(round(float(inferred)))

    if {"lap", "race_progress"}.issubset(race_df.columns):
        valid = race_df.loc[
            race_df["lap"].notna() & (race_df["lap"] > 0) & (race_df["race_progress"] > 0),
            ["lap", "race_progress"],
        ]
        if not valid.empty:
            latest = valid.sort_values("lap").iloc[-1]
            inferred = float(latest["lap"]) / float(latest["race_progress"])
            if inferred >= 1:
                return int(round(inferred))

    return None


def _select_checkpoint_rows(df: pd.DataFrame, pct: float | None) -> pd.DataFrame:
    """Select one snapshot lap per race matching lap 1 or closest to pct * race_length."""
    if df.empty:
        return df

    selected_parts: list[pd.DataFrame] = []
    for _, race_df in df.groupby("race_id", sort=False):
        avail_laps = sorted(race_df["lap"].unique())
        if not avail_laps:
            continue
        if pct is None:
            if 1 not in avail_laps:
                continue
            target_lap = 1
        else:
            race_length = _infer_race_length(race_df)
            total_laps = race_length if race_length is not None else max(avail_laps)
            desired = max(1, round(pct * total_laps))
            if race_length is not None and desired > max(avail_laps):
                continue
            target_lap = min(avail_laps, key=lambda lap_n: (abs(lap_n - desired), lap_n))
        selected_parts.append(race_df[race_df["lap"] == target_lap])

    return pd.concat(selected_parts, ignore_index=True) if selected_parts else df.iloc[0:0]


def _top1_win_accuracy(cp_df: pd.DataFrame, win_prob_col: str) -> float:
    """Fraction of races at checkpoint where argmax(win_prob) actually won."""
    if cp_df.empty:
        return 0.0
    hits = 0
    total = 0
    for _, race_df in cp_df.groupby("race_id", sort=False):
        if race_df["won_race"].sum() == 0:
            continue
        top_idx = race_df[win_prob_col].idxmax()
        hits += int(race_df.loc[top_idx, "won_race"] == 1)
        total += 1
    return round(hits / total, 6) if total > 0 else 0.0


def _top3_podium_precision(cp_df: pd.DataFrame, podium_prob_col: str) -> float:
    """Average Precision@3 across races at checkpoint for podium prediction."""
    if cp_df.empty:
        return 0.0
    scores: list[float] = []
    for _, race_df in cp_df.groupby("race_id", sort=False):
        if race_df["podium"].sum() == 0:
            continue
        top3 = race_df.nlargest(3, podium_prob_col)
        scores.append(float(top3["podium"].sum()) / max(1, len(top3)))
    return round(float(np.mean(scores)), 6) if scores else 0.0


def evaluate_predictions(
    df: pd.DataFrame,
    win_prob_col: str = "win_prob",
    podium_prob_col: str = "podium_prob",
) -> dict[str, Any]:
    """Compute overall and per-checkpoint probability and ranking metrics."""
    if df.empty:
        return {"rows": 0, "races": 0, "win": {}, "podium": {}, "checkpoints": {}}

    y_win = df["won_race"].to_numpy()
    p_win = df[win_prob_col].to_numpy()
    y_pod = df["podium"].to_numpy()
    p_pod = df[podium_prob_col].to_numpy()

    checkpoints: dict[str, Any] = {}
    for cp_name, pct in CHECKPOINTS:
        cp_df = _select_checkpoint_rows(df, pct)
        checkpoints[cp_name] = {
            "top1_accuracy": _top1_win_accuracy(cp_df, win_prob_col),
            "podium_precision_at_3": _top3_podium_precision(cp_df, podium_prob_col),
            "win_log_loss": round(
                safe_log_loss(cp_df["won_race"].to_numpy(), cp_df[win_prob_col].to_numpy()), 6
            ),
            "win_brier_score": round(
                safe_brier_score(cp_df["won_race"].to_numpy(), cp_df[win_prob_col].to_numpy()), 6
            ),
        }

    return {
        "rows": int(len(df)),
        "races": int(df["race_id"].nunique()),
        "win": {
            "log_loss": round(safe_log_loss(y_win, p_win), 6),
            "brier_score": round(safe_brier_score(y_win, p_win), 6),
            "calibration": compute_calibration_curve(y_win, p_win),
        },
        "podium": {
            "log_loss": round(safe_log_loss(y_pod, p_pod), 6),
            "brier_score": round(safe_brier_score(y_pod, p_pod), 6),
            "calibration": compute_calibration_curve(y_pod, p_pod),
        },
        "checkpoints": checkpoints,
    }


def analyze_race_errors(
    df: pd.DataFrame,
    win_prob_col: str = "win_prob",
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Identify the top_k races with highest mean win log loss and summarize race context."""
    if df.empty or top_k <= 0:
        return []

    records: list[dict[str, Any]] = []
    for race_id, race_df in df.groupby("race_id", sort=False):
        race_loss = safe_log_loss(race_df["won_race"].to_numpy(), race_df[win_prob_col].to_numpy())
        winners = race_df[race_df["won_race"] == 1]
        winner_id = str(winners["driver_id"].iloc[0]) if not winners.empty else None
        winner_prob = float(winners[win_prob_col].mean()) if not winners.empty else None
        winner_grid = int(winners["grid_position"].iloc[0]) if not winners.empty else None

        rain_laps = (
            int(race_df.loc[race_df["rain_flag"].fillna(False), "lap"].nunique())
            if "rain_flag" in race_df.columns
            else 0
        )
        sc_laps = (
            int(
                race_df.loc[
                    race_df["safety_car_active"].fillna(False)
                    | race_df["vsc_active"].fillna(False),
                    "lap",
                ].nunique()
            )
            if {"safety_car_active", "vsc_active"}.issubset(race_df.columns)
            else 0
        )

        records.append(
            {
                "race_id": str(race_id),
                "mean_win_log_loss": round(race_loss, 6),
                "winner_id": winner_id,
                "winner_grid": winner_grid,
                "mean_winner_win_prob": (
                    round(winner_prob, 6) if winner_prob is not None else None
                ),
                "rain_laps": rain_laps,
                "sc_or_vsc_laps": sc_laps,
            }
        )

    records.sort(key=lambda item: item["mean_win_log_loss"], reverse=True)
    return records[:top_k]
