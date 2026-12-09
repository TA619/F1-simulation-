"""Per-lap probability normalization and Baseline A / Baseline B models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DEFAULT_FIELD_SIZE = 20


def _project_capped_sum(scores: np.ndarray, target_sum: float) -> np.ndarray:
    """Scale non-negative scores to sum to min(target_sum, n) while capping each <= 1.0."""
    n = len(scores)
    if n == 0:
        return scores.astype("float64")
    goal = min(float(target_sum), float(n))
    if goal <= 0.0:
        return np.zeros(n, dtype="float64")

    probs = np.clip(scores.astype("float64"), 0.0, None)
    if probs.sum() <= 0.0:
        return np.full(n, goal / n, dtype="float64")

    if goal >= n - 1e-12:
        return np.ones(n, dtype="float64")

    # Iterative water-filling projection: cap entries > 1.0 and redistribute remainder
    fixed = np.zeros(n, dtype=bool)
    result = np.zeros(n, dtype="float64")
    remaining = goal

    while True:
        free_mask = ~fixed
        free_scores = probs[free_mask]
        free_sum = float(free_scores.sum())
        if free_sum <= 0.0:
            result[free_mask] = remaining / max(1, int(free_mask.sum()))
            break
        scaled = free_scores * (remaining / free_sum)
        over = scaled > 1.0
        if not np.any(over):
            result[free_mask] = scaled
            break
        free_indices = np.flatnonzero(free_mask)
        capped_indices = free_indices[over]
        result[capped_indices] = 1.0
        fixed[capped_indices] = True
        remaining -= float(len(capped_indices))

    return np.clip(result, 0.0, 1.0)


def normalize_lap_probabilities(
    df: pd.DataFrame,
    scores: np.ndarray | pd.Series,
    target_sum: float = 1.0,
) -> np.ndarray:
    """Normalize per-driver raw probabilities within each (race_id, lap) group."""
    if df.empty:
        return np.array([], dtype="float64")

    score_arr = np.asarray(scores, dtype="float64")
    out = np.zeros(len(df), dtype="float64")
    pos_index = pd.Series(np.arange(len(df)), index=df.index)

    for _, group_idx in df.groupby(["race_id", "lap"], sort=False).groups.items():
        positions = pos_index.loc[group_idx].to_numpy()
        out[positions] = _project_capped_sum(score_arr[positions], target_sum=target_sum)

    return out


@dataclass(frozen=True)
class PositionRateBaseline:
    """Empirical win/podium probability baseline conditioned on a single rank column."""

    feature_col: str
    win_rates: dict[int, float]
    podium_rates: dict[int, float]
    default_win_rate: float
    default_podium_rate: float

    @classmethod
    def fit(cls, train_df: pd.DataFrame, feature_col: str) -> PositionRateBaseline:
        """Fit smoothed empirical win and podium rates per rank on the training split."""
        if train_df.empty:
            return cls(
                feature_col=feature_col,
                win_rates={},
                podium_rates={},
                default_win_rate=1.0 / DEFAULT_FIELD_SIZE,
                default_podium_rate=3.0 / DEFAULT_FIELD_SIZE,
            )

        base_win = float(train_df["won_race"].mean())
        base_pod = float(train_df["podium"].mean())
        prior_weight = 20.0

        ranks = pd.to_numeric(train_df[feature_col], errors="coerce").fillna(999).astype(int)
        grouped = train_df.assign(_rank=ranks).groupby("_rank")
        win_rates: dict[int, float] = {}
        podium_rates: dict[int, float] = {}

        for rank_val, grp in grouped:
            count = float(len(grp))
            win_sum = float(grp["won_race"].sum())
            pod_sum = float(grp["podium"].sum())
            win_rates[int(rank_val)] = (win_sum + prior_weight * base_win) / (count + prior_weight)
            podium_rates[int(rank_val)] = (pod_sum + prior_weight * base_pod) / (
                count + prior_weight
            )

        return cls(
            feature_col=feature_col,
            win_rates=win_rates,
            podium_rates=podium_rates,
            default_win_rate=base_win if base_win > 0 else 1.0 / DEFAULT_FIELD_SIZE,
            default_podium_rate=base_pod if base_pod > 0 else 3.0 / DEFAULT_FIELD_SIZE,
        )

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predict normalized per-lap (win_prob, podium_prob) arrays."""
        if df.empty:
            empty = np.array([], dtype="float64")
            return empty, empty

        ranks = pd.to_numeric(df[self.feature_col], errors="coerce").fillna(999).astype(int)
        raw_win = ranks.map(lambda r: self.win_rates.get(r, self.default_win_rate)).to_numpy()
        raw_pod = ranks.map(lambda r: self.podium_rates.get(r, self.default_podium_rate)).to_numpy()
        return (
            normalize_lap_probabilities(df, raw_win, target_sum=1.0),
            normalize_lap_probabilities(df, raw_pod, target_sum=3.0),
        )
