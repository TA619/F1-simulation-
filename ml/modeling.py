"""XGBoost modeling pipeline, grouped CV tuning, inference, and joblib persistence."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from features import FEATURE_COLUMNS
from ml.baselines import normalize_lap_probabilities
from ml.metrics import safe_log_loss

CATEGORICAL_FEATURES: tuple[str, ...] = ("tyre_compound",)
NUMERIC_FEATURES: tuple[str, ...] = tuple(
    col for col in FEATURE_COLUMNS if col not in CATEGORICAL_FEATURES
)

DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_lambda": 2.0,
}

DEFAULT_PARAM_GRID: tuple[dict[str, Any], ...] = (
    {
        "n_estimators": 150,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "reg_lambda": 2.0,
    },
    DEFAULT_XGB_PARAMS,
    {
        "n_estimators": 250,
        "max_depth": 4,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "reg_lambda": 5.0,
    },
    {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 10,
        "reg_lambda": 5.0,
    },
)


@dataclass(frozen=True)
class RaceOutcomeModels:
    """Bundled win and podium classifiers with schema contract metadata."""

    win_model: Pipeline
    podium_model: Pipeline
    feature_columns: tuple[str, ...]
    win_params: dict[str, Any]
    podium_params: dict[str, Any]
    version: str = "0.1.0"


def _prepare_feature_frame(
    df: pd.DataFrame, feature_columns: tuple[str, ...] = FEATURE_COLUMNS
) -> pd.DataFrame:
    """Copy and coerce feature columns cleanly for ColumnTransformer + XGBoost."""
    missing = [col for col in feature_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    out = df[list(feature_columns)].copy()
    for col in feature_columns:
        if col in CATEGORICAL_FEATURES:
            out[col] = out[col].fillna("UNKNOWN").astype(str)
        else:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    return out


def build_xgb_pipeline(
    params: dict[str, Any] | None = None,
    feature_columns: tuple[str, ...] = FEATURE_COLUMNS,
) -> Pipeline:
    """Create an sklearn Pipeline with preprocessing and an XGBoost binary classifier."""
    cat_cols = [c for c in feature_columns if c in CATEGORICAL_FEATURES]
    num_cols = [c for c in feature_columns if c not in CATEGORICAL_FEATURES]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    merged_params = {**DEFAULT_XGB_PARAMS, **(params or {})}
    clf = XGBClassifier(
        **merged_params,
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
    )
    return Pipeline([("prep", preprocessor), ("clf", clf)])


def _evaluate_param_config_oof(
    train_df: pd.DataFrame,
    X_all: pd.DataFrame,
    y_all: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any],
    target_sum: float,
) -> float:
    fold_losses: list[float] = []
    for tr_idx, va_idx in splits:
        y_tr, y_va = y_all[tr_idx], y_all[va_idx]
        if len(np.unique(y_tr)) < 2:
            continue
        pipe = build_xgb_pipeline(params=params)
        pipe.fit(X_all.iloc[tr_idx], y_tr)
        raw_probs = pipe.predict_proba(X_all.iloc[va_idx])[:, 1]
        norm_probs = normalize_lap_probabilities(
            train_df.iloc[va_idx], raw_probs, target_sum=target_sum
        )
        fold_losses.append(safe_log_loss(y_va, norm_probs))

    return float(np.mean(fold_losses)) if fold_losses else float("inf")


def tune_xgb_params(
    train_df: pd.DataFrame,
    target_col: str,
    param_grid: tuple[dict[str, Any], ...] = DEFAULT_PARAM_GRID,
    n_splits: int = 5,
) -> dict[str, Any]:
    """Tune XGBoost hyperparameters with GroupKFold grouped by race_id."""
    if train_df.empty or not param_grid:
        return dict(DEFAULT_XGB_PARAMS)

    n_races = int(train_df["race_id"].nunique())
    if n_races < 2:
        return dict(param_grid[0])

    k = min(n_splits, n_races)
    gkf = GroupKFold(n_splits=k)
    X_all = _prepare_feature_frame(train_df)
    y_all = train_df[target_col].to_numpy(dtype=int)
    splits = list(gkf.split(X_all, y_all, groups=train_df["race_id"]))
    target_sum = 1.0 if target_col == "won_race" else 3.0

    best_params = dict(param_grid[0])
    best_loss = float("inf")
    for candidate in param_grid:
        loss = _evaluate_param_config_oof(train_df, X_all, y_all, splits, candidate, target_sum)
        if loss < best_loss:
            best_loss = loss
            best_params = dict(candidate)
    return best_params


def fit_race_models(
    train_df: pd.DataFrame,
    tune: bool = True,
    param_grid: tuple[dict[str, Any], ...] = DEFAULT_PARAM_GRID,
) -> RaceOutcomeModels:
    """Fit win and podium XGBoost pipelines on the training split."""
    if train_df.empty:
        raise ValueError("Cannot train models on an empty training DataFrame")

    win_params = (
        tune_xgb_params(train_df, "won_race", param_grid=param_grid)
        if tune
        else dict(DEFAULT_XGB_PARAMS)
    )
    pod_params = (
        tune_xgb_params(train_df, "podium", param_grid=param_grid)
        if tune
        else dict(DEFAULT_XGB_PARAMS)
    )

    X_train = _prepare_feature_frame(train_df, FEATURE_COLUMNS)
    win_pipe = build_xgb_pipeline(win_params, FEATURE_COLUMNS)
    win_pipe.fit(X_train, train_df["won_race"].to_numpy(dtype=int))

    pod_pipe = build_xgb_pipeline(pod_params, FEATURE_COLUMNS)
    pod_pipe.fit(X_train, train_df["podium"].to_numpy(dtype=int))

    return RaceOutcomeModels(
        win_model=win_pipe,
        podium_model=pod_pipe,
        feature_columns=FEATURE_COLUMNS,
        win_params=win_params,
        podium_params=pod_params,
    )


def predict_race_probabilities(
    bundle: RaceOutcomeModels, features_df: pd.DataFrame
) -> pd.DataFrame:
    """Predict per-lap normalized win and podium probabilities for features_df."""
    if features_df.empty:
        return pd.DataFrame(columns=["race_id", "driver_id", "lap", "win_prob", "podium_prob"])

    X = _prepare_feature_frame(features_df, bundle.feature_columns)
    raw_win = bundle.win_model.predict_proba(X)[:, 1]
    raw_pod = bundle.podium_model.predict_proba(X)[:, 1]

    out = features_df[["race_id", "driver_id", "lap"]].copy()
    out["win_prob"] = normalize_lap_probabilities(features_df, raw_win, target_sum=1.0)
    out["podium_prob"] = normalize_lap_probabilities(features_df, raw_pod, target_sum=3.0)
    return out


def save_models(bundle: RaceOutcomeModels, path: Path) -> Path:
    """Persist trained model bundle with joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_models(path: Path) -> RaceOutcomeModels:
    """Load and validate a joblib-persisted RaceOutcomeModels bundle."""
    loaded = joblib.load(path)
    if not isinstance(loaded, RaceOutcomeModels):
        raise TypeError(f"Expected RaceOutcomeModels artifact, got {type(loaded).__name__}")
    return loaded
