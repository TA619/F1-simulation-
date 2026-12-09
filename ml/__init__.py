"""Modeling, evaluation, and probability calibration package."""

from ml.baselines import PositionRateBaseline, normalize_lap_probabilities
from ml.metrics import analyze_race_errors, compute_calibration_curve, evaluate_predictions
from ml.modeling import (
    RaceOutcomeModels,
    fit_race_models,
    load_models,
    predict_race_probabilities,
    save_models,
)
from ml.splits import DatasetSplits, parse_race_id, split_by_chronology
from ml.train import train_and_evaluate

__all__ = [
    "DatasetSplits",
    "PositionRateBaseline",
    "RaceOutcomeModels",
    "analyze_race_errors",
    "compute_calibration_curve",
    "evaluate_predictions",
    "fit_race_models",
    "load_models",
    "normalize_lap_probabilities",
    "parse_race_id",
    "predict_race_probabilities",
    "save_models",
    "split_by_chronology",
    "train_and_evaluate",
]
