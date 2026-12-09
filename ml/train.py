"""End-to-end training, baseline comparison, evaluation, and artifact export."""

from __future__ import annotations

import argparse
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Any

import pandas as pd

from features import build_training_dataset
from ml.baselines import PositionRateBaseline
from ml.metrics import CHECKPOINTS, analyze_race_errors, evaluate_predictions
from ml.modeling import (
    DEFAULT_PARAM_GRID,
    RaceOutcomeModels,
    fit_race_models,
    predict_race_probabilities,
    save_models,
)
from ml.splits import split_by_chronology

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_DIR = Path("ml/artifacts")
DEFAULT_SEASONS = [2023, 2024, 2025]


def _evaluate_split(
    split_df: pd.DataFrame,
    bundle: RaceOutcomeModels,
    baseline_a: PositionRateBaseline,
    baseline_b: PositionRateBaseline,
) -> dict[str, Any]:
    """Evaluate XGBoost model alongside Baseline A and Baseline B on one split."""
    if split_df.empty:
        return {"rows": 0, "races": 0}

    preds = predict_race_probabilities(bundle, split_df)
    base_a_win, base_a_pod = baseline_a.predict(split_df)
    base_b_win, base_b_pod = baseline_b.predict(split_df)

    eval_df = split_df.copy()
    eval_df["model_win_prob"] = preds["win_prob"].to_numpy()
    eval_df["model_pod_prob"] = preds["podium_prob"].to_numpy()
    eval_df["base_a_win_prob"] = base_a_win
    eval_df["base_a_pod_prob"] = base_a_pod
    eval_df["base_b_win_prob"] = base_b_win
    eval_df["base_b_pod_prob"] = base_b_pod

    return {
        "model": evaluate_predictions(eval_df, "model_win_prob", "model_pod_prob"),
        "baseline_a_grid": evaluate_predictions(eval_df, "base_a_win_prob", "base_a_pod_prob"),
        "baseline_b_position": evaluate_predictions(eval_df, "base_b_win_prob", "base_b_pod_prob"),
        "error_analysis": analyze_race_errors(eval_df, "model_win_prob", top_k=5),
    }


def _save_checkpoint_plot(split_metrics: dict[str, Any], output_path: Path) -> bool:
    """Plot Top-1 win accuracy across race checkpoints; return True if a file was written."""
    if "model" not in split_metrics or not split_metrics["model"].get("checkpoints"):
        return False

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cp_names = [name for name, _ in CHECKPOINTS]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series = (
        ("XGBoost", "model"),
        ("Baseline A (Grid)", "baseline_a_grid"),
        ("Baseline B (Position)", "baseline_b_position"),
    )
    for label, key in series:
        cps = split_metrics[key]["checkpoints"]
        vals = [cps[name]["top1_accuracy"] for name in cp_names]
        ax.plot(cp_names, vals, marker="o", label=label)

    ax.set_title("Top-1 Win Accuracy by Race Checkpoint")
    ax.set_ylabel("Top-1 Accuracy")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return True


def train_and_evaluate(
    dataset_df: pd.DataFrame,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    tune: bool = True,
    evaluate_test: bool = False,
    save_plots: bool = True,
    param_grid: tuple[dict[str, Any], ...] = DEFAULT_PARAM_GRID,
) -> dict[str, Any]:
    """Train models on train split, evaluate on val (and optionally test), save artifacts."""
    splits = split_by_chronology(dataset_df)
    if splits.train.empty:
        raise ValueError("Training split is empty; cannot train Phase 4 models")

    baseline_a = PositionRateBaseline.fit(splits.train, "grid_position")
    baseline_b = PositionRateBaseline.fit(splits.train, "position")
    bundle = fit_race_models(splits.train, tune=tune, param_grid=param_grid)

    metrics: dict[str, Any] = {
        "splits": {
            "train_rows": int(len(splits.train)),
            "train_races": int(splits.train["race_id"].nunique()),
            "val_rows": int(len(splits.val)),
            "val_races": int(splits.val["race_id"].nunique()),
            "test_rows": int(len(splits.test)),
            "test_races": int(splits.test["race_id"].nunique()),
        },
        "hyperparameters": {
            "win_model": bundle.win_params,
            "podium_model": bundle.podium_params,
        },
        "validation": _evaluate_split(splits.val, bundle, baseline_a, baseline_b),
    }

    if evaluate_test:
        metrics["test"] = _evaluate_split(splits.test, bundle, baseline_a, baseline_b)

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    plot_path = artifacts_dir / "checkpoint_comparison.png"

    tmp_suffix = f".tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
    tmp_model = (artifacts_dir / "models.joblib").with_suffix(tmp_suffix)
    tmp_metrics = (artifacts_dir / "metrics.json").with_suffix(tmp_suffix)
    tmp_plot = artifacts_dir / f"checkpoint_comparison{tmp_suffix}.png"
    wrote_plot = False
    try:
        save_models(bundle, tmp_model)
        tmp_metrics.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if save_plots:
            plot_split = metrics.get("test") if evaluate_test else metrics["validation"]
            if isinstance(plot_split, dict):
                wrote_plot = _save_checkpoint_plot(plot_split, tmp_plot)

        os.replace(tmp_model, artifacts_dir / "models.joblib")
        os.replace(tmp_metrics, artifacts_dir / "metrics.json")
        if wrote_plot:
            os.replace(tmp_plot, plot_path)
        else:
            plot_path.unlink(missing_ok=True)
    finally:
        tmp_model.unlink(missing_ok=True)
        tmp_metrics.unlink(missing_ok=True)
        tmp_plot.unlink(missing_ok=True)

    return metrics


def main() -> None:
    """CLI entrypoint for training and evaluating Phase 4 models from the database."""
    parser = argparse.ArgumentParser(description="Train and evaluate F1 race models.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Directory to write models.joblib, metrics.json, and plots",
    )
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=DEFAULT_SEASONS,
        help="Seasons to load from DB (default: 2023 2024 2025)",
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip GroupKFold hyperparameter tuning and use default XGB params",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate on held-out 2025 test split (run only once at the end)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    dataset_df = build_training_dataset(seasons=args.seasons, include_targets=True)
    metrics = train_and_evaluate(
        dataset_df=dataset_df,
        artifacts_dir=args.artifacts_dir,
        tune=not args.no_tune,
        evaluate_test=args.evaluate_test,
    )
    logger.info("Training complete. Splits: %s", metrics["splits"])


if __name__ == "__main__":
    main()
