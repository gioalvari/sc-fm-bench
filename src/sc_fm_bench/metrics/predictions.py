"""Metric computation for portable annotation prediction files."""

import numpy as np
import pandas as pd

from sc_fm_bench.metrics.classification import balanced_accuracy, macro_f1


def prediction_scores(
    predictions: pd.DataFrame, n_resamples: int = 1_000, seed: int = 0
) -> dict[str, float]:
    """Score test predictions with deterministic row-bootstrap confidence intervals."""
    required = {"obs_id", "y_true", "y_pred"}
    missing = required.difference(predictions.columns)
    if missing:
        raise ValueError(
            f"Prediction file is missing required columns: {sorted(missing)}"
        )
    if predictions.empty:
        raise ValueError("Prediction file must contain at least one test prediction.")
    if not predictions["obs_id"].astype(str).is_unique:
        raise ValueError("Prediction obs_id values must be unique.")
    y_true = predictions["y_true"].to_numpy()
    y_pred = predictions["y_pred"].to_numpy()
    rng = np.random.default_rng(seed)
    bootstrap_f1: list[float] = []
    bootstrap_balanced: list[float] = []
    for _ in range(n_resamples):
        index = rng.integers(0, len(predictions), len(predictions))
        bootstrap_f1.append(macro_f1(y_true[index], y_pred[index]))
        bootstrap_balanced.append(balanced_accuracy(y_true[index], y_pred[index]))
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "macro_f1_ci_low": float(np.quantile(bootstrap_f1, 0.025)),
        "macro_f1_ci_high": float(np.quantile(bootstrap_f1, 0.975)),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
        "balanced_accuracy_ci_low": float(np.quantile(bootstrap_balanced, 0.025)),
        "balanced_accuracy_ci_high": float(np.quantile(bootstrap_balanced, 0.975)),
    }


def read_predictions(path: str) -> pd.DataFrame:
    """Read a portable CSV or Parquet annotation prediction file."""
    if path.endswith(".parquet"):
        return pd.read_parquet(path)
    if path.endswith(".csv"):
        return pd.read_csv(path)
    raise ValueError("Prediction path must end in .csv or .parquet.")
