"""Metrics for held-out perturbation prediction."""

import numpy as np


def pearson_delta(
    observed: np.ndarray, predicted: np.ndarray, control: np.ndarray
) -> float:
    """Return Pearson correlation between observed and predicted expression deltas."""
    observed_delta = np.ravel(np.asarray(observed) - np.asarray(control))
    predicted_delta = np.ravel(np.asarray(predicted) - np.asarray(control))
    if np.std(observed_delta) == 0 or np.std(predicted_delta) == 0:
        return float("nan")
    return float(np.corrcoef(observed_delta, predicted_delta)[0, 1])


def mse_top_k_de(
    observed_delta: np.ndarray, predicted_delta: np.ndarray, k: int = 20
) -> float:
    """Return MSE on the top-absolute-effect genes in the observed delta."""
    observed = np.ravel(np.asarray(observed_delta, dtype=float))
    predicted = np.ravel(np.asarray(predicted_delta, dtype=float))
    if observed.shape != predicted.shape:
        raise ValueError("Observed and predicted deltas must have the same shape.")
    if k < 1:
        raise ValueError("k must be positive.")
    indices = np.argsort(np.abs(observed))[-min(k, observed.size) :]
    return float(np.mean((observed[indices] - predicted[indices]) ** 2))
