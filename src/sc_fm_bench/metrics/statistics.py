"""Uncertainty estimates for repeated benchmark results."""

from collections.abc import Callable

import numpy as np


def bootstrap_ci(
    values: np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 1_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Compute a deterministic percentile bootstrap confidence interval."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        raise ValueError("Bootstrap confidence intervals need at least two values.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between zero and one.")
    rng = np.random.default_rng(seed)
    samples = np.asarray(
        [
            statistic(rng.choice(values, size=values.size, replace=True))
            for _ in range(n_resamples)
        ]
    )
    alpha = (1 - confidence) / 2
    return (float(np.quantile(samples, alpha)), float(np.quantile(samples, 1 - alpha)))
