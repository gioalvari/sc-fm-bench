"""Perturbation prediction contracts and transparent baselines."""

from collections.abc import Iterable

import numpy as np

from sc_fm_bench.tasks.splits import assert_disjoint_groups


def held_out_perturbation_split(
    perturbations: Iterable[object], held_out: Iterable[object]
) -> tuple[np.ndarray, np.ndarray]:
    """Split cells so held-out perturbations occur only in the test partition."""
    values = np.asarray(list(perturbations))
    held_out_values = np.asarray(list(held_out))
    if not len(held_out_values):
        raise ValueError("At least one perturbation must be held out.")
    test_mask = np.isin(values, held_out_values)
    train_mask = ~test_mask
    assert_disjoint_groups(values[train_mask], values[test_mask])
    return np.flatnonzero(train_mask), np.flatnonzero(test_mask)


def control_mean_baseline(
    control_expression: np.ndarray, n_predictions: int
) -> np.ndarray:
    """Predict every perturbed profile with the observed control mean."""
    return np.tile(np.mean(control_expression, axis=0), (n_predictions, 1))


def additive_baseline(
    control_expression: np.ndarray, single_effects: np.ndarray
) -> np.ndarray:
    """Predict combined perturbations as the control mean plus summed effects."""
    return np.mean(control_expression, axis=0) + np.sum(single_effects, axis=0)
