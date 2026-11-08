"""Cell-type annotation task contracts."""

from collections.abc import Iterable

import numpy as np

from sc_fm_bench.metrics.classification import balanced_accuracy, macro_f1
from sc_fm_bench.tasks.splits import donor_group_splits


def annotation_splits(
    donors: Iterable[object], n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return donor-level annotation folds; cell-level splitting is not supported."""
    return donor_group_splits(donors, n_splits)


def annotation_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute pre-registered annotation metrics."""
    return {
        "macro_f1": macro_f1(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy(y_true, y_pred),
    }
