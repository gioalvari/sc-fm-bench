"""Grouped split utilities which reject leakage across biological units."""

from collections.abc import Iterable

import numpy as np
from sklearn.model_selection import GroupKFold


def assert_disjoint_groups(
    train_groups: Iterable[object], test_groups: Iterable[object]
) -> None:
    """Raise when train and test partitions share any biological group."""
    overlap = set(train_groups).intersection(test_groups)
    if overlap:
        sample = ", ".join(str(value) for value in sorted(overlap, key=str)[:5])
        raise ValueError(f"Group leakage detected between train and test: {sample}")


def donor_group_splits(
    donors: Iterable[object], n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create donor-level folds and validate every partition for leakage.

    Parameters
    ----------
    donors
        One donor or study identifier per cell.
    n_splits
        Number of grouped cross-validation folds.

    Returns
    -------
    list[tuple[numpy.ndarray, numpy.ndarray]]
        Train and test cell indices for each donor-disjoint fold.
    """
    groups = np.asarray(list(donors))
    unique_groups = np.unique(groups)
    if len(unique_groups) < n_splits:
        raise ValueError("n_splits cannot exceed the number of unique donors/studies.")
    indices = np.arange(len(groups))
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_index, test_index in GroupKFold(n_splits=n_splits).split(
        indices, groups=groups
    ):
        assert_disjoint_groups(groups[train_index], groups[test_index])
        folds.append((train_index, test_index))
    return folds
