"""Leakage guards shared by split implementations."""

from collections.abc import Iterable


def assert_disjoint_groups(
    train_groups: Iterable[object], test_groups: Iterable[object]
) -> None:
    """Raise when two partitions share any group (e.g. a perturbation label).

    Parameters
    ----------
    train_groups
        Group identifiers of the first partition.
    test_groups
        Group identifiers of the second partition.

    Raises
    ------
    ValueError
        If any identifier occurs in both partitions.
    """
    overlap = set(train_groups).intersection(test_groups)
    if overlap:
        sample = ", ".join(str(value) for value in sorted(overlap, key=str)[:5])
        raise ValueError(f"Group leakage detected between train and test: {sample}")
