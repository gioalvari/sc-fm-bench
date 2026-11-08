"""Tests for leakage guards and grouped split helpers."""

import numpy as np
import pytest

from sc_fm_bench.tasks.perturbation import held_out_perturbation_split
from sc_fm_bench.tasks.splits import assert_disjoint_groups, donor_group_splits


def test_donor_splits_keep_every_donor_in_one_partition() -> None:
    """A donor cannot appear in both sides of any fold."""
    donors = np.array(["a", "a", "b", "b", "c", "c"])
    for train, test in donor_group_splits(donors, n_splits=3):
        assert not set(donors[train]).intersection(donors[test])


def test_group_leakage_raises() -> None:
    """Directly supplied overlapping groups are rejected."""
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint_groups(["donor-a"], ["donor-a"])


def test_held_out_perturbation_split_is_disjoint() -> None:
    """Held-out perturbations never occur in training cells."""
    values = np.array(["control", "g1", "g1", "g2"])
    train, test = held_out_perturbation_split(values, ["g2"])
    assert set(values[train]) == {"control", "g1"}
    assert set(values[test]) == {"g2"}


def test_invalid_split_requests_raise() -> None:
    """Impossible donor folds and empty held-out sets fail early."""
    with pytest.raises(ValueError, match="unique donors"):
        donor_group_splits(["a", "b"], n_splits=3)
    with pytest.raises(ValueError, match="At least one"):
        held_out_perturbation_split(["control"], [])
