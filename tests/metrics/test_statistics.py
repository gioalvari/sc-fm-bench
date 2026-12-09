"""Tests for bootstrap uncertainty estimates."""

import numpy as np
import pytest

from sc_fm_bench.metrics import bootstrap_ci


def test_bootstrap_ci_is_reproducible() -> None:
    """A fixed seed produces stable confidence interval endpoints."""
    values = np.array([1.0, 2.0, 3.0])
    assert bootstrap_ci(values, n_resamples=100) == bootstrap_ci(
        values, n_resamples=100
    )
    low, high = bootstrap_ci(values, n_resamples=100)
    assert 1.0 <= low <= high <= 3.0


def test_bootstrap_ci_invalid_inputs() -> None:
    """Invalid settings raise explicit errors."""
    with pytest.raises(ValueError, match="at least two values"):
        bootstrap_ci(np.array([1.0]))
    with pytest.raises(ValueError, match="between zero and one"):
        bootstrap_ci(np.array([1.0, 2.0]), confidence=1.0)
