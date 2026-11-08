"""Tests for implemented benchmark metrics."""

import numpy as np
import pytest

from sc_fm_bench.metrics import (
    balanced_accuracy,
    bootstrap_ci,
    macro_f1,
    mse_top_k_de,
    pearson_delta,
)
from sc_fm_bench.metrics.integration import ari, nmi, silhouette


def test_classification_metrics_are_perfect_for_equal_labels() -> None:
    """Perfect predictions receive perfect classification scores."""
    labels = np.array(["a", "a", "b", "b"])
    assert macro_f1(labels, labels) == 1.0
    assert balanced_accuracy(labels, labels) == 1.0


def test_perturbation_metrics_match_known_values() -> None:
    """Delta correlation and top-k MSE use expected arithmetic."""
    control = np.array([1.0, 1.0, 1.0])
    observed = np.array([2.0, 3.0, 4.0])
    predicted = np.array([2.0, 3.0, 4.0])
    assert pearson_delta(observed, predicted, control) == pytest.approx(1.0)
    assert mse_top_k_de(observed - control, predicted - control, k=2) == 0.0


def test_bootstrap_ci_is_reproducible() -> None:
    """A fixed seed produces stable confidence interval endpoints."""
    assert bootstrap_ci(np.array([1.0, 2.0, 3.0]), n_resamples=100) == bootstrap_ci(
        np.array([1.0, 2.0, 3.0]), n_resamples=100
    )


def test_integration_metric_wrappers() -> None:
    """Wrappers return expected values for two separated clusters."""
    labels = np.array([0, 0, 1, 1])
    embedding = np.array([[0, 0], [0, 1], [4, 4], [4, 5]])
    assert ari(labels, labels) == 1.0
    assert nmi(labels, labels) == 1.0
    assert silhouette(embedding, labels) > 0


def test_metric_invalid_inputs_are_explicit() -> None:
    """Undefined metrics and invalid settings do not return misleading values."""
    assert np.isnan(pearson_delta(np.ones(2), np.ones(2), np.zeros(2)))
    with pytest.raises(ValueError, match="same shape"):
        mse_top_k_de(np.ones(2), np.ones(3))
    with pytest.raises(ValueError, match="positive"):
        mse_top_k_de(np.ones(2), np.ones(2), k=0)
    with pytest.raises(ValueError, match="at least two values"):
        bootstrap_ci(np.array([1.0]))
    with pytest.raises(ValueError, match="between zero and one"):
        bootstrap_ci(np.array([1.0, 2.0]), confidence=1.0)
    with pytest.raises(ValueError, match="at least two labels"):
        silhouette(np.array([[0.0], [1.0]]), np.array([0, 0]))
