"""Tests for construction-free DE recovery metrics."""

import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.metrics import de_recovery_at_matched_size, real_de_sets


def test_real_de_sets_thresholds_fdr() -> None:
    """Significant genes are grouped per target; empty targets are kept."""
    table = pd.DataFrame(
        {
            "target": ["A", "A", "A", "B"],
            "feature": ["g0", "g1", "g2", "g0"],
            "fdr": [0.01, 0.2, 0.049, 0.5],
        }
    )
    assert real_de_sets(table) == {"A": ["g0", "g2"], "B": []}
    assert real_de_sets(table, fdr=0.3) == {"A": ["g0", "g1", "g2"], "B": []}


def test_de_recovery_at_matched_size() -> None:
    """Top-k overlap and average precision ignore the predicted DE count."""
    genes = [f"g{i}" for i in range(6)]
    control = pd.Series(1.0, index=genes)
    shift = np.array([[3.0, -2.0, 0.5, 0.0, 0.1, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    pred = pd.DataFrame(1.0 + shift, index=["A", "B"], columns=genes)
    real = {"A": ["g0", "g1", "zzz"], "B": ["g0", "g1"]}
    frame = de_recovery_at_matched_size(pred, control, real)
    assert frame.loc["A", "n_real_de"] == 2
    assert frame.loc["A", "overlap_at_k"] == 1.0
    assert frame.loc["A", "average_precision"] == 1.0
    # B ranks g5 first, then ties in gene order (g0, g1): hits at ranks 2 and 3.
    assert frame.loc["B", "overlap_at_k"] == 0.5
    assert frame.loc["B", "average_precision"] == pytest.approx((1 / 2 + 2 / 3) / 2)
    # Scaling the shift (a different "DE count") leaves the scores unchanged.
    scaled = pd.DataFrame(1.0 + 10.0 * shift, index=["A", "B"], columns=genes)
    pd.testing.assert_frame_equal(
        frame, de_recovery_at_matched_size(scaled, control, real)
    )


def test_de_recovery_without_real_de_is_nan() -> None:
    """No real DE genes (or an unknown perturbation) gives NaN scores."""
    genes = ["g0", "g1"]
    pred = pd.DataFrame([[1.0, 2.0], [0.0, 1.0]], index=["A", "C"], columns=genes)
    frame = de_recovery_at_matched_size(pred, pd.Series(1.0, index=genes), {"A": []})
    assert frame["n_real_de"].tolist() == [0.0, 0.0]
    assert frame[["overlap_at_k", "average_precision"]].isna().all(axis=None)


def test_de_recovery_constant_prediction_is_nan() -> None:
    """A prediction with the same shift for every gene ranks nothing."""
    genes = ["g0", "g1", "g2"]
    control = pd.Series(1.0, index=genes)
    pred = pd.DataFrame([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]], index=["A", "B"])
    pred.columns = genes
    frame = de_recovery_at_matched_size(pred, control, {"A": ["g0"], "B": ["g1"]})
    assert frame["n_real_de"].tolist() == [1.0, 1.0]
    assert frame[["overlap_at_k", "average_precision"]].isna().all(axis=None)
