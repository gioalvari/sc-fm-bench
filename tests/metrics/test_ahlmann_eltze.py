"""Tests of the Ahlmann-Eltze et al. L2 and Pearson delta port."""

import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.metrics.ahlmann_eltze import (
    AE_METRIC_COLUMNS,
    ahlmann_eltze_metrics,
    top_expressed_genes,
)

GENES = ["a", "b", "c", "d", "e"]


def test_top_expressed_genes_ties_first() -> None:
    """Highest control means first; ties keep the gene order (ties='first')."""
    control = pd.Series([1.0, 3.0, 3.0, 0.5, 2.0], index=GENES)
    assert top_expressed_genes(control, 3) == ["b", "c", "e"]
    assert top_expressed_genes(control, 1) == ["b"]


@pytest.mark.parametrize("n_genes", [0, 6])
def test_top_expressed_genes_rejects_bad_sizes(n_genes: int) -> None:
    """Non-positive sizes or more genes than available raise."""
    control = pd.Series(np.arange(5.0), index=GENES)
    with pytest.raises(ValueError):
        top_expressed_genes(control, n_genes)


def test_metrics_match_hand_computation() -> None:
    """L2 and Pearson delta are computed on the top control genes only."""
    control = pd.Series([5.0, 4.0, 3.0, 0.1, 0.2], index=GENES)
    truth = pd.DataFrame(
        [[6.0, 3.0, 3.5, 9.0, 9.0], [5.0, 4.5, 2.0, 0.0, 0.0]],
        index=["A+B", "C+D"],
        columns=GENES,
    )
    pred = pd.DataFrame(
        [[5.5, 3.5, 3.0, 0.0, 0.0], [5.0, 4.0, 3.0, 7.0, 7.0]],
        index=["A+B", "C+D"],
        columns=GENES,
    )
    out = ahlmann_eltze_metrics(pred, truth, control, n_genes=3)
    assert list(out.columns) == list(AE_METRIC_COLUMNS)
    top = ["a", "b", "c"]
    for label in out.index:
        p = pred.loc[label, top].to_numpy()
        t = truth.loc[label, top].to_numpy()
        c = control[top].to_numpy()
        assert out.loc[label, "ae_l2"] == pytest.approx(np.sqrt(((p - t) ** 2).sum()))
        expected = np.corrcoef(p - c, t - c)[0, 1] if np.ptp(p - c) else np.nan
        if np.isnan(expected):
            assert np.isnan(out.loc[label, "ae_pearson_delta"])
        else:
            assert out.loc[label, "ae_pearson_delta"] == pytest.approx(expected)


def test_no_change_has_undefined_pearson_and_control_l2() -> None:
    """A control prediction has NaN Pearson delta (R cor gives NA) and L2 > 0."""
    control = pd.Series([2.0, 1.0, 0.5, 0.0, 0.0], index=GENES)
    truth = pd.DataFrame([[3.0, 0.0, 0.5, 1.0, 0.0]], index=["A+B"], columns=GENES)
    pred = pd.DataFrame([control.to_numpy()], index=["A+B"], columns=GENES)
    out = ahlmann_eltze_metrics(pred, truth, control, n_genes=3)
    assert np.isnan(out.loc["A+B", "ae_pearson_delta"])
    assert out.loc["A+B", "ae_l2"] == pytest.approx(np.sqrt(2.0))


def test_column_order_does_not_matter() -> None:
    """Predictions with permuted columns give the same values."""
    rng = np.random.default_rng(0)
    control = pd.Series(rng.random(5), index=GENES)
    truth = pd.DataFrame(rng.random((2, 5)), index=["x", "y"], columns=GENES)
    pred = pd.DataFrame(rng.random((2, 5)), index=["x", "y"], columns=GENES)
    shuffled = pred.loc[["y", "x"], GENES[::-1]]
    a = ahlmann_eltze_metrics(pred, truth, control, n_genes=4)
    b = ahlmann_eltze_metrics(shuffled, truth, control, n_genes=4)
    pd.testing.assert_frame_equal(a, b.loc[a.index])
