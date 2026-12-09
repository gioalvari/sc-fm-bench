"""Tests for the Systema evaluation metrics."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sc_fm_bench.metrics import (
    centroid_accuracy,
    pearson_delta_reference,
    perturbed_centroid_reference,
)

GENES = ["g0", "g1", "g2", "g3"]


@pytest.fixture()
def truth() -> pd.DataFrame:
    """Three distinct held-out profiles."""
    return pd.DataFrame(
        [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [0.0, 5.0, 0.0, 5.0]],
        index=["A", "B", "C"],
        columns=GENES,
    )


def test_perturbed_centroid_reference_excludes_control() -> None:
    """The reference is the equal-weight mean of perturbed training profiles."""
    train = pd.DataFrame(
        [[1.0, 1.0], [3.0, 5.0], [100.0, 100.0]],
        index=["A", "B", "control"],
        columns=["g0", "g1"],
    )
    reference = perturbed_centroid_reference(train)
    np.testing.assert_allclose(reference.to_numpy(), [2.0, 3.0])
    with pytest.raises(ValueError, match="No perturbed"):
        perturbed_centroid_reference(train.loc[["control"]])


def test_centroid_accuracy_perfect_and_swapped(truth: pd.DataFrame) -> None:
    """pred == truth scores 1; predicting another profile scores lower."""
    np.testing.assert_allclose(centroid_accuracy(truth, truth), 1.0)
    swapped = truth.loc[["B", "A", "C"]].set_axis(["A", "B", "C"])
    scores = centroid_accuracy(swapped, truth)
    assert scores["A"] == 0.5  # truth C is farther from pred A than truth A
    assert scores["B"] == 0.0  # tie with truth C counts against (strict >)
    assert scores["C"] == 1.0


def test_centroid_accuracy_decoys_and_edge_cases(truth: pd.DataFrame) -> None:
    """Extra ground truth acts as decoys; undefined cases are NaN."""
    pred = truth.loc[["A"], GENES[::-1]]
    assert centroid_accuracy(pred, truth)["A"] == 1.0
    assert np.isnan(centroid_accuracy(pred, truth.loc[["A"]])["A"])
    nan_pred = truth.copy()
    nan_pred.loc["B"] = np.nan
    scores = centroid_accuracy(nan_pred, truth)
    assert np.isnan(scores["B"]) and scores["A"] == 1.0
    with pytest.raises(ValueError, match="lack ground truth"):
        centroid_accuracy(truth, truth.loc[["A", "B"]])
    with pytest.raises(ValueError, match="same genes"):
        centroid_accuracy(truth.iloc[:, :3], truth)
    with pytest.raises(ValueError, match="duplicated"):
        centroid_accuracy(pd.concat([truth, truth]), truth)


def test_pearson_delta_reference(truth: pd.DataFrame) -> None:
    """Matches scipy pearsonr on deltas against the reference."""
    reference = pd.Series([2.0, 2.0, 2.0, 2.0], index=GENES)
    rng = np.random.default_rng(0)
    pred = truth + rng.normal(0, 0.5, truth.shape)
    top_de = {"A": ["g0", "g1", "g3"], "B": ["g0", "g2", "g3"], "C": ["g1", "g2"]}
    result = pearson_delta_reference(pred, truth, reference, top_de)
    for label in truth.index:
        expected = stats.pearsonr(truth.loc[label] - 2.0, pred.loc[label] - 2.0)[0]
        assert result.loc[label, "systema_pearson_delta"] == pytest.approx(expected)
    de_a = ["g0", "g1", "g3"]
    expected_top = stats.pearsonr(
        truth.loc["A", de_a] - 2.0, pred.loc["A", de_a] - 2.0
    )[0]
    assert result.loc["A", "systema_pearson_delta_top20de"] == pytest.approx(
        expected_top
    )
    perfect = pearson_delta_reference(truth, truth, reference)
    np.testing.assert_allclose(perfect["systema_pearson_delta"], 1.0)
    assert perfect["systema_pearson_delta_top20de"].isna().all()
    flat = pd.DataFrame(2.0, index=truth.index, columns=GENES)
    assert (
        pearson_delta_reference(flat, truth, reference)["systema_pearson_delta"]
        .isna()
        .all()
    )
