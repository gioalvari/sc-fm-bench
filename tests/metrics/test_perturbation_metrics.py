"""Tests for delta-based perturbation metrics and DE gene ranking."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse, stats

from sc_fm_bench.metrics import per_perturbation_metrics, top_k_de_genes

GENES = [f"g{i}" for i in range(6)]


def _cells() -> tuple[np.ndarray, list[str]]:
    """Control and two perturbations with known strongest genes."""
    rng = np.random.default_rng(0)
    control = rng.normal(2.0, 0.3, size=(40, 6))
    a = rng.normal(2.0, 0.3, size=(30, 6))
    a[:, 3] += 2.0
    a[:, 1] -= 1.0
    b = rng.normal(2.0, 0.3, size=(30, 6))
    b[:, 5] -= 3.0
    labels = ["control"] * 40 + ["A"] * 30 + ["B"] * 30
    return np.vstack([control, a, b]), labels


def test_top_k_de_genes_matches_welch_t_test() -> None:
    """Ranking follows |Welch t| against control; sparse equals dense."""
    cells, labels = _cells()
    top = top_k_de_genes(cells, labels, GENES, k=2)
    assert top["A"] == ["g3", "g1"]
    assert top["B"][0] == "g5"
    full = top_k_de_genes(cells, labels, GENES, k=10)
    label_array = np.asarray(labels)
    t, _ = stats.ttest_ind(
        cells[label_array == "A"], cells[label_array == "control"], equal_var=False
    )
    expected = [GENES[i] for i in np.argsort(-np.abs(t), kind="stable")]
    assert full["A"] == expected
    assert top_k_de_genes(sparse.csr_matrix(cells), labels, GENES, k=10) == full


def test_top_k_de_genes_scanpy_nan_and_inf_handling() -> None:
    """Constant genes: equal means score 0, different means score inf."""
    control = np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 2.0]])
    pert = np.array([[1.0, 2.0, 0.0, 1.5], [1.0, 2.0, 0.0, 1.0]])
    genes = ["same", "jump", "zero", "noisy"]
    labels = ["control", "control", "P", "P"]
    top = top_k_de_genes(np.vstack([control, pert]), labels, genes, k=4)
    assert top["P"][0] == "jump"
    assert set(top["P"][1:]) == {"same", "zero", "noisy"}
    no_drop = top_k_de_genes(
        np.vstack([control, pert]), labels, genes, k=4, exclude_dropouts=True
    )
    assert "zero" in no_drop["P"]


def test_top_k_de_genes_excludes_dropouts() -> None:
    """Genes with zero mean in the perturbation but not in control are dropped."""
    control = np.array([[1.0, 1.0], [2.0, 1.2]])
    pert = np.array([[0.0, 1.2], [0.0, 1.4]])
    labels = ["control", "control", "P", "P"]
    cells = np.vstack([control, pert])
    assert top_k_de_genes(cells, labels, ["drop", "up"], k=2)["P"][0] == "drop"
    assert top_k_de_genes(
        cells, labels, ["drop", "up"], k=2, exclude_dropouts=True
    ) == {"P": ["up"]}


def test_top_k_de_genes_validation() -> None:
    """Invalid inputs raise ValueError."""
    cells, labels = _cells()
    with pytest.raises(ValueError, match="k must"):
        top_k_de_genes(cells, labels, GENES, k=0)
    with pytest.raises(ValueError, match="two-dimensional"):
        top_k_de_genes(cells[0], labels, GENES)
    with pytest.raises(ValueError, match="shape"):
        top_k_de_genes(cells, labels[:-1], GENES)
    with pytest.raises(ValueError, match="duplicates"):
        top_k_de_genes(cells, labels, ["g"] * 6)
    with pytest.raises(ValueError, match="two 'control' cells"):
        top_k_de_genes(cells, ["A"] * len(labels), GENES)
    single = labels[:-1] + ["C"]
    with pytest.raises(ValueError, match="fewer than two cells"):
        top_k_de_genes(cells, single, GENES)


@pytest.fixture()
def profiles() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Ground truth, a perfect prediction and the control mean."""
    control = pd.Series(np.ones(6), index=GENES)
    truth = pd.DataFrame(
        [[2.0, 1.0, 0.5, 1.0, 3.0, 1.0], [1.0, 0.0, 1.0, 2.0, 1.0, 1.5]],
        index=["A", "B"],
        columns=GENES,
    )
    return truth.copy(), truth, control


def test_per_perturbation_metrics_perfect_prediction(
    profiles: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    """A perfect prediction gives pearson 1 and MSE 0, aligned by label."""
    pred, truth, control = profiles
    top_de = {"A": ["g0", "g2", "g4"], "B": ["g1", "g3"]}
    shuffled = pred.loc[["B", "A"], GENES[::-1]]
    result = per_perturbation_metrics(shuffled, truth, control, top_de)
    assert list(result.index) == ["B", "A"]
    np.testing.assert_allclose(result["pearson_delta"], 1.0)
    np.testing.assert_allclose(result["pearson_delta_top20de"], 1.0)
    np.testing.assert_allclose(result[["mse", "mse_top20de"]], 0.0)


def test_per_perturbation_metrics_nan_cases(
    profiles: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    """Zero-variance deltas, missing DE sets and tiny DE sets yield NaN."""
    _, truth, control = profiles
    no_change = pd.DataFrame(
        np.tile(control.to_numpy(), (2, 1)), index=truth.index, columns=GENES
    )
    result = per_perturbation_metrics(no_change, truth, control)
    assert result["pearson_delta"].isna().all()
    assert result["pearson_delta_top20de"].isna().all()
    assert result["mse_top20de"].isna().all()
    expected_mse = ((truth - 1.0) ** 2).mean(axis=1)
    np.testing.assert_allclose(result["mse"], expected_mse)
    tiny = per_perturbation_metrics(truth, truth, control, {"A": ["g0"], "B": []})
    assert tiny["pearson_delta_top20de"].isna().all()
    assert tiny.loc["A", "mse_top20de"] == 0.0
    assert np.isnan(tiny.loc["B", "mse_top20de"])


def test_per_perturbation_metrics_validation(
    profiles: tuple[pd.DataFrame, pd.DataFrame, pd.Series],
) -> None:
    """Misaligned labels, genes or DE sets raise ValueError."""
    pred, truth, control = profiles
    with pytest.raises(ValueError, match="same perturbations"):
        per_perturbation_metrics(pred.iloc[:1], truth, control)
    with pytest.raises(ValueError, match="same genes"):
        per_perturbation_metrics(pred.iloc[:, :5], truth, control)
    with pytest.raises(ValueError, match="reference genes"):
        per_perturbation_metrics(pred, truth, control.iloc[:5])
    with pytest.raises(ValueError, match="duplicated"):
        per_perturbation_metrics(pd.concat([pred, pred]), truth, control)
    with pytest.raises(ValueError, match="reference has duplicated"):
        per_perturbation_metrics(pred, truth, pd.concat([control, control]))
    with pytest.raises(ValueError, match="no entry"):
        per_perturbation_metrics(pred, truth, control, {"A": ["g0"]})
    with pytest.raises(ValueError, match="not all in"):
        per_perturbation_metrics(pred, truth, control, {"A": ["x"], "B": ["g0"]})
