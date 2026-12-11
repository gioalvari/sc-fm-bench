"""Tests for week 2 features, cross-fitted scoring and metrics."""

import numpy as np
import pandas as pd
import pytest

from sc_fm_bench.genetics.features import (
    COVARIATES,
    chromosome_from_location,
    covariate_frame,
    fold_projections,
    proximity_mask,
    randomized_pca,
    readout_coordinates,
)
from sc_fm_bench.genetics.metrics import (
    average_precision,
    bootstrap_blocks,
    bootstrap_ci,
    delta_r2,
    mh_log_odds_ratio,
    partial_correlation,
    universe_percentile,
)
from sc_fm_bench.genetics.scoring import choose_lambda, cross_fit, ridge_path


@pytest.mark.parametrize(
    ("location", "expected"),
    [
        ("1p36.33", "1"),
        ("10q22.1", "10"),
        ("Xq28", "X"),
        ("Yp11.2", "Y"),
        ("mitochondria", "MT"),
        ("22", "22"),
        ("not on reference assembly", None),
        (None, None),
        ("", None),
    ],
)
def test_chromosome_from_location(location: object, expected: str | None) -> None:
    """HGNC cytogenetic locations are parsed to chromosomes."""
    assert chromosome_from_location(location) == expected


def test_readout_coordinates_keep_rules() -> None:
    """Off-autosome genes without coordinates are kept; others are dropped."""
    hgnc = pd.DataFrame(
        {
            "hgnc_id": ["HGNC:1", "HGNC:2", "HGNC:3"],
            "symbol": ["A", "XG", "LNC"],
            "entrez_id": ["1", "2", "3"],
            "ensembl_gene_id": ["E1", "E2", "E3"],
            "prev_symbol": [None, None, None],
            "location": ["1p36", "Xq28", "5q31"],
        }
    )
    magma = pd.DataFrame({"GENE": ["1"], "CHR": ["1"], "START": [100], "STOP": [200]})
    var = pd.DataFrame(
        {"gene_name": ["A", "XG", "LNC", "NONE"]}, index=["E1", "E2", "E3", "E9"]
    )
    out = readout_coordinates(var, hgnc, magma)
    assert out["keep"].tolist() == [True, True, False, False]
    assert out.loc["E2", "chromosome"] == "X" and np.isnan(out.loc["E2", "start"])
    assert out.loc["E1", "start"] == 100


def test_proximity_mask_modes() -> None:
    """Cis, whole-chromosome and no masking."""
    targets = pd.DataFrame(
        {"chromosome": ["1", "2"], "start": [1_000_000, 0], "stop": [1_100_000, 10]}
    )
    readout = pd.DataFrame(
        {
            "chromosome": ["1", "1", "2", "X", "3"],
            "start": [2_000_000, 2_200_000, 5_000_000, np.nan, 0],
            "stop": [2_050_000, 2_300_000, 5_000_100, np.nan, 10],
        }
    )
    cis = proximity_mask(targets, readout, 1_000_000, "cis")
    assert cis.tolist() == [
        [True, False, False, False, False],
        [False, False, False, False, False],
    ]
    chrom = proximity_mask(targets, readout, 1_000_000, "chromosome")
    assert chrom.sum(axis=1).tolist() == [2, 1]
    assert not proximity_mask(targets, readout, 1, "none").any()
    lonely = pd.DataFrame({"chromosome": ["7"], "start": [0], "stop": [1]})
    assert not proximity_mask(lonely, readout, 10, "cis").any()


def test_randomized_pca_matches_svd() -> None:
    """The randomized range finder recovers the leading principal axes."""
    rng = np.random.default_rng(0)
    scores = rng.standard_normal((200, 3)) * np.array([10.0, 5.0, 2.0])
    loadings = np.linalg.qr(rng.standard_normal((40, 3)))[0].T
    data = scores @ loadings + 0.01 * rng.standard_normal((200, 40))
    mean, comps = randomized_pca(data, 3, seed=1)
    _, _, vt = np.linalg.svd(data - data.mean(axis=0), full_matrices=False)
    np.testing.assert_allclose(np.abs(comps @ vt[:3].T), np.eye(3), atol=1e-3)
    np.testing.assert_allclose(mean, data.mean(axis=0), rtol=1e-5, atol=1e-5)
    assert randomized_pca(data[:2], 5)[1].shape == (2, 40)
    folds = np.repeat([0, 1], 100)
    proj = fold_projections(data, folds, 2)
    assert set(proj) == {0, 1} and proj[0].shape == (200, 2)


def test_covariate_frame() -> None:
    """Covariates come from the universe and the trait's MAGMA table."""
    genes = pd.DataFrame(
        {
            "entrez_id": ["1", "2"],
            "log_control_expr": [0.1, 0.2],
            "essential": [True, False],
            "knockdown": [0.9, 0.5],
            "de_count": [0, 9],
            "log_gene_length": [3.0, 4.0],
            "local_gene_density": [1, 2],
        },
        index=["E1", "E2"],
    )
    magma = pd.DataFrame(
        {"GENE": ["1"], "NSNPS": [np.e], "NPARAM": [3], "ZSTAT": [2.5]}
    )
    out = covariate_frame(genes, magma)
    assert list(out.columns) == [*COVARIATES, "z"]
    assert out.loc["E1", "log_nsnps"] == pytest.approx(1.0)
    assert out.loc["E2", "log_de_count"] == pytest.approx(np.log(10))
    assert np.isnan(out.loc["E2", "z"]) and out.loc["E1", "essential"] == 1.0


def test_ridge_path_and_lambda_choice() -> None:
    """Ridge matches the closed form; CV prefers small λ when signal is strong."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((120, 4))
    y = x @ np.array([1.0, -2.0, 0.0, 0.5]) + 0.1 * rng.standard_normal(120)
    coef = ridge_path(x, y, [3.0])[0]
    expected = np.linalg.solve(x.T @ x + 3.0 * np.eye(4), x.T @ y)
    np.testing.assert_allclose(coef, expected)
    groups = np.repeat(np.arange(4), 30)
    assert choose_lambda(x, y, groups, [0.1, 1e6]) == 0.1
    noise = rng.standard_normal(120)
    assert choose_lambda(x, noise, groups, [1e-3, 1e8]) == 1e8
    assert choose_lambda(x, y, np.zeros(120), [1.0, 2.0]) == 2.0


def test_cross_fit_matches_joint_penalised_solution() -> None:
    """FWL implementation equals ridge with unpenalised covariates."""
    rng = np.random.default_rng(2)
    n = 90
    cov = pd.DataFrame(rng.standard_normal((n, 2)), columns=["c1", "c2"])
    feats = rng.standard_normal((n, 3))
    y = pd.Series(cov["c1"] + feats[:, 0] + 0.3 * rng.standard_normal(n))
    folds = np.repeat([0, 1, 2], 30)
    lam = 5.0
    result = cross_fit(cov, y, folds, {f: feats for f in range(3)}, 3, [lam])
    assert result.lambdas == {0: lam, 1: lam, 2: lam}
    train, test = folds != 0, folds == 0
    c = cov.to_numpy()
    mean, sd = c[train].mean(0), c[train].std(0)
    design_c = np.column_stack([np.ones(n), (c - mean) / sd])
    fm, fs = feats[train].mean(0), feats[train].std(0)
    design_f = (feats - fm) / fs
    full = np.column_stack([design_c, design_f])
    penalty = np.diag([0.0] * 3 + [lam] * 3)
    coef = np.linalg.solve(
        full[train].T @ full[train] + penalty, full[train].T @ y[train]
    )
    np.testing.assert_allclose(result.frame.loc[test, "yhat"], full[test] @ coef)
    a0 = cross_fit(cov, y, folds, None, 0, [lam])
    assert (a0.frame["score_resid"] == 0).all() and a0.lambdas == {}
    np.testing.assert_allclose(a0.frame["yhat_a0"], result.frame["yhat_a0"])
    y_missing = y.copy()
    y_missing.iloc[:30] = np.nan
    partial = cross_fit(cov, y_missing, folds, None, 0, [lam])
    assert len(partial.frame) == 60


def test_z_metrics() -> None:
    """Incremental R² and partial correlation behave as defined."""
    y = np.array([1.0, 2.0, 3.0, 4.0])
    yr = np.array([1.0, -1.0, 1.0, -1.0])
    assert delta_r2(y, yr, yr) == pytest.approx(4 / 5)
    assert delta_r2(y, yr, np.zeros(4)) == 0
    assert delta_r2(y, yr, -yr) == pytest.approx(-12 / 5)
    assert np.isnan(delta_r2(np.ones(3), yr[:3], yr[:3]))
    assert partial_correlation(yr, 2 * yr) == pytest.approx(1.0)
    assert np.isnan(partial_correlation(yr, np.zeros(4)))


def test_average_precision_and_mh() -> None:
    """AP and the MH odds ratio on small worked examples."""
    labels = np.array([1, 0, 1, 0])
    assert average_precision(labels, np.array([4, 3, 2, 1])) == pytest.approx(
        (1 + 2 / 3) / 2
    )
    assert np.isnan(average_precision(np.zeros(3), np.arange(3)))
    top = np.array([1, 0, 0, 0])
    strata = np.array(["a", "a", "b", "b"])
    raw, log_c = mh_log_odds_ratio(labels, top, strata)
    assert np.isinf(raw) and log_c == pytest.approx(np.log(2.0))
    raw, _ = mh_log_odds_ratio(labels, np.zeros(4), strata)
    assert np.isnan(raw)
    labels2 = np.array([1, 0, 0, 1, 0, 0])
    top2 = np.array([1, 1, 0, 0, 1, 0])
    raw2, _ = mh_log_odds_ratio(labels2, top2, np.zeros(6))
    assert raw2 == pytest.approx((1 * 2 / 6) / (1 * 2 / 6))


def test_block_bootstrap() -> None:
    """Block resampling is deterministic and yields an interval around a constant."""
    samples = bootstrap_blocks(["1", "2", "3"], 50, seed=3)
    assert len(samples) == 50 and all(len(s) == 3 for s in samples)
    blocks = np.array(["1", "1", "2", "3"])
    est, lo, hi = bootstrap_ci(lambda idx: float(len(idx) > 0), blocks, samples, 0.9)
    assert (est, lo, hi) == (1.0, 1.0, 1.0)
    est, lo, hi = bootstrap_ci(lambda idx: float("nan"), blocks, samples, 0.9)
    assert np.isnan(lo) and np.isnan(hi)
    pct = universe_percentile(pd.Series([3.0, 1.0, 2.0, 2.0]))
    assert pct.tolist() == [1.0, 0.25, 0.625, 0.625]
