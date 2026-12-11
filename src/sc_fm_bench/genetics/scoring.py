"""Cross-fitted PoPS-style scoring of genes from features (week 2).

For each held-out chromosome group, a ridge regression of MAGMA z on
standardised features is fitted on the training groups with the A0 covariates
unpenalised. Unpenalised covariates are handled exactly through the
Frisch-Waugh-Lovell identity: z and every feature are residualised on the
covariates (OLS on training genes), the ridge is fitted on the residuals, and
the held-out prediction is

    ŷ = C_ho β_C + (F_ho − C_ho Γ) w

which equals the solution of ``min ||y − Cb − Fw||² + λ||w||²``. The penalty
λ is chosen by leave-one-group-out CV over the training groups (using the
outer-training residualisation and PCA; PCA is unsupervised, so this only
affects the choice of λ).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)


def _design(cov: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Return ``[1, standardised covariates]``."""
    return np.column_stack([np.ones(len(cov)), (cov - mean) / scale])


def _standardiser(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return column means and scales (1 where a column is constant)."""
    mean = np.nanmean(train, axis=0)
    scale = np.nanstd(train, axis=0)
    scale[~np.isfinite(scale) | (scale == 0)] = 1.0
    return mean, scale


def ridge_path(
    features: np.ndarray, target: np.ndarray, lambdas: Sequence[float]
) -> np.ndarray:
    """Solve ridge regression (no intercept) for several penalties at once.

    Parameters
    ----------
    features
        ``(n, k)`` design.
    target
        ``(n,)`` response.
    lambdas
        Penalties.

    Returns
    -------
    numpy.ndarray
        ``(len(lambdas), k)`` coefficients.
    """
    u, s, vt = np.linalg.svd(features, full_matrices=False)
    uty = u.T @ target
    lam = np.asarray(lambdas, dtype=float)[:, None]
    return (s / (s**2 + lam) * uty) @ vt


def choose_lambda(
    features: np.ndarray,
    target: np.ndarray,
    groups: np.ndarray,
    lambdas: Sequence[float],
) -> float:
    """Pick the ridge penalty by leave-one-group-out CV (summed squared error).

    Parameters
    ----------
    features
        ``(n, k)`` residualised training features.
    target
        ``(n,)`` residualised training response.
    groups
        Group label per row.
    lambdas
        Candidate penalties.

    Returns
    -------
    float
        The penalty with the lowest held-out squared error (largest on ties).
    """
    sse = np.zeros(len(lambdas))
    for group in np.unique(groups):
        held = groups == group
        if held.all():
            continue
        coefs = ridge_path(features[~held], target[~held], lambdas)
        resid = target[held][None, :] - coefs @ features[held].T
        sse += (resid**2).sum(axis=1)
    order = np.argsort(np.asarray(lambdas))[::-1]
    best = order[np.argmin(sse[order])]
    return float(lambdas[best])


@dataclass(frozen=True)
class CrossFitResult:
    """Out-of-fold predictions of one arm for one trait.

    Parameters
    ----------
    frame
        Indexed by gene with ``fold``, ``y`` (MAGMA z), ``y_resid``
        (covariate-residualised z, residualisation fitted in-fold),
        ``yhat_a0`` (covariates-only prediction), ``yhat`` (arm prediction)
        and ``score_resid`` (``yhat - yhat_a0``).
    lambdas
        Chosen penalty per fold (empty for A0).
    """

    frame: pd.DataFrame
    lambdas: dict[int, float]


def cross_fit(
    covariates: pd.DataFrame,
    y: pd.Series,
    folds: np.ndarray,
    projections: dict[int, np.ndarray] | None,
    k: int,
    lambdas: Sequence[float],
) -> CrossFitResult:
    """Cross-fit one arm for one trait.

    Parameters
    ----------
    covariates
        A0 covariates (no missing values), indexed by gene.
    y
        MAGMA z aligned with ``covariates``; genes with NaN are skipped.
    folds
        Fold label per gene.
    projections
        Output of :func:`sc_fm_bench.genetics.features.fold_projections`, or
        ``None`` for the covariates-only arm A0.
    k
        Number of leading components to use.
    lambdas
        Ridge penalty grid.

    Returns
    -------
    CrossFitResult
        Out-of-fold predictions.
    """
    cov = covariates.to_numpy(dtype=float)
    target = y.to_numpy(dtype=float)
    valid = np.isfinite(target) & np.isfinite(cov).all(axis=1)
    columns = ["fold", "y", "y_resid", "yhat_a0", "yhat", "score_resid"]
    out = pd.DataFrame(np.nan, index=covariates.index, columns=columns)
    chosen: dict[int, float] = {}
    for fold in np.unique(folds):
        test = valid & (folds == fold)
        train = valid & (folds != fold)
        if not test.any():
            continue
        c_mean, c_scale = _standardiser(cov[train])
        c_train = _design(cov[train], c_mean, c_scale)
        c_test = _design(cov[test], c_mean, c_scale)
        beta, *_ = np.linalg.lstsq(c_train, target[train], rcond=None)
        yhat_a0 = c_test @ beta
        yhat = yhat_a0.copy()
        if projections is not None:
            feats = projections[int(fold)][:, :k]
            f_mean, f_scale = _standardiser(feats[train])
            f_train = (feats[train] - f_mean) / f_scale
            f_test = (feats[test] - f_mean) / f_scale
            gamma, *_ = np.linalg.lstsq(c_train, f_train, rcond=None)
            f_train_r = f_train - c_train @ gamma
            f_test_r = f_test - c_test @ gamma
            y_train_r = target[train] - c_train @ beta
            lam = choose_lambda(f_train_r, y_train_r, folds[train], lambdas)
            w = ridge_path(f_train_r, y_train_r, [lam])[0]
            yhat = yhat_a0 + f_test_r @ w
            chosen[int(fold)] = lam
        rows = np.flatnonzero(test)
        out.iloc[rows, 0] = fold
        out.iloc[rows, 1] = target[test]
        out.iloc[rows, 2] = target[test] - yhat_a0
        out.iloc[rows, 3] = yhat_a0
        out.iloc[rows, 4] = yhat
        out.iloc[rows, 5] = yhat - yhat_a0
    return CrossFitResult(out.dropna(subset=["y"]), chosen)
