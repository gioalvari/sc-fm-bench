"""Normalisation, gene selection and pseudobulk helpers.

All functions operate on numpy/scipy objects and keep sparse matrices sparse.
"""

from collections.abc import Iterable, Sequence
from typing import TypeAlias

import numpy as np
import pandas as pd
import scipy.sparse as sp

from sc_fm_bench.logging import get_logger

logger = get_logger(__name__)

TARGET_SUM = 1e4
N_MEAN_BINS = 20

Matrix: TypeAlias = np.ndarray | sp.spmatrix | sp.sparray


def normalize_log1p(counts: Matrix, target_sum: float = TARGET_SUM) -> sp.csr_matrix:
    """Library-size normalise to ``target_sum`` and apply ``log1p``.

    Equivalent to ``scanpy.pp.normalize_total(target_sum=1e4)`` followed by
    ``scanpy.pp.log1p``. Cells with zero total counts stay all-zero.

    Parameters
    ----------
    counts
        Raw count matrix, cells x genes (dense or sparse).
    target_sum
        Total counts per cell after scaling.

    Returns
    -------
    scipy.sparse.csr_matrix
        ``float32`` log-normalised expression.
    """
    matrix = sp.csr_matrix(counts, dtype=np.float32)
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.zeros_like(totals, dtype=np.float64)
    nonzero = totals > 0
    scale[nonzero] = target_sum / totals[nonzero]
    normalized = sp.csr_matrix(sp.diags(scale) @ matrix, dtype=np.float32)
    np.log1p(normalized.data, out=normalized.data)
    return normalized


def _column_mean_var(matrix: Matrix) -> tuple[np.ndarray, np.ndarray]:
    if sp.issparse(matrix):
        csr = sp.csr_matrix(matrix, dtype=np.float64)
        mean = np.asarray(csr.mean(axis=0)).ravel()
        mean_sq = np.asarray(csr.multiply(csr).mean(axis=0)).ravel()
    else:
        dense = np.asarray(matrix, dtype=np.float64)
        mean = dense.mean(axis=0)
        mean_sq = (dense**2).mean(axis=0)
    n = matrix.shape[0]
    var = (mean_sq - mean**2) * (n / max(n - 1, 1))
    return mean, np.clip(var, 0.0, None)


def dispersion_scores(matrix: Matrix, n_bins: int = N_MEAN_BINS) -> np.ndarray:
    """Return mean-binned, z-scored log dispersions per gene.

    A simplified Seurat-v1 style criterion computed directly on log-normalised
    values: ``dispersion = var / mean``, log-transformed, then standardised
    within ``n_bins`` equal-width bins of the mean. Genes with zero mean get
    ``-inf``. Bins holding a single gene get a normalised dispersion of 1, as
    in scanpy's ``flavor="seurat"``.

    Parameters
    ----------
    matrix
        Log-normalised expression, cells x genes.
    n_bins
        Number of mean-expression bins.

    Returns
    -------
    numpy.ndarray
        One score per gene; larger means more variable.
    """
    mean, var = _column_mean_var(matrix)
    scores = np.full(mean.shape, -np.inf)
    expressed = mean > 0
    if not expressed.any():
        return scores
    dispersion = np.log(np.maximum(var[expressed] / mean[expressed], 1e-12))
    bins = pd.cut(pd.Series(mean[expressed]), bins=n_bins, labels=False)
    frame = pd.DataFrame({"bin": bins.to_numpy(), "dispersion": dispersion})
    grouped = frame.groupby("bin")["dispersion"]
    bin_mean = grouped.transform("mean").to_numpy()
    bin_std = grouped.transform("std").to_numpy()
    normalized = np.ones_like(dispersion)
    valid = np.isfinite(bin_std) & (bin_std > 0)
    normalized[valid] = (dispersion[valid] - bin_mean[valid]) / bin_std[valid]
    scores[expressed] = normalized
    return scores


def select_hvgs(
    matrix: Matrix,
    genes: Sequence[str],
    n_top: int,
    force_include: Iterable[str] = (),
) -> list[str]:
    """Select highly variable genes, always keeping ``force_include`` genes.

    Forced genes present in ``genes`` are taken first; the remaining slots up to
    ``n_top`` are filled by :func:`dispersion_scores` rank. Call this on
    training cells only to avoid test leakage.

    Parameters
    ----------
    matrix
        Log-normalised expression of the training cells, cells x genes.
    genes
        Gene names matching the columns of ``matrix``.
    n_top
        Target number of genes. The result is larger only if more than
        ``n_top`` genes are forced.
    force_include
        Genes to keep regardless of variability (e.g. perturbation targets).

    Returns
    -------
    list[str]
        Selected genes in their original column order.
    """
    gene_index = pd.Index(genes)
    forced = gene_index.isin(list(force_include))
    scores = dispersion_scores(matrix)
    scores[forced] = np.inf
    n_keep = max(n_top, int(forced.sum()))
    order = np.argsort(-scores, kind="stable")[:n_keep]
    order = order[np.isfinite(scores[order]) | forced[order]]
    keep = np.sort(order)
    logger.info(
        "Selected %d genes (%d forced perturbation targets)", keep.size, forced.sum()
    )
    return [str(gene) for gene in gene_index[keep]]


def pseudobulk(
    matrix: Matrix, labels: Sequence[str], genes: Sequence[str]
) -> pd.DataFrame:
    """Average expression per label.

    Parameters
    ----------
    matrix
        Expression, cells x genes (dense or sparse).
    labels
        One perturbation label per cell.
    genes
        Column names.

    Returns
    -------
    pandas.DataFrame
        Index: sorted unique labels; columns: ``genes``.
    """
    codes, uniques = pd.factorize(np.asarray(labels), sort=True)
    n_groups = len(uniques)
    counts = np.bincount(codes, minlength=n_groups).astype(np.float64)
    indicator = sp.csr_matrix(
        (1.0 / counts[codes], (codes, np.arange(len(codes)))),
        shape=(n_groups, len(codes)),
    )
    means = indicator @ matrix
    dense = means.toarray() if sp.issparse(means) else np.asarray(means)
    return pd.DataFrame(
        dense, index=pd.Index(uniques, name="perturbation"), columns=list(genes)
    )
