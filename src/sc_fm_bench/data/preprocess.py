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
CHUNK_NNZ = 1 << 24
CHUNK_GENES = 512

Matrix: TypeAlias = np.ndarray | sp.spmatrix | sp.sparray


def _row_scale(totals: np.ndarray, target_sum: float) -> np.ndarray:
    scale = np.zeros(totals.shape, dtype=np.float64)
    nonzero = totals > 0
    scale[nonzero] = target_sum / totals[nonzero]
    return scale


def _log1p_scaled(values: np.ndarray, scale: np.ndarray) -> np.ndarray:
    # Same arithmetic as normalize_log1p: float64 scaling, float32 log1p.
    return np.log1p((values * scale).astype(np.float32))


def library_sizes(counts: Matrix) -> np.ndarray:
    """Return total counts per cell without copying the matrix.

    Parameters
    ----------
    counts
        Raw count matrix, cells x genes.

    Returns
    -------
    numpy.ndarray
        ``float64`` row sums. Sparse float32 input is summed with a float32
        mat-vec, which is exact for integer totals below 2**24.
    """
    if sp.issparse(counts):
        ones = np.ones(counts.shape[1], dtype=counts.dtype)
        return np.asarray(counts @ ones, dtype=np.float64).ravel()
    return np.asarray(counts, dtype=np.float64).sum(axis=1)


def normalize_log1p(
    counts: Matrix,
    target_sum: float = TARGET_SUM,
    totals: np.ndarray | None = None,
) -> sp.csr_matrix | sp.csc_matrix:
    """Library-size normalise to ``target_sum`` and apply ``log1p``.

    Equivalent to ``scanpy.pp.normalize_total(target_sum=1e4)`` followed by
    ``scanpy.pp.log1p``. Cells with zero total counts stay all-zero.

    The matrix is processed in chunks: for ``float32`` CSR/CSC input the
    result *shares* ``indices``/``indptr`` with ``counts`` and only a new
    ``data`` array is allocated (CSC input, the scPerturb on-disk format,
    stays CSC). Arithmetic: ``float64`` scaling, cast to ``float32``, then
    ``log1p`` in ``float32``.

    Parameters
    ----------
    counts
        Raw count matrix, cells x genes (dense or sparse).
    target_sum
        Total counts per cell after scaling.
    totals
        Library size per cell; defaults to the row sums of ``counts``. Pass
        the totals over *all* genes when ``counts`` is a gene subset.

    Returns
    -------
    scipy.sparse.csr_matrix or scipy.sparse.csc_matrix
        ``float32`` log-normalised expression (CSC only for float32 CSC input).
    """
    if (
        isinstance(counts, sp.csc_matrix | sp.csc_array)
        and counts.dtype == np.float32
        and counts.has_canonical_format
    ):
        csc = sp.csc_matrix(counts, copy=False)
        if totals is None:
            totals = library_sizes(csc)
        scale = _row_scale(np.asarray(totals, dtype=np.float64), target_sum)
        data = np.empty_like(csc.data)
        for start in range(0, data.size, CHUNK_NNZ):
            stop = min(start + CHUNK_NNZ, data.size)
            rows = csc.indices[start:stop]
            data[start:stop] = _log1p_scaled(csc.data[start:stop], scale[rows])
        return sp.csc_matrix(
            (data, csc.indices, csc.indptr), shape=csc.shape, copy=False
        )
    matrix = sp.csr_matrix(counts, dtype=np.float32)
    if totals is None:
        totals = library_sizes(matrix)
    scale = _row_scale(np.asarray(totals, dtype=np.float64), target_sum)
    # Row blocks: a new float32 ``data`` array only; index arrays are shared.
    data = np.empty_like(matrix.data)
    rows_per_block = max(1, CHUNK_NNZ // max(1, matrix.shape[1]))
    for first in range(0, matrix.shape[0], rows_per_block):
        last = min(first + rows_per_block, matrix.shape[0])
        start, stop = matrix.indptr[first], matrix.indptr[last]
        row_ids = np.repeat(
            np.arange(first, last), np.diff(matrix.indptr[first : last + 1])
        )
        data[start:stop] = _log1p_scaled(matrix.data[start:stop], scale[row_ids])
    return sp.csr_matrix(
        (data, matrix.indices, matrix.indptr), shape=matrix.shape, copy=False
    )


def _column_mean_var(
    matrix: Matrix,
    row_mask: np.ndarray | None = None,
    row_scale: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if sp.issparse(matrix):
        return _sparse_column_mean_var(matrix, row_mask, row_scale)
    dense = np.asarray(matrix, dtype=np.float64)
    if row_scale is not None:
        dense = _log1p_scaled(dense, row_scale[:, None]).astype(np.float64)
    if row_mask is not None:
        dense = dense[row_mask]
    mean = dense.mean(axis=0)
    mean_sq = (dense**2).mean(axis=0)
    n = dense.shape[0]
    var = (mean_sq - mean**2) * (n / max(n - 1, 1))
    return mean, np.clip(var, 0.0, None)


def _sparse_column_mean_var(
    matrix: sp.spmatrix | sp.sparray,
    row_mask: np.ndarray | None,
    row_scale: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    # Column blocks keep the float64 working copy small (no full-matrix
    # float64 or row-subset copy). With ``row_scale`` the block holds raw
    # counts and is log-normalised on the fly.
    csc = sp.csc_matrix(matrix, copy=False)
    rows = None if row_mask is None else np.flatnonzero(row_mask)
    n = csc.shape[0] if rows is None else rows.size
    scale = None
    if row_scale is not None:
        scale = row_scale if rows is None else row_scale[rows]
    n_genes = csc.shape[1]
    total = np.zeros(n_genes)
    total_sq = np.zeros(n_genes)
    for start in range(0, n_genes, CHUNK_GENES):
        stop = min(start + CHUNK_GENES, n_genes)
        block = csc[:, start:stop]
        if rows is not None:
            block = block[rows]
        block = sp.csc_matrix(block, dtype=np.float64)
        if scale is not None:
            block.data = _log1p_scaled(block.data, scale[block.indices]).astype(
                np.float64
            )
        total[start:stop] = np.asarray(block.sum(axis=0)).ravel()
        block.data **= 2
        total_sq[start:stop] = np.asarray(block.sum(axis=0)).ravel()
    mean = total / max(n, 1)
    mean_sq = total_sq / max(n, 1)
    var = (mean_sq - mean**2) * (n / max(n - 1, 1))
    return mean, np.clip(var, 0.0, None)


def dispersion_scores(
    matrix: Matrix,
    n_bins: int = N_MEAN_BINS,
    row_mask: np.ndarray | None = None,
    counts_totals: np.ndarray | None = None,
) -> np.ndarray:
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
    row_mask
        Optional boolean mask of the cells to use (avoids copying a row
        subset of a large sparse matrix).
    counts_totals
        When given, ``matrix`` holds raw counts and is log-normalised on the
        fly (as :func:`normalize_log1p`) with these per-cell library sizes,
        so the full log-normalised matrix is never materialised.

    Returns
    -------
    numpy.ndarray
        One score per gene; larger means more variable.
    """
    row_scale = None
    if counts_totals is not None:
        row_scale = _row_scale(np.asarray(counts_totals, dtype=np.float64), TARGET_SUM)
    mean, var = _column_mean_var(matrix, row_mask, row_scale)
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
    row_mask: np.ndarray | None = None,
    counts_totals: np.ndarray | None = None,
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
    row_mask
        Optional boolean mask selecting the (training) cells of ``matrix``.
    counts_totals
        Per-cell library sizes when ``matrix`` holds raw counts (see
        :func:`dispersion_scores`).

    Returns
    -------
    list[str]
        Selected genes in their original column order.
    """
    scores = dispersion_scores(matrix, row_mask=row_mask, counts_totals=counts_totals)
    return _select_by_scores(scores, genes, n_top, force_include)


def _select_by_scores(
    scores: np.ndarray,
    genes: Sequence[str],
    n_top: int,
    force_include: Iterable[str],
) -> list[str]:
    """Keep forced genes plus the best-scoring rest, in column order."""
    gene_index = pd.Index(genes)
    forced = gene_index.isin(list(force_include))
    scores = np.array(scores, dtype=np.float64)
    scores[forced] = np.inf
    n_keep = max(n_top, int(forced.sum()))
    order = np.argsort(-scores, kind="stable")[:n_keep]
    order = order[np.isfinite(scores[order]) | forced[order]]
    keep = np.sort(order)
    logger.info(
        "Selected %d genes (%d forced perturbation targets)", keep.size, forced.sum()
    )
    return [str(gene) for gene in gene_index[keep]]


def select_top_mean_genes(
    matrix: Matrix,
    genes: Sequence[str],
    n_top: int,
    force_include: Iterable[str] = (),
    row_mask: np.ndarray | None = None,
    counts_totals: np.ndarray | None = None,
) -> list[str]:
    """Select the genes with the highest mean expression in ``row_mask`` cells.

    With ``row_mask`` selecting the control cells this keeps the genes the
    Ahlmann-Eltze et al. metrics are computed on (the most expressed control
    genes, :mod:`sc_fm_bench.metrics.ahlmann_eltze`). Ties keep column order
    (stable sort, R ``ties = "first"``); ``force_include`` genes are always
    kept, on top of the ``n_top`` best.

    Parameters
    ----------
    matrix
        Log-normalised expression (or raw counts with ``counts_totals``),
        cells x genes.
    genes
        Gene names matching the columns of ``matrix``.
    n_top
        Number of top-mean genes.
    force_include
        Genes to keep regardless of their mean (e.g. perturbation targets).
    row_mask
        Boolean mask of the cells to average over.
    counts_totals
        Per-cell library sizes when ``matrix`` holds raw counts.

    Returns
    -------
    list[str]
        Selected genes in their original column order.
    """
    row_scale = None
    if counts_totals is not None:
        row_scale = _row_scale(np.asarray(counts_totals, dtype=np.float64), TARGET_SUM)
    mean, _ = _column_mean_var(matrix, row_mask, row_scale)
    gene_index = pd.Index(genes)
    forced = gene_index.isin(list(force_include))
    top = np.argsort(-mean, kind="stable")[:n_top]
    keep = np.union1d(top, np.flatnonzero(forced))
    logger.info(
        "Selected %d genes (%d top control-mean, %d forced targets)",
        keep.size,
        top.size,
        forced.sum(),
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
