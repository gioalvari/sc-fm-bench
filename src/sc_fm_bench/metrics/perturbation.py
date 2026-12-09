"""Delta-based metrics for held-out perturbation-effect prediction.

Differentially expressed (DE) gene sets used here are computed from the
held-out ground-truth cells versus control cells, the field convention
introduced by GEARS. They are identical for every model and are used for
evaluation only, never for training or model selection.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from sc_fm_bench.metrics._utils import align_profiles, de_positions, pearson_or_nan

METRIC_COLUMNS = ("pearson_delta", "pearson_delta_top20de", "mse", "mse_top20de")


def _group_mean_var(matrix: np.ndarray | sparse.spmatrix) -> tuple[np.ndarray, int]:
    """Return per-gene mean and unbiased variance stacked, plus the cell count."""
    n_cells = matrix.shape[0]
    if sparse.issparse(matrix):
        csr = sparse.csr_matrix(matrix, dtype=float)
        mean = np.asarray(csr.mean(axis=0)).ravel()
        mean_sq = np.asarray(csr.multiply(csr).mean(axis=0)).ravel()
        var = (mean_sq - mean**2) * n_cells / (n_cells - 1)
    else:
        dense = np.asarray(matrix, dtype=float)
        mean = dense.mean(axis=0)
        var = dense.var(axis=0, ddof=1)
    return np.vstack([mean, np.maximum(var, 0.0)]), n_cells


def top_k_de_genes(
    cells: np.ndarray | sparse.spmatrix,
    labels: Sequence[str],
    genes: Sequence[str],
    control_label: str = "control",
    k: int = 20,
    exclude_dropouts: bool = False,
) -> dict[str, list[str]]:
    """Rank genes by Welch t-statistic against control cells.

    Re-implements the GEARS convention (``gears/data_utils.py``,
    ``rank_genes_groups_by_cov``): ``scanpy.tl.rank_genes_groups`` with
    ``method="t-test"`` (Welch, unbiased variances) on log-normalised data,
    ``reference=control`` and ``rankby_abs=True``; the top ``k`` genes by
    absolute score form the DE set (GEARS uses ``k=20``). As in scanpy, NaN
    scores (zero variance and zero difference) are set to 0 while infinite
    scores are kept. Ties are broken by gene order (stable sort), which may
    differ from scanpy's ``argpartition`` order on exact ties.

    With ``exclude_dropouts=True`` genes are first restricted to GEARS'
    "non-dropout" genes (``top_non_dropout_de_20``): genes with a non-zero mean
    in the perturbation, or zero in both perturbation and control.

    These DE sets are evaluation-only: compute them from held-out ground truth
    versus control, never use them for training or model selection.

    Parameters
    ----------
    cells : numpy.ndarray or scipy.sparse matrix
        Log-normalised expression (cells x genes).
    labels : Sequence of str
        Perturbation label of each cell.
    genes : Sequence of str
        Gene names of the columns of ``cells``.
    control_label : str, default="control"
        Label of the reference control cells.
    k : int, default=20
        Number of top genes returned per perturbation.
    exclude_dropouts : bool, default=False
        Restrict the ranking to GEARS non-dropout genes.

    Returns
    -------
    dict of str to list of str
        Perturbation -> top-``k`` genes ordered by decreasing ``|t|``.

    Raises
    ------
    ValueError
        On shape mismatches, ``k < 1``, or groups (control included) with fewer
        than two cells.
    """
    if k < 1:
        raise ValueError("k must be positive.")
    if cells.ndim != 2:
        raise ValueError("cells must be a two-dimensional cells x genes matrix.")
    label_array = np.asarray([str(label) for label in labels])
    gene_index = pd.Index([str(gene) for gene in genes])
    if cells.shape != (label_array.size, len(gene_index)):
        raise ValueError(
            f"cells has shape {cells.shape} but there are {label_array.size} labels "
            f"and {len(gene_index)} genes."
        )
    if gene_index.has_duplicates:
        raise ValueError("genes contains duplicates.")
    matrix = sparse.csr_matrix(cells) if sparse.issparse(cells) else cells
    control_mask = label_array == control_label
    if control_mask.sum() < 2:
        raise ValueError(f"Need at least two {control_label!r} cells for the t-test.")
    (control_mean, control_var), n_control = _group_mean_var(matrix[control_mask])
    result: dict[str, list[str]] = {}
    for group in pd.unique(label_array):
        if group == control_label:
            continue
        mask = label_array == group
        if mask.sum() < 2:
            raise ValueError(f"Perturbation {group!r} has fewer than two cells.")
        (mean, var), n_group = _group_mean_var(matrix[mask])
        with np.errstate(divide="ignore", invalid="ignore"):
            scores = (mean - control_mean) / np.sqrt(
                var / n_group + control_var / n_control
            )
        scores[np.isnan(scores)] = 0.0
        candidates = np.arange(len(gene_index))
        if exclude_dropouts:
            keep = (mean != 0) | (control_mean == 0)
            candidates = candidates[keep]
        order = candidates[np.argsort(-np.abs(scores[candidates]), kind="stable")]
        result[str(group)] = [str(gene) for gene in gene_index[order[:k]]]
    return result


def per_perturbation_metrics(
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    control_mean: pd.Series,
    top_de: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Score predicted pseudobulk profiles against ground truth.

    Deltas are taken with respect to ``control_mean`` (the GEARS / Ahlmann-Eltze
    ``pearson_delta`` convention). ``mse`` is computed on expression values,
    which equals the MSE on deltas because the same control is subtracted.

    Parameters
    ----------
    pred : pandas.DataFrame
        Predicted mean log-normalised expression (perturbations x genes).
    truth : pandas.DataFrame
        Ground-truth means with exactly the same perturbations and genes.
    control_mean : pandas.Series
        Control mean expression indexed by the same genes.
    top_de : Mapping of str to Sequence of str, optional
        Evaluation-only DE genes per perturbation (see :func:`top_k_de_genes`).
        When ``None`` the ``*_top20de`` columns are NaN.

    Returns
    -------
    pandas.DataFrame
        Index = perturbations (``pred`` order); columns ``pearson_delta``,
        ``pearson_delta_top20de``, ``mse``, ``mse_top20de``. Undefined values
        (zero variance, fewer than two genes, non-finite input) are NaN; no
        perturbation is dropped.

    Raises
    ------
    ValueError
        On misaligned perturbations or genes, or invalid ``top_de`` entries.
    """
    pred_aligned, truth_aligned, control = align_profiles(pred, truth, control_mean)
    pred_delta = pred_aligned.to_numpy() - control.to_numpy()
    true_delta = truth_aligned.to_numpy() - control.to_numpy()
    rows: list[dict[str, float]] = []
    for i, label in enumerate(pred_aligned.index):
        positions = de_positions(top_de, str(label), truth_aligned.columns)
        errors = (pred_delta[i] - true_delta[i]) ** 2
        row = {
            "pearson_delta": pearson_or_nan(pred_delta[i], true_delta[i]),
            "mse": float(errors.mean()) if errors.size else float("nan"),
            "pearson_delta_top20de": float("nan"),
            "mse_top20de": float("nan"),
        }
        if positions is not None:
            row["pearson_delta_top20de"] = pearson_or_nan(
                pred_delta[i, positions], true_delta[i, positions]
            )
            if positions.size:
                row["mse_top20de"] = float(errors[positions].mean())
        rows.append(row)
    return pd.DataFrame(
        rows,
        index=pd.Index(pred_aligned.index, name="perturbation"),
        columns=list(METRIC_COLUMNS),
        dtype=float,
    )
