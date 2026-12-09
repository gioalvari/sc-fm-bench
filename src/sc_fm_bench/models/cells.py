"""Cell-level synthesis of mean-only perturbation predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import sparse

from sc_fm_bench.models.predictors import CONTROL_LABEL


def synthesize_cells(
    pred_means: pd.DataFrame,
    control_cells: np.ndarray | sparse.spmatrix,
    control_mean: pd.Series,
    n_cells: int,
    rng: np.random.Generator,
    control_label: str = CONTROL_LABEL,
    pert_col: str = "perturbation",
) -> AnnData:
    """Turn predicted pseudobulk profiles into synthetic single cells.

    Cell-level evaluators such as cell-eval compute differential expression and
    distributional metrics on cells. A mean-only prediction replicated ``n``
    times would have zero within-perturbation variance, which makes t-tests and
    discrimination metrics degenerate. Instead, for every perturbation ``p``
    this function resamples ``n_cells`` real control cells *with replacement*
    and shifts each of them by the predicted delta
    ``pred_means.loc[p] - control_mean``, clipping at zero (log-normalised
    expression is non-negative). The cell-to-cell noise is therefore the
    control noise, identical across models, so differences between models come
    only from their predicted means. ``n_cells`` resampled, unshifted control
    cells labelled ``control_label`` are prepended as the reference group.

    Clipping makes the synthetic mean differ slightly from the predicted mean
    for genes whose predicted expression is close to zero.

    Parameters
    ----------
    pred_means : pandas.DataFrame
        Predicted mean log-normalised expression (perturbations x genes). Must
        not contain the control label.
    control_cells : numpy.ndarray or scipy.sparse matrix
        Control cells (cells x genes), columns in ``pred_means.columns`` order.
    control_mean : pandas.Series
        Control mean expression indexed by the genes of ``pred_means``.
    n_cells : int
        Number of synthetic cells per perturbation (and for the control).
    rng : numpy.random.Generator
        Random generator used for resampling control cells.
    control_label : str, default="control"
        Label written for the control cells.
    pert_col : str, default="perturbation"
        Name of the ``obs`` column holding perturbation labels.

    Returns
    -------
    anndata.AnnData
        Dense float32 matrix with ``n_cells * (n_perturbations + 1)`` cells,
        ``var_names`` equal to ``pred_means.columns`` and ``obs[pert_col]``.

    Raises
    ------
    ValueError
        On misaligned genes, missing control cells, a control row in
        ``pred_means``, non-finite predictions or ``n_cells < 1``.
    """
    if n_cells < 1:
        raise ValueError("n_cells must be positive.")
    genes = pred_means.columns
    if genes.has_duplicates or pred_means.index.has_duplicates:
        raise ValueError("pred_means has duplicated genes or perturbation labels.")
    if control_label in pred_means.index:
        raise ValueError(
            f"pred_means must not contain the control label {control_label!r}."
        )
    if set(genes) != set(control_mean.index) or len(control_mean) != len(genes):
        raise ValueError("control_mean genes do not match pred_means columns.")
    if control_cells.ndim != 2 or control_cells.shape[1] != len(genes):
        raise ValueError(
            "control_cells must be a cells x genes matrix with "
            f"{len(genes)} columns in pred_means column order."
        )
    n_control = control_cells.shape[0]
    if n_control == 0:
        raise ValueError("control_cells is empty.")
    predicted = pred_means.to_numpy(dtype=float)
    if not np.all(np.isfinite(predicted)):
        raise ValueError("pred_means contains non-finite values.")
    deltas = predicted - control_mean.reindex(genes).to_numpy(dtype=float)

    def _sample() -> np.ndarray:
        rows: Any = control_cells[rng.integers(0, n_control, size=n_cells)]
        if sparse.issparse(rows):
            rows = rows.toarray()
        return np.asarray(rows, dtype=float)

    blocks = [_sample()]
    labels = [control_label] * n_cells
    for label, delta in zip(pred_means.index, deltas, strict=True):
        blocks.append(np.clip(_sample() + delta, 0.0, None))
        labels.extend([str(label)] * n_cells)
    matrix = np.vstack(blocks).astype(np.float32)
    categories = [control_label, *(str(label) for label in pred_means.index)]
    obs = pd.DataFrame(
        {pert_col: pd.Categorical(labels, categories=categories)},
        index=pd.Index([f"cell_{i}" for i in range(len(labels))]),
    )
    var = pd.DataFrame(index=pd.Index([str(gene) for gene in genes]))
    return AnnData(X=matrix, obs=obs, var=var)
